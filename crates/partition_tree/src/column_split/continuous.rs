//! Continuous column split searcher.
//!
//! Handles `Float64`, `Float32` and similar continuous numeric columns
//! using a presorted scan with a moving XY pointer.
use std::sync::Arc;

use super::{clip_candidate_positions, cumsum, split_nulls};
use crate::dataset_view::ColumnView;
use crate::loss::CellStats;
use crate::split_result::{ContinuousSplitOp, SplitKind, SplitPoint};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ContinuousCandidate {
    pub boundary_position: usize,
    pub threshold: f64,
}

pub(crate) trait ContinuousTargetCandidateGenerator: Send + Sync {
    fn generate(
        &self,
        sorted_y: &[u32],
        valid_boundaries: &[usize],
        column: &dyn ColumnView,
        max_candidates: Option<usize>,
    ) -> Vec<ContinuousCandidate>;
}

pub(crate) fn interpolate_finite(left: f64, right: f64, fraction: f64) -> f64 {
    debug_assert!(left.is_finite() && right.is_finite());
    debug_assert!(left < right);
    debug_assert!((0.0..=1.0).contains(&fraction));

    if left.is_sign_negative() == right.is_sign_negative() {
        left + fraction * (right - left)
    } else {
        (1.0 - fraction) * left + fraction * right
    }
}

pub(crate) fn interpolate_strictly_between(left: f64, right: f64, fraction: f64) -> Option<f64> {
    debug_assert!(left.is_finite() && right.is_finite());
    debug_assert!(left < right);
    debug_assert!((0.0..=1.0).contains(&fraction));

    let interpolated = interpolate_finite(left, right, fraction);
    let threshold = if interpolated <= left {
        left.next_up()
    } else if interpolated >= right {
        right.next_down()
    } else {
        interpolated
    };
    (threshold.is_finite() && left < threshold && threshold < right).then_some(threshold)
}

fn ordinary_continuous_candidates(
    candidates: &[u32],
    valid_candidate_positions: &[usize],
    col: &dyn ColumnView,
    max_candidates: Option<usize>,
) -> Vec<ContinuousCandidate> {
    clip_candidate_positions(valid_candidate_positions, max_candidates)
        .into_iter()
        .filter_map(|boundary_position| {
            let left = col.get_f64(candidates[boundary_position] as usize)?;
            let right = col.get_f64(candidates[boundary_position + 1] as usize)?;
            let threshold = interpolate_strictly_between(left, right, 0.5)?;
            Some(ContinuousCandidate {
                boundary_position,
                threshold,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// ContinuousColumnSplitSearcher
// ---------------------------------------------------------------------------

/// Presorted-scan split search for continuous columns.
///
/// ## Algorithm
///
/// 1. Extract the node-local presorted lists for the split column and
///    separate null from non-null indices.
/// 2. Choose the **candidate list** based on split kind:
///    `sorted_x` for `XSplit`, `sorted_y` for `YSplit`.
/// 3. Build prefix sums on the candidate list weights.
/// 4. Use a **moving pointer** on `sorted_xy` to compute `w_xy_left` at
///    each candidate midpoint threshold.
/// 5. Evaluate gain at each midpoint; return the best.
///
/// Both `none_to_left = true` and `false` are tried.
///
/// ## Complexity
///
/// $O(n \log n)$ for the initial sort (done once at dataset construction),
/// $O(n)$ per split search where $n$ is the node's sample count.
pub struct ContinuousColumnSplitSearcher {
    target_candidate_generator: Option<Arc<dyn ContinuousTargetCandidateGenerator>>,
}

impl ContinuousColumnSplitSearcher {
    pub fn new() -> Self {
        Self {
            target_candidate_generator: None,
        }
    }

    pub(crate) fn with_target_candidate_generator(
        generator: Arc<dyn ContinuousTargetCandidateGenerator>,
    ) -> Self {
        Self {
            target_candidate_generator: Some(generator),
        }
    }
}

impl Default for ContinuousColumnSplitSearcher {
    fn default() -> Self {
        Self::new()
    }
}

impl super::BuiltInScanner for ContinuousColumnSplitSearcher {
    fn scan<const BOTH_ROUTES: bool>(
        &self,
        ctx: &super::ColumnScanContext<'_>,
        mut offer: impl FnMut(crate::selection::CandidateView<'_>, bool) -> bool,
    ) -> Option<SplitPoint> {
        let super::ColumnScanContext {
            node,
            cell,
            col,
            split_kind,
            dataset,
            loss,
            restrictions,
            max_candidate_split_points,
            context,
            ..
        } = *ctx;

        let col_name = col.name();
        let weights_xy = dataset.weights_xy();
        let weights_x = dataset.weights_x();
        let weights_y = dataset.weights_y();

        let sx = node.sorted.sorted_x.get(col_name)?;
        let sy = node.sorted.sorted_y.get(col_name)?;
        let sxy = node.sorted.sorted_xy.get(col_name)?;

        // Separate nulls and compute their weights
        let (sx_some, wx_null) = split_nulls(sx, col, weights_x);
        let (sy_some, wy_null) = split_nulls(sy, col, weights_y);
        let (sxy_some, wxy_null) = split_nulls(sxy, col, weights_xy);

        // Total weights at parent
        let w_x_parent: f64 = sx_some.iter().map(|&i| weights_x[i as usize]).sum::<f64>() + wx_null;
        let w_y_parent: f64 = sy_some.iter().map(|&i| weights_y[i as usize]).sum::<f64>() + wy_null;
        let w_xy_parent: f64 = sxy_some
            .iter()
            .map(|&i| weights_xy[i as usize])
            .sum::<f64>()
            + wxy_null;

        let vol_parent = cell.target_volume();
        let parent_stats = CellStats::new(w_xy_parent, w_x_parent, w_y_parent, vol_parent);

        // Choose candidate list based on split kind
        let candidates = match split_kind {
            SplitKind::XSplit => &sx_some,
            SplitKind::YSplit => &sy_some,
        };

        if candidates.len() < 2 {
            return None;
        }

        // Only keep boundaries where the sorted column value actually changes.
        // If adjacent candidates have the same value, their midpoint would not
        // separate any rows and therefore cannot produce a real split.
        let ordinary = split_kind == SplitKind::XSplit || self.target_candidate_generator.is_none();
        let valid_candidate_positions: Vec<usize> = (0..candidates.len() - 1)
            .filter(|&k| {
                let i0 = candidates[k] as usize;
                let i1 = candidates[k + 1] as usize;

                matches!(
                    (col.get_f64(i0), col.get_f64(i1)),
                    (Some(v0), Some(v1)) if (v0 - v1).abs() >= f64::EPSILON && (!ordinary || v0.next_up() < v1)
                )
            })
            .collect();
        let mut generated_candidates = match (split_kind, &self.target_candidate_generator) {
            (SplitKind::YSplit, Some(generator)) => generator.generate(
                &sy_some,
                &valid_candidate_positions,
                col,
                max_candidate_split_points,
            ),
            _ => ordinary_continuous_candidates(
                candidates,
                &valid_candidate_positions,
                col,
                max_candidate_split_points,
            ),
        };
        let interval = cell
            .get_rule(col_name)?
            .as_any()
            .downcast_ref::<crate::rules::ContinuousInterval>()?;
        generated_candidates.retain(|candidate| {
            let k = candidate.boundary_position;
            candidates
                .get(k)
                .zip(candidates.get(k + 1))
                .and_then(|(&left_index, &right_index)| {
                    col.get_f64(left_index as usize)
                        .zip(col.get_f64(right_index as usize))
                })
                .is_some_and(|(left, right)| {
                    candidate.threshold.is_finite()
                        && interval.low < candidate.threshold
                        && candidate.threshold < interval.high
                        && left < candidate.threshold
                        && candidate.threshold <= right
                })
        });

        let candidates_are_ordered = generated_candidates.windows(2).all(|pair| {
            pair[0].boundary_position <= pair[1].boundary_position
                && pair[0].threshold < pair[1].threshold
        });
        debug_assert!(candidates_are_ordered);
        if !candidates_are_ordered {
            return None;
        }
        debug_assert!(generated_candidates.iter().all(|candidate| {
            let k = candidate.boundary_position;
            let left = col.get_f64(candidates[k] as usize).unwrap();
            let right = col.get_f64(candidates[k + 1] as usize).unwrap();
            left < candidate.threshold && candidate.threshold <= right
        }));

        if generated_candidates.is_empty() {
            return None;
        }

        // Prefix sums on candidate weights
        let candidate_weights = match split_kind {
            SplitKind::XSplit => weights_x,
            SplitKind::YSplit => weights_y,
        };
        let prefix_candidate = cumsum(candidates.iter().map(|&i| candidate_weights[i as usize]));
        let prefix_wxy = cumsum(sxy_some.iter().map(|&i| weights_xy[i as usize]));

        let (candidate_total, candidate_rows, candidate_null, minimum) = match split_kind {
            SplitKind::XSplit => (w_x_parent, sx.len(), wx_null, restrictions.min_samples_x),
            SplitKind::YSplit => (w_y_parent, sy.len(), wy_null, restrictions.min_samples_y),
        };
        let mut candidate_right = super::RightMass::new(candidate_total, candidate_rows, minimum);
        let mut joint_right =
            super::RightMass::new(w_xy_parent, sxy.len(), restrictions.min_samples_xy);
        let domain_volume = cell.target_continuous_domain_volume();
        let fixed_target_volumes = cell
            .split_keeps_target_cell(col_name)
            .then_some((vol_parent, vol_parent));
        let fixed_continuous_volumes = cell
            .split_keeps_target_cell(col_name)
            .then(|| cell.target_continuous_volume().map(|v| (v, v)));

        let mut best = None;
        let has_nulls = sxy_some.len() != sxy.len()
            || match split_kind {
                SplitKind::XSplit => sx_some.len() != sx.len(),
                SplitKind::YSplit => sy_some.len() != sy.len(),
            };
        let tie_break_start = (candidates.len() - 1) / 2;

        // Try both none_to_left options
        for &none_to_left in &[true, false] {
            let mut p_xy: usize = 0;

            for &ContinuousCandidate {
                boundary_position: k,
                threshold: t,
            } in &generated_candidates
            {
                // Candidate-measure left weights
                let w_candidate_left = prefix_candidate[k];

                let left = w_candidate_left + if none_to_left { candidate_null } else { 0.0 };
                let right = candidate_right.get(
                    candidate_total - left,
                    k + 1,
                    if none_to_left { 0.0 } else { candidate_null },
                    candidates.iter().map(|&i| candidate_weights[i as usize]),
                );
                let (w_x_left, w_x_right, w_y_left, w_y_right) = match split_kind {
                    SplitKind::XSplit => (left, right, w_y_parent, w_y_parent),
                    SplitKind::YSplit => (w_x_parent, w_x_parent, left, right),
                };

                // Move pointer on sxy_some to compute w_xy_left
                while p_xy < sxy_some.len() {
                    match col.get_f64(sxy_some[p_xy] as usize) {
                        Some(v) if v < t => p_xy += 1,
                        _ => break,
                    }
                }
                let w_xy_left_some = if p_xy > 0 { prefix_wxy[p_xy - 1] } else { 0.0 };
                let w_xy_left = w_xy_left_some + if none_to_left { wxy_null } else { 0.0 };
                let w_xy_right = joint_right.get(
                    w_xy_parent - w_xy_left,
                    p_xy,
                    if none_to_left { 0.0 } else { wxy_null },
                    sxy_some.iter().map(|&i| weights_xy[i as usize]),
                );

                // Child volumes
                let cont_op = ContinuousSplitOp {
                    threshold: t,
                    k_candidate: k,
                    p_xy,
                };
                let (vol_left, vol_right) = fixed_target_volumes
                    .unwrap_or_else(|| cell.child_target_volumes(col_name, &cont_op, none_to_left));

                let left_stats = CellStats::new(w_xy_left, w_x_left, w_y_left, vol_left);
                let right_stats = CellStats::new(w_xy_right, w_x_right, w_y_right, vol_right);

                // Validate restrictions
                if !restrictions.is_valid_children(
                    &left_stats,
                    &right_stats,
                    node.depth,
                    domain_volume,
                    fixed_continuous_volumes.unwrap_or_else(|| {
                        cell.child_target_continuous_volumes(col_name, &cont_op, none_to_left)
                    }),
                ) {
                    continue;
                }

                // Compute gain
                let gain = loss.gain(&parent_stats, &left_stats, &right_stats, context);
                let prefer_tie = k < tie_break_start;
                if gain.is_finite()
                    && (BOTH_ROUTES || has_nulls || none_to_left != prefer_tie)
                    && offer(
                        crate::selection::CandidateView {
                            op: &cont_op,
                            none_to_left,
                            gain,
                            left_stats,
                            right_stats,
                        },
                        prefer_tie,
                    )
                {
                    best = Some((cont_op, none_to_left, gain, left_stats, right_stats));
                }
            }
        }

        best.map(
            |(op, none_to_left, gain, left_stats, right_stats)| SplitPoint {
                col_name: col_name.to_owned(),
                split_kind,
                none_to_left,
                gain,
                left_stats,
                right_stats,
                op: Box::new(op),
            },
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PTFrame;
    use crate::conf::target_name;
    use crate::dataset_view::NativeDataset;
    use crate::loss::{CellStats, ConditionalLogLoss, LossFunc};
    use crate::rule::DynRule;
    use crate::rules::ContinuousInterval;
    use crate::{Cell, ColumnSplitSearcher, DatasetView, Node, SplitRestrictions};
    use arrow_array::{ArrayRef, Float64Array};
    use std::sync::Arc;

    #[derive(Debug)]
    struct OneTargetCandidate {
        boundary_position: usize,
        threshold: f64,
    }

    impl ContinuousTargetCandidateGenerator for OneTargetCandidate {
        fn generate(
            &self,
            _sorted_y: &[u32],
            _valid_boundaries: &[usize],
            _column: &dyn ColumnView,
            _max_candidates: Option<usize>,
        ) -> Vec<ContinuousCandidate> {
            vec![ContinuousCandidate {
                boundary_position: self.boundary_position,
                threshold: self.threshold,
            }]
        }
    }

    #[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
    struct ZeroGainLoss;

    #[typetag::serde(name = "ContinuousScannerZeroGainLoss")]
    impl LossFunc for ZeroGainLoss {
        fn cell_loss(&self, _stats: &CellStats, _context: crate::loss::ScoreContext) -> f64 {
            0.0
        }

        fn clone_box(&self) -> Box<dyn LossFunc> {
            Box::new(self.clone())
        }
    }

    fn make_test_dataset() -> NativeDataset {
        // Craft data so that an X-split at x1=2.5 is informative:
        // rows with x1<2.5 are associated with low target values,
        // rows with x1>2.5 with high target values.
        // This creates a non-uniform density w_xy/(w_x*vol) across children.
        let df = PTFrame::from_columns([
            (
                "x1".to_owned(),
                Arc::new(Float64Array::from(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0])) as ArrayRef,
            ),
            (
                target_name("y1"),
                Arc::new(Float64Array::from(vec![10.0_f64, 11.0, 40.0, 41.0, 42.0])) as ArrayRef,
            ),
        ])
        .unwrap();
        NativeDataset::presorted(&df, &Default::default()).unwrap()
    }

    fn make_root_node(dataset: &dyn DatasetView) -> Node {
        let cell = Cell::new()
            .with_rule(
                "x1",
                Box::new(ContinuousInterval::new(
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    true,
                    true,
                    Some((f64::NEG_INFINITY, f64::INFINITY)),
                    true,
                )) as Box<dyn DynRule>,
            )
            .with_rule(
                target_name("y1").as_str(),
                Box::new(ContinuousInterval::new(
                    0.0,
                    60.0,
                    true,
                    true,
                    Some((0.0, 60.0)),
                    true,
                )) as Box<dyn DynRule>,
            );
        Node::root(dataset, cell)
    }

    #[test]
    fn finite_interpolation_handles_extreme_same_and_opposite_sign_values() {
        for (left, right) in [
            (f64::MAX / 2.0, f64::MAX),
            (-f64::MAX, -f64::MAX / 2.0),
            (-f64::MAX, f64::MAX),
        ] {
            let midpoint = interpolate_finite(left, right, 0.5);
            assert!(midpoint.is_finite());
            assert!(left <= midpoint && midpoint <= right);
        }
    }

    #[test]
    fn target_candidate_generator_controls_target_threshold_and_stats() {
        let dataset = make_test_dataset();
        let node = make_root_node(&dataset);
        let col = dataset.column(target_name("y1").as_str()).unwrap();
        let generator = Arc::new(OneTargetCandidate {
            boundary_position: 1,
            threshold: 20.0,
        });
        let searcher = ContinuousColumnSplitSearcher::with_target_candidate_generator(generator);

        let split = searcher
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col,
                    split_kind: SplitKind::YSplit,
                    dataset: &dataset,
                    loss: &ConditionalLogLoss,
                    restrictions: &SplitRestrictions::default(),
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(5.0),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split
            .expect("the injected target candidate should produce a split");

        assert!(format!("{:?}", split.op).contains("k_candidate: 1"));
        assert_eq!(split.left_stats.w_y, 2.0);
        assert_eq!(split.left_stats.volume, 20.0);
        assert_eq!(split.right_stats.volume, 40.0);
    }

    #[test]
    fn arbitrary_midpoints_keep_exact_masses_at_observations_and_within_one_gap() {
        struct Candidates(Vec<ContinuousCandidate>);
        impl ContinuousTargetCandidateGenerator for Candidates {
            fn generate(
                &self,
                _: &[u32],
                _: &[usize],
                _: &dyn ColumnView,
                _: Option<usize>,
            ) -> Vec<ContinuousCandidate> {
                self.0.clone()
            }
        }
        let dataset = make_test_dataset();
        let node = make_root_node(&dataset);
        let col = dataset.column(target_name("y1").as_str()).unwrap();
        for thresholds in [vec![40.0], vec![12.0, 20.0]] {
            let candidates = thresholds
                .into_iter()
                .map(|threshold| ContinuousCandidate {
                    boundary_position: 1,
                    threshold,
                })
                .collect();
            let searcher = ContinuousColumnSplitSearcher::with_target_candidate_generator(
                Arc::new(Candidates(candidates)),
            );
            let split = searcher
                .select(
                    &crate::column_split::ColumnScanContext {
                        node: &node,
                        cell: &node.cell,
                        col,
                        split_kind: SplitKind::YSplit,
                        dataset: &dataset,
                        loss: &ConditionalLogLoss,
                        restrictions: &SplitRestrictions::default(),
                        max_candidate_split_points: None,
                        context: crate::ReferenceMeasure::Geometric.context(5.0),
                        first_occurrence: false,
                    },
                    Default::default(),
                )
                .split
                .unwrap();
            assert_eq!(split.left_stats.w_y, 2.0);
            assert_eq!(split.right_stats.w_y, 3.0);
            let (left_cell, right_cell) =
                node.cell
                    .apply_split(target_name("y1").as_str(), split.op.as_ref(), true);
            let (left, right) = node.propagate_children(&split, &dataset, left_cell, right_cell);
            assert_eq!(left.w_xy, split.left_stats.w_xy);
            assert_eq!(right.w_xy, split.right_stats.w_xy);
        }
    }

    #[test]
    fn midpoint_on_the_target_domain_edge_cannot_create_a_zero_width_child() {
        let dataset = make_test_dataset();
        let cell = Cell::new().with_rule(
            target_name("y1").as_str(),
            Box::new(ContinuousInterval::new(
                0.0,
                42.0,
                true,
                true,
                Some((0.0, 42.0)),
                true,
            )),
        );
        let node = Node::root(&dataset, cell);
        let col = dataset.column(target_name("y1").as_str()).unwrap();
        let searcher = ContinuousColumnSplitSearcher::with_target_candidate_generator(Arc::new(
            OneTargetCandidate {
                boundary_position: 3,
                threshold: 42.0,
            },
        ));
        assert!(
            searcher
                .select(
                    &crate::column_split::ColumnScanContext {
                        node: &node,
                        cell: &node.cell,
                        col,
                        split_kind: SplitKind::YSplit,
                        dataset: &dataset,
                        loss: &ConditionalLogLoss,
                        restrictions: &SplitRestrictions::default(),
                        max_candidate_split_points: None,
                        context: crate::ReferenceMeasure::Geometric.context(5.0),
                        first_occurrence: false
                    },
                    Default::default()
                )
                .split
                .is_none()
        );
    }

    #[test]
    fn two_ulp_pair_midpoint_keeps_y_and_xy_child_statistics_aligned() {
        use crate::flow::pair_candidates::PairMidpointCandidates;
        let right = 1.0_f64;
        let middle = right.next_down();
        let left = middle.next_down();
        let frame = PTFrame::from_columns([(
            target_name("y1"),
            Arc::new(Float64Array::from(vec![left, right])) as ArrayRef,
        )])
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let cell = Cell::new().with_rule(
            target_name("y1").as_str(),
            Box::new(ContinuousInterval::new(
                0.0,
                1.0,
                true,
                true,
                Some((0.0, 1.0)),
                true,
            )) as Box<dyn DynRule>,
        );
        let node = Node::root(&dataset, cell);
        let col = dataset.column(target_name("y1").as_str()).unwrap();
        let searcher = ContinuousColumnSplitSearcher::with_target_candidate_generator(Arc::new(
            PairMidpointCandidates {
                seed: 7,
                max_pairs: 1,
            },
        ));

        let split = searcher
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col,
                    split_kind: SplitKind::YSplit,
                    dataset: &dataset,
                    loss: &ConditionalLogLoss,
                    restrictions: &SplitRestrictions::default(),
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(2.0),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split
            .expect("the representable interior threshold should produce a legal split");

        assert_eq!(split.left_stats.w_y, 1.0);
        assert_eq!(split.right_stats.w_y, 1.0);
        assert_eq!(split.left_stats.w_xy, 1.0);
        assert_eq!(split.right_stats.w_xy, 1.0);
        assert_eq!(split.left_stats.volume.to_bits(), middle.to_bits());
    }

    #[test]
    fn target_candidate_generator_does_not_change_feature_midpoints() {
        let dataset = make_test_dataset();
        let node = make_root_node(&dataset);
        let col = dataset.column("x1").unwrap();
        let generator = Arc::new(OneTargetCandidate {
            boundary_position: 1,
            threshold: 20.0,
        });
        let searcher = ContinuousColumnSplitSearcher::with_target_candidate_generator(generator);

        let split = searcher
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col,
                    split_kind: SplitKind::XSplit,
                    dataset: &dataset,
                    loss: &ConditionalLogLoss,
                    restrictions: &SplitRestrictions::default(),
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(5.0),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split
            .expect("feature split should still use ordinary candidates");

        assert!(format!("{}", split.op).contains("threshold=2.500000"));
    }

    #[test]
    fn continuous_split_finds_valid_split() {
        let dataset = make_test_dataset();
        let node = make_root_node(&dataset);
        // Search on the target column (YSplit) — this changes volume and produces
        // positive gain under ConditionalLogLoss.
        let col = dataset.column(target_name("y1").as_str()).unwrap();
        let loss = ConditionalLogLoss;
        let restrictions = SplitRestrictions::default();

        let searcher = ContinuousColumnSplitSearcher::new();
        let result = searcher
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col,
                    split_kind: SplitKind::YSplit,
                    dataset: &dataset,
                    loss: &loss,
                    restrictions: &restrictions,
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(5.0),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split;

        assert!(result.is_some(), "should find a valid split");
        let split = result.unwrap();
        assert_eq!(split.col_name, target_name("y1").as_str());
        assert!(split.gain > 0.0, "gain should be positive");
    }

    #[test]
    fn continuous_scanner_rejects_zero_gain_at_positive_threshold() {
        let dataset = make_test_dataset();
        let node = make_root_node(&dataset);
        let col = dataset.column(target_name("y1").as_str()).unwrap();
        let restrictions = SplitRestrictions {
            min_samples_xy: 0.0,
            min_samples_x: 0.0,
            min_samples_y: 0.0,
            min_samples_split: 0.0,
            min_gain: f64::from_bits(1),
            ..Default::default()
        };

        assert!(
            ContinuousColumnSplitSearcher::new()
                .select(
                    &crate::column_split::ColumnScanContext {
                        node: &node,
                        cell: &node.cell,
                        col,
                        split_kind: SplitKind::YSplit,
                        dataset: &dataset,
                        loss: &ZeroGainLoss,
                        restrictions: &restrictions,
                        max_candidate_split_points: None,
                        context: crate::ReferenceMeasure::Geometric.context(5.0),
                        first_occurrence: false
                    },
                    Default::default()
                )
                .split
                .is_none()
        );
    }

    #[test]
    fn continuous_split_on_target_column() {
        let dataset = make_test_dataset();
        let node = make_root_node(&dataset);
        let col = dataset.column(target_name("y1").as_str()).unwrap();
        let loss = ConditionalLogLoss;
        let restrictions = SplitRestrictions::default();

        let searcher = ContinuousColumnSplitSearcher::new();
        let result = searcher
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col,
                    split_kind: SplitKind::YSplit,
                    dataset: &dataset,
                    loss: &loss,
                    restrictions: &restrictions,
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(5.0),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split;

        assert!(result.is_some(), "should find a valid target split");
        let split = result.unwrap();
        assert_eq!(split.split_kind, SplitKind::YSplit);
    }
}
