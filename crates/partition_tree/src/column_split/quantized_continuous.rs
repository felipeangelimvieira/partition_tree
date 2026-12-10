//! Quantized-continuous column split searcher.
//!
//! Handles numeric columns by snapping values to bins centered on
//! `resolution * i` and using integer-style split thresholds on the bin indices.
use super::{clip_candidate_positions, cumsum, split_nulls};
use crate::dataset_view::LogicalDType;
use crate::loss::CellStats;
use crate::split_result::{QuantizedContinuousSplitOp, SplitKind, SplitPoint};

/// Presorted-scan split search for quantized-continuous columns.
#[derive(Debug, Clone)]
pub struct QuantizedContinuousColumnSplitSearcher;

impl super::BuiltInScanner for QuantizedContinuousColumnSplitSearcher {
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

        let spec = match col.logical_dtype() {
            LogicalDType::QuantizedContinuous(spec) => spec,
            dtype => panic!(
                "QuantizedContinuousColumnSplitSearcher requires a quantized column, got {dtype:?}"
            ),
        };
        let resolution = spec.resolution();
        let quantize = |value: f64| {
            crate::rules::QuantizedContinuousInterval::quantize_value(value, resolution)
                .unwrap_or_else(|_| {
                    panic!(
                        "column '{}' contains value {} that could not be quantized at resolution {}",
                        col.name(),
                        value,
                        resolution
                    )
                })
        };

        let col_name = col.name();
        let weights_xy = dataset.weights_xy();
        let weights_x = dataset.weights_x();
        let weights_y = dataset.weights_y();

        let sx = node.sorted.sorted_x.get(col_name)?;
        let sy = node.sorted.sorted_y.get(col_name)?;
        let sxy = node.sorted.sorted_xy.get(col_name)?;

        let (sx_some, wx_null) = split_nulls(sx, col, weights_x);
        let (sy_some, wy_null) = split_nulls(sy, col, weights_y);
        let (sxy_some, wxy_null) = split_nulls(sxy, col, weights_xy);

        let w_x_parent: f64 = sx_some.iter().map(|&i| weights_x[i as usize]).sum::<f64>() + wx_null;
        let w_y_parent: f64 = sy_some.iter().map(|&i| weights_y[i as usize]).sum::<f64>() + wy_null;
        let w_xy_parent: f64 = sxy_some
            .iter()
            .map(|&i| weights_xy[i as usize])
            .sum::<f64>()
            + wxy_null;

        let vol_parent = cell.target_volume();
        let parent_stats = CellStats::new(w_xy_parent, w_x_parent, w_y_parent, vol_parent);

        let candidates = match split_kind {
            SplitKind::XSplit => &sx_some,
            SplitKind::YSplit => &sy_some,
        };

        if candidates.len() < 2 {
            return None;
        }

        let valid_candidate_positions: Vec<usize> = (0..candidates.len() - 1)
            .filter(|&k| {
                let i0 = candidates[k] as usize;
                let i1 = candidates[k + 1] as usize;

                matches!((col.get_f64(i0), col.get_f64(i1)), (Some(v0), Some(v1)) if quantize(v0) != quantize(v1))
            })
            .collect();
        let candidate_positions =
            clip_candidate_positions(&valid_candidate_positions, max_candidate_split_points);

        if candidate_positions.is_empty() {
            return None;
        }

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

        for &none_to_left in &[true, false] {
            let mut p_xy: usize = 0;

            for &k in &candidate_positions {
                let i0 = candidates[k] as usize;
                let i1 = candidates[k + 1] as usize;

                let v0 = match col.get_f64(i0) {
                    Some(v) => quantize(v),
                    None => continue,
                };
                let v1 = match col.get_f64(i1) {
                    Some(v) => quantize(v),
                    None => continue,
                };

                if v0 == v1 {
                    continue;
                }

                let threshold_idx = v1;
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

                while p_xy < sxy_some.len() {
                    match col.get_f64(sxy_some[p_xy] as usize) {
                        Some(v) if quantize(v) < threshold_idx => p_xy += 1,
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

                let quantized_op = QuantizedContinuousSplitOp {
                    threshold_idx,
                    resolution,
                    k_candidate: k,
                    p_xy,
                };
                let (vol_left, vol_right) = fixed_target_volumes.unwrap_or_else(|| {
                    cell.child_target_volumes(col_name, &quantized_op, none_to_left)
                });

                let left_stats = CellStats::new(w_xy_left, w_x_left, w_y_left, vol_left);
                let right_stats = CellStats::new(w_xy_right, w_x_right, w_y_right, vol_right);

                if !restrictions.is_valid_children(
                    &left_stats,
                    &right_stats,
                    node.depth,
                    domain_volume,
                    fixed_continuous_volumes.unwrap_or_else(|| {
                        cell.child_target_continuous_volumes(col_name, &quantized_op, none_to_left)
                    }),
                ) {
                    continue;
                }

                let gain = loss.gain(&parent_stats, &left_stats, &right_stats, context);
                let prefer_tie = k < tie_break_start;
                if gain.is_finite()
                    && (BOTH_ROUTES || has_nulls || none_to_left != prefer_tie)
                    && offer(
                        crate::selection::CandidateView {
                            op: &quantized_op,
                            none_to_left,
                            gain,
                            left_stats,
                            right_stats,
                        },
                        prefer_tie,
                    )
                {
                    best = Some((quantized_op, none_to_left, gain, left_stats, right_stats));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PTFrame;
    use crate::conf::target_name;
    use crate::dataset_view::{LogicalDType, NativeDataset};
    use crate::loss::ConditionalLogLoss;
    use crate::rule::DynRule;
    use crate::rules::QuantizedContinuousInterval;
    use crate::{Cell, ColumnSplitSearcher, DatasetView, Node, SplitRestrictions};
    use arrow_array::{ArrayRef, Float64Array};
    use std::sync::Arc;

    fn make_test_dataset() -> NativeDataset {
        let df = PTFrame::from_columns([
            (
                "x1".to_owned(),
                Arc::new(Float64Array::from(vec![0.0_f64, 0.5, 1.0, 1.5, 2.0])) as ArrayRef,
            ),
            (
                target_name("y1"),
                Arc::new(Float64Array::from(vec![10.0_f64, 10.5, 20.0, 20.5, 21.0])) as ArrayRef,
            ),
        ])
        .unwrap();

        let mut overrides = std::collections::HashMap::new();
        overrides.insert(
            target_name("y1"),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        );

        NativeDataset::presorted(&df, &overrides).unwrap()
    }

    fn make_root_node(dataset: &dyn DatasetView) -> Node {
        let cell = Cell::new().with_rule(
            target_name("y1").as_str(),
            Box::new(QuantizedContinuousInterval::new(
                20,
                42,
                0.5,
                Some((20, 42)),
                true,
            )) as Box<dyn DynRule>,
        );
        Node::root(dataset, cell)
    }

    #[test]
    fn quantized_continuous_split_finds_valid_split() {
        let dataset = make_test_dataset();
        let node = make_root_node(&dataset);
        let col = dataset.column(target_name("y1").as_str()).unwrap();
        let loss = ConditionalLogLoss;
        let restrictions = SplitRestrictions::default();

        let searcher = QuantizedContinuousColumnSplitSearcher;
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
        assert!(split.gain > 0.0, "gain should be positive");
    }
}
