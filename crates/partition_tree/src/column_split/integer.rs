//! Integer column split searcher.
//!
//! Handles integer columns using a presorted scan
//! analogous to the continuous searcher but with integer thresholds.
use super::{clip_candidate_positions, cumsum, split_nulls};
use crate::loss::CellStats;
use crate::split_result::{IntegerSplitOp, SplitKind, SplitPoint};

/// First integer at or above the midpoint of two distinct ordered values.
pub(crate) fn integer_midpoint_cut(left: i64, right: i64) -> i64 {
    debug_assert!(left < right);
    let sum = i128::from(left) + i128::from(right);
    (sum.div_euclid(2) + sum.rem_euclid(2)) as i64
}

// ---------------------------------------------------------------------------
// IntegerColumnSplitSearcher
// ---------------------------------------------------------------------------

/// Presorted-scan split search for integer columns.
///
/// ## Algorithm
///
/// Analogous to [`ContinuousColumnSplitSearcher`](super::ContinuousColumnSplitSearcher)
/// but operates on `i64` values.
/// At each adjacent pair of distinct values $(v_0, v_1)$, the split threshold
/// is the ceiling of their midpoint. Values below the threshold go left.
///
/// Both `none_to_left = true` and `false` are tried.
///
/// ## Complexity
///
/// $O(n \log n)$ for the initial sort (done once at dataset construction),
/// $O(n)$ per split search where $n$ is the node's sample count.
#[derive(Debug, Clone)]
pub struct IntegerColumnSplitSearcher;

impl super::BuiltInScanner for IntegerColumnSplitSearcher {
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

        let valid_candidate_positions: Vec<usize> = (0..candidates.len() - 1)
            .filter(|&k| {
                let i0 = candidates[k] as usize;
                let i1 = candidates[k + 1] as usize;

                matches!((col.get_i64(i0), col.get_i64(i1)), (Some(v0), Some(v1)) if v0 != v1)
            })
            .collect();
        let candidate_positions =
            clip_candidate_positions(&valid_candidate_positions, max_candidate_split_points);

        if candidate_positions.is_empty() {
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

            for &k in &candidate_positions {
                let i0 = candidates[k] as usize;
                let i1 = candidates[k + 1] as usize;

                let v0 = match col.get_i64(i0) {
                    Some(v) => v,
                    None => continue,
                };
                let v1 = match col.get_i64(i1) {
                    Some(v) => v,
                    None => continue,
                };

                if v0 == v1 {
                    continue;
                }

                let t = integer_midpoint_cut(v0, v1);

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
                    match col.get_i64(sxy_some[p_xy] as usize) {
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
                let int_op = IntegerSplitOp {
                    threshold: t,
                    k_candidate: k,
                    p_xy,
                };
                let (vol_left, vol_right) = fixed_target_volumes
                    .unwrap_or_else(|| cell.child_target_volumes(col_name, &int_op, none_to_left));

                let left_stats = CellStats::new(w_xy_left, w_x_left, w_y_left, vol_left);
                let right_stats = CellStats::new(w_xy_right, w_x_right, w_y_right, vol_right);

                // Validate restrictions
                if !restrictions.is_valid_children(
                    &left_stats,
                    &right_stats,
                    node.depth,
                    domain_volume,
                    fixed_continuous_volumes.unwrap_or_else(|| {
                        cell.child_target_continuous_volumes(col_name, &int_op, none_to_left)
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
                            op: &int_op,
                            none_to_left,
                            gain,
                            left_stats,
                            right_stats,
                        },
                        prefer_tie,
                    )
                {
                    best = Some((int_op, none_to_left, gain, left_stats, right_stats));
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
    use super::integer_midpoint_cut;

    #[test]
    fn integer_midpoint_cuts_cover_the_domain() {
        for (left, right, threshold) in [
            (0, 10, 5),
            (-10, -1, -5),
            (0, 1, 1),
            (i64::MIN, i64::MIN + 1, i64::MIN + 1),
            (i64::MAX - 1, i64::MAX, i64::MAX),
            (i64::MIN, i64::MAX, 0),
        ] {
            assert_eq!(integer_midpoint_cut(left, right), threshold);
            assert!(left < threshold && threshold <= right);
        }
    }
}
