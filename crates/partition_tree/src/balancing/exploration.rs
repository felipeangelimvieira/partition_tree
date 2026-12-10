use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::column_split::clip_candidate_positions;
use crate::dataset_view::{ColumnView, DatasetView, LogicalDType};
use crate::dtype_plugin::DTypeRegistry;
use crate::loss::{CellStats, LossFunc};
use crate::node::Node;
use crate::split_result::{
    CategoricalSplitOp, ContinuousSplitOp, IntegerSplitOp, QuantizedContinuousSplitOp, SplitKind,
    SplitOp, SplitPoint, SplitRestrictions,
};

use super::{BalancingCategoricalCache, BalancingHistogramCache, CoordinateOrder, CoordinateScan};

#[derive(Debug, Clone)]
pub(crate) struct ExplorationCandidate {
    pub coordinate_position: usize,
    pub split: SplitPoint,
    pub imbalance: usize,
    pub canonical_children: (Vec<u32>, Vec<u32>),
}

#[derive(Debug, Clone)]
pub(crate) struct GainCandidate {
    pub node_index: usize,
    pub coordinate_position: usize,
    pub split: SplitPoint,
    pub canonical_children: (Vec<u32>, Vec<u32>),
}

impl PartialEq for GainCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for GainCandidate {}

impl PartialOrd for GainCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GainCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.split
            .gain
            .total_cmp(&other.split.gain)
            .then_with(|| other.node_index.cmp(&self.node_index))
            .then_with(|| other.coordinate_position.cmp(&self.coordinate_position))
            .then_with(|| other.canonical_children.cmp(&self.canonical_children))
    }
}

/// The node's joint rows in ascending row-index order (duplicates kept, as
/// bootstrap sampling can repeat a row).
///
/// Every column's `sorted_xy` list holds the same multiset of rows in a
/// different order; sorting one of them once per node is what lets
/// [`routed_joint_rows`] emit already-canonical children without a sort per
/// candidate.
pub(crate) fn ascending_joint_rows(node: &Node) -> Vec<u32> {
    let Some(rows) = node.sorted.sorted_xy.values().next() else {
        return Vec::new();
    };
    let mut rows = rows.clone();
    rows.sort_unstable();
    rows
}

/// Orient an already row-index-sorted bipartition into its canonical form.
///
/// Both sides arrive sorted because [`routed_joint_rows`] walks the node's
/// rows in ascending row-index order. The debug assertions pin that
/// precondition: violating it silently changes the balancing tie-break.
pub(crate) fn canonical_bipartition(left: Vec<u32>, right: Vec<u32>) -> (Vec<u32>, Vec<u32>) {
    debug_assert!(left.is_sorted(), "left side must arrive row-index sorted");
    debug_assert!(right.is_sorted(), "right side must arrive row-index sorted");
    if (right.as_slice(), left.as_slice()) < (left.as_slice(), right.as_slice()) {
        (right, left)
    } else {
        (left, right)
    }
}

/// Route the node's joint rows and accumulate the XY masses in the same pass.
///
/// The masses are accumulated in row-index order (the order of
/// `ascending_rows`), so the routed vectors come out already sorted and
/// [`canonical_bipartition`] no longer needs to sort them per candidate.
fn routed_joint_rows(
    ascending_rows: &[u32],
    dataset: &dyn DatasetView,
    column: &dyn ColumnView,
    op: &dyn SplitOp,
    none_to_left: bool,
) -> (Vec<u32>, Vec<u32>, f64, f64) {
    let weights_xy = dataset.weights_xy();
    let mut left = Vec::with_capacity(ascending_rows.len());
    let mut right = Vec::with_capacity(ascending_rows.len());
    let mut w_left = 0.0;
    let mut w_right = 0.0;
    for &row in ascending_rows {
        if op.go_left(column, row as usize, none_to_left) {
            left.push(row);
            w_left += weights_xy[row as usize];
        } else {
            right.push(row);
            w_right += weights_xy[row as usize];
        }
    }
    (left, right, w_left, w_right)
}

/// Child stats for one candidate.
///
/// `w_xy_left` / `w_xy_right` come from [`routed_joint_rows`], which already
/// walked the joint rows. Only the X-or-Y family still needs a pass, and it
/// accumulates both sides at once instead of filtering twice.
#[allow(clippy::too_many_arguments)]
fn split_stats(
    node: &Node,
    dataset: &dyn DatasetView,
    column: &dyn ColumnView,
    kind: SplitKind,
    op: &dyn SplitOp,
    none_to_left: bool,
    w_xy_left: f64,
    w_xy_right: f64,
) -> (CellStats, CellStats) {
    let sum_routed = |rows: &[u32], weights: &[f64]| {
        let mut left = 0.0;
        let mut right = 0.0;
        for &row in rows {
            if op.go_left(column, row as usize, none_to_left) {
                left += weights[row as usize];
            } else {
                right += weights[row as usize];
            }
        }
        (left, right)
    };

    let (w_x_left, w_x_right, w_y_left, w_y_right) = match kind {
        SplitKind::XSplit => {
            let rows_x = &node.sorted.sorted_x[column.name()];
            let (left, right) = sum_routed(rows_x, dataset.weights_x());
            (left, right, node.w_y, node.w_y)
        }
        SplitKind::YSplit => {
            let rows_y = &node.sorted.sorted_y[column.name()];
            let (left, right) = sum_routed(rows_y, dataset.weights_y());
            (node.w_x, node.w_x, left, right)
        }
    };
    let (volume_left, volume_right) =
        node.cell
            .child_target_volumes(column.name(), op, none_to_left);
    (
        CellStats::new(w_xy_left, w_x_left, w_y_left, volume_left),
        CellStats::new(w_xy_right, w_x_right, w_y_right, volume_right),
    )
}

const GAIN_ZERO_ULPS: f64 = 64.0;

fn canonicalize_near_zero_gain(
    gain: f64,
    parent: &CellStats,
    left: &CellStats,
    right: &CellStats,
    score_context: crate::ScoreContext,
    loss: &dyn LossFunc,
) -> f64 {
    if gain == 0.0 {
        return 0.0;
    }
    if !gain.is_finite() {
        return gain;
    }
    let loss_scale = loss.cell_loss(parent, score_context).abs()
        + loss.cell_loss(left, score_context).abs()
        + loss.cell_loss(right, score_context).abs();
    if !loss_scale.is_finite() {
        return gain;
    }
    let tolerance = GAIN_ZERO_ULPS * f64::EPSILON * loss_scale.max(1.0);
    if gain.abs() <= tolerance { 0.0 } else { gain }
}

pub(super) fn candidate_gain(
    parent: &CellStats,
    left: &CellStats,
    right: &CellStats,
    score_context: crate::ScoreContext,
    loss: &dyn LossFunc,
) -> f64 {
    canonicalize_near_zero_gain(
        loss.gain(parent, left, right, score_context),
        parent,
        left,
        right,
        score_context,
        loss,
    )
}

fn candidate(
    node: &Node,
    dataset: &dyn DatasetView,
    ascending_rows: &[u32],
    column: &dyn ColumnView,
    kind: SplitKind,
    op: Box<dyn SplitOp>,
    none_to_left: bool,
    score_context: crate::ScoreContext,
    loss: &dyn LossFunc,
) -> Option<(SplitPoint, usize, (Vec<u32>, Vec<u32>))> {
    let (left_rows, right_rows, w_xy_left, w_xy_right) =
        routed_joint_rows(ascending_rows, dataset, column, op.as_ref(), none_to_left);
    if left_rows.is_empty() || right_rows.is_empty() {
        return None;
    }
    let canonical_children = canonical_bipartition(left_rows, right_rows);
    let imbalance = canonical_children
        .0
        .len()
        .abs_diff(canonical_children.1.len());
    let (left_stats, right_stats) = split_stats(
        node,
        dataset,
        column,
        kind,
        op.as_ref(),
        none_to_left,
        w_xy_left,
        w_xy_right,
    );
    let parent_stats = CellStats::new(node.w_xy, node.w_x, node.w_y, node.cell.target_volume());
    let gain = candidate_gain(
        &parent_stats,
        &left_stats,
        &right_stats,
        score_context,
        loss,
    );
    if !gain.is_finite() {
        return None;
    }
    Some((
        SplitPoint {
            col_name: column.name().to_string(),
            split_kind: kind,
            none_to_left,
            gain,
            left_stats,
            right_stats,
            op,
        },
        imbalance,
        canonical_children,
    ))
}

fn numeric_ops(
    node: &Node,
    column: &dyn ColumnView,
    kind: SplitKind,
    max_candidates: Option<usize>,
) -> Vec<Box<dyn SplitOp>> {
    let rows = match kind {
        SplitKind::XSplit => &node.sorted.sorted_x[column.name()],
        SplitKind::YSplit => &node.sorted.sorted_y[column.name()],
    };
    let mut ops: Vec<Box<dyn SplitOp>> = Vec::new();
    match column.logical_dtype() {
        LogicalDType::Continuous => {
            let valid: Vec<usize> = (0..rows.len().saturating_sub(1))
                .filter(|&index| {
                    matches!(
                        (column.get_f64(rows[index] as usize), column.get_f64(rows[index + 1] as usize)),
                        (Some(left), Some(right)) if left < right
                    )
                })
                .collect();
            for index in clip_candidate_positions(&valid, max_candidates) {
                let left = column.get_f64(rows[index] as usize).unwrap();
                let right = column.get_f64(rows[index + 1] as usize).unwrap();
                let threshold =
                    crate::column_split::continuous::interpolate_strictly_between(left, right, 0.5);
                if let Some(threshold) = threshold {
                    ops.push(Box::new(ContinuousSplitOp {
                        threshold,
                        k_candidate: index,
                        p_xy: 0,
                    }));
                }
            }
        }
        LogicalDType::Integer => {
            let valid: Vec<usize> = (0..rows.len().saturating_sub(1))
                .filter(|&index| {
                    matches!(
                        (column.get_i64(rows[index] as usize), column.get_i64(rows[index + 1] as usize)),
                        (Some(left), Some(right)) if left < right
                    )
                })
                .collect();
            for index in clip_candidate_positions(&valid, max_candidates) {
                ops.push(Box::new(IntegerSplitOp {
                    threshold: crate::column_split::integer::integer_midpoint_cut(
                        column.get_i64(rows[index] as usize).unwrap(),
                        column.get_i64(rows[index + 1] as usize).unwrap(),
                    ),
                    k_candidate: index,
                    p_xy: 0,
                }));
            }
        }
        LogicalDType::QuantizedContinuous(spec) => {
            let resolution = spec.resolution();
            let quantize = |row: u32| spec.quantize_value(column.get_f64(row as usize)?).ok();
            let valid: Vec<usize> = (0..rows.len().saturating_sub(1))
                .filter(|&index| {
                    matches!((quantize(rows[index]), quantize(rows[index + 1])), (Some(left), Some(right)) if left < right)
                })
                .collect();
            for index in clip_candidate_positions(&valid, max_candidates) {
                ops.push(Box::new(QuantizedContinuousSplitOp {
                    threshold_idx: quantize(rows[index + 1]).unwrap(),
                    resolution,
                    k_candidate: index,
                    p_xy: 0,
                }));
            }
        }
        LogicalDType::Categorical => {}
    }
    ops
}

fn categorical_order(
    node: &Node,
    dataset: &dyn DatasetView,
    column: &dyn ColumnView,
    kind: SplitKind,
    by_score: bool,
    first_occurrence: &HashMap<usize, u32>,
) -> Vec<usize> {
    let rows = match kind {
        SplitKind::XSplit => &node.sorted.sorted_x[column.name()],
        SplitKind::YSplit => &node.sorted.sorted_y[column.name()],
    };
    let mut active: HashSet<usize> = HashSet::new();
    for &row in rows {
        if let Some(category) = column.get_cat(row as usize) {
            active.insert(category);
        }
    }
    let mut categories: Vec<usize> = active.into_iter().collect();
    if by_score {
        let weights_a = dataset.weights_xy();
        let weights_b = match kind {
            SplitKind::XSplit => dataset.weights_x(),
            SplitKind::YSplit => dataset.weights_y(),
        };
        let joint = &node.sorted.sorted_xy[column.name()];
        let mut a = HashMap::<usize, f64>::new();
        let mut b = HashMap::<usize, f64>::new();
        for &row in joint {
            if let Some(category) = column.get_cat(row as usize) {
                *a.entry(category).or_default() += weights_a[row as usize];
            }
        }
        for &row in rows {
            if let Some(category) = column.get_cat(row as usize) {
                *b.entry(category).or_default() += weights_b[row as usize];
            }
        }
        categories.sort_by(|left, right| {
            let left_score = a.get(left).copied().unwrap_or(0.0) / b[left];
            let right_score = a.get(right).copied().unwrap_or(0.0) / b[right];
            left_score
                .total_cmp(&right_score)
                .then_with(|| first_occurrence[left].cmp(&first_occurrence[right]))
        });
    } else {
        categories.sort_by_key(|category| first_occurrence[category]);
    }
    categories
}

fn categorical_ops(categories: &[usize], max_candidates: Option<usize>) -> Vec<Box<dyn SplitOp>> {
    let valid: Vec<usize> = (0..categories.len().saturating_sub(1)).collect();
    clip_candidate_positions(&valid, max_candidates)
        .into_iter()
        .map(|index| {
            Box::new(CategoricalSplitOp {
                subset_left: categories[..=index].iter().copied().collect(),
            }) as Box<dyn SplitOp>
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn coordinate_candidates(
    node: &Node,
    dataset: &dyn DatasetView,
    ascending_rows: &[u32],
    coordinate_position: usize,
    order: &CoordinateOrder,
    restrictions: &SplitRestrictions,
    max_candidate_split_points: Option<usize>,
    histogram_cache: &BalancingHistogramCache,
    categorical_cache: &BalancingCategoricalCache,
    categorical_by_score: bool,
    score_context: crate::ScoreContext,
    loss: &dyn LossFunc,
) -> Vec<ExplorationCandidate> {
    let Some(column_name) = order.columns.get(coordinate_position) else {
        return Vec::new();
    };
    let Some(column) = dataset.column(column_name) else {
        return Vec::new();
    };
    let kind = order.kinds[coordinate_position];
    let ops = if column.logical_dtype() == LogicalDType::Categorical {
        categorical_ops(
            &categorical_order(
                node,
                dataset,
                column,
                kind,
                categorical_by_score,
                categorical_cache
                    .first_occurrence(column.name())
                    .unwrap_or_else(|| {
                        panic!(
                            "categorical cache must be fitted for column '{}'",
                            column.name()
                        )
                    }),
            ),
            max_candidate_split_points,
        )
    } else if histogram_cache.uses_histogram(kind) {
        let rows = match kind {
            SplitKind::XSplit => &node.sorted.sorted_x[column.name()],
            SplitKind::YSplit => &node.sorted.sorted_y[column.name()],
        };
        histogram_cache.numeric_ops(column, kind, rows, max_candidate_split_points)
    } else {
        numeric_ops(node, column, kind, max_candidate_split_points)
    };
    let mut candidates = Vec::new();
    for none_to_left in [true, false] {
        for op in &ops {
            if let Some((split, imbalance, canonical_children)) = candidate(
                node,
                dataset,
                ascending_rows,
                column,
                kind,
                op.clone_box(),
                none_to_left,
                score_context,
                loss,
            ) {
                if canonical_children.0.is_empty() || canonical_children.1.is_empty() {
                    continue;
                }
                if !restrictions.is_valid_children(
                    &split.left_stats,
                    &split.right_stats,
                    node.depth,
                    node.cell.target_continuous_domain_volume(),
                    node.cell.child_target_continuous_volumes(
                        column.name(),
                        op.as_ref(),
                        none_to_left,
                    ),
                ) {
                    continue;
                }
                candidates.push(ExplorationCandidate {
                    coordinate_position,
                    split,
                    imbalance,
                    canonical_children,
                });
            }
        }
    }
    candidates
}

/// One split kept for canonical tie-breaking. Its canonical children are
/// materialized only by [`smallest_canonical_winner`].
pub(super) struct ScannedWinner {
    op: Box<dyn SplitOp>,
    none_to_left: bool,
    left_stats: CellStats,
    right_stats: CellStats,
    gain: f64,
}

impl ScannedWinner {
    fn new(
        op: &dyn SplitOp,
        none_to_left: bool,
        left_stats: CellStats,
        right_stats: CellStats,
        gain: f64,
    ) -> Self {
        Self {
            op: op.clone_box(),
            none_to_left,
            left_stats,
            right_stats,
            gain,
        }
    }
}

/// The gain rule's tie set for one coordinate: every visited split with the
/// largest strictly positive gain, in visit order.
///
/// Splits with `gain <= 0.0` are dropped: the builder only ever pops a
/// gain-queue entry when the queue's maximum gain is strictly positive
/// (`min_gain` is validated non-negative), so such entries are unobservable.
#[derive(Default)]
pub(super) struct GainWinners {
    best_gain: f64,
    pub(super) winners: Vec<ScannedWinner>,
}

impl GainWinners {
    pub(super) fn offer(
        &mut self,
        op: &dyn SplitOp,
        none_to_left: bool,
        left_stats: CellStats,
        right_stats: CellStats,
        gain: f64,
    ) {
        if gain <= 0.0 {
            return;
        }
        match gain.total_cmp(&self.best_gain) {
            Ordering::Greater => {
                self.best_gain = gain;
                self.winners.clear();
            }
            Ordering::Equal => {}
            Ordering::Less => return,
        }
        self.winners.push(ScannedWinner::new(
            op,
            none_to_left,
            left_stats,
            right_stats,
            gain,
        ));
    }
}

/// The exploration rule's tie set for one coordinate: every visited split
/// with the smallest joint-row imbalance, in visit order.
pub(super) struct BalanceWinners {
    best_imbalance: usize,
    pub(super) winners: Vec<ScannedWinner>,
}

impl Default for BalanceWinners {
    fn default() -> Self {
        Self {
            best_imbalance: usize::MAX,
            winners: Vec::new(),
        }
    }
}

impl BalanceWinners {
    pub(super) fn offer(
        &mut self,
        op: &dyn SplitOp,
        none_to_left: bool,
        left_stats: CellStats,
        right_stats: CellStats,
        gain: f64,
        imbalance: usize,
    ) {
        match imbalance.cmp(&self.best_imbalance) {
            Ordering::Less => {
                self.best_imbalance = imbalance;
                self.winners.clear();
            }
            Ordering::Equal => {}
            Ordering::Greater => return,
        }
        self.winners.push(ScannedWinner::new(
            op,
            none_to_left,
            left_stats,
            right_stats,
            gain,
        ));
    }
}

/// Visit every valid split of a numeric coordinate in O(1) per split op
/// through [`CoordinateScan`], passing its null routing, child stats, finite
/// gain and joint-row imbalance to `visit`.
///
/// This is the fast equivalent of the per-candidate work in
/// [`coordinate_candidates`] for every non-categorical dtype: it skips the
/// same empty, invalid and non-finite-gain splits. `visit` receives the op by
/// reference so that only kept splits pay for a clone.
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_numeric_candidates(
    node: &Node,
    dataset: &dyn DatasetView,
    column: &dyn ColumnView,
    kind: SplitKind,
    restrictions: &SplitRestrictions,
    max_candidate_split_points: Option<usize>,
    histogram_cache: &BalancingHistogramCache,
    score_context: crate::ScoreContext,
    loss: &dyn LossFunc,
    mut visit: impl FnMut(&dyn SplitOp, bool, CellStats, CellStats, f64, usize),
) {
    let ops = if histogram_cache.uses_histogram(kind) {
        let rows = match kind {
            SplitKind::XSplit => &node.sorted.sorted_x[column.name()],
            SplitKind::YSplit => &node.sorted.sorted_y[column.name()],
        };
        histogram_cache.numeric_ops(column, kind, rows, max_candidate_split_points)
    } else {
        numeric_ops(node, column, kind, max_candidate_split_points)
    };
    if ops.is_empty() {
        return;
    }
    let Some(mut scan) = CoordinateScan::build(node, dataset, column, kind) else {
        return;
    };
    let parent_stats = CellStats::new(node.w_xy, node.w_x, node.w_y, node.cell.target_volume());
    let domain_volume = node.cell.target_continuous_domain_volume();
    let child_volumes = |op: &dyn SplitOp, none_to_left: bool| {
        (
            node.cell
                .child_target_volumes(column.name(), op, none_to_left),
            node.cell
                .child_target_continuous_volumes(column.name(), op, none_to_left),
        )
    };
    // A split that keeps the target cell has the same child target volumes
    // for every op, so they are computed once per coordinate.
    let fixed_volumes = node
        .cell
        .split_keeps_target_cell(column.name())
        .then(|| child_volumes(ops[0].as_ref(), true));

    // `ops` is in ascending threshold order (`numeric_ops` and
    // `BalancingHistogramCache::numeric_ops` both emit ascending
    // boundaries, and `clip_candidate_positions` preserves order), which is
    // what lets the scan cursor move only forward. The nesting is ops-outer /
    // `none_to_left`-inner precisely so that `advance_to`/`with_boundary` are
    // called once per op with a non-decreasing boundary; the two null routings
    // are then folded into that single result instead of re-scanning.
    // Callers that break ties by visit order must restore the reference
    // order; see [`smallest_canonical_winner`].
    for op in &ops {
        let base = scan.advance_to(column, op.as_ref());
        let k = op.candidate_boundary();
        let masses = scan.with_boundary(base, k);
        for none_to_left in [true, false] {
            let (n_left, n_right) = scan.child_row_counts(&masses, none_to_left);
            if n_left == 0 || n_right == 0 {
                continue;
            }
            let ((volume_left, volume_right), continuous_volumes) =
                fixed_volumes.unwrap_or_else(|| child_volumes(op.as_ref(), none_to_left));
            let (left_stats, right_stats) =
                scan.child_stats(node, &masses, kind, none_to_left, volume_left, volume_right);
            if !restrictions.is_valid_children(
                &left_stats,
                &right_stats,
                node.depth,
                domain_volume,
                continuous_volumes,
            ) {
                continue;
            }
            let gain = candidate_gain(
                &parent_stats,
                &left_stats,
                &right_stats,
                score_context,
                loss,
            );
            if !gain.is_finite() {
                continue;
            }
            visit(
                op.as_ref(),
                none_to_left,
                left_stats,
                right_stats,
                gain,
                n_left.abs_diff(n_right),
            );
        }
    }
}

/// Materialize the canonical children of the tied `winners` and keep the
/// smallest, the final tie-break of both the gain and the exploration rule.
pub(super) fn smallest_canonical_winner(
    mut winners: Vec<ScannedWinner>,
    dataset: &dyn DatasetView,
    ascending_rows: &[u32],
    column: &dyn ColumnView,
    kind: SplitKind,
    coordinate_position: usize,
) -> Option<ExplorationCandidate> {
    // Restore `coordinate_candidates`' visit order (`none_to_left` outer, ops
    // inner) so an exact tie between (op_i, false) and (op_k, true), i < k,
    // resolves the way the reference path resolves it. `sort_by_key` is stable,
    // so ascending op index is preserved within each group.
    //
    // Such a tie is reachable: `ConditionalLogLoss` is strictly concave in
    // `w_candidate_left`, so two distinct candidate masses either side of its
    // interior maximum score identically (bit-exactly so in the symmetric
    // case, where the two summands are merely swapped). Combined with a node
    // whose joint family is null-free while its candidate family is not --
    // which a `YSplit` produces, since it partitions `sorted_xy` but inherits
    // `sorted_x` whole -- the two orders would otherwise pick different
    // thresholds, moving the child cell boundary and with it every
    // descendant's `target_volume`.
    winners.sort_by_key(|winner| !winner.none_to_left);

    // Smallest canonical bipartition wins; on an exact tie the first in visit
    // order is kept.
    let mut best: Option<ExplorationCandidate> = None;
    for winner in winners {
        let (left_rows, right_rows, _, _) = routed_joint_rows(
            ascending_rows,
            dataset,
            column,
            winner.op.as_ref(),
            winner.none_to_left,
        );
        let canonical_children = canonical_bipartition(left_rows, right_rows);
        let imbalance = canonical_children
            .0
            .len()
            .abs_diff(canonical_children.1.len());
        let replace = best
            .as_ref()
            .is_none_or(|current| canonical_children < current.canonical_children);
        if replace {
            best = Some(ExplorationCandidate {
                coordinate_position,
                split: SplitPoint {
                    col_name: column.name().to_string(),
                    split_kind: kind,
                    none_to_left: winner.none_to_left,
                    gain: winner.gain,
                    left_stats: winner.left_stats,
                    right_stats: winner.right_stats,
                    op: winner.op,
                },
                imbalance,
                canonical_children,
            });
        }
    }
    best
}

/// Best strictly-positive-gain candidate for one coordinate, evaluated in
/// O(1) per split op through [`CoordinateScan`].
///
/// Returns `None` for categorical coordinates -- the caller falls back to
/// [`coordinate_candidates`] there, which stays the reference implementation.
///
/// The two return levels are load-bearing. Outer `None` means "this dtype is
/// not handled here, use the slow fallback"; `Some(None)` means "handled, and
/// no candidate had strictly positive gain". Collapsing them would send every
/// numeric coordinate that found nothing back through the slow path, which
/// re-adds exactly the zero-gain candidates the drop rule removes -- silently,
/// because the tree that comes out is unchanged.
///
/// Candidates with `gain <= 0.0` are dropped: the builder only ever pops a
/// gain-queue entry when the queue's maximum gain is strictly positive
/// (`min_gain` is validated non-negative), so such entries are unobservable.
/// Dropping them also keeps the exact-gain tie set small, which is what makes
/// lazy canonicalization affordable -- `canonicalize_near_zero_gain` snaps a
/// large fraction of candidates to exactly zero, and at the root every X-only
/// split is one of them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn best_gain_candidate(
    node: &Node,
    dataset: &dyn DatasetView,
    ascending_rows: &[u32],
    coordinate_position: usize,
    order: &CoordinateOrder,
    restrictions: &SplitRestrictions,
    max_candidate_split_points: Option<usize>,
    histogram_cache: &BalancingHistogramCache,
    score_context: crate::ScoreContext,
    loss: &dyn LossFunc,
) -> Option<Option<ExplorationCandidate>> {
    let column_name = order.columns.get(coordinate_position)?;
    let column = dataset.column(column_name)?;
    if column.logical_dtype() == LogicalDType::Categorical {
        // Not handled here: the caller must fall back to the slow path.
        return None;
    }
    let kind = order.kinds[coordinate_position];

    let mut found = GainWinners::default();
    scan_numeric_candidates(
        node,
        dataset,
        column,
        kind,
        restrictions,
        max_candidate_split_points,
        histogram_cache,
        score_context,
        loss,
        |op, none_to_left, left_stats, right_stats, gain, _| {
            found.offer(op, none_to_left, left_stats, right_stats, gain)
        },
    );
    Some(smallest_canonical_winner(
        found.winners,
        dataset,
        ascending_rows,
        column,
        kind,
        coordinate_position,
    ))
}

/// Most balanced valid split of one numeric coordinate -- the selection
/// [`best_exploration_split`] makes from [`coordinate_candidates`] -- in O(1)
/// per split op.
///
/// Minimum joint-row imbalance wins, then the smallest canonical bipartition,
/// then the first in the reference visit order. Returns `None` for
/// categorical coordinates, like [`best_gain_candidate`].
#[allow(clippy::too_many_arguments)]
fn most_balanced_numeric_candidate(
    node: &Node,
    dataset: &dyn DatasetView,
    ascending_rows: &[u32],
    column: &dyn ColumnView,
    kind: SplitKind,
    coordinate_position: usize,
    restrictions: &SplitRestrictions,
    max_candidate_split_points: Option<usize>,
    histogram_cache: &BalancingHistogramCache,
    score_context: crate::ScoreContext,
    loss: &dyn LossFunc,
) -> Option<Option<ExplorationCandidate>> {
    if column.logical_dtype() == LogicalDType::Categorical {
        return None;
    }
    let mut found = BalanceWinners::default();
    scan_numeric_candidates(
        node,
        dataset,
        column,
        kind,
        restrictions,
        max_candidate_split_points,
        histogram_cache,
        score_context,
        loss,
        |op, none_to_left, left_stats, right_stats, gain, imbalance| {
            found.offer(op, none_to_left, left_stats, right_stats, gain, imbalance)
        },
    );
    Some(smallest_canonical_winner(
        found.winners,
        dataset,
        ascending_rows,
        column,
        kind,
        coordinate_position,
    ))
}

/// The most balanced valid split of the first coordinate, in cyclic order
/// from `cursor`, that has one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn best_exploration_split(
    node: &Node,
    dataset: &dyn DatasetView,
    ascending_rows: &[u32],
    registry: &DTypeRegistry,
    order: &CoordinateOrder,
    cursor: usize,
    kinds: crate::split_searcher::SplitKinds,
    restrictions: &SplitRestrictions,
    max_candidate_split_points: Option<usize>,
    histogram_cache: &BalancingHistogramCache,
    categorical_cache: &BalancingCategoricalCache,
    score_context: crate::ScoreContext,
    loss: &dyn LossFunc,
) -> Option<ExplorationCandidate> {
    if order.columns.is_empty() {
        return None;
    }
    for offset in 0..order.columns.len() {
        let coordinate_position = (cursor + offset) % order.columns.len();
        if !kinds.allows(order.kinds[coordinate_position]) {
            continue;
        }
        let column = dataset.column(&order.columns[coordinate_position])?;
        registry.get(column.logical_dtype())?;
        let kind = order.kinds[coordinate_position];
        let found = match most_balanced_numeric_candidate(
            node,
            dataset,
            ascending_rows,
            column,
            kind,
            coordinate_position,
            restrictions,
            max_candidate_split_points,
            histogram_cache,
            score_context,
            loss,
        ) {
            Some(found) => found,
            None => coordinate_candidates(
                node,
                dataset,
                ascending_rows,
                coordinate_position,
                order,
                restrictions,
                max_candidate_split_points,
                histogram_cache,
                categorical_cache,
                false,
                score_context,
                loss,
            )
            .into_iter()
            .min_by(|left, right| {
                left.imbalance
                    .cmp(&right.imbalance)
                    .then_with(|| left.canonical_children.cmp(&right.canonical_children))
            }),
        };
        if found.is_some() {
            return found;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use crate::conf::target_name;
    use std::sync::Arc;

    use crate::PTFrame;
    use crate::dataset_view::NativeDataset;
    use arrow_array::record_batch;

    use super::*;
    use crate::balancing::{BalancingHistogramCache, CoordinateScan};
    use crate::loss::{BalancedLogLoss, ConditionalLogLoss};
    use crate::{Cell, DTypeRegistry};

    /// Reference winner for one coordinate, computed from
    /// [`coordinate_candidates`] exactly the way `best_gain_split` reduces
    /// over it within a single coordinate.
    ///
    /// Inside one coordinate of one node, `Ord for GainCandidate`
    /// degenerates to "higher gain wins, then smaller `canonical_children`
    /// wins", and `best_gain_split` keeps the *first* entry on an exact tie
    /// (it replaces only on strict `>`). `coordinate_candidates` yields its
    /// entries `none_to_left`-outer / ops-inner, so this fold reproduces the
    /// reference visit order as well as the reference ordering. The
    /// `gain > 0.0` filter is the drop rule `best_gain_candidate` applies.
    ///
    /// KEEP IN STEP with `best_gain_split`'s inner fold in `builder.rs`. This
    /// helper *is* the differential oracle: if production changes its tie
    /// rule and this does not, the test keeps passing while the two disagree.
    /// That is exactly how a `.max()` (last-wins) reduction once slipped into
    /// `best_gain_split` unnoticed -- and `.max()` is why the inner reduction
    /// there must stay a fold.
    fn reference_best(candidates: Vec<ExplorationCandidate>) -> Option<ExplorationCandidate> {
        let mut best: Option<ExplorationCandidate> = None;
        for candidate in candidates {
            if !(candidate.split.gain > 0.0) {
                continue;
            }
            let better = match &best {
                None => true,
                Some(current) => match candidate.split.gain.total_cmp(&current.split.gain) {
                    Ordering::Greater => true,
                    Ordering::Equal => candidate.canonical_children < current.canonical_children,
                    Ordering::Less => false,
                },
            };
            if better {
                best = Some(candidate);
            }
        }
        best
    }

    fn assert_same_winner(
        label: &str,
        actual: &Option<ExplorationCandidate>,
        expected: &Option<ExplorationCandidate>,
    ) {
        match (actual, expected) {
            (None, None) => {}
            (Some(a), Some(e)) => {
                assert_eq!(
                    a.split.op.to_string(),
                    e.split.op.to_string(),
                    "{label}: split op"
                );
                assert_eq!(
                    a.split.none_to_left, e.split.none_to_left,
                    "{label}: none_to_left"
                );
                assert_eq!(
                    a.split.split_kind, e.split.split_kind,
                    "{label}: split kind"
                );
                assert_eq!(a.split.col_name, e.split.col_name, "{label}: column");
                assert_eq!(
                    a.canonical_children, e.canonical_children,
                    "{label}: canonical children"
                );
                assert_eq!(a.imbalance, e.imbalance, "{label}: imbalance");
                assert_eq!(
                    a.coordinate_position, e.coordinate_position,
                    "{label}: coordinate position"
                );
                // Left-hand masses are summed the same way on both paths and
                // should agree exactly; right-hand masses are obtained by
                // subtracting from the parent total on the fast path, so they
                // get a relative tolerance (see `scan.rs`' module doc).
                for (field, actual_value, expected_value, exact) in [
                    (
                        "left w_xy",
                        a.split.left_stats.w_xy,
                        e.split.left_stats.w_xy,
                        true,
                    ),
                    (
                        "left w_x",
                        a.split.left_stats.w_x,
                        e.split.left_stats.w_x,
                        true,
                    ),
                    (
                        "left w_y",
                        a.split.left_stats.w_y,
                        e.split.left_stats.w_y,
                        true,
                    ),
                    (
                        "left volume",
                        a.split.left_stats.volume,
                        e.split.left_stats.volume,
                        true,
                    ),
                    (
                        "right w_xy",
                        a.split.right_stats.w_xy,
                        e.split.right_stats.w_xy,
                        false,
                    ),
                    (
                        "right w_x",
                        a.split.right_stats.w_x,
                        e.split.right_stats.w_x,
                        false,
                    ),
                    (
                        "right w_y",
                        a.split.right_stats.w_y,
                        e.split.right_stats.w_y,
                        false,
                    ),
                    (
                        "right volume",
                        a.split.right_stats.volume,
                        e.split.right_stats.volume,
                        true,
                    ),
                    ("gain", a.split.gain, e.split.gain, false),
                ] {
                    if exact {
                        assert_eq!(
                            actual_value, expected_value,
                            "{label}: {field} must match exactly"
                        );
                    } else {
                        let scale = actual_value.abs().max(expected_value.abs()).max(1.0);
                        assert!(
                            (actual_value - expected_value).abs() <= 1e-12 * scale,
                            "{label}: {field}: {actual_value} != {expected_value}"
                        );
                    }
                }
            }
            (a, e) => panic!(
                "{label}: one path found a winner and the other did not: {:?} vs {:?}",
                a.as_ref().map(|c| c.split.op.to_string()),
                e.as_ref().map(|c| c.split.op.to_string()),
            ),
        }
    }

    /// Fixture whose left child (below a Y-split) reaches the state in which
    /// the fast path's ops-outer visit order could otherwise diverge from the
    /// reference's `none_to_left`-outer order.
    ///
    /// `x_sparse` is null on two rows, and both of those rows sit on the
    /// *right* of the `target y` split. A `YSplit` partitions `sorted_xy` but
    /// inherits `sorted_x` whole (see `node.rs`' X/Y split semantics table),
    /// so the left child ends up with a **null-free joint family and a
    /// null-bearing candidate family** -- the configuration the root cannot
    /// exhibit, because there all three row families are the same list.
    ///
    /// The non-null `x_sparse` values are 0..=7 and the joint rows are exactly
    /// those with `x_sparse` in {0,1,2,5,6,7}, which makes the boundaries at
    /// 2.5 and 4.5 route the joint family identically (nothing joint lies
    /// between them) while placing their candidate masses symmetrically about
    /// `w_x / 2`. Under `ConditionalLogLoss` that symmetry makes the two
    /// scores a literal swap of the same two summands, so they are bit-equal.
    /// `x_dense` adds a second, null-free, repeated-value coordinate.
    fn tie_fixture() -> PTFrame {
        PTFrame::from_batch(
            record_batch!(
                (
                    "x_sparse",
                    Float64,
                    [
                        Some(0.0_f64),
                        Some(1.0),
                        Some(2.0),
                        Some(5.0),
                        Some(6.0),
                        Some(7.0),
                        Some(3.0),
                        Some(4.0),
                        None,
                        None
                    ]
                ),
                (
                    "x_dense",
                    Float64,
                    [0.0_f64, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
                ),
                (
                    target_name("y").as_str(),
                    Float64,
                    [0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
                )
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn root_node(dataset: &NativeDataset) -> Node {
        let registry = Arc::new(DTypeRegistry::default());
        let mut cell = Cell::new();
        for column in dataset.columns() {
            cell.set_rule(
                column.name(),
                registry
                    .get_or_panic(column.logical_dtype())
                    .default_rule(column, 0.0),
            );
        }
        Node::root(dataset, cell)
    }

    /// Split `node` on `target y` at 0.5, returning `(left, right)`.
    fn y_split_children(node: &Node, dataset: &NativeDataset) -> (Node, Node) {
        let op = ContinuousSplitOp {
            threshold: 0.5,
            k_candidate: 5,
            p_xy: 0,
        };
        let split = SplitPoint {
            col_name: target_name("y"),
            split_kind: SplitKind::YSplit,
            none_to_left: true,
            gain: 1.0,
            left_stats: CellStats::new(0.0, 0.0, 0.0, 1.0),
            right_stats: CellStats::new(0.0, 0.0, 0.0, 1.0),
            op: Box::new(op.clone()),
        };
        let (left_cell, right_cell) = node.cell.apply_split(target_name("y").as_str(), &op, true);
        node.propagate_children(&split, dataset, left_cell, right_cell)
    }

    #[test]
    fn most_balanced_numeric_candidate_matches_the_reference_selection_on_every_numeric_coordinate()
    {
        let frame = tie_fixture();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let order = CoordinateOrder::interleaved(&dataset);
        let root = root_node(&dataset);
        let (left, right) = y_split_children(&root, &dataset);

        let floored = SplitRestrictions {
            min_samples_xy: 2.0,
            min_samples_x: 3.0,
            min_samples_y: 3.0,
            ..SplitRestrictions::default()
        };
        let restrictions = [
            ("default", SplitRestrictions::default()),
            ("floored", floored),
        ];
        let histograms = [
            ("exact", BalancingHistogramCache::default()),
            (
                "histogram",
                BalancingHistogramCache::fit(&dataset, Some(4), Some(4)).unwrap(),
            ),
        ];

        for (node_label, node) in [("root", &root), ("y-left", &left), ("y-right", &right)] {
            let ascending_rows = ascending_joint_rows(node);
            for (restriction_label, restriction) in &restrictions {
                for (histogram_label, histogram_cache) in &histograms {
                    for position in 0..order.columns.len() {
                        let label = format!(
                            "{node_label}/{restriction_label}/{histogram_label}/{}",
                            order.columns[position]
                        );
                        let column = dataset.column(&order.columns[position]).unwrap();
                        let actual = most_balanced_numeric_candidate(
                            node,
                            &dataset,
                            &ascending_rows,
                            column,
                            order.kinds[position],
                            position,
                            restriction,
                            None,
                            histogram_cache,
                            crate::ReferenceMeasure::Empirical.context(root.w_xy),
                            &ConditionalLogLoss,
                        )
                        .unwrap_or_else(|| {
                            panic!("{label}: every coordinate of this fixture is numeric")
                        });
                        let expected = coordinate_candidates(
                            node,
                            &dataset,
                            &ascending_rows,
                            position,
                            &order,
                            restriction,
                            None,
                            histogram_cache,
                            &BalancingCategoricalCache::default(),
                            false,
                            crate::ReferenceMeasure::Empirical.context(root.w_xy),
                            &ConditionalLogLoss,
                        )
                        .into_iter()
                        .min_by(|left, right| {
                            left.imbalance.cmp(&right.imbalance).then_with(|| {
                                left.canonical_children.cmp(&right.canonical_children)
                            })
                        });
                        assert_same_winner(&label, &actual, &expected);
                    }
                }
            }
        }
    }

    #[test]
    fn best_gain_candidate_matches_the_reference_selection_on_every_numeric_coordinate() {
        let frame = tie_fixture();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let order = CoordinateOrder::interleaved(&dataset);
        let restrictions = SplitRestrictions::default();
        let root = root_node(&dataset);
        let (left, right) = y_split_children(&root, &dataset);

        let losses: [(&str, Box<dyn LossFunc>); 2] = [
            ("balanced", Box::new(BalancedLogLoss)),
            ("conditional", Box::new(ConditionalLogLoss)),
        ];
        let histograms = [
            ("exact", BalancingHistogramCache::default()),
            (
                "histogram",
                BalancingHistogramCache::fit(&dataset, Some(4), Some(4)).unwrap(),
            ),
        ];

        for (node_label, node) in [("root", &root), ("y-left", &left), ("y-right", &right)] {
            let ascending_rows = ascending_joint_rows(node);
            for (loss_label, loss) in &losses {
                for (histogram_label, histogram_cache) in &histograms {
                    for position in 0..order.columns.len() {
                        let label = format!(
                            "{node_label}/{loss_label}/{histogram_label}/{}",
                            order.columns[position]
                        );
                        let actual = best_gain_candidate(
                            node,
                            &dataset,
                            &ascending_rows,
                            position,
                            &order,
                            &restrictions,
                            None,
                            histogram_cache,
                            crate::ReferenceMeasure::Empirical.context(root.w_xy),
                            loss.as_ref(),
                        )
                        .unwrap_or_else(|| {
                            panic!("{label}: every coordinate of this fixture is numeric")
                        });
                        let expected = reference_best(coordinate_candidates(
                            node,
                            &dataset,
                            &ascending_rows,
                            position,
                            &order,
                            &restrictions,
                            None,
                            histogram_cache,
                            &BalancingCategoricalCache::default(),
                            true,
                            crate::ReferenceMeasure::Empirical.context(root.w_xy),
                            loss.as_ref(),
                        ));
                        assert_same_winner(&label, &actual, &expected);
                    }
                }
            }
        }
    }

    #[test]
    fn tie_fixture_actually_reaches_the_divergent_visit_order_state() {
        // Without this, the differential test above could pass vacuously: it
        // only catches the ops-outer/`none_to_left`-outer discrepancy if some
        // coordinate genuinely ties `(op_i, false)` against `(op_k, true)`
        // with `i < k`. Pin that this fixture does.
        let frame = tie_fixture();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let order = CoordinateOrder::interleaved(&dataset);
        let root = root_node(&dataset);
        let (left, _right) = y_split_children(&root, &dataset);
        let column = dataset.column("x_sparse").unwrap();
        let position = order
            .columns
            .iter()
            .position(|name| name == "x_sparse")
            .unwrap();

        // Condition 1 + 2: the joint family is null-free while the candidate
        // family still carries the two null rows. This is the state a
        // `YSplit` creates and the root cannot.
        let scan = CoordinateScan::build(&left, &dataset, column, SplitKind::XSplit).unwrap();
        assert_eq!(
            scan.null_joint_mass(),
            0.0,
            "the joint family must be null-free in the left child",
        );
        assert!(
            scan.null_candidate_mass() > 0.0,
            "the candidate family must still carry nulls in the left child",
        );

        let candidates = coordinate_candidates(
            &left,
            &dataset,
            &ascending_joint_rows(&left),
            position,
            &order,
            &SplitRestrictions::default(),
            None,
            &BalancingHistogramCache::default(),
            &BalancingCategoricalCache::default(),
            true,
            crate::ReferenceMeasure::Empirical.context(root.w_xy),
            &ConditionalLogLoss,
        );
        let best_gain = candidates
            .iter()
            .map(|candidate| candidate.split.gain)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(best_gain > 0.0, "the tie must be at a positive gain");
        let tied: Vec<&ExplorationCandidate> = candidates
            .iter()
            .filter(|candidate| candidate.split.gain == best_gain)
            .collect();

        // Conditions 3 + 4: two *different* ops, one routing nulls left and
        // one routing them right, tied bit-exactly at the coordinate maximum
        // and sharing canonical children -- so only the visit order decides.
        assert_eq!(tied.len(), 2, "expected exactly two maximal candidates");
        assert_eq!(
            tied[0].canonical_children, tied[1].canonical_children,
            "the tied candidates must share canonical children",
        );
        let mut rendered: Vec<(String, bool)> = tied
            .iter()
            .map(|candidate| (candidate.split.op.to_string(), candidate.split.none_to_left))
            .collect();
        rendered.sort();
        assert_eq!(
            rendered,
            vec![
                ("Continuous(threshold=2.500000)".to_string(), false),
                ("Continuous(threshold=4.500000)".to_string(), true),
            ],
            "the fixture must tie a lower boundary routing nulls right against \
             a higher boundary routing nulls left",
        );

        // And the fast path must resolve it the reference way (the higher
        // boundary, visited first in the reference's `none_to_left`-outer
        // sweep) -- not the way ops-outer iteration would on its own.
        let winner = best_gain_candidate(
            &left,
            &dataset,
            &ascending_joint_rows(&left),
            position,
            &order,
            &SplitRestrictions::default(),
            None,
            &BalancingHistogramCache::default(),
            crate::ReferenceMeasure::Empirical.context(root.w_xy),
            &ConditionalLogLoss,
        )
        .unwrap()
        .expect("the coordinate has a positive-gain winner");
        assert_eq!(
            winner.split.op.to_string(),
            "Continuous(threshold=4.500000)"
        );
        assert!(winner.split.none_to_left);
    }

    #[test]
    fn canonical_bipartition_uses_lexicographically_smaller_orientation() {
        // canonical_bipartition now requires row-index-sorted inputs (see its
        // debug_assert guards), so both sides are passed pre-sorted here.
        assert_eq!(
            canonical_bipartition(vec![1, 3], vec![0, 2]),
            (vec![0, 2], vec![1, 3])
        );
    }

    #[test]
    fn gain_canonicalization_removes_roundoff_but_keeps_real_signal() {
        let stats = CellStats::new(12.0, 12.0, 12.0, 1.0);

        assert_eq!(
            canonicalize_near_zero_gain(
                f64::EPSILON,
                &stats,
                &stats,
                &stats,
                crate::ReferenceMeasure::Empirical.context(12.0),
                &BalancedLogLoss,
            ),
            0.0,
        );
        assert_eq!(
            canonicalize_near_zero_gain(
                1.0e-12,
                &stats,
                &stats,
                &stats,
                crate::ReferenceMeasure::Empirical.context(12.0),
                &BalancedLogLoss,
            ),
            1.0e-12,
        );
    }

    #[test]
    fn categorical_exploration_orders_levels_by_first_row_occurrence() {
        let frame = PTFrame::from_batch(
            record_batch!(
                ("x", Utf8, ["c", "a", "d", "b", "c", "a", "d", "b"]),
                (
                    target_name("y"),
                    Utf8,
                    ["n", "n", "y", "y", "n", "y", "n", "y"]
                )
            )
            .unwrap(),
        )
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let registry = Arc::new(DTypeRegistry::default());
        let mut cell = Cell::new();
        for column in dataset.columns() {
            cell.set_rule(
                column.name(),
                registry
                    .get_or_panic(column.logical_dtype())
                    .default_rule(column, 0.0),
            );
        }
        let node = Node::root(&dataset, cell);
        let order = CoordinateOrder::interleaved(&dataset);
        let categorical_cache = BalancingCategoricalCache::fit(&dataset);
        let candidates = coordinate_candidates(
            &node,
            &dataset,
            &ascending_joint_rows(&node),
            0,
            &order,
            &SplitRestrictions::default(),
            None,
            &BalancingHistogramCache::default(),
            &categorical_cache,
            false,
            crate::ReferenceMeasure::Empirical.context(node.w_xy),
            &BalancedLogLoss,
        );

        let subsets: Vec<Vec<u32>> = candidates
            .iter()
            .filter(|candidate| candidate.split.none_to_left)
            .map(|candidate| candidate.canonical_children.0.clone())
            .collect();
        assert!(subsets.contains(&vec![0, 1, 4, 5]));
    }

    #[test]
    fn histogram_candidates_keep_exact_weighted_stats_and_both_missing_routes() {
        use std::collections::HashSet;

        use crate::BalancingTreeBuilderConfig;

        let frame = PTFrame::from_batch(
            record_batch!(
                (
                    "x",
                    Float64,
                    [None, Some(0.0_f64), Some(1.0), Some(2.0), Some(3.0)]
                ),
                (
                    target_name("y").as_str(),
                    Float64,
                    [0.0_f64, 0.0, 1.0, 1.0, 0.0]
                )
            )
            .unwrap(),
        )
        .unwrap();
        let weights = vec![0.5, 1.0, 1.5, 2.0, 2.5];
        let dataset = NativeDataset::presorted(&frame, &Default::default())
            .unwrap()
            .with_measure_weights([Some(weights.clone()), Some(weights.clone()), Some(weights)])
            .unwrap();
        let registry = Arc::new(DTypeRegistry::default());
        let mut cell = Cell::new();
        for column in dataset.columns() {
            cell.set_rule(
                column.name(),
                registry
                    .get_or_panic(column.logical_dtype())
                    .default_rule(column, 0.0),
            );
        }
        let node = Node::root(&dataset, cell);
        let order = CoordinateOrder::interleaved(&dataset);
        let histogram_cache = BalancingHistogramCache::fit(&dataset, Some(3), None).unwrap();
        let restrictions = BalancingTreeBuilderConfig::default().restrictions;
        let candidates = coordinate_candidates(
            &node,
            &dataset,
            &ascending_joint_rows(&node),
            0,
            &order,
            &restrictions,
            None,
            &histogram_cache,
            &BalancingCategoricalCache::default(),
            true,
            crate::ReferenceMeasure::Empirical.context(node.w_xy),
            &BalancedLogLoss,
        );
        let exact_candidates = coordinate_candidates(
            &node,
            &dataset,
            &ascending_joint_rows(&node),
            0,
            &order,
            &restrictions,
            None,
            &BalancingHistogramCache::default(),
            &BalancingCategoricalCache::default(),
            true,
            crate::ReferenceMeasure::Empirical.context(node.w_xy),
            &BalancedLogLoss,
        );
        let column = dataset.column("x").unwrap();

        assert_eq!(
            candidates
                .iter()
                .map(|candidate| candidate.split.none_to_left)
                .collect::<HashSet<_>>(),
            HashSet::from([true, false]),
        );
        for candidate in candidates {
            let none_to_left = candidate.split.none_to_left;
            let expected_w_x = node.sorted.sorted_x["x"]
                .iter()
                .filter(|&&row| {
                    candidate
                        .split
                        .op
                        .go_left(column, row as usize, none_to_left)
                })
                .map(|&row| dataset.weights_x()[row as usize])
                .sum::<f64>();
            let expected_w_xy = node.sorted.sorted_xy["x"]
                .iter()
                .filter(|&&row| {
                    candidate
                        .split
                        .op
                        .go_left(column, row as usize, none_to_left)
                })
                .map(|&row| dataset.weights_xy()[row as usize])
                .sum::<f64>();
            assert!((candidate.split.left_stats.w_x - expected_w_x).abs() < 1e-12);
            assert!((candidate.split.left_stats.w_xy - expected_w_xy).abs() < 1e-12);

            let exact = exact_candidates
                .iter()
                .find(|exact| {
                    exact.split.none_to_left == none_to_left
                        && exact.split.op.to_string() == candidate.split.op.to_string()
                })
                .expect("every histogram boundary must be an exact boundary on this fixture");
            for (actual, expected) in [
                (candidate.split.left_stats.w_xy, exact.split.left_stats.w_xy),
                (candidate.split.left_stats.w_x, exact.split.left_stats.w_x),
                (candidate.split.left_stats.w_y, exact.split.left_stats.w_y),
                (
                    candidate.split.right_stats.w_xy,
                    exact.split.right_stats.w_xy,
                ),
                (candidate.split.right_stats.w_x, exact.split.right_stats.w_x),
                (candidate.split.right_stats.w_y, exact.split.right_stats.w_y),
                (candidate.split.gain, exact.split.gain),
            ] {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn ascending_joint_rows_is_row_index_sorted_with_multiplicity() {
        let frame = PTFrame::from_batch(
            record_batch!(
                ("x", Float64, [3.0_f64, 1.0, 2.0, 0.0]),
                (target_name("y").as_str(), Float64, [1.0_f64, 0.0, 1.0, 0.0])
            )
            .unwrap(),
        )
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let registry = Arc::new(DTypeRegistry::default());
        let mut cell = Cell::new();
        for column in dataset.columns() {
            cell.set_rule(
                column.name(),
                registry
                    .get_or_panic(column.logical_dtype())
                    .default_rule(column, 0.0),
            );
        }
        let node = Node::root(&dataset, cell);

        // sorted_xy["x"] is value-ordered (3,1,2,0 -> rows 3,1,2,0); the
        // ascending view must be row-index ordered instead.
        assert_eq!(super::ascending_joint_rows(&node), vec![0, 1, 2, 3]);
    }

    #[test]
    fn next_opposite_cursor_selects_next_coordinate_of_other_kind() {
        let order = CoordinateOrder {
            columns: vec!["x0".into(), "y0".into(), "x1".into(), "y1".into()],
            kinds: vec![
                SplitKind::XSplit,
                SplitKind::YSplit,
                SplitKind::XSplit,
                SplitKind::YSplit,
            ],
        };
        assert_eq!(order.next_opposite_cursor(0), 1);
        assert_eq!(order.next_opposite_cursor(1), 2);
        assert_eq!(order.next_opposite_cursor(3), 0);
    }
}
