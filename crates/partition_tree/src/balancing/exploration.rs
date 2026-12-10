use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

#[cfg(test)]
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

#[cfg(test)]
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

fn visit_numeric_ops(
    node: &Node,
    column: &dyn ColumnView,
    kind: SplitKind,
    cap: Option<usize>,
    mut visit: impl FnMut(super::histogram::BinBoundaryOp),
) {
    use super::histogram::{BinBoundaryOp, visit_clipped};
    let rows = match kind {
        SplitKind::XSplit => &node.sorted.sorted_x[column.name()],
        SplitKind::YSplit => &node.sorted.sorted_y[column.name()],
    };
    let indices = 0..rows.len().saturating_sub(1);
    match column.logical_dtype() {
        LogicalDType::Continuous => {
            let at = |i: usize| column.get_f64(rows[i] as usize);
            let valid = indices.filter(|&i| matches!((at(i),at(i+1)), (Some(l),Some(r)) if l<r));
            visit_clipped(valid, cap, |i| {
                if let Some(threshold) =
                    crate::column_split::continuous::interpolate_strictly_between(
                        at(i).unwrap(),
                        at(i + 1).unwrap(),
                        0.5,
                    )
                {
                    visit(BinBoundaryOp::Continuous(ContinuousSplitOp {
                        threshold,
                        k_candidate: i,
                        p_xy: 0,
                    }));
                }
            });
        }
        LogicalDType::Integer => {
            let at = |i: usize| column.get_i64(rows[i] as usize);
            let valid = indices.filter(|&i| matches!((at(i),at(i+1)), (Some(l),Some(r)) if l<r));
            visit_clipped(valid, cap, |i| {
                visit(BinBoundaryOp::Integer(IntegerSplitOp {
                    threshold: crate::column_split::integer::integer_midpoint_cut(
                        at(i).unwrap(),
                        at(i + 1).unwrap(),
                    ),
                    k_candidate: i,
                    p_xy: 0,
                }))
            });
        }
        LogicalDType::QuantizedContinuous(spec) => {
            let at = |i: usize| spec.quantize_value(column.get_f64(rows[i] as usize)?).ok();
            let valid = indices.filter(|&i| matches!((at(i),at(i+1)), (Some(l),Some(r)) if l<r));
            visit_clipped(valid, cap, |i| {
                visit(BinBoundaryOp::Quantized(QuantizedContinuousSplitOp {
                    threshold_idx: at(i + 1).unwrap(),
                    resolution: spec.resolution(),
                    k_candidate: i,
                    p_xy: 0,
                }))
            });
        }
        LogicalDType::Categorical => unreachable!("numeric scan requires a numeric column"),
    }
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

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_categorical_candidates(
    node: &Node,
    dataset: &dyn DatasetView,
    ascending_rows: &[u32],
    column: &dyn ColumnView,
    kind: SplitKind,
    restrictions: &SplitRestrictions,
    max_candidates: Option<usize>,
    cache: &BalancingCategoricalCache,
    by_score: bool,
    score_context: crate::ScoreContext,
    loss: &dyn LossFunc,
    mut visit: impl FnMut(Boundary<'_>, bool, CellStats, CellStats, f64, usize),
) {
    let order = categorical_order(
        node,
        dataset,
        column,
        kind,
        by_score,
        cache
            .first_occurrence(column.name())
            .expect("fitted category order"),
    );
    let has_joint_null = node.sorted.sorted_xy[column.name()]
        .last()
        .is_some_and(|&row| column.is_null(row as usize));
    let order: std::sync::Arc<[usize]> = order.into();
    let positions = crate::column_split::clip_candidate_positions(
        &(0..order.len().saturating_sub(1)).collect::<Vec<_>>(),
        max_candidates,
    );
    let mut op = CategoricalSplitOp {
        subset_left: HashSet::new(),
    };
    let mut start = 0;
    let parent = CellStats::new(node.w_xy, node.w_x, node.w_y, node.cell.target_volume());
    for end in positions {
        op.subset_left.extend(&order[start..=end]);
        start = end + 1;
        for route in [true, false] {
            let (mut n, mut left_mass, mut right_mass) = (0, 0., 0.);
            for &row in ascending_rows {
                if op.go_left(column, row as usize, route) {
                    n += 1;
                    left_mass += dataset.weights_xy()[row as usize];
                } else {
                    right_mass += dataset.weights_xy()[row as usize];
                }
            }
            if n == 0 || n == ascending_rows.len() {
                continue;
            }
            let (left, right) = split_stats(
                node, dataset, column, kind, &op, route, left_mass, right_mass,
            );
            if !restrictions.is_valid_children(
                &left,
                &right,
                node.depth,
                node.cell.target_continuous_domain_volume(),
                node.cell
                    .child_target_continuous_volumes(column.name(), &op, route),
            ) {
                continue;
            }
            let gain = candidate_gain(&parent, &left, &right, score_context, loss);
            if gain.is_finite() {
                visit(
                    Boundary::Prefix(&order, end, &op, has_joint_null, n),
                    route,
                    left,
                    right,
                    gain,
                    n.abs_diff(ascending_rows.len() - n),
                );
            }
        }
    }
}

#[cfg(test)]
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
#[cfg(test)]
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
        histogram_cache
            .numeric_ops(column, kind, rows, max_candidate_split_points)
            .iter()
            .map(|op| op.as_op().clone_box())
            .collect()
    } else {
        let mut ops = Vec::new();
        visit_numeric_ops(node, column, kind, max_candidate_split_points, |op| {
            ops.push(op.as_op().clone_box())
        });
        ops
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

#[derive(Clone, Copy)]
pub(super) enum Boundary<'a> {
    Numeric(&'a super::histogram::BinBoundaryOp, bool, usize),
    Prefix(
        &'a std::sync::Arc<[usize]>,
        usize,
        &'a CategoricalSplitOp,
        bool,
        usize,
    ),
}

impl<'a> Boundary<'a> {
    pub(super) fn op(self) -> &'a dyn SplitOp {
        match self {
            Self::Numeric(n, ..) => n.as_op(),
            Self::Prefix(_, _, op, ..) => op,
        }
    }
    fn save(self) -> RetainedBoundary {
        match self {
            Self::Numeric(n, ..) => RetainedBoundary::Numeric(n.clone()),
            Self::Prefix(order, end, ..) => RetainedBoundary::Prefix(order.clone(), end),
        }
    }
}

enum RetainedBoundary {
    Numeric(super::histogram::BinBoundaryOp),
    Prefix(std::sync::Arc<[usize]>, usize),
}

impl RetainedBoundary {
    fn go_left(&self, column: &dyn ColumnView, row: usize, route: bool) -> bool {
        match self {
            Self::Numeric(n) => n.as_op().go_left(column, row, route),
            Self::Prefix(order, end) => column
                .get_cat(row)
                .map_or(route, |c| order[..=*end].contains(&c)),
        }
    }

    fn boxed(&self) -> Box<dyn SplitOp> {
        match self {
            Self::Numeric(n) => n.as_op().clone_box(),
            Self::Prefix(order, end) => Box::new(CategoricalSplitOp {
                subset_left: order[..=*end].iter().copied().collect(),
            }),
        }
    }
}

pub(super) struct Winner<'a> {
    rows: &'a [u32],
    column: &'a dyn ColumnView,
    dataset: &'a dyn DatasetView,
    current: Option<(RetainedBoundary, bool, CellStats, CellStats, f64)>,
    left_count: usize,
}

impl<'a> Winner<'a> {
    pub(super) fn new(
        dataset: &'a dyn DatasetView,
        rows: &'a [u32],
        column: &'a dyn ColumnView,
    ) -> Self {
        Self {
            dataset,
            rows,
            column,
            current: None,
            left_count: 0,
        }
    }

    fn offer(
        &mut self,
        rank: Ordering,
        boundary: Boundary<'_>,
        view: crate::selection::CandidateView<'_>,
    ) {
        if rank == Ordering::Less {
            return;
        }
        let (has_null, left_count) = match boundary {
            Boundary::Numeric(_, missing, count) | Boundary::Prefix(_, _, _, missing, count) => {
                (missing, count)
            }
        };
        if let Some((old, route, ..)) = &self.current {
            if rank == Ordering::Equal {
                // Prefixes are nested at a fixed route. Equal row counts then imply identical partitions.
                let order = if self.left_count == left_count
                    && (*route == view.none_to_left || !has_null)
                {
                    Ordering::Equal
                } else {
                    // In a nonempty bipartition the canonical first child contains the smallest row.
                    // Its complement is determined by the parent multiset, including bootstrap duplicates.
                    let first = self.rows[0] as usize;
                    let old_side = old.go_left(self.column, first, *route);
                    let new_side = view.op.go_left(self.column, first, view.none_to_left);
                    let old_rows = self
                        .rows
                        .iter()
                        .copied()
                        .filter(|&r| old.go_left(self.column, r as usize, *route) == old_side);
                    let new_rows = self.rows.iter().copied().filter(|&r| {
                        view.op.go_left(self.column, r as usize, view.none_to_left) == new_side
                    });
                    new_rows.cmp(old_rows)
                };
                if order.then_with(|| (!view.none_to_left).cmp(&!*route)) != Ordering::Less {
                    return;
                }
            }
        }
        self.left_count = left_count;
        self.current = Some((
            boundary.save(),
            view.none_to_left,
            view.left_stats,
            view.right_stats,
            view.gain,
        ));
    }

    pub(super) fn finish(
        self,
        kind: SplitKind,
        coordinate_position: usize,
    ) -> Option<ExplorationCandidate> {
        let (boundary, none_to_left, left_stats, right_stats, gain) = self.current?;
        let op = boundary.boxed();
        let (left, right, _, _) = routed_joint_rows(
            self.rows,
            self.dataset,
            self.column,
            op.as_ref(),
            none_to_left,
        );
        let canonical_children = canonical_bipartition(left, right);
        Some(ExplorationCandidate {
            coordinate_position,
            imbalance: canonical_children
                .0
                .len()
                .abs_diff(canonical_children.1.len()),
            canonical_children,
            split: SplitPoint {
                col_name: self.column.name().to_owned(),
                split_kind: kind,
                none_to_left,
                gain,
                left_stats,
                right_stats,
                op,
            },
        })
    }
}

pub(super) struct GainSelection<'a> {
    winner: Winner<'a>,
    uniform: Option<crate::selection::Uniform>,
    best_gain: f64,
    floor: f64,
}

impl<'a> GainSelection<'a> {
    pub(super) fn new(
        winner: Winner<'a>,
        request: crate::selection::SelectionRequest,
        floor: f64,
    ) -> Self {
        Self {
            winner,
            uniform: (request.policy == crate::selection::SplitSelection::Uniform)
                .then(|| crate::selection::uniform(request, floor)),
            best_gain: 0.,
            floor,
        }
    }
    pub(super) fn offer(
        &mut self,
        boundary: Boundary<'_>,
        view: crate::selection::CandidateView<'_>,
    ) {
        use crate::selection::Reducer;
        if view.gain <= 0. {
            return;
        }
        if let Some(uniform) = &mut self.uniform {
            if view.gain >= self.floor {
                if uniform.retain(view.gain, false) {
                    self.winner.offer(Ordering::Greater, boundary, view);
                }
                return;
            }
            if uniform.count() > 0 {
                return;
            }
        }
        let rank = view.gain.total_cmp(&self.best_gain);
        if rank == Ordering::Greater {
            self.best_gain = view.gain;
        }
        self.winner.offer(rank, boundary, view);
    }
    pub(super) fn finish(
        self,
        kind: SplitKind,
        position: usize,
    ) -> (Option<ExplorationCandidate>, u64) {
        use crate::selection::Reducer;
        (
            self.winner.finish(kind, position),
            self.uniform.as_ref().map_or(0, Reducer::count),
        )
    }
}

pub(super) struct BalanceWinners<'a> {
    winner: Winner<'a>,
    imbalance: usize,
}

impl<'a> BalanceWinners<'a> {
    pub(super) fn new(winner: Winner<'a>) -> Self {
        Self {
            winner,
            imbalance: usize::MAX,
        }
    }
    pub(super) fn offer(
        &mut self,
        boundary: Boundary<'_>,
        none_to_left: bool,
        left_stats: CellStats,
        right_stats: CellStats,
        gain: f64,
        imbalance: usize,
    ) {
        let rank = self.imbalance.cmp(&imbalance);
        self.imbalance = self.imbalance.min(imbalance);
        self.winner.offer(
            rank,
            boundary,
            crate::selection::CandidateView {
                op: boundary.op(),
                none_to_left,
                left_stats,
                right_stats,
                gain,
            },
        );
    }
    pub(super) fn finish(self, kind: SplitKind, position: usize) -> Option<ExplorationCandidate> {
        self.winner.finish(kind, position)
    }
}

/// Visit every valid split of a numeric coordinate in O(1) per split op
/// through [`CoordinateScan`], passing its null routing, child stats, finite
/// gain and joint-row imbalance to `visit`.
///
/// Boundary indices address the fitted marginal prefix, while the joint cursor
/// advances through the corresponding threshold in sorted order.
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
    mut visit: impl FnMut(Boundary<'_>, bool, CellStats, CellStats, f64, usize),
) {
    let Some(mut scan) = CoordinateScan::build(node, dataset, column, kind, restrictions) else {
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
    let fixed = node.cell.split_keeps_target_cell(column.name());
    let mut fixed_volumes = None;
    let emit = |op: super::histogram::BinBoundaryOp| {
        if fixed && fixed_volumes.is_none() {
            fixed_volumes = Some(child_volumes(op.as_op(), true));
        }
        let base = scan.advance_to(column, op.as_op());
        let k = op.boundary();
        let masses = scan.with_boundary(base, k);
        for none_to_left in [true, false] {
            if !none_to_left && !scan.has_nulls {
                break;
            }
            let (n_left, n_right) = scan.child_row_counts(&masses, none_to_left);
            if n_left == 0 || n_right == 0 {
                continue;
            }
            let ((volume_left, volume_right), continuous_volumes) =
                fixed_volumes.unwrap_or_else(|| child_volumes(op.as_op(), none_to_left));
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
                Boundary::Numeric(&op, scan.has_joint_null(), n_left),
                none_to_left,
                left_stats,
                right_stats,
                gain,
                n_left.abs_diff(n_right),
            );
        }
    };
    if histogram_cache.uses_histogram(kind) {
        let rows = match kind {
            SplitKind::XSplit => &node.sorted.sorted_x[column.name()],
            SplitKind::YSplit => &node.sorted.sorted_y[column.name()],
        };
        histogram_cache.visit_numeric_ops(column, kind, rows, max_candidate_split_points, emit);
    } else {
        visit_numeric_ops(node, column, kind, max_candidate_split_points, emit);
    }
}

/// Compare the streaming gain selector with direct row routing in the numeric fixtures.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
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

    let mut found = GainSelection::new(
        Winner::new(dataset, ascending_rows, column),
        Default::default(),
        restrictions.min_gain,
    );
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
            found.offer(
                op,
                crate::selection::CandidateView {
                    op: op.op(),
                    none_to_left,
                    left_stats,
                    right_stats,
                    gain,
                },
            )
        },
    );
    Some(found.finish(kind, coordinate_position).0)
}

/// Most balanced valid split of one numeric coordinate -- the selection
/// [`best_exploration_split`] makes from [`coordinate_candidates`] -- in O(1)
/// per split op.
///
/// Minimum joint-row imbalance wins, then the smallest canonical bipartition,
/// then the first in the reference visit order. Returns `None` for
/// categorical coordinates.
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
    let mut found = BalanceWinners::new(Winner::new(dataset, ascending_rows, column));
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
    Some(found.finish(kind, coordinate_position))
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
            None => {
                let mut found = BalanceWinners::new(Winner::new(dataset, ascending_rows, column));
                scan_categorical_candidates(
                    node,
                    dataset,
                    ascending_rows,
                    column,
                    kind,
                    restrictions,
                    max_candidate_split_points,
                    categorical_cache,
                    false,
                    score_context,
                    loss,
                    |op, route, left, right, gain, imbalance| {
                        found.offer(op, route, left, right, gain, imbalance)
                    },
                );
                found.finish(kind, coordinate_position)
            }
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
        let scan = CoordinateScan::build(
            &left,
            &dataset,
            column,
            SplitKind::XSplit,
            &Default::default(),
        )
        .unwrap();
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
