//! O(1)-per-candidate weighted stats for one (node, column, split-kind).
//!
//! Every numeric split op routes a row by `value < threshold`, and the node's
//! per-column row lists are ascending with nulls last. The going-left set is
//! therefore a prefix of the non-null rows plus, when `none_to_left`, the null
//! tail -- so prefix sums answer every candidate in constant time instead of
//! rescanning the node.
//!
//! Small right-hand masses come from independent suffix sums.

use crate::column_split::{RightMass, cumsum, split_nulls};
use crate::dataset_view::{ColumnView, DatasetView};
use crate::loss::CellStats;
use crate::node::Node;
use crate::split_result::{SplitKind, SplitOp};

/// Masses and counts routed left by one candidate, excluding null rows.
///
/// Produced in two steps: [`CoordinateScan::advance_to`] fills in the joint
/// side (`w_joint_left`, `n_joint_left`) by moving the shared cursor;
/// [`CoordinateScan::with_boundary`] then fills in `w_candidate_left` from
/// the candidate-family prefix sum at a given boundary index. The two are
/// separate because the joint-side cursor advance is stateful (it must see
/// candidates in ascending order) while the candidate-side lookup is a pure
/// O(1) index into a precomputed prefix array -- callers that already know
/// the boundary index (e.g. histogram-derived ops) can skip re-deriving it
/// from `op`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RoutedMasses {
    /// XY mass of the non-null joint rows going left.
    pub w_joint_left: f64,
    /// Candidate-family (X for `XSplit`, Y for `YSplit`) mass going left,
    /// excluding nulls. Left at `0.0` until [`CoordinateScan::with_boundary`]
    /// fills it in -- see that method's doc.
    pub w_candidate_left: f64,
    /// Count of non-null joint rows going left.
    pub n_joint_left: usize,
    pub candidate_end: usize,
}

/// Prefix sums over one node/column/split-kind triple.
///
/// Built once per (node, column, split-kind); then [`advance_to`](Self::advance_to)
/// is called once per candidate, in ascending threshold order, to answer that
/// candidate's routed masses in amortized O(1).
pub(crate) struct CoordinateScan<'a> {
    /// Non-null joint rows, ascending by column value.
    joint_rows: &'a [u32],
    candidate_rows: &'a [u32],
    candidate_weights: &'a [f64],
    joint_weights: &'a [f64],
    joint_right: RightMass,
    candidate_right: RightMass,
    /// Inclusive prefix sums of `joint_rows`' XY weights.
    prefix_joint: Vec<f64>,
    /// Inclusive prefix sums of the candidate family's weights, over its own
    /// non-null rows in column order.
    prefix_candidate: Vec<f64>,

    /// Null mass in the joint family and in the candidate family.
    w_joint_null: f64,
    w_candidate_null: f64,
    /// Null row count in the joint family.
    n_joint_null: usize,
    pub(super) has_nulls: bool,
    /// Moving pointer into `joint_rows`; candidates must be visited in
    /// ascending threshold order.
    cursor: usize,
    /// Last boundary index passed to `with_boundary`, if any. Used only to
    /// debug-assert that boundaries arrive in non-decreasing order; see
    /// `with_boundary`.
    last_boundary: Option<usize>,
}

impl<'a> CoordinateScan<'a> {
    pub(super) fn has_joint_null(&self) -> bool {
        self.n_joint_null != 0
    }

    pub(crate) fn build(
        node: &'a Node,
        dataset: &'a dyn DatasetView,
        column: &dyn ColumnView,
        kind: SplitKind,
        restrictions: &crate::SplitRestrictions,
    ) -> Option<Self> {
        let name = column.name();
        let joint = node.sorted.sorted_xy.get(name)?;
        let (candidate_rows, candidate_weights) = match kind {
            SplitKind::XSplit => (node.sorted.sorted_x.get(name)?, dataset.weights_x()),
            SplitKind::YSplit => (node.sorted.sorted_y.get(name)?, dataset.weights_y()),
        };

        // Null count is derivable for free from `split_nulls`' output: the
        // rows it drops are exactly the null rows.
        //
        // The sorted row lists put nulls last (`dataset_view.rs`'s sort
        // comparator), so the non-null rows occupy a *prefix* of each list.
        // That is what lets a numeric boundary index from the
        // null-inclusive `sorted_x`/`sorted_y` -- index `prefix_candidate`,
        // which is built over the null-exclusive list, identically. Reordering
        // that comparator to put nulls first would silently corrupt every
        // candidate mass computed here.
        let (joint_rows, w_joint_null) = split_nulls(joint, column, dataset.weights_xy());
        let n_joint_null = joint.len() - joint_rows.len();
        let (candidate_some, w_candidate_null) =
            split_nulls(candidate_rows, column, candidate_weights);

        let prefix_joint = cumsum(
            joint_rows
                .iter()
                .map(|&row| dataset.weights_xy()[row as usize]),
        );
        let prefix_candidate = cumsum(
            candidate_some
                .iter()
                .map(|&row| candidate_weights[row as usize]),
        );

        Some(Self {
            joint_rows,
            candidate_rows: candidate_some,
            joint_weights: dataset.weights_xy(),
            candidate_weights,
            joint_right: RightMass::new(node.w_xy, joint.len(), restrictions.min_samples_xy),
            candidate_right: RightMass::new(
                match kind {
                    SplitKind::XSplit => node.w_x,
                    SplitKind::YSplit => node.w_y,
                },
                candidate_rows.len(),
                match kind {
                    SplitKind::XSplit => restrictions.min_samples_x,
                    SplitKind::YSplit => restrictions.min_samples_y,
                },
            ),
            prefix_joint,
            prefix_candidate,
            w_joint_null,
            w_candidate_null,
            n_joint_null,
            has_nulls: n_joint_null > 0 || candidate_some.len() != candidate_rows.len(),
            cursor: 0,
            last_boundary: None,
        })
    }

    /// Number of non-null candidate-family rows; boundary positions are
    /// `0..n_boundaries() - 1`.
    ///
    #[cfg(test)]
    pub(crate) fn n_boundaries(&self) -> usize {
        // `cumsum` is length-preserving, so this is the non-null
        // candidate-family row count.
        self.prefix_candidate.len()
    }

    /// Advance the joint cursor past every row that `op` routes left, and
    /// report the resulting joint-side left masses.
    ///
    /// Candidates MUST be presented in ascending threshold order; the cursor
    /// only moves forward. `none_to_left` is irrelevant here because null
    /// rows were removed at build time.
    ///
    /// The returned `RoutedMasses.w_candidate_left` is a placeholder `0.0` --
    /// this method only advances the joint-side cursor. Pass the result
    /// through [`with_boundary`](Self::with_boundary) to fill in the
    /// candidate-family mass before reading it.
    pub(crate) fn advance_to(&mut self, column: &dyn ColumnView, op: &dyn SplitOp) -> RoutedMasses {
        while self.cursor < self.joint_rows.len()
            && op.go_left(column, self.joint_rows[self.cursor] as usize, false)
        {
            self.cursor += 1;
        }
        let w_joint_left = if self.cursor > 0 {
            self.prefix_joint[self.cursor - 1]
        } else {
            0.0
        };
        RoutedMasses {
            w_joint_left,
            w_candidate_left: 0.0, // filled in by `with_boundary`
            n_joint_left: self.cursor,
            candidate_end: 0,
        }
    }

    /// Attach the candidate-family mass for boundary `k` (rows `..=k` go
    /// left) to `masses`, returning the completed `RoutedMasses`.
    ///
    /// This is the second half of the two-step contract described on
    /// [`advance_to`](Self::advance_to): call `advance_to` first to get the
    /// joint-side masses for a candidate, then call this with that
    /// candidate's boundary index (its position in the non-null
    /// candidate-family row order) to fill in `w_candidate_left`.
    ///
    /// Callers MUST present `k` in non-decreasing order across calls on the
    /// same `CoordinateScan` (mirroring the ascending-order requirement on
    /// [`advance_to`](Self::advance_to)'s `op`). In debug builds this is
    /// enforced by a `debug_assert!`; release builds pay nothing for it and
    /// trust the caller.
    pub(crate) fn with_boundary(&mut self, mut masses: RoutedMasses, k: usize) -> RoutedMasses {
        debug_assert!(
            self.last_boundary.map_or(true, |last| k >= last),
            "CoordinateScan::with_boundary requires boundaries in non-decreasing order; \
             got k={k} after a previous boundary of {:?}",
            self.last_boundary
        );
        self.last_boundary = Some(k);
        masses.candidate_end = k + 1;
        masses.w_candidate_left = self.prefix_candidate[k];
        masses
    }

    /// Total joint row counts on each side, nulls included.
    pub(crate) fn child_row_counts(
        &self,
        masses: &RoutedMasses,
        none_to_left: bool,
    ) -> (usize, usize) {
        let total = self.joint_rows.len() + self.n_joint_null;
        let left = masses.n_joint_left + if none_to_left { self.n_joint_null } else { 0 };
        (left, total - left)
    }

    /// Child `CellStats`, nulls folded in according to `none_to_left`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn child_stats(
        &mut self,
        node: &Node,
        masses: &RoutedMasses,
        kind: SplitKind,
        none_to_left: bool,
        volume_left: f64,
        volume_right: f64,
    ) -> (CellStats, CellStats) {
        let w_xy_left = masses.w_joint_left + if none_to_left { self.w_joint_null } else { 0.0 };
        let w_xy_right = self.joint_right.get(
            node.w_xy - w_xy_left,
            masses.n_joint_left,
            if none_to_left { 0.0 } else { self.w_joint_null },
            self.joint_rows
                .iter()
                .map(|&r| self.joint_weights[r as usize]),
        );
        let w_candidate_left = masses.w_candidate_left
            + if none_to_left {
                self.w_candidate_null
            } else {
                0.0
            };
        let parent = match kind {
            SplitKind::XSplit => node.w_x,
            SplitKind::YSplit => node.w_y,
        };
        let right = self.candidate_right.get(
            parent - w_candidate_left,
            masses.candidate_end,
            if none_to_left {
                0.0
            } else {
                self.w_candidate_null
            },
            self.candidate_rows
                .iter()
                .map(|&r| self.candidate_weights[r as usize]),
        );
        let (w_x_left, w_x_right, w_y_left, w_y_right) = match kind {
            SplitKind::XSplit => (w_candidate_left, right, node.w_y, node.w_y),
            SplitKind::YSplit => (node.w_x, node.w_x, w_candidate_left, right),
        };
        (
            CellStats::new(w_xy_left, w_x_left, w_y_left, volume_left),
            CellStats::new(w_xy_right, w_x_right, w_y_right, volume_right),
        )
    }

    /// Null mass in the joint family. Test-only convenience.
    #[cfg(test)]
    pub(crate) fn null_joint_mass(&self) -> f64 {
        self.w_joint_null
    }

    /// Null mass in the candidate family. Test-only convenience.
    #[cfg(test)]
    pub(crate) fn null_candidate_mass(&self) -> f64 {
        self.w_candidate_null
    }
}

#[cfg(test)]
mod tests {
    use crate::conf::target_name;
    use std::sync::Arc;

    use crate::PTFrame;
    use crate::dataset_view::NativeDataset;
    use arrow_array::{ArrayRef, Float64Array, Int64Array};

    use super::*;

    use crate::cell::Cell;
    use crate::dtype_plugin::DTypeRegistry;
    use crate::split_result::{ContinuousSplitOp, IntegerSplitOp};

    fn root(dataset: &NativeDataset) -> Node {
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

    /// Reference implementation: the O(n) row scan the builder uses today.
    fn reference_left_masses(
        node: &Node,
        dataset: &dyn DatasetView,
        column: &dyn ColumnView,
        kind: SplitKind,
        op: &dyn SplitOp,
        none_to_left: bool,
    ) -> (f64, f64, usize) {
        let sum = |rows: &[u32], weights: &[f64]| {
            rows.iter()
                .filter(|&&row| op.go_left(column, row as usize, none_to_left))
                .map(|&row| weights[row as usize])
                .sum::<f64>()
        };
        let joint = &node.sorted.sorted_xy[column.name()];
        let w_joint = sum(joint, dataset.weights_xy());
        let (candidate_rows, weights) = match kind {
            SplitKind::XSplit => (&node.sorted.sorted_x[column.name()], dataset.weights_x()),
            SplitKind::YSplit => (&node.sorted.sorted_y[column.name()], dataset.weights_y()),
        };
        let n_joint = joint
            .iter()
            .filter(|&&row| op.go_left(column, row as usize, none_to_left))
            .count();
        (w_joint, sum(candidate_rows, weights), n_joint)
    }

    /// Reference implementation of the full child-weight picture that
    /// `CoordinateScan::child_stats` assembles, computed independently by
    /// direct `op.go_left` row scans over each family's own presorted row
    /// list -- never via `CoordinateScan`. In particular the "right" side is
    /// obtained by summing rows that go right, not by subtracting from a
    /// parent total, so it is an independent cross-check of `child_stats`'
    /// subtraction-based right side (see the module doc).
    ///
    /// Returns `(w_xy_left, w_x_left, w_y_left, w_xy_right, w_x_right, w_y_right)`.
    fn reference_child_weights(
        node: &Node,
        dataset: &dyn DatasetView,
        column: &dyn ColumnView,
        kind: SplitKind,
        op: &dyn SplitOp,
        none_to_left: bool,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let routed_sum = |rows: &[u32], weights: &[f64]| -> (f64, f64) {
            let mut left = 0.0;
            let mut right = 0.0;
            for &row in rows {
                let w = weights[row as usize];
                if op.go_left(column, row as usize, none_to_left) {
                    left += w;
                } else {
                    right += w;
                }
            }
            (left, right)
        };

        let joint = &node.sorted.sorted_xy[column.name()];
        let (w_xy_left, w_xy_right) = routed_sum(joint, dataset.weights_xy());

        // Only the candidate family named by `kind` is actually routed; the
        // other family is untouched by this split and keeps its full parent
        // mass on both sides -- this mirrors `child_stats`' X/Y branch, but
        // is computed here independently rather than by calling it.
        match kind {
            SplitKind::XSplit => {
                let x_rows = &node.sorted.sorted_x[column.name()];
                let (w_x_left, w_x_right) = routed_sum(x_rows, dataset.weights_x());
                (
                    w_xy_left, w_x_left, node.w_y, w_xy_right, w_x_right, node.w_y,
                )
            }
            SplitKind::YSplit => {
                let y_rows = &node.sorted.sorted_y[column.name()];
                let (w_y_left, w_y_right) = routed_sum(y_rows, dataset.weights_y());
                (
                    w_xy_left, node.w_x, w_y_left, w_xy_right, node.w_x, w_y_right,
                )
            }
        }
    }

    /// Assert `actual` and `expected` agree to within a relative tolerance
    /// of `1e-12`. Used (rather than the tighter absolute tolerance used
    /// elsewhere in this file) specifically for `child_stats`' right-hand
    /// weights, which are computed by subtracting from the parent total
    /// rather than by summing the right rows -- not bit-identical to a
    /// row-summed reference, per the module doc, but agreeing to within an
    /// ulp or two.
    fn assert_close(actual: f64, expected: f64, label: &str) {
        let scale = actual.abs().max(expected.abs()).max(1.0);
        assert!(
            (actual - expected).abs() <= 1e-12 * scale,
            "{label}: {actual} != {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    /// Distinct non-null values of `values`, ascending. Thresholds for
    /// `ContinuousSplitOp` are derived as midpoints between adjacent entries
    /// of this list so that each threshold lands strictly between two
    /// adjacent distinct column values -- landing exactly on a value (or
    /// outside the whole range) would route a different row count than the
    /// boundary index `k` used for `with_boundary`, and the test would fail
    /// for a reason unrelated to the scan.
    fn sorted_non_null(values: &[Option<f64>]) -> Vec<f64> {
        let mut sorted: Vec<f64> = values.iter().filter_map(|v| *v).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sorted
    }

    #[test]
    fn continuous_scan_matches_the_row_scan_on_every_boundary() {
        // Feature column "x" drives the `XSplit` half of this test; target
        // column target_name("t").as_str() drives the `YSplit` half, both with their own
        // interleaved nulls, so `child_stats`' X/Y branch (which swaps which
        // family is routed and which stays at full parent mass) is exercised
        // both ways, not just for `XSplit`.
        let x_values: Vec<Option<f64>> = (0..40)
            .map(|i| {
                if i % 9 == 0 {
                    None
                } else {
                    Some(i as f64 * 0.5)
                }
            })
            .collect();
        // `i as f64 * 0.3` (not `(i % 13) as f64 * 0.3`) keeps every non-null
        // value distinct, matching `x_values` -- a duplicate-valued column
        // here would make the midpoint-derived threshold below land exactly
        // on a value instead of strictly between two, for reasons unrelated
        // to the scan (see `sorted_non_null`'s doc).
        let y_values: Vec<Option<f64>> = (0..40)
            .map(|i| {
                if i % 11 == 0 {
                    None
                } else {
                    Some(i as f64 * 0.3)
                }
            })
            .collect();
        let weights: Vec<f64> = (0..40).map(|i| 0.5 + (i % 5) as f64).collect();
        let frame = PTFrame::from_columns(vec![
            (
                "x",
                Arc::new(Float64Array::from(x_values.clone())) as ArrayRef,
            ),
            (
                target_name("t").as_str(),
                Arc::new(Float64Array::from(y_values.clone())) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default())
            .unwrap()
            .with_measure_weights([Some(weights.clone()), Some(weights.clone()), Some(weights)])
            .unwrap();
        let node = root(&dataset);

        for (kind, column_name, values) in [
            (SplitKind::XSplit, "x", &x_values),
            (SplitKind::YSplit, target_name("t").as_str(), &y_values),
        ] {
            let column = dataset.column(column_name).unwrap();
            let sorted_values = sorted_non_null(values);

            for none_to_left in [true, false] {
                let mut scan =
                    CoordinateScan::build(&node, &dataset, column, kind, &Default::default())
                        .unwrap();
                assert_eq!(scan.n_boundaries(), sorted_values.len());
                for k in 0..scan.n_boundaries() - 1 {
                    let op = ContinuousSplitOp {
                        threshold: (sorted_values[k] + sorted_values[k + 1]) / 2.0,
                        k_candidate: k,
                        p_xy: 0,
                    };
                    let base = scan.advance_to(column, &op);
                    let masses = scan.with_boundary(base, k);
                    let (w_joint, w_candidate, n_joint) =
                        reference_left_masses(&node, &dataset, column, kind, &op, none_to_left);
                    let scan_w_joint = masses.w_joint_left
                        + if none_to_left {
                            scan.null_joint_mass()
                        } else {
                            0.0
                        };
                    let scan_w_candidate = masses.w_candidate_left
                        + if none_to_left {
                            scan.null_candidate_mass()
                        } else {
                            0.0
                        };
                    let (scan_n_left, _) = scan.child_row_counts(&masses, none_to_left);
                    assert!(
                        (scan_w_joint - w_joint).abs() < 1e-12,
                        "kind={kind} k={k} none_to_left={none_to_left}: joint {scan_w_joint} != {w_joint}"
                    );
                    assert!(
                        (scan_w_candidate - w_candidate).abs() < 1e-12,
                        "kind={kind} k={k}: candidate {scan_w_candidate} != {w_candidate}"
                    );
                    assert_eq!(scan_n_left, n_joint, "kind={kind} k={k}: joint row count");

                    // `child_stats` is the method the gain search consumes;
                    // verify it directly instead of only re-deriving its
                    // null-folding formula inline as above.
                    let (volume_left, volume_right) =
                        node.cell
                            .child_target_volumes(column.name(), &op, none_to_left);
                    let (left_stats, right_stats) = scan.child_stats(
                        &node,
                        &masses,
                        kind,
                        none_to_left,
                        volume_left,
                        volume_right,
                    );
                    let (rw_xy_l, rw_x_l, rw_y_l, rw_xy_r, rw_x_r, rw_y_r) =
                        reference_child_weights(&node, &dataset, column, kind, &op, none_to_left);
                    assert_close(
                        left_stats.w_xy,
                        rw_xy_l,
                        &format!("kind={kind} k={k}: left w_xy"),
                    );
                    assert_close(
                        left_stats.w_x,
                        rw_x_l,
                        &format!("kind={kind} k={k}: left w_x"),
                    );
                    assert_close(
                        left_stats.w_y,
                        rw_y_l,
                        &format!("kind={kind} k={k}: left w_y"),
                    );
                    assert_eq!(
                        left_stats.volume, volume_left,
                        "kind={kind} k={k}: left volume"
                    );
                    assert_close(
                        right_stats.w_xy,
                        rw_xy_r,
                        &format!("kind={kind} k={k}: right w_xy"),
                    );
                    assert_close(
                        right_stats.w_x,
                        rw_x_r,
                        &format!("kind={kind} k={k}: right w_x"),
                    );
                    assert_close(
                        right_stats.w_y,
                        rw_y_r,
                        &format!("kind={kind} k={k}: right w_y"),
                    );
                    assert_eq!(
                        right_stats.volume, volume_right,
                        "kind={kind} k={k}: right volume"
                    );
                }
            }
        }
    }

    #[test]
    fn integer_scan_matches_the_row_scan_on_every_boundary() {
        let values: Vec<Option<i64>> = (0..40)
            .map(|i| if i % 9 == 0 { None } else { Some(i as i64 * 3) })
            .collect();
        let targets: Vec<f64> = (0..40).map(|i| (i % 7) as f64).collect();
        let weights: Vec<f64> = (0..40).map(|i| 0.5 + (i % 5) as f64).collect();
        let frame = PTFrame::from_columns(vec![
            ("x", Arc::new(Int64Array::from(values.clone())) as ArrayRef),
            (
                target_name("t").as_str(),
                Arc::new(Float64Array::from(targets)) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default())
            .unwrap()
            .with_measure_weights([Some(weights.clone()), Some(weights.clone()), Some(weights)])
            .unwrap();
        let node = root(&dataset);
        let column = dataset.column("x").unwrap();
        let mut sorted_values: Vec<i64> = values.iter().filter_map(|v| *v).collect();
        sorted_values.sort_unstable();

        for none_to_left in [true, false] {
            let mut scan = CoordinateScan::build(
                &node,
                &dataset,
                column,
                SplitKind::XSplit,
                &Default::default(),
            )
            .unwrap();
            assert_eq!(scan.n_boundaries(), sorted_values.len());
            for k in 0..scan.n_boundaries() - 1 {
                // `value < threshold`, distinct integer values sorted ascending:
                // threshold = sorted_values[k + 1] puts exactly rows 0..=k left.
                let op = IntegerSplitOp {
                    threshold: sorted_values[k + 1],
                    k_candidate: k,
                    p_xy: 0,
                };
                let base = scan.advance_to(column, &op);
                let masses = scan.with_boundary(base, k);
                let (w_joint, w_candidate, n_joint) = reference_left_masses(
                    &node,
                    &dataset,
                    column,
                    SplitKind::XSplit,
                    &op,
                    none_to_left,
                );
                let scan_w_joint = masses.w_joint_left
                    + if none_to_left {
                        scan.null_joint_mass()
                    } else {
                        0.0
                    };
                let scan_w_candidate = masses.w_candidate_left
                    + if none_to_left {
                        scan.null_candidate_mass()
                    } else {
                        0.0
                    };
                let (scan_n_left, _) = scan.child_row_counts(&masses, none_to_left);
                assert!(
                    (scan_w_joint - w_joint).abs() < 1e-12,
                    "k={k} none_to_left={none_to_left}: joint {scan_w_joint} != {w_joint}"
                );
                assert!(
                    (scan_w_candidate - w_candidate).abs() < 1e-12,
                    "k={k}: candidate {scan_w_candidate} != {w_candidate}"
                );
                assert_eq!(scan_n_left, n_joint, "k={k}: joint row count");

                let (volume_left, volume_right) =
                    node.cell
                        .child_target_volumes(column.name(), &op, none_to_left);
                let (left_stats, right_stats) = scan.child_stats(
                    &node,
                    &masses,
                    SplitKind::XSplit,
                    none_to_left,
                    volume_left,
                    volume_right,
                );
                let (rw_xy_l, rw_x_l, rw_y_l, rw_xy_r, rw_x_r, rw_y_r) = reference_child_weights(
                    &node,
                    &dataset,
                    column,
                    SplitKind::XSplit,
                    &op,
                    none_to_left,
                );
                assert_close(left_stats.w_xy, rw_xy_l, &format!("k={k}: left w_xy"));
                assert_close(left_stats.w_x, rw_x_l, &format!("k={k}: left w_x"));
                assert_close(left_stats.w_y, rw_y_l, &format!("k={k}: left w_y"));
                assert_eq!(left_stats.volume, volume_left, "k={k}: left volume");
                assert_close(right_stats.w_xy, rw_xy_r, &format!("k={k}: right w_xy"));
                assert_close(right_stats.w_x, rw_x_r, &format!("k={k}: right w_x"));
                assert_close(right_stats.w_y, rw_y_r, &format!("k={k}: right w_y"));
                assert_eq!(right_stats.volume, volume_right, "k={k}: right volume");
            }
        }
    }

    #[test]
    fn histogram_ops_index_the_same_boundaries_the_scan_does() {
        use crate::balancing::BalancingHistogramCache;

        // Null rows (MISSING_BIN) interleaved with repeated values, so the
        // bin occurrence prefix and the non-null row index can diverge if
        // either side mishandles nulls or duplicates.
        let values: Vec<Option<f64>> = (0..60)
            .map(|i| match i % 7 {
                0 => None,
                // `(i / 7) % 3` wraps the group index, so groups 0/3/6,
                // 1/4/7, and 2/5/8 land on identical values -- real
                // duplicate raw values, not just same-bin membership.
                r => Some(((i / 7) % 3) as f64 + r as f64 * 0.1),
            })
            .collect();
        let targets: Vec<f64> = (0..60).map(|i| (i % 5) as f64).collect();
        let weights: Vec<f64> = (0..60).map(|i| 0.25 + (i % 4) as f64).collect();
        let frame = PTFrame::from_columns(vec![
            (
                "x",
                Arc::new(Float64Array::from(values.clone())) as ArrayRef,
            ),
            (
                target_name("t").as_str(),
                Arc::new(Float64Array::from(targets)) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default())
            .unwrap()
            .with_measure_weights([Some(weights.clone()), Some(weights.clone()), Some(weights)])
            .unwrap();
        let node = root(&dataset);
        let column = dataset.column("x").unwrap();
        let cache = BalancingHistogramCache::fit(&dataset, Some(8), None).unwrap();
        let rows = &node.sorted.sorted_x["x"];
        let ops = cache.numeric_ops(column, SplitKind::XSplit, rows, None);
        assert!(
            ops.len() >= 3,
            "fixture must produce several bin boundaries"
        );

        // Fixture sanity: the test claims null rows and repeated values are
        // present. Confirm rather than assume.
        let null_count = values.iter().filter(|v| v.is_none()).count();
        assert!(null_count > 0, "fixture must contain null rows");
        let mut non_null: Vec<f64> = values.iter().filter_map(|v| *v).collect();
        let distinct_count = {
            let mut sorted = non_null.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            sorted.dedup();
            sorted.len()
        };
        non_null.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            distinct_count < non_null.len(),
            "fixture must contain repeated values"
        );

        for none_to_left in [true, false] {
            let mut scan = CoordinateScan::build(
                &node,
                &dataset,
                column,
                SplitKind::XSplit,
                &Default::default(),
            )
            .unwrap();
            for op in &ops {
                let base = scan.advance_to(column, op.as_op());
                let masses = scan.with_boundary(base, op.boundary());
                let op = op.as_op();
                let (w_joint, w_candidate, n_joint) = reference_left_masses(
                    &node,
                    &dataset,
                    column,
                    SplitKind::XSplit,
                    op,
                    none_to_left,
                );
                let scan_w_joint = masses.w_joint_left
                    + if none_to_left {
                        scan.null_joint_mass()
                    } else {
                        0.0
                    };
                let scan_w_candidate = masses.w_candidate_left
                    + if none_to_left {
                        scan.null_candidate_mass()
                    } else {
                        0.0
                    };
                let (scan_n_left, _) = scan.child_row_counts(&masses, none_to_left);
                assert!(
                    (scan_w_joint - w_joint).abs() < 1e-12,
                    "histogram op {op}: joint {scan_w_joint} != {w_joint}"
                );
                assert!(
                    (scan_w_candidate - w_candidate).abs() < 1e-12,
                    "histogram op {op}: candidate {scan_w_candidate} != {w_candidate} \
                     -- k_candidate does not index the scan's non-null candidate rows"
                );
                assert_eq!(scan_n_left, n_joint, "histogram op {op}: joint row count");

                let (volume_left, volume_right) =
                    node.cell
                        .child_target_volumes(column.name(), op, none_to_left);
                let (left_stats, right_stats) = scan.child_stats(
                    &node,
                    &masses,
                    SplitKind::XSplit,
                    none_to_left,
                    volume_left,
                    volume_right,
                );
                let (rw_xy_l, rw_x_l, rw_y_l, rw_xy_r, rw_x_r, rw_y_r) = reference_child_weights(
                    &node,
                    &dataset,
                    column,
                    SplitKind::XSplit,
                    op,
                    none_to_left,
                );
                assert_close(
                    left_stats.w_xy,
                    rw_xy_l,
                    &format!("histogram op {op}: left w_xy"),
                );
                assert_close(
                    left_stats.w_x,
                    rw_x_l,
                    &format!("histogram op {op}: left w_x"),
                );
                assert_close(
                    left_stats.w_y,
                    rw_y_l,
                    &format!("histogram op {op}: left w_y"),
                );
                assert_eq!(
                    left_stats.volume, volume_left,
                    "histogram op {op}: left volume"
                );
                assert_close(
                    right_stats.w_xy,
                    rw_xy_r,
                    &format!("histogram op {op}: right w_xy"),
                );
                assert_close(
                    right_stats.w_x,
                    rw_x_r,
                    &format!("histogram op {op}: right w_x"),
                );
                assert_close(
                    right_stats.w_y,
                    rw_y_r,
                    &format!("histogram op {op}: right w_y"),
                );
                assert_eq!(
                    right_stats.volume, volume_right,
                    "histogram op {op}: right volume"
                );
            }
        }
    }

    /// Minimal fixture for the two `with_boundary` monotonicity tests below:
    /// four distinct, non-null "x" values is all the ascending-order guard
    /// needs to exercise.
    fn tiny_monotonic_fixture() -> NativeDataset {
        let values: Vec<Option<f64>> = vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0)];
        let targets: Vec<f64> = vec![0.0, 1.0, 0.0, 1.0];
        let weights: Vec<f64> = vec![1.0, 1.0, 1.0, 1.0];
        let frame = PTFrame::from_columns(vec![
            ("x", Arc::new(Float64Array::from(values)) as ArrayRef),
            (
                target_name("t").as_str(),
                Arc::new(Float64Array::from(targets)) as ArrayRef,
            ),
        ])
        .unwrap();
        NativeDataset::presorted(&frame, &Default::default())
            .unwrap()
            .with_measure_weights([Some(weights.clone()), Some(weights.clone()), Some(weights)])
            .unwrap()
    }

    #[test]
    fn with_boundary_accepts_non_decreasing_boundaries() {
        let dataset = tiny_monotonic_fixture();
        let node = root(&dataset);
        let column = dataset.column("x").unwrap();
        let mut scan = CoordinateScan::build(
            &node,
            &dataset,
            column,
            SplitKind::XSplit,
            &Default::default(),
        )
        .unwrap();

        // k=0, then k=0 again (repeat), then k=2: all non-decreasing, must
        // not panic even under debug_assert.
        let op0 = ContinuousSplitOp {
            threshold: 1.5,
            k_candidate: 0,
            p_xy: 0,
        };
        let base = scan.advance_to(column, &op0);
        let _ = scan.with_boundary(base, 0);
        let base = scan.advance_to(column, &op0);
        let _ = scan.with_boundary(base, 0);

        let op2 = ContinuousSplitOp {
            threshold: 3.5,
            k_candidate: 2,
            p_xy: 0,
        };
        let base = scan.advance_to(column, &op2);
        let masses = scan.with_boundary(base, 2);
        assert_eq!(masses.n_joint_left, 3);
    }

    // The guard this pins is a `debug_assert!`. The workspace release profile
    // sets only `debug = true`, so `debug-assertions` is off there and the
    // call would return normally -- making a `#[should_panic]` test fail under
    // `cargo test --release`. Compile it only where the assertion is live.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "non-decreasing order")]
    fn with_boundary_panics_in_debug_on_a_regressed_boundary() {
        let dataset = tiny_monotonic_fixture();
        let node = root(&dataset);
        let column = dataset.column("x").unwrap();
        let mut scan = CoordinateScan::build(
            &node,
            &dataset,
            column,
            SplitKind::XSplit,
            &Default::default(),
        )
        .unwrap();

        let op2 = ContinuousSplitOp {
            threshold: 3.5,
            k_candidate: 2,
            p_xy: 0,
        };
        let base = scan.advance_to(column, &op2);
        let _ = scan.with_boundary(base, 2);

        // Same op again (cursor is already past it, so `advance_to` is a
        // cheap no-op here) but a smaller boundary index -- this must panic
        // under debug_assert since it regresses `last_boundary`.
        let base = scan.advance_to(column, &op2);
        let _ = scan.with_boundary(base, 1);
    }
}
