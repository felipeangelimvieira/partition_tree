//! Histogram-backed leaf state for balancing growth.
//!
//! Applies when every coordinate is a binned numeric column. A leaf then keeps, per measure family, one row list and
//! one set of per-bin histograms instead of per-column sorted lists:
//!
//! | Family | Weights | Coordinates         | Refined by     |
//! |--------|---------|---------------------|----------------|
//! | joint  | XY      | every coordinate    | every split    |
//! | X      | X       | feature coordinates | `XSplit` only  |
//! | Y      | Y       | target coordinates  | `YSplit` only  |
//!
//! Each histogram bin holds the family mass and row count of the bin, plus one
//! slot for null values, so a threshold scan walks bins instead of rows.
//!
//! A split histograms the smaller child and subtracts it from the parent, rebuilding
//! retained coordinates when cancellation could affect their split masses. The
//! family the split does not refine is identical in both children and is
//! shared by reference. Row lists are ascending by row id with bootstrap
//! duplicates kept, which is the order the canonical-bipartition tie-break
//! routes.
//!
//! The scan emits the same split ops, child stats, gains and imbalances as
//! [`CoordinateScan`](super::CoordinateScan) over the node's sorted lists:
//! every joint row of a leaf is also a row of its candidate family, so the
//! joint rows a bin-boundary threshold routes left are exactly the joint
//! rows in the candidate bins at or below the boundary.

use std::sync::Arc;

use rayon::prelude::*;

use crate::binning::{BinnedColumn, MISSING_BIN};
use crate::cell::Cell;

use crate::dataset_view::{ColumnView, DatasetView};
use crate::loss::{CellStats, LossFunc};
use crate::node::Node;
use crate::split_result::{SplitKind, SplitOp, SplitPoint, SplitRestrictions};

use super::exploration::{
    BalanceWinners, ExplorationCandidate, Winner, ascending_joint_rows, candidate_gain,
};
use super::histogram::BinBoundaryOp;
use super::scan::RoutedMasses;
use super::{BalancingHistogramCache, CoordinateOrder};

/// Histogram builds below this many (row, coordinate) visits run serially;
/// above it they run one coordinate per rayon task.
const PARALLEL_MIN_VISITS: usize = 1 << 15;

#[derive(Clone, Copy, Debug, Default)]
struct Bin {
    mass: f64,
    rows: usize,
}

/// The coordinates one family histograms, each in a chunk of `stride` bins:
/// the column's bins followed by its null slot at index `n_bins()`.
struct FamilyLayout<'a> {
    columns: Vec<&'a BinnedColumn>,
    stride: usize,
}

impl<'a> FamilyLayout<'a> {
    fn new(columns: Vec<&'a BinnedColumn>) -> Self {
        let stride = columns
            .iter()
            .map(|column| column.n_bins() + 1)
            .max()
            .unwrap_or(1);
        Self { columns, stride }
    }

    fn fill_chunk(chunk: &mut [Bin], column: &BinnedColumn, rows: &[u32], weights: &[f64]) {
        let null_slot = column.n_bins();
        for &row in rows {
            let bin = column.bin_for_row(row);
            let slot = if bin == MISSING_BIN {
                null_slot
            } else {
                bin as usize
            };
            chunk[slot].mass += weights[row as usize];
            chunk[slot].rows += 1;
        }
    }

    fn histogram(&self, rows: &[u32], weights: &[f64]) -> Vec<Bin> {
        let mut bins = vec![Bin::default(); self.stride * self.columns.len()];
        let fill = |(chunk, column): (&mut [Bin], &&BinnedColumn)| {
            Self::fill_chunk(chunk, column, rows, weights);
        };
        if rows.len() * self.columns.len() >= PARALLEL_MIN_VISITS {
            bins.par_chunks_mut(self.stride)
                .zip(self.columns.par_iter())
                .for_each(fill);
        } else {
            bins.chunks_mut(self.stride)
                .zip(self.columns.iter())
                .for_each(fill);
        }
        bins
    }

    fn chunk<'b>(&self, bins: &'b [Bin], chunk: usize) -> &'b [Bin] {
        &bins[chunk * self.stride..(chunk + 1) * self.stride]
    }
}

/// Where one coordinate (by global order position) lives in the joint
/// histogram and in its own family's histogram.
struct LayoutCoordinate {
    joint_chunk: usize,
    family_chunk: usize,
}

pub(crate) struct HistogramLayout<'a> {
    coordinates: Vec<LayoutCoordinate>,
    joint: FamilyLayout<'a>,
    x: FamilyLayout<'a>,
    y: FamilyLayout<'a>,
}

impl<'a> HistogramLayout<'a> {
    /// The layout over every coordinate of `order`, or `None` when some
    /// coordinate is not binned (exact numeric search or a categorical
    /// column).
    pub(crate) fn new(
        order: &CoordinateOrder,
        histogram_cache: &'a BalancingHistogramCache,
    ) -> Option<Self> {
        let mut coordinates = Vec::with_capacity(order.columns.len());
        let mut joint = Vec::new();
        let mut x = Vec::new();
        let mut y = Vec::new();
        for (name, &kind) in order.columns.iter().zip(&order.kinds) {
            let column = histogram_cache.column(kind, name)?;
            let family = match kind {
                SplitKind::XSplit => &mut x,
                SplitKind::YSplit => &mut y,
            };
            coordinates.push(LayoutCoordinate {
                joint_chunk: joint.len(),
                family_chunk: family.len(),
            });
            joint.push(column);
            family.push(column);
        }
        Some(Self {
            coordinates,
            joint: FamilyLayout::new(joint),
            x: FamilyLayout::new(x),
            y: FamilyLayout::new(y),
        })
    }
}

/// A retained coordinate is safe to score from inherited bins when every
/// populated side of every boundary is distinguishable from its cutoffs.
fn uncertain_child_minimum(
    bins: &[Bin],
    rows: usize,
    total: f64,
    minimum: f64,
    error: f64,
) -> bool {
    let (missing, observed) = bins.split_last().unwrap();
    let mut left = Bin::default();
    let near = |mass: f64| mass <= error || (mass - minimum).abs() <= error;
    if missing.rows != 0
        && missing.rows < rows
        && (near(missing.mass) || near(total - missing.mass))
    {
        return true;
    }
    for bin in observed {
        if bin.rows == 0 {
            continue;
        }
        left.mass += bin.mass;
        left.rows += bin.rows;
        for extra in [Bin::default(), *missing] {
            let count = left.rows + extra.rows;
            if count == 0 || count == rows {
                continue;
            }
            let mass = left.mass + extra.mass;
            if near(mass) || near(total - mass) {
                return true;
            }
            if missing.rows == 0 {
                break;
            }
        }
    }
    false
}

/// One measure family of a leaf. Cloning shares both the rows and the
/// histograms.
#[derive(Clone)]
struct Family {
    inheritance_error: f64,
    /// Ascending by row id, bootstrap duplicates kept.
    rows: Arc<Vec<u32>>,
    /// `None` once released; rebuilt from `rows` on demand.
    bins: Option<Arc<Vec<Bin>>>,
}

impl Family {
    fn new(rows: Vec<u32>, layout: &FamilyLayout, weights: &[f64]) -> Self {
        let largest = rows
            .iter()
            .map(|&r| weights[r as usize])
            .fold(0.0, f64::max);
        let bound = largest * rows.len().next_power_of_two() as f64;
        // Every subset sum is exact if every weight is on the floating-point grid at this upper bound.
        let exact_bin_sums = rows.iter().all(|&row| {
            let weight = weights[row as usize];
            (bound + weight) - bound == weight
        });
        // Along one descent, removed row sets are disjoint and there are at most n subtractions.
        let inheritance_error = if exact_bin_sums {
            0.0
        } else {
            8.0 * f64::EPSILON
                * (rows.len() as f64 + 2.0)
                * rows.iter().map(|&r| weights[r as usize]).sum::<f64>()
        };
        let bins = layout.histogram(&rows, weights);
        Self {
            inheritance_error,
            rows: Arc::new(rows),
            bins: Some(Arc::new(bins)),
        }
    }

    fn bins(&self) -> &[Bin] {
        self.bins
            .as_deref()
            .expect("scanned leaves hold their histograms")
    }

    fn ensure_bins(&mut self, layout: &FamilyLayout, weights: &[f64]) {
        if self.bins.is_none() {
            self.bins = Some(Arc::new(layout.histogram(&self.rows, weights)));
        }
    }

    /// Split the rows by `go_left`, returning both children and their masses.
    /// Rebuild a retained coordinate when subtraction could change a child minimum.
    fn partition(
        self,
        layout: &FamilyLayout,
        weights: &[f64],
        minimum: f64,
        go_left: impl Fn(u32) -> bool,
    ) -> (Family, Family, f64, f64) {
        let mut left = Vec::with_capacity(self.rows.len());
        let mut right = Vec::with_capacity(self.rows.len());
        let mut mass_left = 0.0;
        let mut mass_right = 0.0;
        for &row in self.rows.iter() {
            if go_left(row) {
                left.push(row);
                mass_left += weights[row as usize];
            } else {
                right.push(row);
                mass_right += weights[row as usize];
            }
        }
        let small_is_left = left.len() <= right.len();
        let (small_rows, large_rows) = if small_is_left {
            (&left, &right)
        } else {
            (&right, &left)
        };
        let small = layout.histogram(small_rows, weights);
        let large = match self.bins {
            Some(parent) => {
                let mut large = Arc::unwrap_or_clone(parent);
                if self.inheritance_error == 0.0 {
                    for (bin, removed) in large.iter_mut().zip(&small) {
                        bin.rows -= removed.rows;
                        bin.mass -= removed.mass;
                    }
                } else {
                    let mass = if small_is_left { mass_right } else { mass_left };
                    for ((bins, removed), column) in large
                        .chunks_mut(layout.stride)
                        .zip(small.chunks(layout.stride))
                        .zip(&layout.columns)
                    {
                        let mut cancelled = false;
                        for (bin, removed) in bins.iter_mut().zip(removed) {
                            let parent = bin.mass;
                            bin.rows -= removed.rows;
                            bin.mass = if bin.rows == 0 {
                                0.0
                            } else {
                                parent - removed.mass
                            };
                            cancelled |= bin.rows != 0
                                && removed.mass > 0.0
                                && bin.mass <= f64::EPSILON.sqrt() * parent;
                        }
                        if cancelled
                            || uncertain_child_minimum(
                                &bins[..=column.n_bins()],
                                large_rows.len(),
                                mass,
                                minimum,
                                self.inheritance_error,
                            )
                        {
                            bins.fill(Bin::default());
                            FamilyLayout::fill_chunk(bins, column, large_rows, weights);
                        }
                    }
                }
                large
            }
            _ => layout.histogram(large_rows, weights),
        };
        let (left_bins, right_bins) = if small_is_left {
            (small, large)
        } else {
            (large, small)
        };
        let family = |rows, bins| Family {
            inheritance_error: self.inheritance_error,
            rows: Arc::new(rows),
            bins: Some(Arc::new(bins)),
        };
        (
            family(left, left_bins),
            family(right, right_bins),
            mass_left,
            mass_right,
        )
    }
}

/// A growing leaf: its cell, masses and depth, plus the three families.
pub(crate) struct HistogramLeaf {
    pub(crate) cell: Cell,
    pub(crate) w_xy: f64,
    pub(crate) w_x: f64,
    pub(crate) w_y: f64,
    pub(crate) depth: usize,
    joint: Family,
    x: Family,
    y: Family,
}

/// Histogram growth over one dataset: the layout plus the settings every
/// scan shares.
pub(crate) struct HistogramGrowth<'a> {
    pub(crate) layout: HistogramLayout<'a>,
    pub(crate) dataset: &'a dyn DatasetView,
    pub(crate) order: &'a CoordinateOrder,
    pub(crate) restrictions: &'a SplitRestrictions,
    pub(crate) max_candidate_split_points: Option<usize>,
    pub(crate) score_context: crate::ScoreContext,
    pub(crate) loss: &'a dyn LossFunc,
}

impl HistogramGrowth<'_> {
    /// The root leaf holding the rows of `root`. At the root all three
    /// families hold the same rows.
    pub(crate) fn root(&self, root: Node) -> HistogramLeaf {
        let rows = ascending_joint_rows(&root);
        let dataset = self.dataset;
        HistogramLeaf {
            joint: Family::new(rows.clone(), &self.layout.joint, dataset.weights_xy()),
            x: Family::new(rows.clone(), &self.layout.x, dataset.weights_x()),
            y: Family::new(rows, &self.layout.y, dataset.weights_y()),
            cell: root.cell,
            w_xy: root.w_xy,
            w_x: root.w_x,
            w_y: root.w_y,
            depth: root.depth,
        }
    }

    pub(crate) fn split(
        &self,
        leaf: HistogramLeaf,
        split: &SplitPoint,
        left_cell: Cell,
        right_cell: Cell,
    ) -> (HistogramLeaf, HistogramLeaf) {
        let dataset = self.dataset;
        let column = dataset
            .column(&split.col_name)
            .expect("split column not found in dataset");
        let go_left = |row: u32| split.op.go_left(column, row as usize, split.none_to_left);
        // The family the split does not refine is shared by both children,
        // with histograms rebuilt once if the parent had released them.
        let (joint_left, joint_right, w_xy_left, w_xy_right) = leaf.joint.partition(
            &self.layout.joint,
            dataset.weights_xy(),
            self.restrictions.min_samples_xy,
            go_left,
        );
        let (x_left, x_right, w_x_left, w_x_right, y_left, y_right, w_y_left, w_y_right) =
            match split.split_kind {
                SplitKind::XSplit => {
                    let (x_left, x_right, w_x_left, w_x_right) = leaf.x.partition(
                        &self.layout.x,
                        dataset.weights_x(),
                        self.restrictions.min_samples_x,
                        go_left,
                    );
                    let mut y = leaf.y;
                    y.ensure_bins(&self.layout.y, dataset.weights_y());
                    (
                        x_left,
                        x_right,
                        w_x_left,
                        w_x_right,
                        y.clone(),
                        y,
                        leaf.w_y,
                        leaf.w_y,
                    )
                }
                SplitKind::YSplit => {
                    let (y_left, y_right, w_y_left, w_y_right) = leaf.y.partition(
                        &self.layout.y,
                        dataset.weights_y(),
                        self.restrictions.min_samples_y,
                        go_left,
                    );
                    let mut x = leaf.x;
                    x.ensure_bins(&self.layout.x, dataset.weights_x());
                    (
                        x.clone(),
                        x,
                        leaf.w_x,
                        leaf.w_x,
                        y_left,
                        y_right,
                        w_y_left,
                        w_y_right,
                    )
                }
            };
        let depth = leaf.depth + 1;
        (
            HistogramLeaf {
                cell: left_cell,
                w_xy: w_xy_left,
                w_x: w_x_left,
                w_y: w_y_left,
                depth,
                joint: joint_left,
                x: x_left,
                y: y_left,
            },
            HistogramLeaf {
                cell: right_cell,
                w_xy: w_xy_right,
                w_x: w_x_right,
                w_y: w_y_right,
                depth,
                joint: joint_right,
                x: x_right,
                y: y_right,
            },
        )
    }

    /// Release the histograms a later split of `leaf` would not profit from.
    ///
    /// A family's histograms are kept only while the leaf waits in the gain
    /// queue and the family has more rows than bins per coordinate; otherwise
    /// rebuilding them from the rows costs no more than subtracting them.
    /// This bounds the retained histograms by a constant multiple of the
    /// retained row lists.
    pub(crate) fn release_bins(&self, leaf: &mut HistogramLeaf, queued: bool) {
        for (family, layout) in [
            (&mut leaf.joint, &self.layout.joint),
            (&mut leaf.x, &self.layout.x),
            (&mut leaf.y, &self.layout.y),
        ] {
            if !queued || family.rows.len() <= layout.stride {
                family.bins = None;
            }
        }
    }

    /// Exploitation candidate and admitted sample count for this coordinate.
    pub(crate) fn best_gain(
        &self,
        leaf: &HistogramLeaf,
        eligible_order: &CoordinateOrder,
        eligible_position: usize,
        global_position: usize,
        request: crate::selection::SelectionRequest,
    ) -> (Option<ExplorationCandidate>, u64) {
        let column = self
            .dataset
            .column(&eligible_order.columns[eligible_position])
            .unwrap();
        let kind = eligible_order.kinds[eligible_position];
        let mut found = super::exploration::GainSelection::new(
            Winner::new(self.dataset, &leaf.joint.rows, column),
            request,
            self.restrictions.min_gain,
        );
        self.scan(
            leaf,
            global_position,
            column,
            kind,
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
        found.finish(kind, eligible_position)
    }

    /// The most balanced valid split of the first coordinate, in cyclic order
    /// of `eligible_order` from `cursor`, that has one -- the rule of
    /// [`best_exploration_split`](super::exploration::best_exploration_split).
    pub(crate) fn exploration_split(
        &self,
        leaf: &mut HistogramLeaf,
        eligible_order: &CoordinateOrder,
        cursor: usize,
        kinds: crate::split_searcher::SplitKinds,
    ) -> Option<ExplorationCandidate> {
        let dataset = self.dataset;
        leaf.joint
            .ensure_bins(&self.layout.joint, dataset.weights_xy());
        leaf.x.ensure_bins(&self.layout.x, dataset.weights_x());
        leaf.y.ensure_bins(&self.layout.y, dataset.weights_y());
        let n_coordinates = eligible_order.columns.len();
        let found = (0..n_coordinates).find_map(|offset| {
            let position = (cursor + offset) % n_coordinates;
            if !kinds.allows(eligible_order.kinds[position]) {
                return None;
            }
            let name = &eligible_order.columns[position];
            let column = dataset.column(name)?;
            let global_position = self
                .order
                .columns
                .iter()
                .position(|global| global == name)?;
            let kind = eligible_order.kinds[position];
            let mut found = BalanceWinners::new(Winner::new(dataset, &leaf.joint.rows, column));
            self.scan(
                leaf,
                global_position,
                column,
                kind,
                |op, none_to_left, left, right, gain, imbalance| {
                    found.offer(op, none_to_left, left, right, gain, imbalance)
                },
            );
            found.finish(kind, position)
        });
        if found.is_none() {
            self.release_bins(leaf, false);
        }
        found
    }

    /// Visit every valid split of one coordinate, passing its null routing,
    /// child stats, finite gain and joint-row imbalance to `visit` -- the
    /// histogram counterpart of `scan_numeric_candidates`, visiting the same
    /// splits in the same order (ops ascending, `none_to_left` inner).
    fn scan(
        &self,
        leaf: &HistogramLeaf,
        global_position: usize,
        column: &dyn ColumnView,
        kind: SplitKind,
        mut visit: impl FnMut(super::exploration::Boundary<'_>, bool, CellStats, CellStats, f64, usize),
    ) {
        let coordinate = &self.layout.coordinates[global_position];
        let (family_layout, family) = match kind {
            SplitKind::XSplit => (&self.layout.x, &leaf.x),
            SplitKind::YSplit => (&self.layout.y, &leaf.y),
        };
        let binned_column = family_layout.columns[coordinate.family_chunk];
        let joint = self
            .layout
            .joint
            .chunk(leaf.joint.bins(), coordinate.joint_chunk);
        let candidate = family_layout.chunk(family.bins(), coordinate.family_chunk);
        let n_bins = binned_column.n_bins();

        // A boundary between consecutive occupied candidate bins, with the
        // non-null masses at and below its lower bin.

        let mut below = RoutedMasses {
            w_joint_left: 0.0,
            w_candidate_left: 0.0,
            n_joint_left: 0,
            candidate_end: 0,
        };
        let mut n_candidate_below = 0_usize;
        let mut previous: Option<usize> = None;
        let cuts = (0..n_bins).filter_map(move |bin| {
            if candidate[bin].rows == 0 {
                return None;
            }
            let op = previous.and_then(|lower| {
                BinBoundaryOp::between(
                    binned_column.boundaries[lower],
                    binned_column.boundaries[bin],
                    n_candidate_below - 1,
                )
            });
            let cut = op.map(|op| (op, below));
            below.candidate_end = bin + 1;
            below.w_joint_left += joint[bin].mass;
            below.n_joint_left += joint[bin].rows;
            below.w_candidate_left += candidate[bin].mass;
            n_candidate_below += candidate[bin].rows;
            previous = Some(bin);
            cut
        });

        let cell = &leaf.cell;
        let name = column.name();
        let null_joint = joint[n_bins];
        let null_candidate_mass = candidate[n_bins].mass;
        let n_joint = leaf.joint.rows.len();
        let parent_stats = CellStats::new(leaf.w_xy, leaf.w_x, leaf.w_y, cell.target_volume());
        let domain_volume = cell.target_continuous_domain_volume();
        let child_volumes = |op: &dyn SplitOp, none_to_left: bool| {
            (
                cell.child_target_volumes(name, op, none_to_left),
                cell.child_target_continuous_volumes(name, op, none_to_left),
            )
        };
        // A split that keeps the target cell has the same child target
        // volumes for every op.
        let fixed = cell.split_keeps_target_cell(name);
        let mut fixed_volumes = None;
        let mut joint_right = crate::column_split::RightMass::new(
            leaf.w_xy,
            n_joint,
            self.restrictions.min_samples_xy,
        );
        let (parent, minimum) = match kind {
            SplitKind::XSplit => (leaf.w_x, self.restrictions.min_samples_x),
            SplitKind::YSplit => (leaf.w_y, self.restrictions.min_samples_y),
        };
        let mut candidate_right =
            crate::column_split::RightMass::new(parent, family.rows.len(), minimum);
        super::histogram::visit_clipped(
            cuts,
            self.max_candidate_split_points,
            |(boundary, below)| {
                let op = boundary.as_op();
                if fixed && fixed_volumes.is_none() {
                    fixed_volumes = Some(child_volumes(op, true));
                }
                for none_to_left in [true, false] {
                    if !none_to_left && null_joint.rows == 0 && candidate[n_bins].rows == 0 {
                        break;
                    }
                    let n_left =
                        below.n_joint_left + if none_to_left { null_joint.rows } else { 0 };
                    let n_right = n_joint - n_left;
                    if n_left == 0 || n_right == 0 {
                        continue;
                    }
                    let ((volume_left, volume_right), continuous_volumes) =
                        fixed_volumes.unwrap_or_else(|| child_volumes(op, none_to_left));
                    let w_xy_left =
                        below.w_joint_left + if none_to_left { null_joint.mass } else { 0.0 };
                    let w_candidate_left = below.w_candidate_left
                        + if none_to_left {
                            null_candidate_mass
                        } else {
                            0.0
                        };
                    let right = candidate_right.get(
                        parent - w_candidate_left,
                        below.candidate_end,
                        if none_to_left {
                            0.0
                        } else {
                            null_candidate_mass
                        },
                        candidate[..n_bins].iter().map(|b| b.mass),
                    );
                    let (w_x_left, w_x_right, w_y_left, w_y_right) = match kind {
                        SplitKind::XSplit => (w_candidate_left, right, leaf.w_y, leaf.w_y),
                        SplitKind::YSplit => (leaf.w_x, leaf.w_x, w_candidate_left, right),
                    };
                    let left_stats = CellStats::new(w_xy_left, w_x_left, w_y_left, volume_left);
                    let right_stats = CellStats::new(
                        joint_right.get(
                            leaf.w_xy - w_xy_left,
                            below.candidate_end,
                            if none_to_left { 0.0 } else { null_joint.mass },
                            joint[..n_bins].iter().map(|b| b.mass),
                        ),
                        w_x_right,
                        w_y_right,
                        volume_right,
                    );
                    if !self.restrictions.is_valid_children(
                        &left_stats,
                        &right_stats,
                        leaf.depth,
                        domain_volume,
                        continuous_volumes,
                    ) {
                        continue;
                    }
                    let gain = candidate_gain(
                        &parent_stats,
                        &left_stats,
                        &right_stats,
                        self.score_context,
                        self.loss,
                    );
                    if !gain.is_finite() {
                        continue;
                    }
                    visit(
                        super::exploration::Boundary::Numeric(
                            &boundary,
                            null_joint.rows != 0,
                            n_left,
                        ),
                        none_to_left,
                        left_stats,
                        right_stats,
                        gain,
                        n_left.abs_diff(n_right),
                    );
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use crate::PTFrame;
    use crate::conf::target_name;
    use crate::dataset_view::NativeDataset;
    use arrow_array::{ArrayRef, Float64Array, Int64Array};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;

    use crate::balancing::exploration::scan_numeric_candidates;
    use crate::dtype_plugin::DTypeRegistry;
    use crate::loss::SplitObjective;

    #[test]
    fn retained_child_bins_match_their_routed_rows() {
        let frame =
            PTFrame::from_columns([("z", Arc::new(Int64Array::from(vec![0, 0, 2])) as ArrayRef)])
                .unwrap();
        for (weights, minimum) in [
            (vec![2_f64.powi(54), 4999., 5000.], 0.0),
            (vec![1_000_000.1, 0.123456, 0.3], 0.123456),
        ] {
            let dataset = NativeDataset::presorted(&frame, &Default::default())
                .unwrap()
                .with_measure_weights([Some(weights), None, None])
                .unwrap();
            let cache = BalancingHistogramCache::fit(&dataset, Some(16), None).unwrap();
            let layout = FamilyLayout::new(vec![cache.column(SplitKind::XSplit, "z").unwrap()]);
            let weights = dataset.weights_xy();
            let family = Family::new(vec![0, 1, 2], &layout, weights);
            let (_, retained, _, _) = family.partition(&layout, weights, minimum, |row| row == 0);
            let direct = layout.histogram(&retained.rows, weights);
            for (inherited, routed) in retained.bins().iter().zip(direct) {
                assert_eq!(inherited.mass, routed.mass);
            }
        }
    }

    /// One visited split: op text, null routing, left and
    /// right `(w_xy, w_x, w_y, volume)`, gain, imbalance.
    type Visit = (String, bool, [f64; 4], [f64; 4], f64, usize);

    fn record(
        visits: &mut Vec<Visit>,
    ) -> impl FnMut(
        crate::balancing::exploration::Boundary<'_>,
        bool,
        CellStats,
        CellStats,
        f64,
        usize,
    ) + '_ {
        |op, none_to_left, left, right, gain, imbalance| {
            let stats = |s: CellStats| [s.w_xy, s.w_x, s.w_y, s.volume];
            visits.push((
                op.op().to_string(),
                none_to_left,
                stats(left),
                stats(right),
                gain,
                imbalance,
            ));
        }
    }

    fn assert_same_visits(label: &str, actual: &[Visit], expected: &[Visit], exact: bool) {
        assert_eq!(actual.len(), expected.len(), "{label}: visit count");
        let close = |a: f64, e: f64| {
            if exact {
                a.to_bits() == e.to_bits()
            } else {
                (a - e).abs() <= 1e-12 * a.abs().max(e.abs()).max(1.0)
            }
        };
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!((&a.0, a.1, a.5), (&e.0, e.1, e.5), "{label}");
            let masses = a.2.iter().chain(&a.3).zip(e.2.iter().chain(&e.3));
            for (x, y) in masses {
                assert!(close(*x, *y), "{label}: {a:?} != {e:?}");
            }
            // The gain is a difference of logs over those masses, so its
            // relative error can exceed theirs.
            assert!(
                exact && a.4.to_bits() == e.4.to_bits() || (a.4 - e.4).abs() <= 1e-9,
                "{label}: gain {a:?} != {e:?}"
            );
        }
    }

    fn frame(n: usize) -> PTFrame {
        let mut rng = StdRng::seed_from_u64(7);
        let mut x1 = Vec::new();
        let mut x2 = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let a: f64 = rng.random();
            x1.push((rng.random::<f64>() > 0.15).then_some(a));
            x2.push((rng.random::<f64>() > 0.15).then_some(rng.random_range(0..9_i64)));
            y.push((rng.random::<f64>() > 0.15).then_some(a + 0.3 * rng.random::<f64>()));
        }
        PTFrame::from_columns(vec![
            ("x1", Arc::new(Float64Array::from(x1)) as ArrayRef),
            ("x2", Arc::new(Int64Array::from(x2)) as ArrayRef),
            (
                target_name("y").as_str(),
                Arc::new(Float64Array::from(y)) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    /// Compare every coordinate's visited splits on `node` / `leaf`, then
    /// split both by the most balanced visit of a coordinate of `kind` and
    /// recurse, alternating kinds. The right child first releases its
    /// histograms, so its children rebuild them from rows.
    #[allow(clippy::too_many_arguments)]
    fn compare_subtree(
        label: &str,
        growth: &HistogramGrowth,
        cache: &BalancingHistogramCache,
        node: Node,
        leaf: HistogramLeaf,
        kind: SplitKind,
        levels: usize,
        exact: bool,
    ) {
        let dataset = growth.dataset;
        let mut chosen: Option<(String, Box<dyn SplitOp>, bool, usize)> = None;
        for (position, (name, &coordinate_kind)) in growth
            .order
            .columns
            .iter()
            .zip(&growth.order.kinds)
            .enumerate()
        {
            let column = dataset.column(name).unwrap();
            let mut expected = Vec::new();
            let mut ops: Vec<(Box<dyn SplitOp>, bool, usize)> = Vec::new();
            scan_numeric_candidates(
                &node,
                dataset,
                column,
                coordinate_kind,
                growth.restrictions,
                growth.max_candidate_split_points,
                cache,
                growth.score_context,
                growth.loss,
                |op, none_to_left, left, right, gain, imbalance| {
                    ops.push((op.op().clone_box(), none_to_left, imbalance));
                    record(&mut expected)(op, none_to_left, left, right, gain, imbalance);
                },
            );
            let mut actual = Vec::new();
            growth.scan(
                &leaf,
                position,
                column,
                coordinate_kind,
                record(&mut actual),
            );
            assert_same_visits(
                &format!("{label} depth {} {name}", node.depth),
                &actual,
                &expected,
                exact,
            );
            if coordinate_kind == kind {
                for (op, none_to_left, imbalance) in ops {
                    if chosen.as_ref().is_none_or(|best| imbalance < best.3) {
                        chosen = Some((name.clone(), op, none_to_left, imbalance));
                    }
                }
            }
        }
        let Some((col_name, op, none_to_left, _)) = chosen else {
            return;
        };
        if levels == 0 {
            return;
        }
        let stats = CellStats::new(0.0, 0.0, 0.0, 0.0);
        let split = SplitPoint {
            col_name,
            split_kind: kind,
            none_to_left,
            gain: 0.0,
            left_stats: stats,
            right_stats: stats,
            op,
        };
        let (left_cell, right_cell) =
            node.cell
                .apply_split(&split.col_name, split.op.as_ref(), none_to_left);
        let (node_left, node_right) =
            node.propagate_children(&split, dataset, left_cell.clone(), right_cell.clone());
        let (leaf_left, mut leaf_right) = growth.split(leaf, &split, left_cell, right_cell);
        let next = match kind {
            SplitKind::XSplit => SplitKind::YSplit,
            SplitKind::YSplit => SplitKind::XSplit,
        };
        compare_subtree(
            label,
            growth,
            cache,
            node_left,
            leaf_left,
            next,
            levels - 1,
            exact,
        );
        growth.release_bins(&mut leaf_right, false);
        if levels > 1 {
            // Scanning needs histograms; split the released leaf straight away
            // by the same rule, one level down.
            let column = growth
                .order
                .columns
                .iter()
                .zip(&growth.order.kinds)
                .find(|(_, k)| **k == next)
                .unwrap()
                .0
                .clone();
            let mut ops: Vec<(Box<dyn SplitOp>, bool, usize)> = Vec::new();
            scan_numeric_candidates(
                &node_right,
                dataset,
                dataset.column(&column).unwrap(),
                next,
                growth.restrictions,
                growth.max_candidate_split_points,
                cache,
                growth.score_context,
                growth.loss,
                |op, none_to_left, _, _, _, imbalance| {
                    ops.push((op.op().clone_box(), none_to_left, imbalance))
                },
            );
            let Some((op, none_to_left, _)) =
                ops.into_iter().min_by_key(|(_, _, imbalance)| *imbalance)
            else {
                return;
            };
            let split = SplitPoint {
                col_name: column,
                split_kind: next,
                none_to_left,
                gain: 0.0,
                left_stats: stats,
                right_stats: stats,
                op,
            };
            let (left_cell, right_cell) =
                node_right
                    .cell
                    .apply_split(&split.col_name, split.op.as_ref(), none_to_left);
            let (node_a, node_b) = node_right.propagate_children(
                &split,
                dataset,
                left_cell.clone(),
                right_cell.clone(),
            );
            let (leaf_a, leaf_b) = growth.split(leaf_right, &split, left_cell, right_cell);
            compare_subtree(
                label,
                growth,
                cache,
                node_a,
                leaf_a,
                kind,
                levels - 2,
                exact,
            );
            compare_subtree(
                label,
                growth,
                cache,
                node_b,
                leaf_b,
                kind,
                levels - 2,
                exact,
            );
        }
    }

    /// The histogram scan visits the splits the sorted-list scan visits, with
    /// the same ops (`k_candidate` included), null routing, child stats,
    /// gains and imbalances, through X and Y splits, subtraction, shared
    /// families and histograms rebuilt from rows.
    #[test]
    fn histogram_scan_visits_the_sorted_list_splits() {
        let n = 400;
        let frame = frame(n);
        let mut rng = StdRng::seed_from_u64(3);
        let mut weights = |integer: bool| -> Vec<f64> {
            (0..n)
                .map(|_| {
                    if integer {
                        f64::from(rng.random_range(1..=4_u8))
                    } else {
                        0.1 + rng.random::<f64>()
                    }
                })
                .collect()
        };
        let integer = NativeDataset::presorted(&frame, &Default::default())
            .unwrap()
            .with_measure_weights([
                Some(weights(true)),
                Some(weights(true)),
                Some(weights(true)),
            ])
            .unwrap();
        let fractional = NativeDataset::presorted(&frame, &Default::default())
            .unwrap()
            .with_measure_weights([
                Some(weights(false)),
                Some(weights(false)),
                Some(weights(false)),
            ])
            .unwrap();
        let registry = DTypeRegistry::default();
        for (weights_label, dataset, exact) in [
            ("integer", &integer, true),
            ("fractional", &fractional, false),
        ] {
            for (bins, max_candidates) in [(1024, None), (6, None), (1024, Some(5))] {
                let label =
                    format!("{weights_label} bins={bins} max_candidates={max_candidates:?}");
                let cache = BalancingHistogramCache::fit(dataset, Some(bins), Some(bins)).unwrap();
                let order = CoordinateOrder::interleaved(dataset);
                let restrictions = SplitRestrictions {
                    min_samples_x: 10.0,
                    min_samples_y: 10.0,
                    ..SplitRestrictions::default()
                };
                let mut cell = Cell::new();
                for column in dataset.columns() {
                    cell.set_rule(
                        column.name(),
                        registry
                            .get_or_panic(column.logical_dtype())
                            .default_rule(column, 0.0),
                    );
                }
                let node =
                    Node::root_bootstrap(dataset, cell, 1.0, true, &mut StdRng::seed_from_u64(1));
                let growth = HistogramGrowth {
                    layout: HistogramLayout::new(&order, &cache).unwrap(),
                    dataset,
                    order: &order,
                    restrictions: &restrictions,
                    max_candidate_split_points: max_candidates,
                    score_context: crate::ReferenceMeasure::Empirical.context(node.w_xy),
                    loss: &SplitObjective::Nll,
                };
                let leaf = growth.root(node.clone());
                compare_subtree(
                    &label,
                    &growth,
                    &cache,
                    node,
                    leaf,
                    SplitKind::XSplit,
                    4,
                    exact,
                );
            }
        }
    }
}
