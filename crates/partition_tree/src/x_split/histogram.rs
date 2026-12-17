use std::sync::{Arc, Mutex, OnceLock};

use crate::binning::{
    BinBoundary, BinnedColumn, BinnedColumns, MISSING_BIN, occupied_cuts, ordered_columns,
};
use crate::column_split::visit_clipped;
use crate::dataset_view::{DatasetView, LogicalDTypeKind};
use crate::loss::CellStats;
use crate::node::Node;
use crate::split_result::{
    ContinuousSplitOp, IntegerSplitOp, QuantizedContinuousSplitOp, SplitKind, SplitOp, SplitPoint,
};
use crate::split_searcher::XSplitStrategy;

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PartitionBinStats {
    w_x: f64,
    w_xy: f64,
    x_occurrences: usize,
}

impl PartitionBinStats {
    fn subtract(&mut self, kind: SplitKind, other: &Self) {
        if kind == SplitKind::XSplit {
            self.x_occurrences -= other.x_occurrences;
            self.w_x -= other.w_x;
        }
        self.w_xy -= other.w_xy;
    }
}

#[derive(Debug)]
pub(crate) struct HistogramXSplitStrategy {
    bins: Arc<BinnedColumns>,
    membership: Option<Arc<str>>,
    eager: Option<Vec<OnceLock<XHistogram>>>,
    lazy: Option<Vec<LazyColumn>>,
}

#[derive(Clone, Debug, PartialEq)]
struct XHistogram {
    bins: Vec<PartitionBinStats>,
    missing: PartitionBinStats,
}

impl XHistogram {
    fn build(feature: &BinnedColumn, rows: &[u32], weights: &[f64]) -> Self {
        let mut histogram = Self {
            bins: vec![PartitionBinStats::default(); feature.n_bins()],
            missing: PartitionBinStats::default(),
        };
        for &row in rows {
            let stats = histogram.bin_mut(feature.bin_for_row(row));
            stats.w_x += weights[row as usize];
            stats.x_occurrences += 1;
        }
        histogram
    }

    fn bin_mut(&mut self, bin: u16) -> &mut PartitionBinStats {
        if bin == MISSING_BIN {
            &mut self.missing
        } else {
            &mut self.bins[bin as usize]
        }
    }

    fn add_xy(&mut self, feature: &BinnedColumn, rows: &[u32], weights: &[f64]) {
        for &row in rows {
            self.bin_mut(feature.bin_for_row(row)).w_xy += weights[row as usize];
        }
    }

    fn bins_mut(&mut self) -> impl Iterator<Item = &mut PartitionBinStats> {
        self.bins.iter_mut().chain([&mut self.missing])
    }

    fn marginal(mut self) -> Self {
        for bin in self.bins_mut() {
            bin.w_xy = 0.0;
        }
        self
    }

    fn subtract_sibling(&mut self, kind: SplitKind, sibling: &Self) -> bool {
        let mut stable = true;
        for (bin, other) in self
            .bins_mut()
            .zip(sibling.bins.iter().chain([&sibling.missing]))
        {
            let parent = bin.w_xy;
            bin.subtract(kind, other);
            // Even an exact floating-point zero can hide positive overlap.
            if bin.x_occurrences == 0 {
                bin.w_xy = 0.0;
            } else if other.w_xy > 0.0 && bin.w_xy <= parent * f64::EPSILON.sqrt() {
                stable = false;
            }
        }
        stable
    }

    fn near_joint_minimum(&self, minimum: f64, total: f64, tolerance: f64) -> bool {
        if minimum <= 0.0 {
            return false;
        }
        let mut prefix = 0.0;
        for bin in &self.bins {
            prefix += bin.w_xy;
            for left in [prefix, prefix + self.missing.w_xy] {
                if (left - minimum).abs() <= tolerance
                    || (total - left - minimum).abs() <= tolerance
                {
                    return true;
                }
            }
        }
        false
    }
}

#[derive(Debug, Default)]
struct LazyColumn {
    histogram: OnceLock<Arc<XHistogram>>,
    source: Option<Arc<Mutex<Option<SiblingSource>>>>,
}

#[derive(Debug)]
struct SiblingSource {
    kind: SplitKind,
    parent: Arc<XHistogram>,
    first: Option<Arc<XHistogram>>,
}

impl LazyColumn {
    fn get_or_init(
        &self,
        near_minimum: impl FnOnce(&XHistogram) -> bool,
        scan: impl FnOnce(Option<XHistogram>) -> XHistogram,
    ) -> &XHistogram {
        self.histogram.get_or_init(|| {
            let Some(source) = &self.source else {
                return Arc::new(scan(None));
            };
            let mut slot = source.lock().unwrap();
            let mut source = slot.take().unwrap();
            if let Some(first) = &source.first {
                let mut sibling = Arc::unwrap_or_clone(source.parent);
                if sibling.subtract_sibling(source.kind, first) && !near_minimum(&sibling) {
                    return Arc::new(sibling);
                }
                return Arc::new(scan(Some(sibling.marginal())));
            }
            let x = (source.kind == SplitKind::YSplit).then(|| (*source.parent).clone().marginal());
            let histogram = Arc::new(scan(x));
            source.first = Some(Arc::clone(&histogram));
            *slot = Some(source);
            histogram
        })
    }
}

impl HistogramXSplitStrategy {
    pub(crate) fn lazy_root(&self, key: &str) -> Self {
        Self {
            bins: Arc::clone(&self.bins),
            membership: Some(key.into()),
            eager: None,
            lazy: Some(
                (0..self.bins.columns.len())
                    .map(|_| LazyColumn::default())
                    .collect(),
            ),
        }
    }

    pub(crate) fn lazy_children(self, kind: SplitKind) -> (Self, Self) {
        let columns = self.lazy.unwrap();
        let (left, right) = columns
            .into_iter()
            .map(|column| {
                let source = column.histogram.into_inner().map(|parent| {
                    Arc::new(Mutex::new(Some(SiblingSource {
                        kind,
                        parent,
                        first: None,
                    })))
                });
                let child = || LazyColumn {
                    histogram: OnceLock::new(),
                    source: source.clone(),
                };
                (child(), child())
            })
            .unzip();
        let strategy = |columns| Self {
            bins: Arc::clone(&self.bins),
            membership: self.membership.clone(),
            eager: None,
            lazy: Some(columns),
        };
        (strategy(left), strategy(right))
    }

    pub(crate) fn ordinary_root(&self, key: &str, lazy: bool) -> Self {
        if lazy {
            return self.lazy_root(key);
        }
        Self {
            bins: Arc::clone(&self.bins),
            membership: Some(key.into()),
            eager: Some(vec![OnceLock::new(); self.bins.columns.len()]),
            lazy: None,
        }
    }

    pub(crate) fn ordinary_children(
        mut self,
        kind: SplitKind,
        left: &Node,
        right: &Node,
        dataset: &dyn DatasetView,
    ) -> (Self, Self) {
        let Some(columns) = self.eager.take() else {
            return self.lazy_children(kind);
        };
        let key = self.membership.as_deref().unwrap();
        let (lx, rx) = (&left.sorted.sorted_x[key], &right.sorted.sorted_x[key]);
        let (lxy, rxy) = (&left.sorted.sorted_xy[key], &right.sorted.sorted_xy[key]);
        let left_xy = lxy.len() <= rxy.len();
        let left_x = if kind == SplitKind::YSplit {
            left_xy
        } else {
            lx.len() <= rx.len()
        };
        let (left, right) = columns
            .into_iter()
            .zip(&self.bins.columns)
            .map(|(column, feature)| {
                if lx.len().max(rx.len()) <= feature.n_bins() {
                    return Default::default();
                }
                let Some(mut parent) = column.into_inner() else {
                    return Default::default();
                };
                let mut child = match kind {
                    SplitKind::XSplit => XHistogram::build(
                        feature,
                        if left_x { lx } else { rx },
                        dataset.weights_x(),
                    ),
                    SplitKind::YSplit => parent.clone().marginal(),
                };
                child.add_xy(
                    feature,
                    if left_xy { lxy } else { rxy },
                    dataset.weights_xy(),
                );
                for (a, b) in parent.bins_mut().zip(child.bins_mut()) {
                    a.subtract(kind, b);
                    // The smaller X and XY populations can be on opposite sides.
                    if left_x != left_xy {
                        std::mem::swap(&mut a.w_xy, &mut b.w_xy);
                    }
                }
                let (left, right) = if left_x {
                    (child, parent)
                } else {
                    (parent, child)
                };
                let keep = |n, h| {
                    if n > feature.n_bins() {
                        OnceLock::from(h)
                    } else {
                        OnceLock::new()
                    }
                };
                (keep(lx.len(), left), keep(rx.len(), right))
            })
            .unzip();
        let strategy = |columns| Self {
            bins: Arc::clone(&self.bins),
            membership: self.membership.clone(),
            eager: Some(columns),
            lazy: None,
        };
        (strategy(left), strategy(right))
    }

    pub(crate) fn fit(dataset: &dyn DatasetView, max_bins: usize) -> Result<Self, String> {
        let columns = ordered_columns(dataset.feature_columns());
        let bins = BinnedColumns::fit(dataset, &columns, max_bins)?;
        Ok(Self {
            bins: Arc::new(bins),
            membership: None,
            eager: None,
            lazy: None,
        })
    }

    pub(crate) fn fit_and_take_rows(
        dataset: &dyn DatasetView,
        max_bins: usize,
        row_ids: &[usize],
    ) -> Result<Self, String> {
        let columns = ordered_columns(dataset.feature_columns());
        let bins = BinnedColumns::fit(dataset, &columns, max_bins)?.take_rows(row_ids)?;
        Ok(Self {
            bins: Arc::new(bins),
            membership: None,
            eager: None,
            lazy: None,
        })
    }
}

impl XSplitStrategy for HistogramXSplitStrategy {
    fn supports(&self, kind: LogicalDTypeKind) -> bool {
        matches!(
            kind,
            LogicalDTypeKind::Continuous
                | LogicalDTypeKind::Integer
                | LogicalDTypeKind::QuantizedContinuous
        )
    }

    fn select(
        &self,
        ctx: &crate::column_split::ColumnScanContext<'_>,
        request: crate::selection::SelectionRequest,
    ) -> crate::selection::SelectionSummary {
        let floor = ctx.restrictions.min_gain;
        match request.policy {
            crate::selection::SplitSelection::MaxGain => {
                self.reduce(ctx, crate::selection::max_gain(floor))
            }
            crate::selection::SplitSelection::Uniform => {
                self.reduce(ctx, crate::selection::uniform(request, floor))
            }
        }
    }
}

impl HistogramXSplitStrategy {
    fn reduce<R: crate::selection::Reducer>(
        &self,
        ctx: &crate::column_split::ColumnScanContext<'_>,
        mut reducer: R,
    ) -> crate::selection::SelectionSummary {
        let split = self.scan(ctx, &mut reducer);
        crate::selection::SelectionSummary {
            split,
            count: reducer.count(),
        }
    }

    fn scan<R: crate::selection::Reducer>(
        &self,
        ctx: &crate::column_split::ColumnScanContext<'_>,
        reducer: &mut R,
    ) -> Option<SplitPoint> {
        let crate::column_split::ColumnScanContext {
            node,
            cell,
            col,
            dataset,
            loss,
            restrictions,
            context,
            max_candidate_split_points,
            ..
        } = *ctx;
        let col_name = col.name();
        let (feature_index, feature) = self.bins.column_with_index(col_name)?;
        let membership = self.membership.as_deref().unwrap_or(col_name);
        let sx = node.sorted.sorted_x.get(membership)?;
        let sxy = node.sorted.sorted_xy.get(membership)?;
        let build_x = || XHistogram::build(feature, sx, dataset.weights_x());
        let scan = |inherited: Option<XHistogram>| {
            let mut histogram = inherited.unwrap_or_else(build_x);
            histogram.add_xy(feature, sxy, dataset.weights_xy());
            histogram
        };
        let local;
        let histogram = if let Some(columns) =
            self.lazy.as_ref().filter(|_| sx.len() > feature.n_bins())
        {
            columns[feature_index].get_or_init(
                |h| {
                    // Each overlapping law contributes at most one to each sum at every depth.
                    let n = dataset.n_rows() as f64;
                    let tolerance = (node.depth + 1) as f64 * (n + 8.0) * n * 8.0 * f64::EPSILON;
                    h.near_joint_minimum(restrictions.min_samples_xy, node.w_xy, tolerance)
                },
                scan,
            )
        } else if let Some(columns) = &self.eager
            && sx.len() > feature.n_bins()
        {
            columns[feature_index].get_or_init(|| scan(None))
        } else {
            local = scan(None);
            &local
        };
        let bins = &histogram.bins;
        let w_x_missing = histogram.missing.w_x;
        let w_xy_missing = histogram.missing.w_xy;

        let mut w_x = 0.0;
        let mut w_xy = 0.0;
        let cuts = occupied_cuts(bins.iter().map(|bin| bin.x_occurrences)).filter_map(move |cut| {
            w_x += bins[cut.left_bin].w_x;
            w_xy += bins[cut.left_bin].w_xy;
            is_valid_candidate_boundary(
                feature.boundaries[cut.left_bin],
                feature.boundaries[cut.right_bin],
            )
            .then_some((cut, w_x, w_xy))
        });
        let n_x_non_missing = sx.len() - histogram.missing.x_occurrences;
        let max_cuts = bins.len().min(n_x_non_missing).saturating_sub(1);
        let mut candidates =
            Vec::with_capacity(max_candidate_split_points.unwrap_or(max_cuts).min(max_cuts));
        visit_clipped(cuts, max_candidate_split_points, |cut| candidates.push(cut));
        if candidates.is_empty() {
            return None;
        }

        let parent_stats = CellStats::new(node.w_xy, node.w_x, node.w_y, cell.target_volume());
        let target_volume = parent_stats.volume;
        let domain_volume = cell.target_continuous_domain_volume();
        let continuous_volumes = cell.target_continuous_volume().map(|v| (v, v));
        let tie_break_start = (n_x_non_missing - 1) / 2;
        let mut joint_right =
            crate::column_split::RightMass::new(node.w_xy, sxy.len(), restrictions.min_samples_xy);
        let mut candidate_right =
            crate::column_split::RightMass::new(node.w_x, sx.len(), restrictions.min_samples_x);
        let mut best = None;
        // XY membership is a subset of X, including bootstrap occurrences.
        let has_nulls = histogram.missing.x_occurrences > 0;

        for &none_to_left in &[true, false] {
            for &(candidate, w_x, w_xy) in &candidates {
                let w_x_left = w_x + if none_to_left { w_x_missing } else { 0.0 };
                let w_xy_left = w_xy + if none_to_left { w_xy_missing } else { 0.0 };
                let left_stats = CellStats::new(w_xy_left, w_x_left, node.w_y, target_volume);
                let right_stats = CellStats::new(
                    joint_right.get(
                        node.w_xy - w_xy_left,
                        candidate.left_bin + 1,
                        if none_to_left { 0.0 } else { w_xy_missing },
                        bins.iter().map(|b| b.w_xy),
                    ),
                    candidate_right.get(
                        node.w_x - w_x_left,
                        candidate.left_bin + 1,
                        if none_to_left { 0.0 } else { w_x_missing },
                        bins.iter().map(|b| b.w_x),
                    ),
                    node.w_y,
                    target_volume,
                );

                if !restrictions.is_valid_children(
                    &left_stats,
                    &right_stats,
                    node.depth,
                    domain_volume,
                    continuous_volumes,
                ) {
                    continue;
                }

                let gain = loss.gain(&parent_stats, &left_stats, &right_stats, context);
                let prefer_tie = candidate.candidate_index < tie_break_start;
                if gain.is_finite()
                    && (R::BOTH_ROUTES || has_nulls || none_to_left != prefer_tie)
                    && reducer.retain(gain, prefer_tie)
                {
                    best = Some((candidate, none_to_left, gain, left_stats, right_stats));
                }
            }
        }

        best.map(
            |(candidate, none_to_left, gain, left_stats, right_stats)| SplitPoint {
                col_name: col_name.to_string(),
                split_kind: SplitKind::XSplit,
                none_to_left,
                gain,
                left_stats,
                right_stats,
                op: split_op(
                    feature.boundaries[candidate.left_bin],
                    feature.boundaries[candidate.right_bin],
                    candidate.candidate_index,
                ),
            },
        )
    }
}

fn histogram_midpoint(left: f64, right: f64) -> Option<f64> {
    let midpoint = left.midpoint(right);
    (right - left >= f64::EPSILON && left < midpoint && midpoint < right).then_some(midpoint)
}

pub(crate) fn is_valid_candidate_boundary(left: BinBoundary, right: BinBoundary) -> bool {
    match (left, right) {
        (
            BinBoundary::Numeric { v_hi: left_hi, .. },
            BinBoundary::Numeric { v_lo: right_lo, .. },
        ) => histogram_midpoint(left_hi, right_lo).is_some(),
        (BinBoundary::Integer { .. }, BinBoundary::Integer { .. })
        | (BinBoundary::Quantized { .. }, BinBoundary::Quantized { .. }) => true,
        _ => unreachable!("histogram numeric boundary kind mismatch"),
    }
}

pub(crate) fn split_op(
    left: BinBoundary,
    right: BinBoundary,
    candidate_index: usize,
) -> Box<dyn SplitOp> {
    match (left, right) {
        (BinBoundary::Numeric { v_hi, .. }, BinBoundary::Numeric { v_lo, .. }) => {
            Box::new(ContinuousSplitOp {
                threshold: histogram_midpoint(v_hi, v_lo)
                    .expect("retained histogram cut has an interior midpoint"),
                k_candidate: candidate_index,
            })
        }
        (BinBoundary::Integer { v_hi, .. }, BinBoundary::Integer { v_lo, .. }) => {
            Box::new(IntegerSplitOp {
                threshold: crate::column_split::integer::integer_midpoint_cut(v_hi, v_lo),
                k_candidate: candidate_index,
            })
        }
        (BinBoundary::Quantized { resolution, .. }, BinBoundary::Quantized { idx_lo, .. }) => {
            Box::new(QuantizedContinuousSplitOp {
                threshold_idx: idx_lo,
                resolution,
                k_candidate: candidate_index,
            })
        }
        _ => unreachable!("histogram numeric boundary kind mismatch"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PTFrame;
    use crate::binning::{BinBoundary, MISSING_BIN};
    use crate::cell::Cell;
    use crate::conf::target_name;
    use crate::dataset_view::{DatasetView, LogicalDType, NativeDataset};
    use crate::dtype_plugin::DTypeRegistry;
    use crate::loss::{CellStats, LossFunc, SplitObjective};
    use crate::node::Node;
    use crate::split_result::{ContinuousSplitOp, SplitKind, SplitPoint, SplitRestrictions};
    use crate::split_searcher::{SplitSearcher, XSplitStrategy};
    use arrow_array::{ArrayRef, Float64Array, Int64Array};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::collections::HashMap;

    const MAX_BINS: usize = 32;

    #[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
    struct PreferredLeftMassLoss {
        preferred: f64,
    }

    #[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
    struct ZeroGainLoss;

    #[typetag::serde(name = "HistogramZeroGainLoss")]
    impl LossFunc for ZeroGainLoss {
        fn cell_loss(&self, _stats: &CellStats, _context: crate::loss::ScoreContext) -> f64 {
            0.0
        }

        fn clone_box(&self) -> Box<dyn LossFunc> {
            Box::new(self.clone())
        }
    }

    #[typetag::serde(name = "HistogramPreferredLeftMassLoss")]
    impl LossFunc for PreferredLeftMassLoss {
        fn cell_loss(&self, _stats: &CellStats, _context: crate::loss::ScoreContext) -> f64 {
            0.0
        }

        fn gain(
            &self,
            _parent: &CellStats,
            left: &CellStats,
            _right: &CellStats,
            _context: crate::loss::ScoreContext,
        ) -> f64 {
            1_000.0 - (left.w_x - self.preferred).abs()
        }

        fn clone_box(&self) -> Box<dyn LossFunc> {
            Box::new(self.clone())
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum NumericCase {
        Continuous,
        Integer,
        Quantized,
    }

    fn numeric_dataset(case: NumericCase, include_missing: bool) -> NativeDataset {
        let target = (
            target_name("y"),
            Arc::new(Float64Array::from(vec![
                10.0_f64, 12.0, 11.0, 45.0, 40.0, 42.0, 43.0, 44.0,
            ])) as ArrayRef,
        );

        match case {
            NumericCase::Continuous => {
                let x = if include_missing {
                    (
                        "x".to_owned(),
                        Arc::new(Float64Array::from(vec![
                            Some(1.0_f64),
                            Some(2.0),
                            Some(2.0),
                            None,
                            Some(4.0),
                            Some(5.0),
                            Some(6.0),
                            Some(6.0),
                        ])) as ArrayRef,
                    )
                } else {
                    (
                        "x".to_owned(),
                        Arc::new(Float64Array::from(vec![
                            1.0_f64, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
                        ])) as ArrayRef,
                    )
                };
                NativeDataset::presorted(
                    &PTFrame::from_columns([x, target]).unwrap(),
                    &Default::default(),
                )
                .unwrap()
            }
            NumericCase::Integer => {
                let x = if include_missing {
                    (
                        "x".to_owned(),
                        Arc::new(Int64Array::from(vec![
                            Some(1_i64),
                            Some(2),
                            Some(2),
                            None,
                            Some(4),
                            Some(5),
                            Some(6),
                            Some(6),
                        ])) as ArrayRef,
                    )
                } else {
                    (
                        "x".to_owned(),
                        Arc::new(Int64Array::from(vec![1_i64, 2, 2, 3, 4, 5, 6, 7])) as ArrayRef,
                    )
                };
                NativeDataset::presorted(
                    &PTFrame::from_columns([x, target]).unwrap(),
                    &Default::default(),
                )
                .unwrap()
            }
            NumericCase::Quantized => {
                let x = if include_missing {
                    (
                        "x".to_owned(),
                        Arc::new(Float64Array::from(vec![
                            Some(0.5_f64),
                            Some(1.0),
                            Some(1.0),
                            None,
                            Some(2.0),
                            Some(2.5),
                            Some(3.0),
                            Some(3.0),
                        ])) as ArrayRef,
                    )
                } else {
                    (
                        "x".to_owned(),
                        Arc::new(Float64Array::from(vec![
                            0.5_f64, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5,
                        ])) as ArrayRef,
                    )
                };
                let df = PTFrame::from_columns([x, target]).unwrap();
                let mut overrides = HashMap::new();
                overrides.insert(
                    "x".to_string(),
                    LogicalDType::quantized_continuous(0.5).unwrap(),
                );
                NativeDataset::presorted(&df, &overrides).unwrap()
            }
        }
    }

    #[test]
    fn projected_children_match_direct_scans_with_repeated_and_missing_rows() {
        let dataset = numeric_dataset(NumericCase::Continuous, true);
        let strategy = HistogramXSplitStrategy::fit(&dataset, MAX_BINS).unwrap();
        let feature = &strategy.bins.columns[0];
        let rows = &[0, 1, 1, 2, 3, 3, 5];
        let weights = [0.5, 0.25, 0.75, 0.5, 0.0, 1.0];
        let direct = |x: &[u32], xy: &[u32], weights: &[f64]| {
            let mut histogram = XHistogram::build(feature, x, &[1.0; 8]);
            histogram.add_xy(feature, xy, weights);
            histogram
        };
        for kind in [SplitKind::XSplit, SplitKind::YSplit] {
            let parent = strategy.lazy_root("x");
            parent.lazy.as_ref().unwrap()[0]
                .get_or_init(|_| false, |_| direct(rows, rows, &weights));
            let (left, right) = parent.lazy_children(kind);
            let (left_x, right_x, left_weights, right_weights) = match kind {
                SplitKind::XSplit => (&rows[..3], &rows[3..], weights, weights),
                SplitKind::YSplit => (
                    &rows[..],
                    &rows[..],
                    [0.25, 0.125, 0.25, 0.125, 0.0, 0.5],
                    [0.25, 0.125, 0.5, 0.375, 0.0, 0.5],
                ),
            };
            let actual = left.lazy.as_ref().unwrap()[0].get_or_init(
                |_| false,
                |inherited| {
                    assert_eq!(inherited.is_some(), kind == SplitKind::YSplit);
                    let mut histogram =
                        inherited.unwrap_or_else(|| XHistogram::build(feature, left_x, &[1.0; 8]));
                    histogram.add_xy(feature, left_x, &left_weights);
                    histogram
                },
            );
            assert_eq!(actual, &direct(left_x, left_x, &left_weights));
            let sibling = right.lazy.as_ref().unwrap()[0]
                .get_or_init(|_| false, |_| panic!("sibling should use subtraction"));
            assert_eq!(sibling, &direct(right_x, right_x, &right_weights));
        }
    }

    #[test]
    fn projected_column_first_scanned_below_root_uses_local_membership() {
        let dataset = numeric_dataset(NumericCase::Integer, true);
        let strategy = HistogramXSplitStrategy::fit(&dataset, MAX_BINS).unwrap();
        let feature = &strategy.bins.columns[0];
        let (_, child) = strategy.lazy_root("x").lazy_children(SplitKind::XSplit);
        let rows = [1, 1, 3, 5];
        let direct = |xy: &[u32], mass| {
            let mut histogram = XHistogram::build(feature, &rows, &[1.0; 8]);
            histogram.add_xy(feature, xy, &[mass; 8]);
            histogram
        };
        child.lazy.as_ref().unwrap()[0].get_or_init(|_| false, |_| direct(&[1, 1, 3], 0.75));
        let (left, right) = child.lazy_children(SplitKind::YSplit);
        right.lazy.as_ref().unwrap()[0].get_or_init(|_| false, |_| direct(&[1, 1], 0.5));
        let actual = left.lazy.as_ref().unwrap()[0]
            .get_or_init(|_| false, |_| panic!("expected subtraction"));
        let mut expected = direct(&[1, 1], 0.25);
        expected.missing.w_xy = 0.75;
        assert_eq!(actual, &expected);
    }

    #[test]
    fn projected_subtraction_recovers_tiny_joint_mass_by_scanning() {
        let dataset = numeric_dataset(NumericCase::Continuous, true);
        let strategy = HistogramXSplitStrategy::fit(&dataset, MAX_BINS).unwrap();
        let feature = &strategy.bins.columns[0];
        let direct = |mass| {
            let mut histogram = XHistogram::build(feature, &[0, 3], &[1.0; 4]);
            histogram.add_xy(feature, &[0, 3], &[mass; 4]);
            histogram
        };
        let root = strategy.lazy_root("x");
        root.lazy.as_ref().unwrap()[0].get_or_init(|_| false, |_| direct(1.0));
        let (left, right) = root.lazy_children(SplitKind::YSplit);
        left.lazy.as_ref().unwrap()[0].get_or_init(|_| false, |_| direct(1.0));
        let actual = right.lazy.as_ref().unwrap()[0].get_or_init(
            |_| false,
            |x| {
                let mut histogram = x.expect("Y split preserves marginal");
                histogram.add_xy(feature, &[0, 3], &[1e-20; 4]);
                histogram
            },
        );
        assert_eq!(actual, &direct(1e-20));
    }

    #[test]
    fn projected_subtraction_rescans_a_cut_at_the_joint_minimum() {
        let dataset = numeric_dataset(NumericCase::Continuous, true);
        let strategy = HistogramXSplitStrategy::fit(&dataset, MAX_BINS).unwrap();
        let feature = &strategy.bins.columns[0];
        let direct = |mass| {
            let mut histogram = XHistogram::build(feature, &[0, 1], &[1.0; 2]);
            histogram.add_xy(feature, &[0, 1], &[mass; 2]);
            histogram
        };
        let root = strategy.lazy_root("x");
        root.lazy.as_ref().unwrap()[0].get_or_init(|_| false, |_| direct(0.7));
        let (left, right) = root.lazy_children(SplitKind::YSplit);
        right.lazy.as_ref().unwrap()[0].get_or_init(|_| false, |_| direct(0.2));
        let actual = left.lazy.as_ref().unwrap()[0]
            .get_or_init(|h| h.near_joint_minimum(0.5, 1.0, 1e-14), |_| direct(0.5));
        assert!(actual.bins[0].w_xy >= 0.5);
    }

    fn root_cell(dataset: &dyn DatasetView) -> Cell {
        let registry = DTypeRegistry::default();
        let mut cell = Cell::new();
        for col in dataset.columns() {
            cell.set_rule(
                col.name(),
                registry
                    .get_or_panic(col.logical_dtype())
                    .default_rule(col, 0.0),
            );
        }
        cell
    }

    #[test]
    fn clipped_numeric_populations_agree_for_exact_and_histogram_search() {
        let request = crate::selection::SelectionRequest {
            policy: crate::selection::SplitSelection::Uniform,
            seed: 259,
        };
        for case in [
            NumericCase::Continuous,
            NumericCase::Integer,
            NumericCase::Quantized,
        ] {
            for missing in [false, true] {
                let dataset = numeric_dataset(case, missing);
                let node = Node::root(&dataset, root_cell(&dataset));
                let registry = DTypeRegistry::default();
                let col = dataset.column("x").unwrap();
                let ctx = crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col,
                    split_kind: SplitKind::XSplit,
                    dataset: &dataset,
                    loss: &ZeroGainLoss,
                    restrictions: &SplitRestrictions::default(),
                    max_candidate_split_points: Some(3),
                    context: crate::ReferenceMeasure::Geometric.context(node.w_xy),
                    first_occurrence: false,
                };
                let exact = registry
                    .get_or_panic(col.logical_dtype())
                    .split_searcher()
                    .select(&ctx, request);
                let histogram = HistogramXSplitStrategy::fit(&dataset, 32)
                    .unwrap()
                    .select(&ctx, request);
                assert_eq!(exact.count, if missing { 6 } else { 3 });
                assert_eq!(histogram.count, exact.count);
                let (exact, histogram) = (exact.split.unwrap(), histogram.split.unwrap());
                assert_eq!(
                    (exact.op.to_string(), exact.none_to_left),
                    (histogram.op.to_string(), histogram.none_to_left)
                );
            }
        }
    }

    fn exact_x_candidate(dataset: &dyn DatasetView, node: &Node) -> SplitPoint {
        let col = dataset.column("x").unwrap();
        let registry = DTypeRegistry::default();
        let loss = SplitObjective::Nll;
        registry
            .get_or_panic(col.logical_dtype())
            .split_searcher()
            .select(
                &crate::column_split::ColumnScanContext {
                    node,
                    cell: &node.cell,
                    col,
                    split_kind: SplitKind::XSplit,
                    dataset,
                    loss: &loss,
                    restrictions: &SplitRestrictions::default(),
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split
            .expect("exact numeric X search should find a candidate")
    }

    fn histogram_x_candidate(
        strategy: &HistogramXSplitStrategy,
        dataset: &dyn DatasetView,
        node: &Node,
    ) -> SplitPoint {
        let loss = SplitObjective::Nll;
        histogram_x_candidate_with(
            strategy,
            dataset,
            node,
            &loss,
            &SplitRestrictions::default(),
            None,
        )
        .expect("histogram numeric X search should find a candidate")
    }

    fn histogram_x_candidate_with(
        strategy: &HistogramXSplitStrategy,
        dataset: &dyn DatasetView,
        node: &Node,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        max_candidate_split_points: Option<usize>,
    ) -> Option<SplitPoint> {
        strategy
            .select(
                &crate::column_split::ColumnScanContext {
                    node,
                    cell: &node.cell,
                    col: dataset.column("x").unwrap(),
                    split_kind: crate::split_result::SplitKind::XSplit,
                    dataset,
                    loss,
                    restrictions,
                    max_candidate_split_points,
                    context: crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split
    }

    fn assert_close(actual: f64, expected: f64, context: &str) {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "{context}: {actual} != {expected}"
        );
    }

    fn propagate(node: &Node, dataset: &dyn DatasetView, split: &SplitPoint) -> (Node, Node) {
        let (left_cell, right_cell) =
            node.cell
                .apply_split(&split.col_name, split.op.as_ref(), split.none_to_left);
        node.propagate_children(split, dataset, left_cell, right_cell)
    }

    fn target_left_child(dataset: &dyn DatasetView, threshold: f64) -> Node {
        let root = Node::root(dataset, root_cell(dataset));
        let op = ContinuousSplitOp {
            threshold,
            k_candidate: 0,
        };
        let target = dataset.column(target_name("y").as_str()).unwrap();
        let w_xy_left: f64 = root.sorted.sorted_xy[target_name("y").as_str()]
            .iter()
            .copied()
            .filter(|&row| op.go_left(target, row as usize, true))
            .map(|row| dataset.weights_xy()[row as usize])
            .sum();
        let w_y_left: f64 = root.sorted.sorted_y[target_name("y").as_str()]
            .iter()
            .copied()
            .filter(|&row| op.go_left(target, row as usize, true))
            .map(|row| dataset.weights_y()[row as usize])
            .sum();
        let (left_volume, right_volume) =
            root.cell
                .child_target_volumes(target_name("y").as_str(), &op, true);
        let split = SplitPoint {
            col_name: target_name("y"),
            split_kind: SplitKind::YSplit,
            none_to_left: true,
            gain: 1.0,
            left_stats: CellStats::new(w_xy_left, root.w_x, w_y_left, left_volume),
            right_stats: CellStats::new(
                root.w_xy - w_xy_left,
                root.w_x,
                root.w_y - w_y_left,
                right_volume,
            ),
            op: Box::new(op),
        };

        propagate(&root, dataset, &split).0
    }

    fn assert_candidates_equivalent(
        node: &Node,
        dataset: &dyn DatasetView,
        histogram: &SplitPoint,
        exact: &SplitPoint,
    ) {
        assert_eq!(histogram.col_name, exact.col_name);
        assert_eq!(histogram.split_kind, SplitKind::XSplit);
        assert_eq!(histogram.split_kind, exact.split_kind);
        assert_eq!(histogram.none_to_left, exact.none_to_left);
        assert_close(histogram.gain, exact.gain, "gain");

        let (hist_left, hist_right) = propagate(node, dataset, histogram);
        let (exact_left, exact_right) = propagate(node, dataset, exact);
        for (hist_child, exact_child) in [(&hist_left, &exact_left), (&hist_right, &exact_right)] {
            assert_eq!(
                hist_child.sorted.sorted_x["x"], exact_child.sorted.sorted_x["x"],
                "X child row membership differs"
            );
            assert_eq!(
                hist_child.sorted.sorted_xy["x"], exact_child.sorted.sorted_xy["x"],
                "XY child row membership differs"
            );
        }
    }

    #[test]
    fn approximate_histogram_candidates_stop_at_bin_edges() {
        let dataset = NativeDataset::presorted(
            &PTFrame::from_columns([
                (
                    "x".to_owned(),
                    Arc::new(Float64Array::from(
                        (0..8).map(f64::from).collect::<Vec<_>>(),
                    )) as ArrayRef,
                ),
                (
                    target_name("y"),
                    Arc::new(Float64Array::from(vec![
                        0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
                    ])) as ArrayRef,
                ),
            ])
            .unwrap(),
            &Default::default(),
        )
        .unwrap();
        let node = Node::root(&dataset, root_cell(&dataset));
        let strategy = HistogramXSplitStrategy::fit(&dataset, 3).unwrap();
        let feature = strategy.bins.column("x").unwrap();

        assert_eq!(
            feature.boundaries(),
            &[
                BinBoundary::Numeric {
                    v_lo: 0.0,
                    v_hi: 2.0,
                },
                BinBoundary::Numeric {
                    v_lo: 3.0,
                    v_hi: 5.0,
                },
                BinBoundary::Numeric {
                    v_lo: 6.0,
                    v_hi: 7.0,
                },
            ]
        );

        for (preferred, expected_left_rows) in [(3.0, vec![0, 1, 2]), (6.0, vec![0, 1, 2, 3, 4, 5])]
        {
            let split = histogram_x_candidate_with(
                &strategy,
                &dataset,
                &node,
                &PreferredLeftMassLoss { preferred },
                &SplitRestrictions::default(),
                None,
            )
            .unwrap();
            let (left, _) = propagate(&node, &dataset, &split);

            assert_eq!(left.sorted.sorted_x["x"], expected_left_rows);
            assert_eq!(left.w_x, preferred);
        }
    }

    #[test]
    fn histogram_candidate_cap_clips_retained_boundaries() {
        let dataset = NativeDataset::presorted(
            &PTFrame::from_columns([
                (
                    "x".to_owned(),
                    Arc::new(Float64Array::from(vec![
                        0.0, 1e-17, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
                    ])) as ArrayRef,
                ),
                (
                    target_name("y"),
                    Arc::new(Float64Array::from(vec![
                        0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
                    ])) as ArrayRef,
                ),
            ])
            .unwrap(),
            &Default::default(),
        )
        .unwrap();
        let node = Node::root(&dataset, root_cell(&dataset));
        let strategy = HistogramXSplitStrategy::fit(&dataset, 8).unwrap();
        let loss = PreferredLeftMassLoss { preferred: 1.0 };

        for (cap, expected_left_rows) in [
            (None, Some(vec![0, 1])),
            (Some(1), Some(vec![0, 1, 2, 3, 4])),
            (Some(0), None),
        ] {
            let split = histogram_x_candidate_with(
                &strategy,
                &dataset,
                &node,
                &loss,
                &SplitRestrictions::default(),
                cap,
            );

            match (split, expected_left_rows) {
                (Some(split), Some(expected)) => {
                    let (left, _) = propagate(&node, &dataset, &split);
                    assert_eq!(left.sorted.sorted_x["x"], expected);
                }
                (None, None) => {}
                (actual, expected) => panic!("cap {cap:?}: got {actual:?}, expected {expected:?}"),
            }
        }
    }

    #[test]
    fn histogram_enforces_child_restrictions_and_gain_floor() {
        let dataset = NativeDataset::presorted(
            &PTFrame::from_columns([
                (
                    "x".to_owned(),
                    Arc::new(Float64Array::from(
                        (0..8).map(f64::from).collect::<Vec<_>>(),
                    )) as ArrayRef,
                ),
                (
                    target_name("y"),
                    Arc::new(Float64Array::from(vec![
                        0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
                    ])) as ArrayRef,
                ),
            ])
            .unwrap(),
            &Default::default(),
        )
        .unwrap();
        let node = Node::root(&dataset, root_cell(&dataset));
        let strategy = HistogramXSplitStrategy::fit(&dataset, 8).unwrap();
        let loss = PreferredLeftMassLoss { preferred: 4.0 };
        let accepted = histogram_x_candidate_with(
            &strategy,
            &dataset,
            &node,
            &loss,
            &SplitRestrictions::default(),
            Some(1),
        )
        .unwrap();
        assert_eq!(accepted.left_stats.w_x, 4.0);
        assert_eq!(accepted.left_stats.w_xy, 4.0);
        assert_eq!(accepted.right_stats.w_x, 4.0);
        assert_eq!(accepted.right_stats.w_xy, 4.0);

        let rejected = [
            (
                "min_samples_xy",
                SplitRestrictions {
                    min_samples_xy: 4.1,
                    ..Default::default()
                },
            ),
            (
                "min_samples_x",
                SplitRestrictions {
                    min_samples_x: 4.1,
                    ..Default::default()
                },
            ),
            (
                "min_samples_y",
                SplitRestrictions {
                    min_samples_y: 8.1,
                    ..Default::default()
                },
            ),
            (
                "min_gain",
                SplitRestrictions {
                    min_gain: 1_000.1,
                    ..Default::default()
                },
            ),
            (
                "max_depth",
                SplitRestrictions {
                    max_depth: 0,
                    ..Default::default()
                },
            ),
        ];

        for (name, restrictions) in rejected {
            assert!(
                histogram_x_candidate_with(
                    &strategy,
                    &dataset,
                    &node,
                    &loss,
                    &restrictions,
                    Some(1),
                )
                .is_none(),
                "{name} should reject the histogram candidate"
            );
        }
    }

    #[test]
    fn histogram_rejects_zero_gain_at_positive_threshold() {
        let dataset = numeric_dataset(NumericCase::Continuous, false);
        let node = Node::root(&dataset, root_cell(&dataset));
        let strategy = HistogramXSplitStrategy::fit(&dataset, 8).unwrap();
        let restrictions = SplitRestrictions {
            min_samples_xy: 0.0,
            min_samples_x: 0.0,
            min_samples_y: 0.0,
            min_samples_split: 0.0,
            min_gain: f64::from_bits(1),
            ..Default::default()
        };

        assert!(
            histogram_x_candidate_with(
                &strategy,
                &dataset,
                &node,
                &ZeroGainLoss,
                &restrictions,
                None,
            )
            .is_none()
        );
    }

    #[test]
    fn histogram_can_uniquely_route_missing_values_right() {
        let dataset = NativeDataset::presorted(
            &PTFrame::from_columns([
                (
                    "x".to_owned(),
                    Arc::new(Float64Array::from(vec![
                        Some(0.0),
                        Some(0.0),
                        Some(1.0),
                        Some(1.0),
                        Some(2.0),
                        Some(2.0),
                        None,
                        None,
                    ])) as ArrayRef,
                ),
                (
                    target_name("y"),
                    Arc::new(Float64Array::from(vec![
                        0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                    ])) as ArrayRef,
                ),
            ])
            .unwrap(),
            &Default::default(),
        )
        .unwrap();
        let node = target_left_child(&dataset, 0.5);
        let strategy = HistogramXSplitStrategy::fit(&dataset, 8).unwrap();
        let split = histogram_x_candidate(&strategy, &dataset, &node);

        assert!(!split.none_to_left);
        let parent = CellStats::new(node.w_xy, node.w_x, node.w_y, node.cell.target_volume());
        let gain_for_direction = |none_to_left| {
            let column = dataset.column("x").unwrap();
            let w_x_left: f64 = node.sorted.sorted_x["x"]
                .iter()
                .copied()
                .filter(|&row| split.op.go_left(column, row as usize, none_to_left))
                .map(|row| dataset.weights_x()[row as usize])
                .sum();
            let w_xy_left: f64 = node.sorted.sorted_xy["x"]
                .iter()
                .copied()
                .filter(|&row| split.op.go_left(column, row as usize, none_to_left))
                .map(|row| dataset.weights_xy()[row as usize])
                .sum();
            let left = CellStats::new(w_xy_left, w_x_left, node.w_y, node.cell.target_volume());
            let right = CellStats::new(
                node.w_xy - w_xy_left,
                node.w_x - w_x_left,
                node.w_y,
                node.cell.target_volume(),
            );
            SplitObjective::Nll.gain(
                &parent,
                &left,
                &right,
                crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
            )
        };
        let right_gain = gain_for_direction(false);
        let left_gain = gain_for_direction(true);
        assert_close(split.gain, right_gain, "right-routing gain");
        assert!(right_gain > left_gain + 1e-12);

        let (left, right) = propagate(&node, &dataset, &split);
        assert_eq!(left.sorted.sorted_x["x"], vec![0, 1, 2, 3]);
        assert_eq!(left.w_xy, 3.0);
        assert_eq!(left.w_x, 4.0);
        assert_eq!(right.w_xy, 0.0);
        assert_eq!(right.w_x, 4.0);
    }

    #[test]
    fn histogram_multi_column_winner_is_deterministic() {
        let dataset = NativeDataset::presorted(
            &PTFrame::from_columns([
                (
                    "x_signal".to_owned(),
                    Arc::new(Float64Array::from(vec![
                        0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
                    ])) as ArrayRef,
                ),
                (
                    "x_noise".to_owned(),
                    Arc::new(Float64Array::from(vec![
                        0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0,
                    ])) as ArrayRef,
                ),
                (
                    target_name("y"),
                    Arc::new(Float64Array::from(vec![
                        0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0,
                    ])) as ArrayRef,
                ),
            ])
            .unwrap(),
            &Default::default(),
        )
        .unwrap();
        let node = target_left_child(&dataset, 0.5);
        let strategy = HistogramXSplitStrategy::fit(&dataset, 8).unwrap();
        let searcher = SplitSearcher::new(Arc::new(DTypeRegistry::default()));
        let loss = SplitObjective::Nll;
        let restrictions = SplitRestrictions::default();
        let noise = strategy
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col: dataset.column("x_noise").unwrap(),
                    split_kind: crate::split_result::SplitKind::XSplit,
                    dataset: &dataset,
                    loss: &loss,
                    restrictions: &restrictions,
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split
            .unwrap();
        let mut winner_signature = None;

        for seed in 0..16 {
            let mut rng = StdRng::seed_from_u64(seed);
            let winner = searcher
                .select(
                    crate::split_searcher::NodeSearchContext {
                        node: &node,
                        dataset: &dataset,
                        loss: &loss,
                        restrictions: &restrictions,
                        col_subsample_per_node: None,
                        max_candidate_split_points: None,
                        context: crate::ReferenceMeasure::Geometric
                            .context(dataset.n_rows() as f64),
                        x_strategy: Some(&strategy),
                        split_kinds: crate::split_searcher::SplitKinds::ALL,
                        selection: Default::default(),
                    },
                    &mut rng,
                )
                .split
                .unwrap();
            let signature = (
                winner.col_name.clone(),
                winner.none_to_left,
                winner.gain.to_bits(),
                winner.left_stats.w_xy.to_bits(),
                winner.right_stats.w_xy.to_bits(),
            );

            assert_eq!(winner.col_name, "x_signal");
            assert!(winner.gain > noise.gain);
            assert_eq!(winner.left_stats.w_xy, 3.0);
            assert_eq!(winner.right_stats.w_xy, 1.0);
            assert_eq!(
                winner_signature.get_or_insert(signature.clone()),
                &signature
            );
        }
    }

    #[test]
    fn integer_feature_candidates_route_the_midpoint_right() {
        let frame = PTFrame::from_columns([
            (
                "x".to_owned(),
                Arc::new(Int64Array::from(vec![0_i64, 0, 10, 10])) as ArrayRef,
            ),
            (
                target_name("y"),
                Arc::new(Float64Array::from(vec![0.0, 0.1, 1.0, 1.1])) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset =
            NativeDataset::presorted(&frame, &[("x".to_owned(), LogicalDType::Integer)].into())
                .unwrap();
        let node = Node::root(&dataset, root_cell(&dataset));
        let strategy = HistogramXSplitStrategy::fit(&dataset, MAX_BINS).unwrap();
        let probe_frame = PTFrame::from_columns([(
            "x".to_owned(),
            Arc::new(Int64Array::from(vec![0_i64, 4, 5, 9, 10])) as ArrayRef,
        )])
        .unwrap();
        let probes = NativeDataset::presorted(
            &probe_frame,
            &[("x".to_owned(), LogicalDType::Integer)].into(),
        )
        .unwrap();
        for candidate in [
            exact_x_candidate(&dataset, &node),
            histogram_x_candidate(&strategy, &dataset, &node),
        ] {
            let x = probes.column("x").unwrap();
            assert_eq!(
                [0, 1, 2, 3, 4].map(|row| candidate.op.go_left(x, row, false)),
                [true, true, false, false, false],
            );
        }
    }

    #[test]
    fn histogram_matches_exact_numeric_candidates_with_missing_values() {
        for case in [
            NumericCase::Continuous,
            NumericCase::Integer,
            NumericCase::Quantized,
        ] {
            let dataset = numeric_dataset(case, true);
            let node = Node::root(&dataset, root_cell(&dataset));
            let strategy = HistogramXSplitStrategy::fit(&dataset, MAX_BINS).unwrap();
            let feature = strategy.bins.column("x").unwrap();
            assert!(
                feature.n_bins() < MAX_BINS,
                "{case:?} test must fit more bins than distinct X runs"
            );

            let exact = exact_x_candidate(&dataset, &node);
            let histogram = histogram_x_candidate(&strategy, &dataset, &node);

            assert_candidates_equivalent(&node, &dataset, &histogram, &exact);
        }
    }

    #[test]
    fn finite_histogram_cuts_preserve_routed_masses() {
        for values in [
            vec![1.0, 1.0_f64.next_up(), 3.0],
            vec![1.0e308, 1.5e308],
            vec![-1.5e308, -1.0e308],
            vec![-1.5e308, 1.5e308],
        ] {
            let frame =
                PTFrame::from_columns([("x", Arc::new(Float64Array::from(values)) as ArrayRef)])
                    .unwrap();
            let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
            let node = Node::root(&dataset, root_cell(&dataset));
            let strategy = HistogramXSplitStrategy::fit(&dataset, 4).unwrap();
            let col = dataset.column("x").unwrap();
            let ctx = crate::column_split::ColumnScanContext {
                node: &node,
                cell: &node.cell,
                col,
                split_kind: SplitKind::XSplit,
                dataset: &dataset,
                loss: &ZeroGainLoss,
                restrictions: &SplitRestrictions::default(),
                context: crate::ReferenceMeasure::Geometric.context(node.w_xy),
                max_candidate_split_points: None,
                first_occurrence: false,
            };
            for policy in [
                crate::selection::SplitSelection::MaxGain,
                crate::selection::SplitSelection::Uniform,
            ] {
                let summary =
                    strategy.select(&ctx, crate::selection::SelectionRequest { policy, seed: 0 });
                assert_eq!(summary.count, 1);
                let split = summary.split.unwrap();
                let n_left = (0..dataset.n_rows())
                    .filter(|&i| split.op.go_left(col, i, split.none_to_left))
                    .count();
                assert_eq!(split.left_stats.w_x, n_left as f64);
                assert_eq!(split.right_stats.w_xy, (dataset.n_rows() - n_left) as f64);
            }
        }
    }

    #[test]
    fn histogram_rejects_sub_epsilon_continuous_boundary_like_exact() {
        let df = PTFrame::from_columns([
            (
                "x".to_owned(),
                Arc::new(Float64Array::from(vec![0.0_f64, f64::EPSILON / 2.0])) as ArrayRef,
            ),
            (
                target_name("y"),
                Arc::new(Float64Array::from(vec![0.0_f64, 1.0])) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&df, &Default::default()).unwrap();
        let node = Node::root(&dataset, root_cell(&dataset));
        let strategy = HistogramXSplitStrategy::fit(&dataset, 4).unwrap();
        assert_eq!(strategy.bins.column("x").unwrap().n_bins(), 2);

        let col = dataset.column("x").unwrap();
        let registry = DTypeRegistry::default();
        let loss = SplitObjective::Nll;
        let restrictions = SplitRestrictions::default();
        let exact = registry
            .get_or_panic(col.logical_dtype())
            .split_searcher()
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col,
                    split_kind: SplitKind::XSplit,
                    dataset: &dataset,
                    loss: &loss,
                    restrictions: &restrictions,
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split;
        let histogram = strategy
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col,
                    split_kind: crate::split_result::SplitKind::XSplit,
                    dataset: &dataset,
                    loss: &loss,
                    restrictions: &restrictions,
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split;

        assert!(
            exact.is_none(),
            "exact search must reject a sub-EPSILON gap"
        );
        assert!(
            histogram.is_none(),
            "histogram search must reject the same sub-EPSILON gap"
        );
    }

    #[test]
    fn ordinary_children_match_direct_scans_for_each_measure() {
        let dataset = numeric_dataset(NumericCase::Continuous, true);
        let strategy = HistogramXSplitStrategy::fit(&dataset, 2).unwrap();
        let feature = &strategy.bins.columns[0];
        let direct = |node: &Node| {
            let mut h = XHistogram::build(feature, &node.sorted.sorted_x["x"], dataset.weights_x());
            h.add_xy(feature, &node.sorted.sorted_xy["x"], dataset.weights_xy());
            h
        };
        for kind in [SplitKind::XSplit, SplitKind::YSplit] {
            let root = Node::root(&dataset, root_cell(&dataset));
            let mut left = root.clone();
            let mut right = root.clone();
            left.sorted.sorted_xy.insert("x".into(), vec![3, 3, 5]);
            right.sorted.sorted_xy.insert("x".into(), vec![1]);
            if kind == SplitKind::XSplit {
                left.sorted.sorted_x.insert("x".into(), vec![3, 3, 5]);
                right
                    .sorted
                    .sorted_x
                    .insert("x".into(), vec![0, 1, 2, 4, 6]);
            } else {
                left.sorted
                    .sorted_x
                    .insert("x".into(), vec![0, 1, 2, 3, 3, 4, 5, 6]);
                right.sorted.sorted_x = left.sorted.sorted_x.clone();
            }
            for (l, r) in [(&left, &right), (&right, &left)] {
                let mut parent = root.clone();
                parent
                    .sorted
                    .sorted_x
                    .insert("x".into(), vec![0, 1, 2, 3, 3, 4, 5, 6]);
                parent.sorted.sorted_xy.insert("x".into(), vec![1, 3, 3, 5]);
                let cached = strategy.ordinary_root("x", false);
                cached.eager.as_ref().unwrap()[0]
                    .set(direct(&parent))
                    .unwrap();
                let (a, b) = cached.ordinary_children(kind, l, r, &dataset);
                for (child, node) in [(a, l), (b, r)] {
                    assert_eq!(
                        child.eager.as_ref().unwrap()[0].get().unwrap(),
                        &direct(node)
                    );
                }
            }
        }
    }

    #[test]
    fn histogram_uses_inherited_x_and_narrowed_xy_after_y_split() {
        let dataset = numeric_dataset(NumericCase::Continuous, false);
        let root = Node::root(&dataset, root_cell(&dataset));
        let y_op = ContinuousSplitOp {
            threshold: 30.0,
            k_candidate: 2,
        };
        let (vol_left, vol_right) =
            root.cell
                .child_target_volumes(target_name("y").as_str(), &y_op, true);
        let y_split = SplitPoint {
            col_name: target_name("y"),
            split_kind: SplitKind::YSplit,
            none_to_left: true,
            gain: 1.0,
            left_stats: CellStats::new(3.0, root.w_x, 3.0, vol_left),
            right_stats: CellStats::new(5.0, root.w_x, 5.0, vol_right),
            op: Box::new(y_op),
        };
        let (left_cell, right_cell) =
            root.cell
                .apply_split(&y_split.col_name, y_split.op.as_ref(), y_split.none_to_left);
        let (child, _) = root.propagate_children(&y_split, &dataset, left_cell, right_cell);

        assert_eq!(child.sorted.sorted_x["x"], root.sorted.sorted_x["x"]);
        assert!(child.sorted.sorted_xy["x"].len() < root.sorted.sorted_xy["x"].len());

        let strategy = HistogramXSplitStrategy::fit(&dataset, MAX_BINS).unwrap();
        let exact = exact_x_candidate(&dataset, &child);
        let histogram = histogram_x_candidate(&strategy, &dataset, &child);

        assert_candidates_equivalent(&child, &dataset, &histogram, &exact);
        assert_close(histogram.left_stats.w_x, exact.left_stats.w_x, "left w_x");
        assert_close(
            histogram.right_stats.w_x,
            exact.right_stats.w_x,
            "right w_x",
        );
        assert_close(
            histogram.left_stats.w_xy,
            exact.left_stats.w_xy,
            "left w_xy",
        );
        assert_close(
            histogram.right_stats.w_xy,
            exact.right_stats.w_xy,
            "right w_xy",
        );
    }

    #[test]
    fn histogram_matches_exact_for_bootstrap_occurrences() {
        let dataset = numeric_dataset(NumericCase::Continuous, false);
        let mut rng = StdRng::seed_from_u64(23);
        let node = Node::root_bootstrap(&dataset, root_cell(&dataset), 0.75, true, &mut rng);
        let strategy = HistogramXSplitStrategy::fit(&dataset, MAX_BINS).unwrap();
        let feature = strategy.bins.column("x").unwrap();
        let mut occurrence_counts = vec![0_usize; feature.n_bins()];
        for &row in &node.sorted.sorted_x["x"] {
            let bin = feature.bin_for_row(row);
            assert_ne!(bin, MISSING_BIN);
            occurrence_counts[bin as usize] += 1;
        }

        assert_eq!(
            occurrence_counts.iter().sum::<usize>(),
            (dataset.n_rows() as f64 * 0.75).floor() as usize
        );

        let exact = exact_x_candidate(&dataset, &node);
        let histogram = histogram_x_candidate(&strategy, &dataset, &node);
        assert_candidates_equivalent(&node, &dataset, &histogram, &exact);
    }
}
