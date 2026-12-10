use std::sync::Arc;

use crate::binning::{BinBoundary, BinnedColumn, BinnedColumns, BinningColumn, MISSING_BIN};
use crate::column_split::continuous::interpolate_strictly_between;
use crate::dataset_view::{ColumnView, DatasetView, LogicalDType};
use crate::split_result::{
    ContinuousSplitOp, IntegerSplitOp, QuantizedContinuousSplitOp, SplitKind, SplitOp,
};

#[derive(Clone, Debug, Default)]
pub(crate) struct BalancingHistogramCache {
    x: Option<Arc<BinnedColumns>>,
    y: Option<Arc<BinnedColumns>>,
}

/// Visit a clipped range in source order. The uncapped scan needs one pass.
pub(super) fn visit_clipped<T>(
    values: impl Iterator<Item = T> + Clone,
    cap: Option<usize>,
    mut visit: impl FnMut(T),
) {
    let Some(cap) = cap else {
        values.for_each(visit);
        return;
    };
    let total = values.clone().count();
    if cap >= total {
        values.for_each(visit);
        return;
    }
    let mut positions = (0..cap)
        .map(|i| {
            if cap == 1 {
                total / 2
            } else {
                i * (total - 1) / (cap - 1)
            }
        })
        .peekable();
    for (i, value) in values.enumerate() {
        if positions.peek() == Some(&i) {
            positions.next();
            visit(value);
        }
        if positions.peek().is_none() {
            break;
        }
    }
}

impl BalancingHistogramCache {
    pub(crate) fn fit(
        dataset: &dyn DatasetView,
        x_max_bins: Option<usize>,
        y_max_bins: Option<usize>,
    ) -> Result<Self, String> {
        let x = x_max_bins
            .map(|max_bins| {
                let columns = ordered_columns(dataset.feature_columns());
                BinnedColumns::fit(dataset, &columns, max_bins, None).map(Arc::new)
            })
            .transpose()?;
        let y = y_max_bins
            .map(|max_bins| {
                let columns = ordered_columns(dataset.target_columns());
                BinnedColumns::fit(dataset, &columns, max_bins, None).map(Arc::new)
            })
            .transpose()?;
        Ok(Self { x, y })
    }

    pub(crate) fn uses_histogram(&self, kind: SplitKind) -> bool {
        self.store(kind).is_some()
    }

    pub(super) fn visit_numeric_ops(
        &self,
        column: &dyn ColumnView,
        kind: SplitKind,
        rows: &[u32],
        max_candidate_split_points: Option<usize>,
        visit: impl FnMut(BinBoundaryOp),
    ) {
        let store = self
            .store(kind)
            .expect("numeric_ops requires histogram mode for this split kind");
        let binned_column = store
            .column(column.name())
            .expect("configured numeric histogram column must be cached");

        let mut occurrences = vec![0_usize; binned_column.n_bins()];
        for &row in rows {
            let bin = binned_column.bin_for_row(row);
            if bin != MISSING_BIN {
                occurrences[bin as usize] += 1;
            }
        }

        let mut prefix = vec![0_usize; occurrences.len() + 1];
        for (index, count) in occurrences.iter().enumerate() {
            prefix[index + 1] = prefix[index] + count;
        }
        let active: Vec<usize> = occurrences
            .iter()
            .enumerate()
            .filter_map(|(index, count)| (*count > 0).then_some(index))
            .collect();

        let boundaries = active.windows(2).filter_map(|pair| {
            BinBoundaryOp::between(
                binned_column.boundaries[pair[0]],
                binned_column.boundaries[pair[1]],
                prefix[pair[0] + 1] - 1,
            )
        });
        visit_clipped(boundaries, max_candidate_split_points, visit);
    }

    #[cfg(test)]
    pub(super) fn numeric_ops(
        &self,
        column: &dyn ColumnView,
        kind: SplitKind,
        rows: &[u32],
        cap: Option<usize>,
    ) -> Vec<BinBoundaryOp> {
        let mut ops = Vec::new();
        self.visit_numeric_ops(column, kind, rows, cap, |op| ops.push(op));
        ops
    }

    /// The fitted bins of one numeric coordinate, if this cache bins it.
    pub(crate) fn column(&self, kind: SplitKind, name: &str) -> Option<&BinnedColumn> {
        self.store(kind)?.column(name)
    }

    fn store(&self, kind: SplitKind) -> Option<&BinnedColumns> {
        match kind {
            SplitKind::XSplit => self.x.as_deref(),
            SplitKind::YSplit => self.y.as_deref(),
        }
    }
}

/// The split op between two adjacent occupied bins, held unboxed so a scan
/// allocates only for the ops it keeps.
#[derive(Clone)]
pub(crate) enum BinBoundaryOp {
    Continuous(ContinuousSplitOp),
    Integer(IntegerSplitOp),
    Quantized(QuantizedContinuousSplitOp),
}

impl BinBoundaryOp {
    /// The op routing every value of bin `left` and below to the left child,
    /// or `None` when no representable threshold separates the two bins.
    pub(crate) fn between(
        left: BinBoundary,
        right: BinBoundary,
        candidate_index: usize,
    ) -> Option<Self> {
        match (left, right) {
            (BinBoundary::Numeric { v_hi, .. }, BinBoundary::Numeric { v_lo, .. }) => {
                let threshold = interpolate_strictly_between(v_hi, v_lo, 0.5)?;
                Some(Self::Continuous(ContinuousSplitOp {
                    threshold,
                    k_candidate: candidate_index,
                    p_xy: 0,
                }))
            }
            (BinBoundary::Integer { v_hi, .. }, BinBoundary::Integer { v_lo, .. }) => {
                Some(Self::Integer(IntegerSplitOp {
                    threshold: crate::column_split::integer::integer_midpoint_cut(v_hi, v_lo),
                    k_candidate: candidate_index,
                    p_xy: 0,
                }))
            }
            (BinBoundary::Quantized { resolution, .. }, BinBoundary::Quantized { idx_lo, .. }) => {
                Some(Self::Quantized(QuantizedContinuousSplitOp {
                    threshold_idx: idx_lo,
                    resolution,
                    k_candidate: candidate_index,
                    p_xy: 0,
                }))
            }
            _ => unreachable!("balancing histogram numeric boundary kind mismatch"),
        }
    }

    pub(crate) fn as_op(&self) -> &dyn SplitOp {
        match self {
            Self::Continuous(op) => op,
            Self::Integer(op) => op,
            Self::Quantized(op) => op,
        }
    }

    pub(crate) fn boundary(&self) -> usize {
        match self {
            Self::Continuous(op) => op.k_candidate,
            Self::Integer(op) => op.k_candidate,
            Self::Quantized(op) => op.k_candidate,
        }
    }
}

fn ordered_columns(columns: Vec<&dyn ColumnView>) -> Vec<BinningColumn> {
    columns
        .into_iter()
        .filter_map(|column| match column.logical_dtype() {
            LogicalDType::Continuous => Some(BinningColumn::continuous(column.name())),
            LogicalDType::Integer => Some(BinningColumn::integer(column.name())),
            LogicalDType::QuantizedContinuous(spec) => {
                Some(BinningColumn::quantized(column.name(), spec.resolution()))
            }
            LogicalDType::Categorical => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use crate::PTFrame;
    use crate::conf::target_name;
    use crate::dataset_view::NativeDataset;
    use arrow_array::{ArrayRef, Float64Array, record_batch};

    use super::*;
    use crate::DatasetView;

    #[test]
    fn x_and_y_histogram_stores_are_independent() {
        let frame = PTFrame::from_columns([
            (
                "x",
                Arc::new(Float64Array::from(
                    (0..10).map(f64::from).collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
            (
                target_name("y").as_str(),
                Arc::new(Float64Array::from(
                    (0..10).rev().map(f64::from).collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let x_only = BalancingHistogramCache::fit(&dataset, Some(4), None).unwrap();
        assert!(x_only.uses_histogram(SplitKind::XSplit));
        assert!(!x_only.uses_histogram(SplitKind::YSplit));

        let y_only = BalancingHistogramCache::fit(&dataset, None, Some(3)).unwrap();
        assert!(!y_only.uses_histogram(SplitKind::XSplit));
        assert!(y_only.uses_histogram(SplitKind::YSplit));
    }

    #[test]
    fn numeric_ops_use_active_bins_and_clip_after_binning() {
        let frame = PTFrame::from_columns([
            (
                "x",
                Arc::new(Float64Array::from(
                    (0..10).map(f64::from).collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
            (
                target_name("y").as_str(),
                Arc::new(Float64Array::from(
                    (0..10).map(f64::from).collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let cache = BalancingHistogramCache::fit(&dataset, Some(4), Some(3)).unwrap();
        let x = dataset.column("x").unwrap();

        let all = cache.numeric_ops(x, SplitKind::XSplit, dataset.sorted_indices("x"), None);
        assert_eq!(all.len(), 3);

        let active_gap = cache.numeric_ops(x, SplitKind::XSplit, &[0, 1, 8, 9], None);
        assert_eq!(active_gap.len(), 1);
        assert_eq!(
            active_gap[0].as_op().to_string(),
            "Continuous(threshold=5.000000)"
        );

        let clipped = cache.numeric_ops(x, SplitKind::XSplit, dataset.sorted_indices("x"), Some(1));
        assert_eq!(clipped.len(), 1);

        let clipped_active_gap = cache.numeric_ops(x, SplitKind::XSplit, &[0, 1, 8, 9], Some(1));
        assert_eq!(clipped_active_gap.len(), 1);
        assert_eq!(
            clipped_active_gap[0].as_op().to_string(),
            "Continuous(threshold=5.000000)",
        );
    }

    #[test]
    fn nonrepresentable_continuous_boundaries_are_removed_before_clipping() {
        let adjacent_left = 1.0_f64.next_up();
        let adjacent_right = adjacent_left.next_up();
        let frame = PTFrame::from_columns([
            (
                "x",
                Arc::new(Float64Array::from(vec![
                    0.0_f64,
                    adjacent_left,
                    adjacent_right,
                ])) as ArrayRef,
            ),
            (
                target_name("y").as_str(),
                Arc::new(Float64Array::from(vec![0.0_f64; 3])) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let cache = BalancingHistogramCache::fit(&dataset, Some(3), None).unwrap();
        let column = dataset.column("x").unwrap();

        let ops = cache.numeric_ops(
            column,
            SplitKind::XSplit,
            dataset.sorted_indices("x"),
            Some(1),
        );

        assert_eq!(ops.len(), 1);
        assert!(ops[0].as_op().go_left(column, 0, false));
        assert!(!ops[0].as_op().go_left(column, 1, false));
        assert!(!ops[0].as_op().go_left(column, 2, false));
    }

    #[test]
    fn target_integer_and_quantized_ops_keep_dtype_specific_thresholds() {
        use crate::LogicalDType;
        use std::collections::HashMap;

        let integer_frame = PTFrame::from_batch(
            record_batch!(
                ("x", Float64, [0.0_f64, 1.0, 2.0, 3.0]),
                (target_name("y").as_str(), Int64, [0_i64, 1, 2, 3])
            )
            .unwrap(),
        )
        .unwrap();
        let integer_dataset =
            NativeDataset::presorted(&integer_frame, &Default::default()).unwrap();
        let integer_cache = BalancingHistogramCache::fit(&integer_dataset, None, Some(8)).unwrap();
        let integer_ops = integer_cache.numeric_ops(
            integer_dataset.column(target_name("y").as_str()).unwrap(),
            SplitKind::YSplit,
            integer_dataset.sorted_indices(target_name("y").as_str()),
            None,
        );
        assert_eq!(integer_ops[0].as_op().to_string(), "Integer(threshold=1)");

        let quantized_frame = PTFrame::from_batch(
            record_batch!(
                ("x", Float64, [0.0_f64, 1.0, 2.0, 3.0]),
                (target_name("y").as_str(), Float64, [0.0_f64, 0.5, 1.0, 1.5])
            )
            .unwrap(),
        )
        .unwrap();
        let mut overrides = HashMap::new();
        overrides.insert(
            target_name("y"),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        );
        let quantized_dataset = NativeDataset::presorted(&quantized_frame, &overrides).unwrap();
        let quantized_cache =
            BalancingHistogramCache::fit(&quantized_dataset, None, Some(8)).unwrap();
        let quantized_ops = quantized_cache.numeric_ops(
            quantized_dataset.column(target_name("y").as_str()).unwrap(),
            SplitKind::YSplit,
            quantized_dataset.sorted_indices(target_name("y").as_str()),
            None,
        );
        assert_eq!(
            quantized_ops[0].as_op().to_string(),
            "QuantizedContinuous(threshold=0.250000, resolution=0.5)",
        );
    }
}
