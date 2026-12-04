use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use crate::dataset_view::{ColumnView, DatasetView};
use crate::rules::QuantizedContinuousInterval;
use crate::x_split::validate_x_max_bins;

pub(crate) const MISSING_BIN: u16 = u16::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub(crate) enum BinnedFeatureKind {
    Continuous,
    Integer,
    Quantized { resolution: f64 },
    Categorical,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BinningColumn {
    pub(crate) name: String,
    pub(crate) kind: BinnedFeatureKind,
}

impl BinningColumn {
    pub(crate) fn continuous(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: BinnedFeatureKind::Continuous,
        }
    }

    pub(crate) fn integer(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: BinnedFeatureKind::Integer,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn quantized(name: impl Into<String>, resolution: f64) -> Self {
        Self {
            name: name.into(),
            kind: BinnedFeatureKind::Quantized { resolution },
        }
    }

    pub(crate) fn categorical(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: BinnedFeatureKind::Categorical,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum XBinBoundary {
    Numeric {
        v_lo: f64,
        v_hi: f64,
    },
    Integer {
        v_lo: i64,
        v_hi: i64,
    },
    Quantized {
        idx_lo: i64,
        idx_hi: i64,
        resolution: f64,
    },
    Categorical {
        code: usize,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct BinnedFeature {
    pub(crate) name: String,
    pub(crate) kind: BinnedFeatureKind,
    bins: Vec<u16>,
    pub(crate) boundaries: Vec<XBinBoundary>,
    pub(crate) cat_labels: Option<Arc<Vec<String>>>,
}

#[derive(Clone, Debug)]
pub(crate) struct XBinnedFeatures {
    pub(crate) features: Vec<BinnedFeature>,
    by_name: HashMap<String, usize>,
}

impl BinnedFeature {
    pub(crate) fn n_bins(&self) -> usize {
        self.boundaries.len()
    }

    pub(crate) fn bin_for_row(&self, row: u32) -> u16 {
        self.bins[row as usize]
    }

    #[allow(dead_code)]
    pub(crate) fn boundaries(&self) -> &[XBinBoundary] {
        &self.boundaries
    }

    fn take_rows(&self, row_ids: &[usize]) -> Result<Self, String> {
        let bins = row_ids
            .iter()
            .map(|&row| {
                self.bins.get(row).copied().ok_or_else(|| {
                    format!(
                        "histogram X row id {row} is out of bounds for fitted feature '{}' with {} rows",
                        self.name,
                        self.bins.len()
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            name: self.name.clone(),
            kind: self.kind,
            bins,
            boundaries: self.boundaries.clone(),
            cat_labels: self.cat_labels.clone(),
        })
    }
}

impl XBinnedFeatures {
    pub(crate) fn feature(&self, name: &str) -> Option<&BinnedFeature> {
        self.feature_with_index(name).map(|(_, feature)| feature)
    }

    pub(crate) fn feature_with_index(&self, name: &str) -> Option<(usize, &BinnedFeature)> {
        self.by_name
            .get(name)
            .copied()
            .map(|idx| (idx, &self.features[idx]))
    }

    pub(crate) fn fit(
        dataset: &dyn DatasetView,
        columns: &[BinningColumn],
        max_bins: usize,
        row_ids: Option<&[u32]>,
    ) -> Result<Self, String> {
        validate_x_max_bins(max_bins)?;
        let row_mask = row_ids
            .map(|rows| row_membership_mask(rows, dataset.n_rows()))
            .transpose()?;
        let mut features = Vec::with_capacity(columns.len());
        for meta in columns {
            let col = dataset
                .column(&meta.name)
                .ok_or_else(|| format!("X feature column '{}' not found", meta.name))?;
            let sorted = sorted_rows_for_fit(dataset, &meta.name, row_mask.as_deref());
            features.push(bin_column(
                dataset.n_rows(),
                meta,
                col,
                sorted.as_ref(),
                max_bins,
            )?);
        }
        let by_name = features
            .iter()
            .enumerate()
            .map(|(idx, feature)| (feature.name.clone(), idx))
            .collect();
        Ok(Self { features, by_name })
    }

    pub(crate) fn take_rows(&self, row_ids: &[usize]) -> Result<Self, String> {
        let features = self
            .features
            .iter()
            .map(|feature| feature.take_rows(row_ids))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            features,
            by_name: self.by_name.clone(),
        })
    }
}

#[derive(Clone, Copy)]
struct ValueRun<T> {
    start: usize,
    end: usize,
    value: T,
}

fn row_membership_mask(row_ids: &[u32], n_rows: usize) -> Result<Vec<bool>, String> {
    let mut mask = vec![false; n_rows];
    for &row in row_ids {
        let idx = row as usize;
        if idx >= n_rows {
            return Err(format!(
                "histogram X row id {row} is out of bounds for dataset with {n_rows} rows"
            ));
        }
        mask[idx] = true;
    }
    Ok(mask)
}

fn sorted_rows_for_fit<'a>(
    dataset: &'a dyn DatasetView,
    col_name: &str,
    row_mask: Option<&[bool]>,
) -> Cow<'a, [u32]> {
    let sorted = dataset.sorted_indices(col_name);
    match row_mask {
        Some(mask) => Cow::Owned(
            sorted
                .iter()
                .copied()
                .filter(|&row| mask[row as usize])
                .collect(),
        ),
        None => Cow::Borrowed(sorted),
    }
}

fn bin_column(
    n_rows: usize,
    meta: &BinningColumn,
    col: &dyn ColumnView,
    sorted_rows: &[u32],
    max_bins: usize,
) -> Result<BinnedFeature, String> {
    match meta.kind {
        BinnedFeatureKind::Continuous => bin_ordered_feature(
            meta.name.clone(),
            meta.kind,
            col,
            sorted_rows,
            n_rows,
            max_bins,
            |col, row| Ok(col.get_f64(row)),
            |v_lo, v_hi| XBinBoundary::Numeric { v_lo, v_hi },
        ),
        BinnedFeatureKind::Integer => bin_ordered_feature(
            meta.name.clone(),
            meta.kind,
            col,
            sorted_rows,
            n_rows,
            max_bins,
            |col, row| Ok(col.get_i64(row)),
            |v_lo, v_hi| XBinBoundary::Integer { v_lo, v_hi },
        ),
        BinnedFeatureKind::Quantized { resolution } => bin_ordered_feature(
            meta.name.clone(),
            meta.kind,
            col,
            sorted_rows,
            n_rows,
            max_bins,
            |col, row| {
                col.get_f64(row)
                    .map(|value| QuantizedContinuousInterval::quantize_value(value, resolution))
                    .transpose()
            },
            |idx_lo, idx_hi| XBinBoundary::Quantized {
                idx_lo,
                idx_hi,
                resolution,
            },
        ),
        BinnedFeatureKind::Categorical => {
            bin_categorical_feature(meta.name.clone(), meta.kind, col, sorted_rows, n_rows)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn bin_ordered_feature<T, GetValue, MakeBoundary>(
    name: String,
    kind: BinnedFeatureKind,
    col: &dyn ColumnView,
    sorted_rows: &[u32],
    n_rows: usize,
    max_bins: usize,
    get_value: GetValue,
    make_boundary: MakeBoundary,
) -> Result<BinnedFeature, String>
where
    T: Copy + PartialEq,
    GetValue: Fn(&dyn ColumnView, usize) -> Result<Option<T>, String>,
    MakeBoundary: Fn(T, T) -> XBinBoundary,
{
    let mut bins = vec![MISSING_BIN; n_rows];
    let mut values: Vec<(u32, T)> = Vec::new();
    for &row in sorted_rows {
        if let Some(value) = get_value(col, row as usize)? {
            values.push((row, value));
        }
    }

    let runs = value_runs(&values);
    let mut boundaries = Vec::new();
    if !runs.is_empty() {
        assign_ordered_bins(
            &mut bins,
            &values,
            &runs,
            max_bins,
            &mut boundaries,
            make_boundary,
        );
    }

    Ok(BinnedFeature {
        name,
        kind,
        bins,
        boundaries,
        cat_labels: None,
    })
}

fn value_runs<T: Copy + PartialEq>(values: &[(u32, T)]) -> Vec<ValueRun<T>> {
    let mut runs = Vec::new();
    let mut start = 0;
    while start < values.len() {
        let value = values[start].1;
        let mut end = start + 1;
        while end < values.len() && values[end].1 == value {
            end += 1;
        }
        runs.push(ValueRun { start, end, value });
        start = end;
    }
    runs
}

fn assign_ordered_bins<T, MakeBoundary>(
    bins: &mut [u16],
    values: &[(u32, T)],
    runs: &[ValueRun<T>],
    max_bins: usize,
    boundaries: &mut Vec<XBinBoundary>,
    make_boundary: MakeBoundary,
) where
    T: Copy,
    MakeBoundary: Fn(T, T) -> XBinBoundary,
{
    if runs.len() <= max_bins {
        for run_idx in 0..runs.len() {
            push_ordered_bin(
                bins,
                values,
                runs,
                run_idx,
                run_idx + 1,
                boundaries,
                &make_boundary,
            );
        }
        return;
    }

    let total = values.len();
    let mut start_run = 0;
    let mut bin_idx = 0;
    while start_run < runs.len() && bin_idx < max_bins {
        let remaining_runs = runs.len() - start_run;
        let remaining_bins = max_bins - bin_idx;
        if remaining_runs <= remaining_bins {
            while start_run < runs.len() {
                push_ordered_bin(
                    bins,
                    values,
                    runs,
                    start_run,
                    start_run + 1,
                    boundaries,
                    &make_boundary,
                );
                start_run += 1;
            }
            break;
        }

        let numerator = (bin_idx + 1)
            .saturating_mul(total)
            .saturating_add(max_bins - 1);
        let target = numerator / max_bins;
        let mut end_run = start_run + 1;
        while end_run < runs.len() && runs[end_run - 1].end < target {
            end_run += 1;
        }

        push_ordered_bin(
            bins,
            values,
            runs,
            start_run,
            end_run,
            boundaries,
            &make_boundary,
        );
        start_run = end_run;
        bin_idx += 1;
    }
}

fn push_ordered_bin<T, MakeBoundary>(
    bins: &mut [u16],
    values: &[(u32, T)],
    runs: &[ValueRun<T>],
    start_run: usize,
    end_run: usize,
    boundaries: &mut Vec<XBinBoundary>,
    make_boundary: &MakeBoundary,
) where
    T: Copy,
    MakeBoundary: Fn(T, T) -> XBinBoundary,
{
    let bin = boundaries.len() as u16;
    boundaries.push(make_boundary(
        runs[start_run].value,
        runs[end_run - 1].value,
    ));
    for run in &runs[start_run..end_run] {
        for &(row, _) in &values[run.start..run.end] {
            bins[row as usize] = bin;
        }
    }
}

fn bin_categorical_feature(
    name: String,
    kind: BinnedFeatureKind,
    col: &dyn ColumnView,
    sorted_rows: &[u32],
    n_rows: usize,
) -> Result<BinnedFeature, String> {
    let mut bins = vec![MISSING_BIN; n_rows];
    let mut boundaries = Vec::new();
    let mut by_code: HashMap<usize, u16> = HashMap::new();

    for &row in sorted_rows {
        let Some(code) = col.get_cat(row as usize) else {
            continue;
        };
        let bin = match by_code.get(&code) {
            Some(&bin) => bin,
            None => {
                if boundaries.len() >= u16::MAX as usize {
                    return Err(format!(
                        "categorical X feature '{name}' has more observed categorical bins than the u16::MAX storage limit"
                    ));
                }
                let bin = boundaries.len() as u16;
                boundaries.push(XBinBoundary::Categorical { code });
                by_code.insert(code, bin);
                bin
            }
        };
        bins[row as usize] = bin;
    }

    Ok(BinnedFeature {
        name,
        kind,
        bins,
        boundaries,
        cat_labels: col.cat_labels().map(|labels| Arc::new(labels.to_vec())),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset_view::{LogicalDType, PolarsDatasetView};
    use polars::prelude::*;
    use std::collections::HashMap;

    #[test]
    fn named_feature_lookup_returns_stable_index() {
        let df = df![
            "first" => &[1.0, 2.0],
            "second" => &[3.0, 4.0],
        ]
        .unwrap();
        let view = PolarsDatasetView::new(&df);
        let bins = XBinnedFeatures::fit(
            &view,
            &[
                BinningColumn::continuous("first"),
                BinningColumn::continuous("second"),
            ],
            8,
            None,
        )
        .unwrap();

        let (index, feature) = bins.feature_with_index("second").unwrap();

        assert_eq!(index, 1);
        assert_eq!(feature.name, "second");
        assert!(bins.feature_with_index("missing").is_none());
    }

    #[test]
    fn ordered_bins_preserve_runs_and_missing_storage() {
        let df = df!["x" => &[Some(1.0), Some(1.0), Some(2.0), Some(3.0), None]].unwrap();
        let view = PolarsDatasetView::new(&df);
        let columns = [BinningColumn::continuous("x")];
        let bins = XBinnedFeatures::fit(&view, &columns, 8, None).unwrap();
        let x = bins.feature("x").unwrap();

        assert_eq!(x.n_bins(), 3);
        assert_eq!(x.bin_for_row(0), x.bin_for_row(1));
        assert_ne!(x.bin_for_row(1), x.bin_for_row(2));
        assert_eq!(x.bin_for_row(4), MISSING_BIN);
    }

    #[test]
    fn approximate_bins_never_split_equal_runs() {
        let values = vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
        let view = PolarsDatasetView::new(&df!["x" => values].unwrap());
        let bins = XBinnedFeatures::fit(&view, &[BinningColumn::continuous("x")], 2, None).unwrap();
        let x = bins.feature("x").unwrap();

        assert_eq!(x.n_bins(), 2);
        for pair in [[0, 1], [2, 3], [4, 5], [6, 7]] {
            assert_eq!(x.bin_for_row(pair[0]), x.bin_for_row(pair[1]));
        }
    }

    #[test]
    fn fit_rows_excludes_validation_only_extreme() {
        let view = PolarsDatasetView::new(&df!["x" => &[0.0, 1.0, 2.0, 1_000.0]].unwrap());
        let bins = XBinnedFeatures::fit(
            &view,
            &[BinningColumn::continuous("x")],
            8,
            Some(&[0, 1, 2]),
        )
        .unwrap();
        let x = bins.feature("x").unwrap();

        assert_eq!(x.bin_for_row(3), MISSING_BIN);
        assert_eq!(x.n_bins(), 3);
    }

    #[test]
    fn quantized_boundaries_store_lattice_indices() {
        let df = df!["x" => &[0.0, 0.5, 1.0, 1.5]].unwrap();
        let mut overrides = HashMap::new();
        overrides.insert(
            "x".to_string(),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        );
        let view = PolarsDatasetView::try_with_dtype_overrides(&df, &overrides).unwrap();
        let bins =
            XBinnedFeatures::fit(&view, &[BinningColumn::quantized("x", 0.5)], 8, None).unwrap();

        assert!(matches!(
            bins.feature("x").unwrap().boundaries()[1],
            XBinBoundary::Quantized {
                idx_lo: 1,
                idx_hi: 1,
                resolution: 0.5
            }
        ));
    }
}
