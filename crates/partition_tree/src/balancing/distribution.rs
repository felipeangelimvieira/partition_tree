//! Conditional laws against the fitted weighted empirical target marginal.
use std::collections::HashMap;
use std::sync::Arc;

use estimators::api::PredictError;
use polars::prelude::*;
use rayon::prelude::*;

use super::TargetReference;
use super::reference::{canonicalize, compare_atoms};
use crate::conf::original_target_name;
use crate::dataset_view::{ColumnView, LogicalDType, PolarsColumnView};
use crate::estimators::target_join::align_target_columns;
use crate::parallelism::WorkerBudget;
use crate::predict::PiecewiseDensityRatioDistribution;
use crate::predict::conditional::ConditionalBatch;
use crate::rule::{DynRule, DynValue};
use crate::rules::{ContinuousInterval, IntegerInterval, QuantizedContinuousInterval};

pub(crate) struct EmpiricalDistributions {
    reference: Arc<TargetReference>,
    labels: Arc<Vec<Option<Vec<String>>>>,
    laws: Vec<Arc<PiecewiseDensityRatioDistribution>>,
    workers: WorkerBudget,
}

pub(crate) fn fitted_reference(
    reference: Option<&Arc<TargetReference>>,
) -> Result<&Arc<TargetReference>, PredictError> {
    reference.ok_or_else(|| {
        PredictError::InvalidInput(
            "refit the estimator to obtain the empirical target atoms".into(),
        )
    })
}

impl TargetReference {
    /// Align numeric queries to the fitted representation. Off-lattice atoms
    /// have zero point mass, while a numeric CDF threshold can fall between atoms.
    pub(crate) fn query_frame(
        &self,
        y: &DataFrame,
        rows: usize,
        cdf: bool,
    ) -> Result<(DataFrame, Vec<bool>), PredictError> {
        if y.width() != self.columns.len() || y.height() != rows {
            return Err(PredictError::InvalidInput(format!(
                "expected {rows} target rows and {} columns",
                self.columns.len()
            )));
        }
        let targets = self
            .columns
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        let y = align_target_columns(y, &targets)?;
        let mut outside = vec![false; rows];
        let mut fields = Vec::with_capacity(y.width());
        for (name, dtype) in &self.columns {
            let field = y.column(name).map_err(|_| {
                PredictError::InvalidInput(format!("missing target column '{name}'"))
            })?;
            let error = |e: PolarsError| PredictError::InvalidInput(e.to_string());
            let mut field = match dtype {
                LogicalDType::Integer if field.dtype().is_float() => {
                    let floats = field.cast(&DataType::Float64).map_err(error)?;
                    if cdf
                        && floats
                            .f64()
                            .map_err(error)?
                            .into_iter()
                            .flatten()
                            .any(f64::is_nan)
                    {
                        return Err(PredictError::InvalidInput("NaN CDF threshold".into()));
                    }
                    let values: Vec<_> = floats
                        .f64()
                        .map_err(error)?
                        .into_iter()
                        .enumerate()
                        .map(|(i, value)| {
                            value.map(|v| {
                                let lower = i64::MIN as f64;
                                let upper = -(i64::MIN as f64);
                                outside[i] |= v.is_nan()
                                    || v < lower
                                    || (!cdf && (v >= upper || v.fract() != 0.));
                                v.floor() as i64
                            })
                        })
                        .collect();
                    Column::new(name.as_str().into(), values)
                }
                LogicalDType::Integer if field.dtype().is_integer() => {
                    field.strict_cast(&DataType::Int64).map_err(error)?
                }
                LogicalDType::QuantizedContinuous(spec) if !cdf && field.dtype().is_numeric() => {
                    let floats = field.cast(&DataType::Float64).map_err(error)?;
                    let values: Vec<_> = floats
                        .f64()
                        .map_err(error)?
                        .into_iter()
                        .enumerate()
                        .map(|(i, value)| {
                            value.map(|v| {
                                if spec.quantize_value(v).is_err() {
                                    outside[i] = true;
                                    0.
                                } else {
                                    v
                                }
                            })
                        })
                        .collect();
                    Column::new(name.as_str().into(), values)
                }
                LogicalDType::Continuous | LogicalDType::QuantizedContinuous(_)
                    if field.dtype().is_numeric() =>
                {
                    field.cast(&DataType::Float64).map_err(error)?
                }
                _ => field.clone(),
            };
            field.rename(name.as_str().into());
            fields.push(field);
        }
        Ok((
            DataFrame::new(fields).map_err(|e| PredictError::InvalidInput(e.to_string()))?,
            outside,
        ))
    }

    pub(crate) fn mask_unknown_atoms(
        &self,
        target: &dyn crate::DatasetView,
        unknown: &[bool],
        ratios: &mut [f64],
    ) {
        let columns: Vec<_> = self
            .columns
            .iter()
            .map(|(name, _)| target.column(name).unwrap())
            .collect();
        for (row, ratio) in ratios.iter_mut().enumerate() {
            let atom: Vec<_> = columns
                .iter()
                .map(|column| {
                    let mut v = column.get_dyn_value(row);
                    canonicalize(&mut v, column.logical_dtype());
                    v
                })
                .collect();
            if unknown[row] || self.index(&atom).is_none() {
                *ratio = 0.;
            }
        }
    }
}

/// Map a scalar interval to its contiguous slice of the ordered training atoms.
impl TargetReference {
    fn interval(&self, rule: &dyn DynRule) -> std::ops::Range<usize> {
        use DynValue::*;
        let (low, high, closed_low, closed_high) =
            if let Some(r) = rule.as_any().downcast_ref::<IntegerInterval>() {
                (Integer(r.low), Integer(r.high), true, true)
            } else if let Some(r) = rule.as_any().downcast_ref::<ContinuousInterval>() {
                (
                    Continuous(r.low),
                    Continuous(r.high),
                    r.lower_closed,
                    r.upper_closed,
                )
            } else {
                let r = rule
                    .as_any()
                    .downcast_ref::<QuantizedContinuousInterval>()
                    .expect("ordered target rules are numeric intervals");
                (
                    Continuous(r.low_idx as f64 * r.resolution),
                    Continuous(r.high_idx as f64 * r.resolution),
                    r.lower_closed,
                    r.upper_closed,
                )
            };
        let mut lower = [Some(low)];
        let mut upper = [Some(high)];
        canonicalize(&mut lower[0], LogicalDType::Continuous);
        canonicalize(&mut upper[0], LogicalDType::Continuous);
        let start = self.rows.partition_point(|atom| {
            let cmp = compare_atoms(atom, &lower);
            cmp.is_lt() || (!closed_low && cmp.is_eq())
        });
        let end = self.rows.partition_point(|atom| {
            let cmp = compare_atoms(atom, &upper);
            cmp.is_lt() || (closed_high && cmp.is_eq())
        });
        start..end
    }

    fn prefix_mass(&self) -> &[f64] {
        self.cumulative_weights.get_or_init(|| {
            let mut prefix = Vec::with_capacity(self.weights.len() + 1);
            let mut sum = 0.;
            prefix.push(sum);
            for w in &self.weights {
                sum += w;
                prefix.push(sum);
            }
            prefix
        })
    }
}

fn cumulative_mass(ranges: &[(std::ops::Range<usize>, f64)], prefix: &[f64], end: usize) -> f64 {
    ranges
        .iter()
        .filter(|(range, _)| range.start < end)
        .map(|(range, ratio)| ratio * (prefix[range.end.min(end)] - prefix[range.start]))
        .sum::<f64>()
        .clamp(0., 1.)
}

impl EmpiricalDistributions {
    pub(crate) fn new(
        reference: Arc<TargetReference>,
        labels: &HashMap<String, Vec<String>>,
        laws: Vec<PiecewiseDensityRatioDistribution>,
        workers: WorkerBudget,
    ) -> Self {
        let labels = reference
            .columns
            .iter()
            .map(|(name, _)| labels.get(name).cloned())
            .collect();
        Self {
            reference,
            labels: Arc::new(labels),
            laws: laws.into_iter().map(Arc::new).collect(),
            workers,
        }
    }

    fn columns(&self, y: &DataFrame, cdf: bool) -> Result<Vec<PolarsColumnView>, PredictError> {
        self.reference
            .columns
            .iter()
            .zip(self.labels.iter())
            .map(|((name, dtype), labels)| {
                let field = y
                    .column(name)
                    .map_err(|e| PredictError::InvalidInput(e.to_string()))?;
                let dtype = if cdf && matches!(dtype, LogicalDType::QuantizedContinuous(_)) {
                    LogicalDType::Continuous
                } else {
                    *dtype
                };
                PolarsColumnView::try_from_series_with_dtype_and_labels(
                    field.as_materialized_series(),
                    dtype,
                    labels.as_deref(),
                )
                .map_err(PredictError::InvalidInput)
            })
            .collect()
    }

    fn ratio(&self, law: &PiecewiseDensityRatioDistribution, atom: &[Option<DynValue>]) -> f64 {
        law.cells()
            .iter()
            .filter(|cell| {
                self.reference
                    .columns
                    .iter()
                    .zip(atom)
                    .all(|((name, _), value)| cell.target_rules[name].contains(value.as_ref()))
            })
            .map(|cell| cell.normalized_ratio())
            .sum()
    }

    fn evaluate(&self, y: &DataFrame, mass: bool) -> Result<Vec<f64>, PredictError> {
        self.workers.install(PredictError::InvalidInput, || {
            let (y, outside) = self.reference.query_frame(y, self.len(), false)?;
            let columns = self.columns(&y, false)?;
            let fields = y.get_columns();
            Ok(self
                .laws
                .par_iter()
                .enumerate()
                .map(|(row, law)| {
                    if outside[row] {
                        return 0.;
                    }
                    let mut atom = Vec::with_capacity(columns.len());
                    for (column, field) in columns.iter().zip(fields) {
                        let mut value = column.get_dyn_value(row);
                        if value.is_none() && field.get(row).is_ok_and(|v| !v.is_null()) {
                            return 0.;
                        }
                        canonicalize(&mut value, column.logical_dtype());
                        atom.push(value);
                    }
                    self.reference.index(&atom).map_or(0., |i| {
                        self.ratio(law, &atom) * if mass { self.reference.weights[i] } else { 1. }
                    })
                })
                .collect())
        })
    }

    fn intervals(
        &self,
        law: &PiecewiseDensityRatioDistribution,
        name: &str,
    ) -> Vec<(std::ops::Range<usize>, f64)> {
        law.cells()
            .iter()
            .filter_map(|cell| {
                let range = self.reference.interval(cell.target_rules[name].as_ref());
                (!range.is_empty() && cell.normalized_ratio() > 0.)
                    .then(|| (range, cell.normalized_ratio()))
            })
            .collect()
    }

    fn ordered(&self) -> Result<(&str, LogicalDType), PredictError> {
        match self.reference.columns.as_slice() {
            [(name, dtype)]
                if *dtype != LogicalDType::Categorical
                    && self.reference.rows.first().is_some_and(|r| r[0].is_some()) =>
            {
                Ok((name, *dtype))
            }
            _ => Err(PredictError::InvalidInput(
                "expected one ordered numeric target without missing outcomes".into(),
            )),
        }
    }
}

impl ConditionalBatch for EmpiricalDistributions {
    fn len(&self) -> usize {
        self.laws.len()
    }
    fn take(&self, indices: &[usize]) -> Result<crate::ConditionalDistributions, PredictError> {
        Ok(crate::ConditionalDistributions::from_batch(Self {
            reference: self.reference.clone(),
            labels: self.labels.clone(),
            laws: indices.iter().map(|&i| self.laws[i].clone()).collect(),
            workers: self.workers.clone(),
        }))
    }
    fn mean(&self) -> Result<Vec<f64>, PredictError> {
        let (name, dtype) = self.ordered()?;
        self.workers.install(PredictError::InvalidInput, || {
            Ok(self
                .laws
                .par_iter()
                .map(|law| {
                    if matches!(dtype, LogicalDType::QuantizedContinuous(_)) {
                        self.reference
                            .rows
                            .iter()
                            .zip(&self.reference.weights)
                            .map(|(atom, weight)| {
                                let Some(DynValue::Continuous(value)) = atom[0] else {
                                    unreachable!()
                                };
                                self.ratio(law, atom) * weight * value
                            })
                            .sum()
                    } else {
                        law.cells()
                            .iter()
                            .map(|cell| {
                                cell.normalized_ratio() * cell.reference.numeric_first_moments[name]
                            })
                            .sum()
                    }
                })
                .collect())
        })
    }
    fn density(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, false)
    }
    fn probability_mass(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, true)
    }
    fn cdf(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        let (name, _) = self.ordered()?;
        self.workers.install(PredictError::InvalidInput, || {
            let (y, outside) = self.reference.query_frame(y, self.len(), true)?;
            let columns = self.columns(&y, true)?;
            self.laws
                .par_iter()
                .enumerate()
                .map(|(row, law)| {
                    if outside[row] {
                        return Ok(0.);
                    }
                    let v = columns[0].get_dyn_value(row).ok_or_else(|| {
                        PredictError::InvalidInput("missing CDF threshold".into())
                    })?;
                    if matches!(v, DynValue::Continuous(x) if x.is_nan()) {
                        return Err(PredictError::InvalidInput("NaN CDF threshold".into()));
                    }
                    let mut threshold = [Some(v)];
                    canonicalize(&mut threshold[0], LogicalDType::Continuous);
                    let end = self
                        .reference
                        .rows
                        .partition_point(|atom| !compare_atoms(atom, &threshold).is_gt());
                    Ok(cumulative_mass(
                        &self.intervals(law, name),
                        self.reference.prefix_mass(),
                        end,
                    ))
                })
                .collect()
        })
    }
    fn quantile(&self, probabilities: &[f64]) -> Result<DataFrame, PredictError> {
        let (name, dtype) = self.ordered()?;
        if probabilities.len() != self.len()
            || probabilities.iter().any(|p| !(0.0..=1.0).contains(p))
        {
            return Err(PredictError::InvalidInput(
                "expected one probability in [0, 1] per row".into(),
            ));
        }
        let indices: Vec<_> = self.workers.install(PredictError::InvalidInput, || {
            Ok(self
                .laws
                .par_iter()
                .zip(probabilities)
                .map(|(law, p)| {
                    let ranges = self.intervals(law, name);
                    let mut low = ranges.iter().map(|(r, _)| r.start).min().unwrap();
                    let mut high = ranges.iter().map(|(r, _)| r.end - 1).max().unwrap();
                    if *p == 0. {
                        return low;
                    }
                    if *p == 1. {
                        return high;
                    }
                    let prefix = self.reference.prefix_mass();
                    while low < high {
                        let mid = low + (high - low) / 2;
                        if cumulative_mass(&ranges, prefix, mid + 1) < *p {
                            low = mid + 1;
                        } else {
                            high = mid;
                        }
                    }
                    low
                })
                .collect())
        })?;
        let name: PlSmallStr = original_target_name(name).into();
        let out = if dtype == LogicalDType::Integer {
            Series::new(
                name,
                indices
                    .into_iter()
                    .map(|i| match self.reference.rows[i][0] {
                        Some(DynValue::Integer(x)) => x,
                        _ => unreachable!(),
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            Series::new(
                name,
                indices
                    .into_iter()
                    .map(|i| match self.reference.rows[i][0] {
                        Some(DynValue::Continuous(x)) => x,
                        _ => unreachable!(),
                    })
                    .collect::<Vec<_>>(),
            )
        };
        Ok(out.into_frame())
    }
}
