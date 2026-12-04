//! Row-aligned conditional probability queries for geometric outcome measures.
use std::sync::Arc;

use estimators::api::PredictError;
use polars::prelude::*;
use rayon::prelude::*;

use super::{AxisRole, CompactRule, PiecewiseConstantDistribution, PredictionSchema};
use crate::conf::{TARGET_PREFIX, original_target_name, target_name};
use crate::dataset_view::{ColumnView, DatasetView, LogicalDType, PolarsColumnView};
use crate::estimators::PartitionTreePredictor;
use crate::estimators::target_join::align_target_columns;
use crate::parallelism::WorkerBudget;
use crate::rule::DynValue;
use crate::rules::{ContinuousInterval, IntegerInterval, QuantizedContinuousInterval};

/// A batch of conditional laws, one per feature row. Values and probabilities
/// passed to batch operations are paired in row order.
pub struct ConditionalDistributions(Box<dyn ConditionalBatch>);

pub(crate) trait ConditionalBatch: Send + Sync {
    fn mean(&self) -> Result<Vec<f64>, PredictError> {
        Err(PredictError::InvalidInput(
            "scalar mean is unavailable for this law".into(),
        ))
    }
    fn take(&self, indices: &[usize]) -> Result<ConditionalDistributions, PredictError>;
    fn len(&self) -> usize;
    fn density(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError>;
    fn probability_mass(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError>;
    fn cdf(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError>;
    fn quantile(&self, probabilities: &[f64]) -> Result<DataFrame, PredictError>;
}

struct GeometricDistributions {
    schema: Arc<PredictionSchema>,
    laws: Vec<Arc<PiecewiseConstantDistribution>>,
    workers: WorkerBudget,
}

/// Convert a paired query to the fitted numerical representation. Null integer
/// values mark observations outside the counting measure's support.
pub(crate) fn density_query_column(column: &Column, dtype: LogicalDType) -> Result<Column, String> {
    let physical = column.dtype();
    let cast = |dtype: &DataType| column.cast(dtype).map_err(|e| e.to_string());
    match dtype {
        LogicalDType::Integer if physical.is_float() => {
            let floats = cast(&DataType::Float64)?;
            let atoms: Int64Chunked = floats
                .f64()
                .map_err(|e| e.to_string())?
                .into_iter()
                .map(|v| {
                    v.and_then(|v| {
                        (v.fract() == 0. && v >= i64::MIN as f64 && v < -(i64::MIN as f64))
                            .then_some(v as i64)
                    })
                })
                .collect();
            Ok(atoms.into_column().with_name(column.name().clone()))
        }
        LogicalDType::Integer if physical.is_integer() => cast(&DataType::Int64),
        LogicalDType::Continuous | LogicalDType::QuantizedContinuous(_)
            if physical.is_integer() =>
        {
            let floats = cast(&DataType::Float64)?;
            let exact = floats
                .strict_cast(physical)
                .is_ok_and(|back| back.equals_missing(column));
            if !exact {
                return Err(format!(
                    "target '{}' cannot be represented exactly as Float64",
                    column.name()
                ));
            }
            Ok(floats)
        }
        _ => Ok(column.clone()),
    }
}

pub(crate) fn target_columns(
    schema: &PredictionSchema,
    y: &DataFrame,
    rows: usize,
    cdf: bool,
) -> Result<Vec<PolarsColumnView>, PredictError> {
    let axes = schema
        .axes()
        .iter()
        .filter(|axis| axis.role == AxisRole::Target);
    if y.height() != rows || y.width() != axes.clone().count() {
        return Err(PredictError::InvalidInput(format!(
            "expected {rows} target rows and {} target columns",
            axes.count()
        )));
    }
    let names = axes.clone().map(|axis| axis.name.clone()).collect::<Vec<_>>();
    let y = align_target_columns(y, &names)?;
    axes.map(|axis| {
        let column = y
            .column(&axis.name)
            .map_err(|_| PredictError::InvalidInput(format!("missing target '{}'", axis.name)))?;
        let (column, dtype) = if cdf
            && axis.dtype == LogicalDType::Integer
            && column.dtype().is_float()
        {
            (column.clone(), LogicalDType::Continuous)
        } else if cdf && axis.dtype == LogicalDType::Integer && column.dtype() == &DataType::UInt64
        {
            let values: Int64Chunked = column
                .u64()
                .map_err(|e| PredictError::InvalidInput(e.to_string()))?
                .into_iter()
                .map(|v| v.map(|v| v.min(i64::MAX as u64) as i64))
                .collect();
            (values.into_column(), axis.dtype)
        } else {
            (
                density_query_column(column, axis.dtype).map_err(PredictError::InvalidInput)?,
                axis.dtype,
            )
        };
        let mut series = column.take_materialized_series();
        series.rename(axis.name.as_str().into());
        PolarsColumnView::try_from_series_with_dtype_and_labels(
            &series,
            dtype,
            Some(&axis.categories),
        )
        .map_err(PredictError::InvalidInput)
    })
    .collect()
}

pub(crate) fn query_outcomes(
    target: &str,
    y: &DataFrame,
    rows: usize,
    allow_null: bool,
    query: impl FnOnce(&[f64]) -> Result<Vec<f64>, PredictError>,
) -> Result<Vec<f64>, PredictError> {
    if y.width() != 1 || y.height() != rows {
        return Err(PredictError::InvalidInput(format!(
            "expected {rows} rows for scalar target '{target}'"
        )));
    }
    let column = y
        .column(target)
        .or_else(|_| match target.strip_prefix(TARGET_PREFIX) {
            Some(original) => y.column(original),
            None => y.column(&target_name(target)),
        })
        .map_err(|_| PredictError::InvalidInput(format!("missing target '{target}'")))?;
    if !column.dtype().is_primitive_numeric() && column.dtype() != &DataType::Null {
        return Err(PredictError::InvalidInput(format!(
            "expected a numeric target '{target}'"
        )));
    }
    let numeric = column
        .cast(&DataType::Float64)
        .map_err(|e| PredictError::InvalidInput(e.to_string()))?;
    let values = numeric
        .f64()
        .map_err(|e| PredictError::InvalidInput(e.to_string()))?;
    let mut inputs = Vec::with_capacity(rows);
    let mut missing = Vec::new();
    for (row, value) in values.into_iter().enumerate() {
        match value {
            Some(value) if value.is_finite() => inputs.push(value),
            None if allow_null => {
                missing.push(row);
                inputs.push(0.0);
            }
            _ => {
                return Err(PredictError::InvalidInput(format!(
                    "expected a finite target at row {row}"
                )));
            }
        }
    }
    let mut result = query(&inputs)?;
    for row in missing {
        result[row] = 0.0;
    }
    Ok(result)
}

impl ConditionalDistributions {
    pub(crate) fn new(
        schema: Arc<PredictionSchema>,
        laws: Vec<Arc<PiecewiseConstantDistribution>>,
        workers: WorkerBudget,
    ) -> Self {
        Self::from_batch(GeometricDistributions {
            schema,
            laws,
            workers,
        })
    }
    pub(crate) fn from_batch(batch: impl ConditionalBatch + 'static) -> Self {
        Self(Box::new(batch))
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Select whole laws in the requested row order, preserving repeated indices.
    pub fn take(&self, indices: &[usize]) -> Result<Self, PredictError> {
        if let Some(index) = indices.iter().find(|&&i| i >= self.len()) {
            return Err(PredictError::InvalidInput(format!(
                "conditional row {index} out of bounds for {} rows",
                self.len()
            )));
        }
        self.0.take(indices)
    }
    /// Expected values for supported scalar numeric laws.
    pub fn mean(&self) -> Result<Vec<f64>, PredictError> {
        self.0.mean()
    }
    /// Evaluate each law's density against its fitted reference measure.
    pub fn density(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        self.0.density(y)
    }
    /// Point probabilities for atomic outcome tuples.
    pub fn probability_mass(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        self.0.probability_mass(y)
    }
    /// Cumulative probabilities for ordered scalar outcomes.
    pub fn cdf(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        self.0.cdf(y)
    }
    /// Row-aligned scalar quantiles in the outcome's native dtype.
    pub fn quantile(&self, probabilities: &[f64]) -> Result<DataFrame, PredictError> {
        self.0.quantile(probabilities)
    }
}

impl GeometricDistributions {
    fn ordered_target(&self) -> Result<(&str, LogicalDType), PredictError> {
        let mut axes = self
            .schema
            .axes()
            .iter()
            .filter(|a| a.role == AxisRole::Target);
        let axis = axes
            .next()
            .filter(|a| a.dtype != LogicalDType::Categorical && axes.next().is_none())
            .ok_or_else(|| {
                PredictError::InvalidInput("expected one ordered numeric target".into())
            })?;
        Ok((&axis.name, axis.dtype))
    }
}

impl ConditionalBatch for GeometricDistributions {
    fn mean(&self) -> Result<Vec<f64>, PredictError> {
        let (name, _) = self.ordered_target()?;
        self.workers.install(PredictError::InvalidInput, || {
            self.laws
                .par_iter()
                .map(|law| {
                    law.mean_vector()
                        .get(name)
                        .and_then(|v| v.first())
                        .copied()
                        .ok_or_else(invalid_region)
                })
                .collect()
        })
    }
    fn take(&self, indices: &[usize]) -> Result<ConditionalDistributions, PredictError> {
        Ok(ConditionalDistributions::new(
            self.schema.clone(),
            indices.iter().map(|&i| self.laws[i].clone()).collect(),
            self.workers.clone(),
        ))
    }
    fn len(&self) -> usize {
        self.laws.len()
    }

    /// Density against Lebesgue, counting, or quantized bin-width measure on each axis.
    fn density(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        self.workers.install(PredictError::InvalidInput, || {
            let columns = target_columns(&self.schema, y, self.len(), false)?;
            if let [column] = columns.as_slice()
                && column.logical_dtype() == LogicalDType::Continuous
            {
                return Ok(self
                    .laws
                    .par_iter()
                    .enumerate()
                    .map(|(row, law)| {
                        column
                            .get_f64(row)
                            .map_or(0., |y| continuous_density(law, y))
                    })
                    .collect());
            }
            let cols: Vec<&dyn ColumnView> = columns.iter().map(|c| c as &dyn ColumnView).collect();
            Ok(self
                .laws
                .par_iter()
                .enumerate()
                .map(|(row, law)| {
                    if cols.iter().any(|c| c.is_null(row)) {
                        return 0.;
                    }
                    law.pdf_at_row(&cols, row)
                })
                .collect())
        })
    }

    /// Point probability for an atomic target tuple.
    fn probability_mass(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        let mut atom_volume = 1.;
        for axis in self
            .schema
            .axes()
            .iter()
            .filter(|a| a.role == AxisRole::Target)
        {
            match axis.dtype {
                LogicalDType::Continuous => {
                    return Err(PredictError::InvalidInput(
                        "probability_mass requires atomic targets".into(),
                    ));
                }
                LogicalDType::QuantizedContinuous(spec) => atom_volume *= spec.resolution(),
                LogicalDType::Integer | LogicalDType::Categorical => (),
            }
        }
        let mut result = self.density(y)?;
        for d in &mut result {
            *d *= atom_volume;
        }
        Ok(result)
    }

    /// Cumulative probability at each paired scalar target.
    fn cdf(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        let (name, dtype) = self.ordered_target()?;
        let columns = target_columns(&self.schema, y, self.len(), true)?;
        let col = &columns[0];
        self.workers.install(PredictError::InvalidInput, || {
            self.laws
                .par_iter()
                .enumerate()
                .map(|(row, law)| {
                    let missing =
                        || PredictError::InvalidInput(format!("missing target at row {row}"));
                    match dtype {
                        LogicalDType::Integer if col.logical_dtype() == LogicalDType::Continuous => {
                            let y = col.get_f64(row).ok_or_else(missing)?;
                            if y.is_nan() {
                                Err(PredictError::InvalidInput("CDF query is NaN".into()))
                            } else if y < i64::MIN as f64 {
                                Ok(0.)
                            } else {
                                integer_cdf(law, name, y.floor() as i64)
                            }
                        }
                        LogicalDType::Integer => {
                            integer_cdf(law, name, col.get_i64(row).ok_or_else(missing)?)
                        }
                        LogicalDType::Continuous => {
                            continuous_cdf(law, name, col.get_f64(row).ok_or_else(missing)?)
                        }
                        LogicalDType::QuantizedContinuous(_) => law
                            .quantized_cdf(col.get_f64(row).ok_or_else(missing)?)
                            .map_err(PredictError::InvalidInput),
                        LogicalDType::Categorical => unreachable!(),
                    }
                })
                .collect()
        })
    }

    /// Generalized inverse with one probability per row. Integer outputs retain i64 precision.
    fn quantile(&self, probabilities: &[f64]) -> Result<DataFrame, PredictError> {
        let (name, dtype) = self.ordered_target()?;
        if probabilities.len() != self.len()
            || probabilities.iter().any(|p| !(0.0..=1.0).contains(p))
        {
            return Err(PredictError::InvalidInput(
                "expected one probability in [0, 1] per row".into(),
            ));
        }
        self.workers.install(PredictError::InvalidInput, || {
            let name_out = original_target_name(name).into();
            let pairs = self.laws.par_iter().zip(probabilities);
            let col = match dtype {
                LogicalDType::Integer => {
                    let values = pairs
                        .map(|(law, &p)| integer_quantile(law, name, p))
                        .collect::<Result<Vec<_>, PredictError>>()?;
                    Column::new(name_out, values)
                }
                _ => {
                    let values = pairs
                        .map(|(law, &p)| match dtype {
                            LogicalDType::QuantizedContinuous(_) => law
                                .quantized_quantile(p)
                                .map_err(PredictError::InvalidInput),
                            _ => continuous_quantile(law, name, p),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    Column::new(name_out, values)
                }
            };
            DataFrame::new(vec![col]).map_err(|e| PredictError::InvalidInput(e.to_string()))
        })
    }
}

fn invalid_region() -> PredictError {
    PredictError::Numerical("missing or invalid outcome region".into())
}

fn continuous_density(law: &PiecewiseConstantDistribution, y: f64) -> f64 {
    let total = law.total_mass();
    if total <= 0. {
        return 0.;
    }
    let value = DynValue::Continuous(y);
    let mut density = 0.;
    for cell in &law.cells {
        // A scalar fitted law has one target rule. An unconstrained cell has unit volume.
        let volume = match cell.target_rules.values().next() {
            Some(rule) if rule.contains(Some(&value)) => rule.volume(),
            Some(_) => continue,
            None => 1.,
        };
        if volume > 0. {
            density += cell.mass / (total * volume);
        }
    }
    density
}

fn continuous_cdf(
    law: &PiecewiseConstantDistribution,
    name: &str,
    y: f64,
) -> Result<f64, PredictError> {
    if y.is_nan() {
        return Err(PredictError::InvalidInput("CDF query is NaN".into()));
    }
    let mass = law.total_mass();
    if mass <= 0. {
        return Err(invalid_region());
    }
    let mut sum = 0.;
    for cell in &law.cells {
        let r = cell.target_rules[name]
            .as_any()
            .downcast_ref::<ContinuousInterval>()
            .ok_or_else(invalid_region)?;
        let fraction = if y <= r.low {
            0.
        } else if y >= r.high {
            1.
        } else {
            (y - r.low) / (r.high - r.low)
        };
        sum += cell.mass * fraction;
    }
    Ok((sum / mass).clamp(0., 1.))
}

fn integer_cdf(
    law: &PiecewiseConstantDistribution,
    name: &str,
    y: i64,
) -> Result<f64, PredictError> {
    let mass = law.total_mass();
    if mass <= 0. {
        return Err(invalid_region());
    }
    let mut sum = 0.;
    for cell in &law.cells {
        let r = cell.target_rules[name]
            .as_any()
            .downcast_ref::<IntegerInterval>()
            .ok_or_else(invalid_region)?;
        let count = (i128::from(y.min(r.high)) - i128::from(r.low) + 1).max(0);
        let width = i128::from(r.high) - i128::from(r.low) + 1;
        sum += cell.mass * (count as f64 / width as f64);
    }
    Ok((sum / mass).clamp(0., 1.))
}

pub(crate) fn integer_quantile(
    law: &PiecewiseConstantDistribution,
    name: &str,
    p: f64,
) -> Result<i64, PredictError> {
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    for cell in &law.cells {
        if cell.mass <= 0. {
            continue;
        }
        let r = cell.target_rules[name]
            .as_any()
            .downcast_ref::<IntegerInterval>()
            .ok_or_else(invalid_region)?;
        lo = lo.min(r.low);
        hi = hi.max(r.high);
    }
    if lo > hi {
        return Err(invalid_region());
    }
    if p == 1.0 {
        return Ok(hi);
    }
    while lo < hi {
        let mid = (i128::from(lo) + (i128::from(hi) - i128::from(lo)) / 2) as i64;
        if integer_cdf(law, name, mid)? >= p {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}

pub(crate) fn continuous_quantile(
    law: &PiecewiseConstantDistribution,
    name: &str,
    p: f64,
) -> Result<f64, PredictError> {
    let mut edges = Vec::with_capacity(2 * law.cells.len());
    for cell in &law.cells {
        if cell.mass <= 0. {
            continue;
        }
        let r = cell.target_rules[name]
            .as_any()
            .downcast_ref::<ContinuousInterval>()
            .ok_or_else(invalid_region)?;
        edges.extend([r.low, r.high]);
    }
    edges.sort_unstable_by(f64::total_cmp);
    edges.dedup();
    if edges.is_empty() {
        return Err(invalid_region());
    }
    if p == 0. {
        return Ok(edges[0]);
    }
    if p == 1. {
        return Ok(*edges.last().unwrap());
    }
    let (mut left, mut right) = (0, edges.len() - 1);
    while right - left > 1 {
        let mid = left + (right - left) / 2;
        if continuous_cdf(law, name, edges[mid])? >= p {
            right = mid;
        } else {
            left = mid;
        }
    }
    let (lo, hi) = (edges[left], edges[right]);
    let a = continuous_cdf(law, name, lo)?;
    let b = continuous_cdf(law, name, hi)?;
    if b <= a {
        return Ok(lo);
    }
    Ok(lo + (hi - lo) * ((p - a) / (b - a)).clamp(0., 1.))
}

/// Evaluate member-normalized densities while retaining only the reachable arena indices.
pub(crate) fn paired_density<'a>(
    members: impl Iterator<Item = &'a PartitionTreePredictor>,
    x: &dyn DatasetView,
    y: &DataFrame,
    schema: &PredictionSchema,
) -> Result<Vec<f64>, PredictError> {
    let columns = target_columns(schema, y, x.n_rows(), false)?;
    let mut sums = vec![(0., 0usize); x.n_rows()];
    for member in members {
        let reachable = member.predict_leaves_x(x)?;
        sums.par_iter_mut()
            .zip(reachable)
            .enumerate()
            .try_for_each(|(row, ((sum, count), indices))| {
                let mut normalizer = 0.;
                let mut density = 0.;
                for index in indices {
                    let leaf = member
                        .tree()
                        .leaf_payload(index as u32)
                        .ok_or_else(invalid_region)?;
                    let mass = leaf.conditional_mass();
                    normalizer += mass;
                    if mass == 0. {
                        continue;
                    }
                    let mut matches = true;
                    for ((_, rule), column) in leaf.outcome.rules().iter().zip(&columns) {
                        let Some(value) = column.get_dyn_value(row) else {
                            matches = false;
                            break;
                        };
                        let contains = match rule {
                            CompactRule::QuantizedContinuous {
                                low_index,
                                high_index,
                                lower_closed,
                                upper_closed,
                                resolution,
                                ..
                            } => QuantizedContinuousInterval::quantize_value(
                                column.get_f64(row).unwrap(),
                                *resolution,
                            )
                            .is_ok_and(|i| {
                                (i > *low_index || (*lower_closed && i == *low_index))
                                    && (i < *high_index || (*upper_closed && i == *high_index))
                            }),
                            _ => rule.contains(Some(&value))?,
                        };
                        if !contains {
                            matches = false;
                            break;
                        }
                    }
                    if matches {
                        density += leaf
                            .conditional_density()
                            .map_err(|e| PredictError::Numerical(e.to_string()))?;
                    }
                }
                if normalizer > 0. {
                    *sum += density / normalizer;
                    *count += 1;
                }
                Ok::<(), PredictError>(())
            })?;
    }
    Ok(sums
        .into_iter()
        .map(|(sum, count)| if count == 0 { 0. } else { sum / count as f64 })
        .collect())
}
