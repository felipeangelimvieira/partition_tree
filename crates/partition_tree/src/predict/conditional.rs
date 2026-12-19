//! Row-aligned conditional probability queries for geometric outcome measures.
use std::sync::Arc;

use crate::PTFrame;
use crate::api::PredictError;
use arrow_array::{Array, ArrayRef, Float64Array, Int64Array, UInt64Array};
use arrow_schema::DataType;
use rayon::prelude::*;

use super::{AxisRole, CompactRule, PiecewiseConstantDistribution, PredictionSchema};
use crate::conf::{original_target_name, target_name};
use crate::dataset_view::{ColumnView, DatasetView, LogicalDType, NativeColumn};
use crate::estimators::PartitionTreePredictor;
use crate::estimators::target_join::align_target_columns;
use crate::parallelism::WorkerBudget;
use crate::rule::DynValue;
use crate::rules::{ContinuousInterval, IntegerInterval, QuantizedContinuousInterval};

/// Materialize one owned conditional law per complete query row, in input order.
pub trait PredictDistribution {
    fn predict_distribution(
        &self,
        query: &PTFrame,
    ) -> Result<ConditionalDistributions, PredictError>;
}

/// A batch of conditional laws, one per feature row. Values and probabilities
/// passed to batch operations are paired in row order.
pub struct ConditionalDistributions(pub(super) Box<dyn ConditionalBatch>);

pub(crate) trait ConditionalBatch: Send + Sync {
    fn sample(&self, n: usize, rng: &mut rand::rngs::StdRng) -> Result<PTFrame, PredictError>;
    fn category_code(&self, field: &str, label: &str) -> Result<Option<usize>, PredictError>;
    fn probability(&self, events: &[super::events::Event]) -> Result<Vec<f64>, PredictError>;
    fn output_names(&self) -> Vec<&str>;
    fn project(&self, indices: &[usize]) -> Result<ConditionalDistributions, PredictError>;
    fn means(&self) -> Result<Vec<Vec<f64>>, PredictError>;
    fn take(&self, indices: &[usize]) -> Result<ConditionalDistributions, PredictError>;
    fn len(&self) -> usize;
    fn density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError>;
    fn point_density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError>;
    fn probability_mass(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError>;
    fn cdf(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError>;
    fn quantile(&self, probabilities: &[f64]) -> Result<PTFrame, PredictError>;
}

struct GeometricDistributions {
    schema: Arc<PredictionSchema>,
    laws: Vec<Arc<PiecewiseConstantDistribution>>,
    workers: WorkerBudget,
}

pub(crate) fn is_grid_point(
    spec: crate::dataset_view::QuantizedContinuousSpec,
    value: f64,
) -> bool {
    spec.quantize_value(value)
        .is_ok_and(|index| index as f64 * spec.resolution() == value)
}

/// Prepare outcome coordinates in fitted order. At a fractional integer
/// query the CDF uses the floor and the point probability is zero.
pub(crate) fn target_columns(
    schema: &PredictionSchema,
    y: &PTFrame,
    rows: usize,
    cdf: bool,
) -> Result<Vec<NativeColumn>, PredictError> {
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
    let names = axes
        .clone()
        .map(|axis| axis.name.clone())
        .collect::<Vec<_>>();
    let y = align_target_columns(y, &names)?;
    axes.enumerate()
        .map(|(index, axis)| {
            let field = y.batch().schema_ref().field(index);
            let normalized = NativeColumn::scalar_array(field, y.batch().column(index))
                .map_err(PredictError::InvalidInput)?;
            let source = &normalized;
            let mut dtype = axis.dtype;
            let mut data = source.clone();
            if dtype == LogicalDType::Integer && source.data_type().is_floating() {
                if cdf {
                    dtype = LogicalDType::Continuous;
                } else {
                    let floats = arrow_cast::cast(source, &DataType::Float64)
                        .map_err(|error| PredictError::InvalidInput(error.to_string()))?;
                    let floats = floats.as_any().downcast_ref::<Float64Array>().unwrap();
                    data = Arc::new(Int64Array::from_iter(floats.iter().map(|v| {
                        v.and_then(|v| {
                            (v.fract() == 0. && v >= i64::MIN as f64 && v < -(i64::MIN as f64))
                                .then_some(v as i64)
                        })
                    })));
                }
            } else if cdf
                && dtype == LogicalDType::Integer
                && source.data_type() == &DataType::UInt64
            {
                let unsigned = source.as_any().downcast_ref::<UInt64Array>().unwrap();
                data = Arc::new(Int64Array::from_iter(
                    unsigned
                        .iter()
                        .map(|v| v.map(|v| v.min(i64::MAX as u64) as i64)),
                ));
            }
            let mut field = field.clone().with_data_type(data.data_type().clone());
            if cdf && axis.dtype == LogicalDType::Integer && source.data_type().is_floating() {
                let mut metadata = field.metadata().clone();
                for (key, expected, replacement) in [
                    ("pt.logical_dtype", "integer", "continuous"),
                    ("pt.reference_measure", "counting", "lebesgue"),
                ] {
                    if let Some(value) = metadata.get(key) {
                        if value != expected {
                            return Err(PredictError::InvalidInput(format!(
                                "target '{}': {key} {value:?} conflicts with required integer field",
                                axis.name
                            )));
                        }
                        metadata.insert(key.into(), replacement.into());
                    }
                }
                field = field.with_metadata(metadata);
            }
            NativeColumn::from_scalar_array(
                axis.name.clone(),
                &field,
                &data,
                Some(dtype),
                Some(&axis.categories),
            )
            .map_err(|error| PredictError::InvalidInput(format!("target '{}': {error}", axis.name)))
        })
        .collect()
}

pub(crate) fn query_outcomes(
    target: &str,
    dtype: LogicalDType,
    y: &PTFrame,
    rows: usize,
    allow_null: bool,
    query: impl FnOnce(&[f64]) -> Result<Vec<f64>, PredictError>,
) -> Result<Vec<f64>, PredictError> {
    if y.width() != 1 || y.height() != rows {
        return Err(PredictError::InvalidInput(format!(
            "expected {rows} rows for scalar target '{target}'"
        )));
    }
    let field = y.batch().schema_ref().field(0);
    if field.name() != target && target_name(field.name()) != target_name(target) {
        return Err(PredictError::InvalidInput(format!(
            "missing target '{target}'"
        )));
    }
    let column = NativeColumn::new(
        field.name().clone(),
        field,
        y.batch().column(0),
        Some(dtype),
        None,
    )
    .map_err(PredictError::InvalidInput)?;
    let mut inputs = Vec::with_capacity(rows);
    let mut missing = Vec::new();
    for row in 0..rows {
        match column.get_f64(row) {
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
    pub fn sample(&self, n: usize, seed: Option<u64>) -> Result<PTFrame, PredictError> {
        use rand::SeedableRng;
        if n == 0
            || self.len().checked_mul(n).is_none_or(|count| {
                count > (isize::MAX as usize) / std::mem::size_of::<Vec<DynValue>>()
            })
        {
            return Err(PredictError::InvalidInput(
                "sample count must be positive and fit in memory".into(),
            ));
        }
        let mut rng = match seed {
            Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
            None => rand::rngs::StdRng::from_os_rng(),
        };
        self.0.sample(n, &mut rng)
    }
    pub fn category_code(&self, field: &str, label: &str) -> Result<Option<usize>, PredictError> {
        self.0.category_code(field, label)
    }
    pub fn probability(&self, events: &[super::events::Event]) -> Result<Vec<f64>, PredictError> {
        self.0.probability(events)
    }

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
    /// Retain the named outcomes in caller order, integrating out the other axes.
    pub fn select_outputs(&self, names: &[&str]) -> Result<Self, PredictError> {
        if names.is_empty() {
            return Err(PredictError::InvalidInput(
                "select at least one output".into(),
            ));
        }
        let available = self.0.output_names();
        let mut indices = Vec::with_capacity(names.len());
        for name in names {
            let index = available
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| PredictError::InvalidInput(format!("unknown output '{name}'")))?;
            if indices.contains(&index) {
                return Err(PredictError::InvalidInput(format!(
                    "duplicate output '{name}'"
                )));
            }
            indices.push(index);
        }
        self.0.project(&indices)
    }

    /// Marginal quantile of each ordered output at the same probability.
    pub fn quantiles(&self, p: f64) -> Result<PTFrame, PredictError> {
        if !(0.0..=1.0).contains(&p) {
            return Err(PredictError::InvalidInput(
                "expected a probability in [0, 1]".into(),
            ));
        }
        let probabilities = vec![p; self.len()];
        let names = self.0.output_names();
        if names.len() == 1 {
            return self.quantile(&probabilities);
        }
        let mut columns = Vec::with_capacity(names.len());
        for (index, name) in names.into_iter().enumerate() {
            let values = self.0.project(&[index])?.quantile(&probabilities)?;
            columns.push((name, values.batch().column(0).clone()));
        }
        PTFrame::from_columns(columns).map_err(PredictError::InvalidInput)
    }

    /// Expected values for supported scalar numeric laws.
    pub fn mean(&self) -> Result<Vec<f64>, PredictError> {
        let [values]: [_; 1] = self.means()?.try_into().map_err(|_| {
            PredictError::InvalidInput("expected one ordered numeric target".into())
        })?;
        Ok(values)
    }
    /// Expected values by numeric target in fitted order, each in query order.
    pub fn means(&self) -> Result<Vec<Vec<f64>>, PredictError> {
        self.0.means()
    }
    /// Evaluate each law's density against its fitted reference measure.
    pub fn density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.0.density(y)
    }
    /// Paired density against Lebesgue measure for continuous axes and counting
    /// measure for discrete axes, recorded grid representatives and empirical atoms.
    pub fn point_density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.0.point_density(y)
    }
    /// Point probabilities for atomic outcome tuples.
    pub fn probability_mass(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.0.probability_mass(y)
    }
    /// Cumulative probabilities for ordered scalar outcomes.
    pub fn cdf(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.0.cdf(y)
    }
    /// Row-aligned scalar quantiles in the outcome's native dtype.
    pub fn quantile(&self, probabilities: &[f64]) -> Result<PTFrame, PredictError> {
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
    fn sample(&self, n: usize, rng: &mut rand::rngs::StdRng) -> Result<PTFrame, PredictError> {
        let columns: Vec<_> = self
            .schema
            .axes()
            .iter()
            .filter(|a| a.role == AxisRole::Target)
            .map(|a| (a.name.clone(), a.dtype, a.categories.to_vec()))
            .collect();
        let mut draws = Vec::with_capacity(self.len() * n);
        for law in &self.laws {
            use rand::Rng;
            let cells = super::sampling::sampler(law.cells.iter().map(|cell| cell.mass))?;
            for _ in 0..n {
                let cell = &law.cells[rng.sample(&cells)];
                let draw = columns
                    .iter()
                    .map(|(name, _, _)| {
                        let rule = cell.target_rules.get(name).ok_or_else(invalid_region)?;
                        super::sampling::sample_rule(rule.as_ref(), rng)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                draws.push(draw);
            }
        }
        super::sampling::draw_frame(&columns, draws)
    }

    fn category_code(&self, field: &str, label: &str) -> Result<Option<usize>, PredictError> {
        let axis = self
            .schema
            .axes()
            .iter()
            .find(|a| {
                a.role == AxisRole::Target
                    && (a.name == field || original_target_name(&a.name) == field)
            })
            .ok_or_else(|| PredictError::InvalidInput(format!("unknown output '{field}'")))?;
        Ok((axis.dtype == LogicalDType::Categorical).then(|| {
            axis.categories
                .iter()
                .position(|v| v == label)
                .unwrap_or(usize::MAX)
        }))
    }
    fn probability(&self, events: &[super::events::Event]) -> Result<Vec<f64>, PredictError> {
        let mut constraints = std::collections::BTreeMap::new();
        for event in events {
            let name = self
                .schema
                .axes()
                .iter()
                .find(|axis| {
                    axis.role == AxisRole::Target && original_target_name(&axis.name) == event.field
                })
                .ok_or_else(|| {
                    PredictError::InvalidInput(format!("unknown output '{}'", event.field))
                })?;
            constraints
                .entry(&name.name)
                .or_insert_with(Vec::new)
                .push(event);
        }
        self.laws
            .iter()
            .map(|law| {
                let total = law.total_mass();
                if total <= 0. {
                    return Err(invalid_region());
                }
                let mut sum = 0.;
                for cell in &law.cells {
                    let mut fraction = 1.;
                    for (name, events) in &constraints {
                        let rule = cell.target_rules.get(*name).ok_or_else(invalid_region)?;
                        fraction *= super::events::rule_fraction(rule.as_ref(), events)?;
                    }
                    sum += cell.mass * fraction;
                }
                Ok((sum / total).clamp(0., 1.))
            })
            .collect()
    }

    fn output_names(&self) -> Vec<&str> {
        self.schema
            .axes()
            .iter()
            .filter(|axis| axis.role == AxisRole::Target)
            .map(|axis| original_target_name(&axis.name))
            .collect()
    }

    fn project(&self, indices: &[usize]) -> Result<ConditionalDistributions, PredictError> {
        let targets: Vec<_> = self
            .schema
            .axes()
            .iter()
            .filter(|axis| axis.role == AxisRole::Target)
            .collect();
        let axes = indices.iter().map(|&i| targets[i].clone()).collect();
        let schema = PredictionSchema::try_from_axes(axes, &Default::default())
            .map_err(|error| PredictError::InvalidInput(error.to_string()))?;
        let laws = if indices.len() == targets.len() {
            self.laws.clone()
        } else {
            let mut projected = std::collections::HashMap::new();
            self.laws
                .iter()
                .map(|law| {
                    projected
                        .entry(Arc::as_ptr(law))
                        .or_insert_with(|| {
                            let mut cells = law.cells.clone();
                            for cell in &mut cells {
                                cell.target_rules.retain(|name, _| {
                                    schema.axes().iter().any(|axis| axis.name == *name)
                                });
                            }
                            Arc::new(PiecewiseConstantDistribution::from_cells(cells))
                        })
                        .clone()
                })
                .collect()
        };
        Ok(ConditionalDistributions::new(
            Arc::new(schema),
            laws,
            self.workers.clone(),
        ))
    }

    fn means(&self) -> Result<Vec<Vec<f64>>, PredictError> {
        let targets: Vec<_> = self
            .schema
            .axes()
            .iter()
            .filter(|axis| axis.role == AxisRole::Target)
            .collect();
        if targets
            .iter()
            .any(|axis| axis.dtype == LogicalDType::Categorical)
        {
            return Err(PredictError::InvalidInput(
                "expected numeric targets".into(),
            ));
        }
        self.workers.install(PredictError::InvalidInput, || {
            let values = self
                .laws
                .par_iter()
                .flat_map_iter(|law| {
                    let row = law.mean_vector();
                    targets.iter().map(move |axis| {
                        row.get(&axis.name)
                            .and_then(|v| v.first())
                            .copied()
                            .ok_or_else(invalid_region)
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            if targets.len() == 1 {
                return Ok(vec![values]);
            }
            Ok((0..targets.len())
                .map(|column| {
                    values
                        .iter()
                        .skip(column)
                        .step_by(targets.len())
                        .copied()
                        .collect()
                })
                .collect())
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
    fn density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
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

    fn point_density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        if !self.schema.axes().iter().any(|axis| {
            axis.role == AxisRole::Target
                && matches!(axis.dtype, LogicalDType::QuantizedContinuous(_))
        }) {
            return self.density(y);
        }
        self.workers.install(PredictError::InvalidInput, || {
            let columns = target_columns(&self.schema, y, self.len(), false)?;
            let cols: Vec<&dyn ColumnView> = columns.iter().map(|c| c as &dyn ColumnView).collect();
            Ok(self
                .laws
                .par_iter()
                .enumerate()
                .map(|(row, law)| {
                    if cols.iter().any(|col| match col.logical_dtype() {
                        LogicalDType::QuantizedContinuous(spec) => {
                            !col.get_f64(row).is_some_and(|v| is_grid_point(spec, v))
                        }
                        _ => col.is_null(row),
                    }) {
                        return 0.;
                    }
                    let total = law.total_mass();
                    if total <= 0. {
                        return 0.;
                    }
                    law.cells
                        .iter()
                        .filter(|cell| cell.contains_target_row(row, &cols))
                        .map(|cell| {
                            let volume = cell
                                .target_rules
                                .values()
                                .map(|rule| {
                                    if let Some(grid) =
                                        rule.as_any().downcast_ref::<QuantizedContinuousInterval>()
                                    {
                                        QuantizedContinuousInterval::discrete_volume(
                                            grid.low_idx,
                                            grid.high_idx,
                                            grid.lower_closed,
                                            grid.upper_closed,
                                        )
                                    } else {
                                        rule.volume()
                                    }
                                })
                                .product::<f64>();
                            if volume > 0. {
                                cell.mass / (total * volume)
                            } else {
                                0.
                            }
                        })
                        .sum()
                })
                .collect())
        })
    }

    /// Point probability for an atomic target tuple.
    fn probability_mass(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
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
    fn cdf(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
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
                        LogicalDType::Integer
                            if col.logical_dtype() == LogicalDType::Continuous =>
                        {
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
    fn quantile(&self, probabilities: &[f64]) -> Result<PTFrame, PredictError> {
        let (name, dtype) = self.ordered_target()?;
        if probabilities.len() != self.len()
            || probabilities.iter().any(|p| !(0.0..=1.0).contains(p))
        {
            return Err(PredictError::InvalidInput(
                "expected one probability in [0, 1] per row".into(),
            ));
        }
        self.workers.install(PredictError::InvalidInput, || {
            let name_out = original_target_name(name);
            let pairs = self.laws.par_iter().zip(probabilities);
            let col: ArrayRef = match dtype {
                LogicalDType::Integer => {
                    let values = pairs
                        .map(|(law, &p)| integer_quantile(law, name, p))
                        .collect::<Result<Vec<_>, PredictError>>()?;
                    Arc::new(Int64Array::from(values))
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
                    Arc::new(Float64Array::from(values))
                }
            };
            PTFrame::from_columns([(name_out, col)]).map_err(PredictError::InvalidInput)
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
    y: &PTFrame,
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
                            _ => rule.contains(Some(&value)),
                        };
                        if !contains {
                            matches = false;
                            break;
                        }
                    }
                    if matches {
                        density += leaf.conditional_density();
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
