mod conditional;
mod frame;
mod interval_batch;
mod observations;
use conditional::PyConditionalDistributions;
use interval_batch::PyIntervalBatch;
use partition_tree::PredictDistribution;
use partition_tree::api::*;
use partition_tree::artifact::{
    ArtifactMetadata, ArtifactOptions, ArtifactProfile, Compression, Encoding, LoadError,
    LoadOptions, ModelKind, SaveError,
};
use partition_tree::dataset_view::{LogicalDType, QuantizedContinuousSpec};
use partition_tree::estimators::{
    BalancingPartitionForest, BalancingPartitionTree, PartitionForest, PartitionTree,
    PartitionTreePredictor, ResearchDiagnosticsError, ResearchNode,
};
use partition_tree::flow::{
    FlowTargetKind, QuantizedRunBatch, QuantizedRunBatchView, QuantizedRunDistribution,
};
use partition_tree::learning_rate::LearningRateSchedule;
use partition_tree::loss::{InverseWeightSquaredError, LossFunc, ReferenceMeasure, SplitObjective};
use partition_tree::predict::{
    CompactNode, CompactRule, PiecewiseConstantDistribution, PiecewiseDensityRatioDistribution,
};
use partition_tree::rules::{
    BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval,
};
use std::collections::HashMap;

use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::*;
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[pyclass(
    name = "OutcomeForm",
    module = "pyo3_partition_tree",
    frozen,
    eq,
    hash,
    rename_all = "SCREAMING_SNAKE_CASE"
)]
pub enum PyOutcomeForm {
    Point,
    QuantizedInterval,
    ExplicitInterval,
    ClassSet,
    Distribution,
}

#[pymethods]
impl PyOutcomeForm {
    #[getter]
    fn value(&self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::QuantizedInterval => "quantized_interval",
            Self::ExplicitInterval => "explicit_interval",
            Self::ClassSet => "class_set",
            Self::Distribution => "distribution",
        }
    }
}

impl From<OutcomeForm> for PyOutcomeForm {
    fn from(form: OutcomeForm) -> Self {
        match form {
            OutcomeForm::Point => Self::Point,
            OutcomeForm::QuantizedInterval => Self::QuantizedInterval,
            OutcomeForm::ExplicitInterval => Self::ExplicitInterval,
            OutcomeForm::ClassSet => Self::ClassSet,
            OutcomeForm::Distribution => Self::Distribution,
        }
    }
}

#[pyclass(name = "EstimatorCapabilities", module = "pyo3_partition_tree", frozen)]
pub struct PyEstimatorCapabilities {
    #[pyo3(get)]
    outcomes: Py<PyFrozenSet>,
    #[pyo3(get)]
    target_domains: Py<PyFrozenSet>,
}

fn capabilities<T: EstimatorCapabilities>(py: Python<'_>) -> PyResult<PyEstimatorCapabilities> {
    let forms = T::SUPPORTED_OUTCOMES
        .iter()
        .map(|&form| Py::new(py, PyOutcomeForm::from(form)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyEstimatorCapabilities {
        outcomes: PyFrozenSet::new(py, forms)?.unbind(),
        target_domains: PyFrozenSet::new(
            py,
            T::TARGET_DOMAINS.iter().map(|&inner| {
                Domain {
                    inner,
                    support: None,
                }
                .kind()
            }),
        )?
        .unbind(),
    })
}

fn supports<T: EstimatorCapabilities>(form: PyOutcomeForm) -> bool {
    T::SUPPORTED_OUTCOMES
        .iter()
        .any(|&supported| PyOutcomeForm::from(supported) == form)
}

fn validate_outcomes<T: EstimatorCapabilities>(
    frame: &frame::PyPTFrame,
    role: &str,
) -> PyResult<()> {
    let role = match role {
        "target" => "target",
        "validation target" => "validation target",
        "treatment" => "treatment",
        _ => {
            return Err(PyValueError::new_err(
                "role must be target, validation target, or treatment",
            ));
        }
    };
    T::validate_outcomes_for(&frame.inner, role)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyclass(module = "pyo3_partition_tree", name = "Domain", frozen)]
pub struct Domain {
    inner: LogicalDType,
    support: Option<partition_tree::frame::ContinuousSupport>,
}

#[pymethods]
impl Domain {
    #[staticmethod]
    #[pyo3(signature = (support=None))]
    pub fn continuous(support: Option<(f64, f64)>) -> PyResult<Self> {
        Ok(Self {
            inner: LogicalDType::Continuous,
            support: support
                .map(|(lo, hi)| partition_tree::frame::ContinuousSupport::new(lo, hi))
                .transpose()
                .map_err(PyValueError::new_err)?,
        })
    }

    #[getter]
    fn support(&self) -> Option<(f64, f64)> {
        self.support.map(|s| s.bounds())
    }

    #[staticmethod]
    pub fn categorical() -> Self {
        Self {
            inner: LogicalDType::Categorical,
            support: None,
        }
    }

    #[staticmethod]
    pub fn integer() -> Self {
        Self {
            inner: LogicalDType::Integer,
            support: None,
        }
    }

    #[staticmethod]
    pub fn quantized_continuous(resolution: f64) -> PyResult<Self> {
        let inner = LogicalDType::quantized_continuous(resolution)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            inner,
            support: None,
        })
    }

    /// Infer a quantized domain from the populated-bin fraction of fitting values.
    #[staticmethod]
    #[pyo3(signature = (values, lattice_resolution=None))]
    pub fn infer_quantized_continuous(
        values: Vec<f64>,
        lattice_resolution: Option<f64>,
    ) -> PyResult<Self> {
        let lattice = lattice_resolution
            .map(QuantizedContinuousSpec::new)
            .transpose()
            .map_err(PyValueError::new_err)?;
        let inner = QuantizedContinuousSpec::infer(&values, lattice)
            .map_or(LogicalDType::Continuous, LogicalDType::QuantizedContinuous);
        Ok(Self {
            inner,
            support: None,
        })
    }

    #[getter]
    pub fn kind(&self) -> &'static str {
        match self.inner {
            LogicalDType::Continuous => "continuous",
            LogicalDType::Categorical => "categorical",
            LogicalDType::Integer => "integer",
            LogicalDType::QuantizedContinuous(_) => "quantized_continuous",
        }
    }

    #[getter]
    pub fn resolution(&self) -> Option<f64> {
        match self.inner {
            LogicalDType::QuantizedContinuous(spec) => Some(spec.resolution()),
            _ => None,
        }
    }

    pub fn __repr__(&self) -> String {
        if let Some(bounds) = self.support() {
            return format!("Domain.continuous(support={bounds:?})");
        }
        match self.inner {
            LogicalDType::Continuous => "Domain.continuous()".to_string(),
            LogicalDType::Categorical => "Domain.categorical()".to_string(),
            LogicalDType::Integer => "Domain.integer()".to_string(),
            LogicalDType::QuantizedContinuous(spec) => {
                format!("Domain.quantized_continuous({})", spec.resolution())
            }
        }
    }

    pub fn __str__(&self) -> String {
        self.__repr__()
    }

    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let constructor = py.get_type::<Self>().getattr(self.kind())?;
        let args = match self.resolution() {
            Some(resolution) => PyTuple::new(py, [resolution])?,
            None if self.support.is_some() => PyTuple::new(py, [self.support()])?,
            None => PyTuple::empty(py),
        };
        Ok((constructor, args))
    }
}

fn parse_dtype_overrides(
    py: Python<'_>,
    dtype_overrides: Option<Py<PyDict>>,
) -> PyResult<HashMap<String, LogicalDType>> {
    let mut parsed = HashMap::new();
    let Some(dtype_overrides) = dtype_overrides else {
        return Ok(parsed);
    };

    for (key, value) in dtype_overrides.bind(py).iter() {
        let column = key.extract::<String>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "dtype_overrides keys must be column names as strings",
            )
        })?;
        let domain = value.extract::<PyRef<'_, Domain>>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "dtype_overrides['{column}'] must be a Domain"
            ))
        })?;
        if domain.support.is_some() {
            return Err(PyValueError::new_err(format!(
                "declare support for {column:?} on the PTFrame field"
            )));
        }
        parsed.insert(column, domain.inner);
    }

    Ok(parsed)
}

fn parse_loss(loss: Option<String>) -> PyResult<Option<(ReferenceMeasure, Box<dyn LossFunc>)>> {
    use ReferenceMeasure::{Empirical, Geometric};
    let Some(loss) = loss else {
        return Ok(None);
    };
    let (reference, objective): (_, Box<dyn LossFunc>) = match loss.as_str() {
        "conditional_log_loss" => (Geometric, Box::new(SplitObjective::Nll)),
        "balanced_log_loss" => (Empirical, Box::new(SplitObjective::Nll)),
        "density_ratio_mise" => (Empirical, Box::new(SplitObjective::Mise)),
        "inverse_weight_mise" => (Empirical, Box::new(InverseWeightSquaredError)),
        "mise" => (Geometric, Box::new(SplitObjective::Mise)),
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Invalid loss function. Supported: 'conditional_log_loss', 'balanced_log_loss', 'mise', 'density_ratio_mise', 'inverse_weight_mise'",
            ));
        }
    };
    Ok(Some((reference, objective)))
}

fn default_learning_rate_py() -> PyObject {
    Python::with_gil(|py| {
        pyo3::IntoPyObject::into_pyobject(0.1f64, py)
            .unwrap()
            .into_any()
            .unbind()
    })
}

fn default_split_objective_py() -> PyObject {
    Python::with_gil(|py| "nll".into_pyobject(py).unwrap().into_any().unbind())
}

fn parse_split_objective(py: Python<'_>, obj: PyObject) -> PyResult<SplitObjective> {
    let bound = obj.bind(py);
    if let Ok(name) = bound.extract::<String>() {
        return match name.as_str() {
            "nll" => Ok(SplitObjective::Nll),
            "mise" => Ok(SplitObjective::Mise),
            "hellinger" => Ok(SplitObjective::Hellinger),
            "jensen-shannon" => Ok(SplitObjective::JensenShannon),
            _ => Err(PyValueError::new_err(
                "Invalid objective. Supported strings: 'nll', 'mise', 'hellinger', 'jensen-shannon'; tunable skew-KL: {'kind': 'skew-kl', 'weight': w}",
            )),
        };
    }

    let dict = bound.downcast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(
            "objective must be a supported string or {'kind': 'skew-kl', 'weight': w}",
        )
    })?;
    let mut actual_keys = dict
        .keys()
        .iter()
        .map(|key| {
            key.extract::<String>()
                .map_err(|_| PyValueError::new_err("objective dictionary keys must be strings"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    actual_keys.sort();
    if actual_keys != ["kind".to_string(), "weight".to_string()] {
        return Err(PyValueError::new_err(format!(
            "skew-KL objective requires exactly keys ['kind', 'weight']; got {actual_keys:?}"
        )));
    }
    let kind = dict
        .get_item("kind")?
        .unwrap()
        .extract::<String>()
        .map_err(|_| PyTypeError::new_err("objective kind must be a string"))?;
    if kind != "skew-kl" {
        return Err(PyValueError::new_err(format!(
            "objective dictionary kind must be 'skew-kl'; got '{kind}'"
        )));
    }
    let weight_value = dict.get_item("weight")?.unwrap();
    if weight_value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "skew-KL weight must be a real number, not bool",
        ));
    }
    let real_type = py.import("numbers")?.getattr("Real")?;
    if !weight_value.is_instance(&real_type)? {
        return Err(PyTypeError::new_err("skew-KL weight must be a real number"));
    }
    let weight = weight_value
        .extract::<f64>()
        .map_err(|_| PyTypeError::new_err("skew-KL weight must be a real number"))?;
    let objective = SplitObjective::SkewKl { weight };
    objective.validate().map_err(PyValueError::new_err)?;
    Ok(objective)
}

/// Parse the Python `learning_rate` argument.
fn parse_learning_rate(py: Python<'_>, obj: PyObject) -> PyResult<LearningRateSchedule> {
    let bound = obj.bind(py);
    let number_type = py.import("numbers")?.getattr("Number")?;

    if bound.is_instance_of::<PyBool>() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "learning_rate must be a number or dictionary schedule, not bool",
        ));
    }

    if bound.is_instance(&number_type)? {
        let v = bound.extract::<f64>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "learning_rate must be a number or dictionary schedule",
            )
        })?;
        let schedule = LearningRateSchedule::Fixed { rate: v };
        schedule
            .validate()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        return Ok(schedule);
    }

    let dict = bound.downcast::<PyDict>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "learning_rate must be a number or dictionary schedule",
        )
    })?;
    let kind_value = dict.get_item("kind")?.ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(
            "learning_rate dictionary must contain the key 'kind'",
        )
    })?;
    let kind = kind_value.extract::<String>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err("learning_rate kind must be a string")
    })?;

    let expected_keys: &[&str] = match kind.as_str() {
        "cosine" => &["kind", "initial", "final"],
        "exponential" => &["kind", "initial", "decay"],
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "learning_rate kind must be 'cosine' or 'exponential'; got '{kind}'"
            )));
        }
    };
    let mut actual_keys = dict
        .keys()
        .iter()
        .map(|key| {
            key.extract::<String>().map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(
                    "learning_rate dictionary keys must be strings",
                )
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    actual_keys.sort();
    let mut expected_keys_sorted = expected_keys.to_vec();
    expected_keys_sorted.sort();
    if actual_keys != expected_keys_sorted {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "learning_rate {kind} schedule requires exactly keys {expected_keys_sorted:?}; got {actual_keys:?}"
        )));
    }

    let extract_number = |key: &str| -> PyResult<f64> {
        let value = dict
            .get_item(key)?
            .expect("key presence was checked against the exact key set");
        if value.is_instance_of::<PyBool>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "learning_rate {key} must be a number, not bool"
            )));
        }
        if !value.is_instance(&number_type)? {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "learning_rate {key} must be a number"
            )));
        }
        value.extract::<f64>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(format!("learning_rate {key} must be a number"))
        })
    };

    let initial = extract_number("initial")?;
    let schedule = match kind.as_str() {
        "cosine" => LearningRateSchedule::Cosine {
            initial,
            final_rate: extract_number("final")?,
        },
        "exponential" => LearningRateSchedule::Exponential {
            initial,
            decay: extract_number("decay")?,
        },
        _ => unreachable!("learning_rate kind was validated above"),
    };
    schedule
        .validate()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(schedule)
}

fn parse_max_bins(name: &str, value: i64) -> PyResult<usize> {
    let value = usize::try_from(value).map_err(|_| {
        PyValueError::new_err(format!("{name} must be in [2, {}], got {value}", u16::MAX))
    })?;
    partition_tree::validate_max_bins(name, value).map_err(PyValueError::new_err)?;
    Ok(value)
}

fn parse_split_selection(value: &str) -> PyResult<partition_tree::SplitSelection> {
    match value {
        "max_gain" => Ok(partition_tree::SplitSelection::MaxGain),
        "uniform" => Ok(partition_tree::SplitSelection::Uniform),
        other => Err(PyValueError::new_err(format!(
            "Invalid split_selection '{other}'. Supported values are 'max_gain' and 'uniform'."
        ))),
    }
}

fn split_selection_name(value: partition_tree::SplitSelection) -> &'static str {
    match value {
        partition_tree::SplitSelection::MaxGain => "max_gain",
        partition_tree::SplitSelection::Uniform => "uniform",
    }
}

fn parse_x_split_backend(value: &str) -> PyResult<partition_tree::x_split::XSplitBackend> {
    match value {
        "exact" => Ok(partition_tree::x_split::XSplitBackend::Exact),
        "histogram" => Ok(partition_tree::x_split::XSplitBackend::Histogram),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Invalid x_split_backend '{other}'. Supported values are 'exact' and 'histogram'."
        ))),
    }
}

/// Convert a single `FittedNode` (by arena index) into a Python dict.
fn fitted_node_to_dict<'py>(
    py: Python<'py>,
    idx: usize,
    node: &partition_tree::FittedNode,
) -> Bound<'py, PyDict> {
    let d = PyDict::new(py);
    d.set_item("node_index", idx).unwrap();
    d.set_item("is_leaf", node.is_leaf).unwrap();
    d.set_item("depth", node.depth).unwrap();
    d.set_item("parent", node.parent).unwrap();
    d.set_item("left_child", node.left_child).unwrap();
    d.set_item("right_child", node.right_child).unwrap();
    d.set_item("w_xy", node.w_xy).unwrap();
    d.set_item("w_x", node.w_x).unwrap();
    d.set_item("w_y", node.w_y).unwrap();
    d.set_item("conditional_density", node.conditional_density())
        .unwrap();

    let partitions = PyDict::new(py);
    for (name, rule) in &node.cell.rules {
        let info = PyDict::new(py);
        if let Some(ci) = rule.as_any().downcast_ref::<ContinuousInterval>() {
            info.set_item("type", "continuous").unwrap();
            info.set_item("low", ci.low).unwrap();
            info.set_item("high", ci.high).unwrap();
            info.set_item("lower_closed", ci.lower_closed).unwrap();
            info.set_item("upper_closed", ci.upper_closed).unwrap();
        } else if let Some(ii) = rule.as_any().downcast_ref::<IntegerInterval>() {
            info.set_item("type", "integer").unwrap();
            info.set_item("low", ii.low).unwrap();
            info.set_item("high", ii.high).unwrap();
        } else if let Some(qi) = rule.as_any().downcast_ref::<QuantizedContinuousInterval>() {
            info.set_item("type", "quantized_continuous").unwrap();
            info.set_item("low", qi.low()).unwrap();
            info.set_item("high", qi.high()).unwrap();
            info.set_item("resolution", qi.resolution).unwrap();
            info.set_item("lower_closed", qi.lower_closed).unwrap();
            info.set_item("upper_closed", qi.upper_closed).unwrap();
        } else if let Some(bt) = rule.as_any().downcast_ref::<BelongsTo>() {
            info.set_item("type", "categorical").unwrap();
            let cats: Vec<String> = bt
                .values
                .iter()
                .filter_map(|&i| bt.domain_names.get(i).cloned())
                .collect();
            info.set_item("categories", cats).unwrap();
        }
        partitions.set_item(name, info).unwrap();
    }
    d.set_item("partitions", partitions).unwrap();
    d
}

fn compact_rule_to_dict<'py>(
    py: Python<'py>,
    rule: &CompactRule,
    categories: &[String],
) -> PyResult<Bound<'py, PyDict>> {
    let info = PyDict::new(py);
    match rule {
        CompactRule::Continuous {
            low,
            high,
            lower_closed,
            upper_closed,
            ..
        } => {
            info.set_item("type", "continuous")?;
            info.set_item("low", low)?;
            info.set_item("high", high)?;
            info.set_item("lower_closed", lower_closed)?;
            info.set_item("upper_closed", upper_closed)?;
        }
        CompactRule::Integer { low, high, .. } => {
            info.set_item("type", "integer")?;
            info.set_item("low", low)?;
            info.set_item("high", high)?;
        }
        CompactRule::QuantizedContinuous {
            low_index,
            high_index,
            resolution,
            lower_closed,
            upper_closed,
            ..
        } => {
            info.set_item("type", "quantized_continuous")?;
            info.set_item("low", *low_index as f64 * resolution)?;
            info.set_item("high", *high_index as f64 * resolution)?;
            info.set_item("resolution", resolution)?;
            info.set_item("lower_closed", lower_closed)?;
            info.set_item("upper_closed", upper_closed)?;
        }
        CompactRule::Categorical { accepted, .. } => {
            info.set_item("type", "categorical")?;
            let names = accepted
                .iter()
                .filter_map(|id| usize::try_from(*id).ok())
                .filter_map(|index| categories.get(index).cloned())
                .collect::<Vec<_>>();
            info.set_item("categories", names)?;
        }
    }
    Ok(info)
}

fn compact_partitions_to_dict<'py>(
    py: Python<'py>,
    predictor: &PartitionTreePredictor,
    constraints: &[(u32, CompactRule)],
) -> PyResult<Bound<'py, PyDict>> {
    let partitions = PyDict::new(py);
    for (axis, rule) in constraints {
        let spec = predictor.schema().axis(*axis).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "compact inspection axis {axis} is out of bounds"
            ))
        })?;
        partitions.set_item(
            &spec.name,
            compact_rule_to_dict(py, rule, &spec.categories)?,
        )?;
    }
    Ok(partitions)
}

fn compact_research_node_to_dict<'py>(
    py: Python<'py>,
    predictor: &PartitionTreePredictor,
    node: &ResearchNode,
) -> PyResult<Bound<'py, PyDict>> {
    let index = usize::try_from(node.node_id).map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("compact node ID cannot be indexed")
    })?;
    let topology = predictor.tree().nodes().get(index).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("compact node {index} is out of bounds"))
    })?;
    let (is_leaf, left, right) = match topology {
        CompactNode::Split { left, right, .. } => (
            false,
            Some(usize::try_from(*left).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("left child ID cannot be indexed")
            })?),
            Some(usize::try_from(*right).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("right child ID cannot be indexed")
            })?),
        ),
        CompactNode::Leaf { .. } => (true, None, None),
    };

    let dict = PyDict::new(py);
    dict.set_item("node_index", index)?;
    dict.set_item("is_leaf", is_leaf)?;
    dict.set_item("depth", node.depth)?;
    dict.set_item("parent", node.parent.map(|id| id as usize))?;
    dict.set_item("left_child", left)?;
    dict.set_item("right_child", right)?;
    dict.set_item("w_xy", node.w_xy)?;
    dict.set_item("w_x", node.w_x)?;
    dict.set_item("w_y", node.w_y)?;
    dict.set_item(
        "conditional_density",
        node.conditional_density(predictor.schema())
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
    )?;
    dict.set_item(
        "partitions",
        compact_partitions_to_dict(py, predictor, node.path_constraints())?,
    )?;
    Ok(dict)
}

fn compact_split_history_to_object(
    py: Python<'_>,
    records: &[partition_tree::SplitRecord],
) -> PyResult<PyObject> {
    let records = records
        .iter()
        .map(|record| -> PyResult<PyObject> {
            let dict = PyDict::new(py);
            dict.set_item("parent_index", record.parent_index)?;
            dict.set_item("col_name", &record.col_name)?;
            dict.set_item("split_kind", record.split_kind.to_string())?;
            dict.set_item("gain", record.gain)?;
            dict.set_item("left_child_index", record.left_child_index)?;
            dict.set_item("right_child_index", record.right_child_index)?;
            Ok(dict.into())
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, records)?.into())
}

fn artifact_save_error(error: SaveError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn artifact_load_error(error: LoadError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn model_kind_name(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::PartitionTree => "partition_tree",
        ModelKind::PartitionForest => "partition_forest",
        ModelKind::BalancingPartitionTree => "balancing_partition_tree",
        ModelKind::BalancingPartitionForest => "balancing_partition_forest",
        ModelKind::FlowPartitionTree => "flow_partition_tree",
    }
}

fn encoding_name(encoding: Encoding) -> &'static str {
    match encoding {
        Encoding::Bincode1FixintLittleEndian => "bincode1_fixint_little_endian",
    }
}

fn compression_name(compression: Compression) -> &'static str {
    match compression {
        Compression::None => "none",
        Compression::Zstd3 => "zstd3",
    }
}

fn artifact_options(profile: &str) -> PyResult<ArtifactOptions> {
    match profile {
        "production" => Ok(ArtifactOptions::production()),
        "research" => Ok(ArtifactOptions::research()),
        _ => Err(PyValueError::new_err(
            "profile must be 'production' or 'research'",
        )),
    }
}

fn artifact_profile_name(profile: ArtifactProfile) -> &'static str {
    match profile {
        ArtifactProfile::Production => "production",
        ArtifactProfile::Research => "research",
    }
}

fn artifact_metadata_to_object(py: Python<'_>, bytes: &[u8]) -> PyResult<PyObject> {
    let metadata = ArtifactMetadata::inspect(bytes).map_err(artifact_load_error)?;
    let result = PyDict::new(py);
    result.set_item("container_version", metadata.container_version)?;
    result.set_item("model_kind", model_kind_name(metadata.model_kind))?;
    result.set_item("model_schema_version", metadata.model_schema_version)?;
    result.set_item("encoding", encoding_name(metadata.encoding))?;
    result.set_item("compression", compression_name(metadata.compression))?;
    result.set_item("profile", artifact_profile_name(metadata.profile))?;
    result.set_item("encoded_len", metadata.encoded_len)?;
    result.set_item("decoded_len", metadata.decoded_len)?;
    result.set_item("checksum", metadata.checksum)?;
    Ok(result.into())
}

fn research_inspection_error(error: ResearchDiagnosticsError, subject: &str) -> PyErr {
    match error {
        ResearchDiagnosticsError::NotFitted => {
            pyo3::exceptions::PyRuntimeError::new_err(error.to_string())
        }
        ResearchDiagnosticsError::ResearchDiagnosticsUnavailable => {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "{subject} was not persisted in this production artifact"
            ))
        }
    }
}

fn fitted_features(schema: &partition_tree::predict::PredictionSchema) -> Vec<String> {
    schema
        .axes()
        .iter()
        .filter(|axis| axis.role == partition_tree::predict::AxisRole::Feature)
        .map(|axis| axis.name.clone())
        .collect()
}

fn balancing_feature_names(schema: Option<&[(String, LogicalDType)]>) -> PyResult<Vec<String>> {
    let schema = schema.ok_or_else(|| PyValueError::new_err("Model is not fitted"))?;
    Ok(schema
        .iter()
        .map(|(name, _)| name)
        .filter(|name| !name.starts_with(partition_tree::conf::TARGET_PREFIX))
        .cloned()
        .collect())
}

fn reference_prediction(
    py: Python<'_>,
    model: &(impl partition_tree::predict::MarginalPredict + Sync),
    x: &Bound<'_, PyAny>,
    over: Vec<String>,
    reference: &Bound<'_, PyAny>,
    weights: Option<Vec<f64>>,
) -> PyResult<PyConditionalDistributions> {
    let x = frame::PyPTFrame::from_data(x)?;
    let reference = frame::PyPTFrame::from_data(reference)?;
    py.allow_threads(|| {
        model.predict_marginal_with_reference(&x.inner, &over, &reference.inner, weights.as_deref())
    })
    .map(PyConditionalDistributions::from)
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyclass(module = "pyo3_partition_tree")]
pub struct PyPartitionTree {
    inner: PartitionTree,
}

#[pymethods]
impl PyPartitionTree {
    #[classattr]
    fn capabilities(py: Python<'_>) -> PyResult<PyEstimatorCapabilities> {
        capabilities::<PartitionTree>(py)
    }

    #[staticmethod]
    fn supports(form: PyOutcomeForm) -> bool {
        supports::<PartitionTree>(form)
    }

    #[staticmethod]
    #[pyo3(signature = (frame, *, role="target"))]
    fn _validate_outcomes(frame: &frame::PyPTFrame, role: &str) -> PyResult<()> {
        validate_outcomes::<PartitionTree>(frame, role)
    }

    #[getter]
    fn split_selection(&self) -> &'static str {
        split_selection_name(self.inner.params().split_selection)
    }

    #[setter]
    fn set_split_selection(&mut self, value: &str) -> PyResult<()> {
        let selection = parse_split_selection(value)?;
        self.inner.set_split_selection(selection);
        Ok(())
    }

    /// Export a canonical model artifact shared with Rust services.
    #[pyo3(signature = (profile="production"))]
    pub fn to_bytes<'py>(&self, py: Python<'py>, profile: &str) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .to_bytes(artifact_options(profile)?)
            .map_err(artifact_save_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Load a canonical Partition Tree artifact.
    #[staticmethod]
    pub fn from_bytes(state: &Bound<'_, PyBytes>) -> PyResult<Self> {
        let inner = PartitionTree::from_bytes(state.as_bytes(), LoadOptions::default())
            .map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    /// Save the standalone artifact for deployment in Python or Rust.
    #[pyo3(signature = (path, profile="production"))]
    pub fn save(&self, path: std::path::PathBuf, profile: &str) -> PyResult<()> {
        self.inner
            .save(path, artifact_options(profile)?)
            .map_err(artifact_save_error)
    }

    #[staticmethod]
    pub fn load(path: std::path::PathBuf) -> PyResult<Self> {
        let inner =
            PartitionTree::load(path, LoadOptions::default()).map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    /// Describe the canonical Production artifact returned by `to_bytes`.
    pub fn artifact_metadata(&self, py: Python<'_>) -> PyResult<PyObject> {
        let bytes = self
            .inner
            .to_bytes(ArtifactOptions::production())
            .map_err(artifact_save_error)?;
        artifact_metadata_to_object(py, &bytes)
    }

    /// Serialize the tree state for pickling as a canonical production artifact.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.to_bytes(py, "production")
    }

    /// Deserialize the production artifact from pickle state.
    pub fn __setstate__(&mut self, state: &Bound<'_, PyBytes>) -> PyResult<()> {
        *self = Self::from_bytes(state)?;
        Ok(())
    }

    #[new]
    #[pyo3(signature = (
        max_leaves = usize::MAX,
        boundaries_expansion_factor = 0.1,
        min_samples_xy = 0.0,
        min_samples_x = 1.0,
        min_samples_y = 1.0,
        min_gain = 0.0,
        min_volume_fraction = 0.0,
        max_depth = usize::MAX,
        min_samples_split = 2.0,
        row_subsampling_per_tree = None,
        row_subsampling_per_tree_with_replacement = true,
        col_subsample_per_node = None,
        max_candidate_split_points = None,
        x_split_backend = "histogram".to_string(),
        x_max_bins = 256,
        loss = None,
        seed = None,
        dtype_overrides = None,
        max_x_splits = None,
        max_y_splits = None,
        n_jobs = None,
        split_selection="max_gain",
        leaf_smoothing_lambda=0.0,
    ))]
    pub fn new(
        py: Python<'_>,
        max_leaves: usize,
        boundaries_expansion_factor: f64,
        min_samples_xy: f64,
        min_samples_x: f64,
        min_samples_y: f64,
        min_gain: f64,
        min_volume_fraction: f64,
        max_depth: usize,
        min_samples_split: f64,
        row_subsampling_per_tree: Option<f64>,
        row_subsampling_per_tree_with_replacement: bool,
        col_subsample_per_node: Option<f64>,
        max_candidate_split_points: Option<usize>,
        x_split_backend: String,
        x_max_bins: i64,
        loss: Option<String>,
        seed: Option<u64>,
        dtype_overrides: Option<Py<PyDict>>,
        max_x_splits: Option<usize>,
        max_y_splits: Option<usize>,
        n_jobs: Option<i64>,
        split_selection: &str,
        leaf_smoothing_lambda: f64,
    ) -> PyResult<Self> {
        let x_split_backend = parse_x_split_backend(&x_split_backend)?;
        let x_max_bins = parse_max_bins("x_max_bins", x_max_bins)?;
        let loss_obj = parse_loss(loss)?;
        let dtype_overrides = parse_dtype_overrides(py, dtype_overrides)?;

        let mut inner = PartitionTree::new(
            max_leaves,
            boundaries_expansion_factor,
            min_samples_xy,
            min_samples_x,
            min_samples_y,
            min_gain,
            min_volume_fraction,
            max_depth,
            min_samples_split,
            row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement,
            col_subsample_per_node,
            loss_obj,
            seed,
            dtype_overrides,
        );
        inner.params_mut().max_candidate_split_points = max_candidate_split_points;
        inner.params_mut().x_split_backend = x_split_backend;
        inner.params_mut().x_max_bins = x_max_bins;
        partition_tree::loss::validate_leaf_smoothing(leaf_smoothing_lambda)
            .map_err(PyValueError::new_err)?;
        inner.params_mut().leaf_smoothing_lambda = leaf_smoothing_lambda;
        inner.set_split_selection(parse_split_selection(split_selection)?);
        inner.params_mut().max_x_splits = max_x_splits;
        inner.params_mut().max_y_splits = max_y_splits;
        inner.params_mut().n_jobs = partition_tree::parallelism::WorkerBudget::new(n_jobs)
            .map_err(PyValueError::new_err)?;

        Ok(Self { inner })
    }

    #[pyo3(signature = (x, y, sample_weights=None))]
    pub fn fit(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        sample_weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        let weights = native_sample_weights(sample_weights)?;
        self.inner = py
            .allow_threads(|| self.inner.fit(&x.inner, &y.inner, weights.as_deref()))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(())
    }

    fn fitted_feature_names(&self) -> PyResult<Vec<String>> {
        Ok(fitted_features(
            self.inner
                .fitted_predictor()
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .schema(),
        ))
    }

    pub fn predict(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<frame::PyPTFrame> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict(&x.inner))
            .map(frame::PyPTFrame::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn predict_distribution(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyConditionalDistributions> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_distribution(&x.inner))
            .map(PyConditionalDistributions::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Predict from reachable leaves or from a weighted reference population.
    #[pyo3(signature = (x, *, over, reference=None, reference_sample_weights=None))]
    fn predict_marginal(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        over: Vec<String>,
        reference: Option<&Bound<'_, PyAny>>,
        reference_sample_weights: Option<Vec<f64>>,
    ) -> PyResult<PyConditionalDistributions> {
        if let Some(reference) = reference {
            return reference_prediction(
                py,
                &self.inner,
                x,
                over,
                reference,
                reference_sample_weights,
            );
        }
        if reference_sample_weights.is_some() {
            return Err(PyValueError::new_err(
                "reference_sample_weights requires a reference",
            ));
        }
        let features = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_marginal(&features.inner, &over))
            .map(PyConditionalDistributions::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (x, *, over))]
    fn _predict_proba_marginal(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        over: Vec<String>,
    ) -> PyResult<Vec<PyPiecewiseDistribution>> {
        let features = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_proba_marginal(&features.inner, &over))
            .map(|laws| {
                laws.into_iter()
                    .map(PyPiecewiseDistribution::from)
                    .collect()
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (x, *, over))]
    fn _predict_marginal_interval_batch(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        over: Vec<String>,
    ) -> PyResult<PyIntervalBatch> {
        let features = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| {
            partition_tree::predict::IntervalBatch::from_distributions(
                self.inner.predict_proba_marginal(&features.inner, &over)?,
                false,
            )
        })
        .map(PyIntervalBatch)
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn predict_density(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.predict_density(&x.inner, &y.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn predict_interval_batch(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyIntervalBatch> {
        self._predict_marginal_interval_batch(py, x, Vec::new())
    }

    pub fn predict_proba(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyPiecewiseDistribution>> {
        self._predict_proba_marginal(py, x, Vec::new())
    }

    /// Leaf indices reachable from the supplied feature columns.
    pub fn apply_x(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.apply_x(&x.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Leaf indices for each row's joint (x, y) position. Returns one list of
    /// leaf node indices per row — a single entry unless a feature column the
    /// tree splits on is missing from `x`.
    pub fn apply_xy(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<usize>>> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.apply_xy(&x.inner, &y.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Get detailed information about all leaves in the tree.
    /// Returns a list of dictionaries, one per leaf, containing:
    /// - leaf_index: index of the leaf node
    /// - depth: depth of the leaf in the tree
    /// - w_xy: joint weight
    /// - w_x: feature weight
    /// - w_y: target weight
    /// - conditional_density: estimated density
    /// - target_volume: target-space volume
    /// - partitions: dict mapping column names to their partition info
    pub fn get_leaves_info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let leaves_info = self
            .inner
            .leaves_info()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

        let state = self
            .inner
            .fitted_state()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Model is not fitted"))?;
        let paths = state
            .predictor()
            .leaf_path_constraints()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if leaves_info.len() != paths.len() {
            return Err(PyValueError::new_err(format!(
                "compact leaf inspection returned {} leaves but {} paths",
                leaves_info.len(),
                paths.len()
            )));
        }

        let py_leaves: Vec<PyObject> = leaves_info
            .into_iter()
            .zip(paths)
            .map(|(leaf, (node_id, constraints))| -> PyResult<PyObject> {
                if usize::try_from(node_id).ok() != Some(leaf.index) {
                    return Err(PyValueError::new_err(
                        "compact leaf inspection order does not match arena node order",
                    ));
                }
                let leaf_dict = PyDict::new(py);
                leaf_dict.set_item("leaf_index", leaf.index)?;
                leaf_dict.set_item("depth", leaf.depth)?;
                leaf_dict.set_item("w_xy", leaf.w_xy)?;
                leaf_dict.set_item("w_x", leaf.w_x)?;
                leaf_dict.set_item("w_y", leaf.w_y)?;
                leaf_dict.set_item("conditional_density", leaf.conditional_density)?;
                leaf_dict.set_item("target_volume", leaf.target_volume)?;
                leaf_dict.set_item(
                    "partitions",
                    compact_partitions_to_dict(py, state.predictor(), &constraints)?,
                )?;
                Ok(leaf_dict.into())
            })
            .collect::<PyResult<_>>()?;

        Ok(PyList::new(py, py_leaves)?.into())
    }

    /// Get information about every node in the fitted tree.
    ///
    /// Returns a list of dicts (length = total nodes), one per node in
    /// arena order. Each dict contains: node_index, is_leaf, depth,
    /// parent, left_child, right_child, w_xy, w_x, w_y,
    /// conditional_density, partitions.
    pub fn get_nodes_info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let state = self
            .inner
            .fitted_state()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Model is not fitted"))?;
        let research = state
            .research_diagnostics()
            .map_err(|error| research_inspection_error(error, "node information"))?;

        let nodes: Vec<PyObject> = research
            .nodes()
            .iter()
            .map(|node| compact_research_node_to_dict(py, state.predictor(), node).map(Into::into))
            .collect::<PyResult<_>>()?;

        Ok(PyList::new(py, nodes)?.into())
    }

    /// Get the split history of the fitted tree.
    ///
    /// Returns a list of dicts, one per split, in best-first order.
    /// Each dict contains: parent_index, col_name, split_kind, gain,
    /// left_child_index, right_child_index.
    pub fn get_split_history(&self, py: Python<'_>) -> PyResult<PyObject> {
        let records = self
            .inner
            .get_split_history()
            .map_err(|error| research_inspection_error(error, "split history"))?;
        compact_split_history_to_object(py, records)
    }

    /// Compute feature importances based on cumulative gain from all splits.
    ///
    /// Parameters
    /// ----------
    /// normalize : bool, default True
    ///     If True, normalize importances to sum to 1.0.
    ///
    /// Returns
    /// -------
    /// dict
    ///     Dictionary mapping feature names to their importance scores.
    #[pyo3(signature = (normalize = true))]
    pub fn get_feature_importances(&self, normalize: bool) -> PyResult<HashMap<String, f64>> {
        self.inner
            .feature_importances(normalize)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }
}

#[pyclass(module = "pyo3_partition_tree")]
pub struct PyPartitionForest {
    inner: PartitionForest,
}

#[pymethods]
impl PyPartitionForest {
    #[classattr]
    fn capabilities(py: Python<'_>) -> PyResult<PyEstimatorCapabilities> {
        capabilities::<PartitionForest>(py)
    }

    #[staticmethod]
    fn supports(form: PyOutcomeForm) -> bool {
        supports::<PartitionForest>(form)
    }

    #[staticmethod]
    #[pyo3(signature = (frame, *, role="target"))]
    fn _validate_outcomes(frame: &frame::PyPTFrame, role: &str) -> PyResult<()> {
        validate_outcomes::<PartitionForest>(frame, role)
    }

    #[getter]
    fn split_selection(&self) -> &'static str {
        split_selection_name(self.inner.params().split_selection)
    }

    #[setter]
    fn set_split_selection(&mut self, value: &str) -> PyResult<()> {
        let selection = parse_split_selection(value)?;
        self.inner.set_split_selection(selection);
        Ok(())
    }

    /// Export a canonical model artifact shared with Rust services.
    #[pyo3(signature = (profile="production"))]
    pub fn to_bytes<'py>(&self, py: Python<'py>, profile: &str) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .to_bytes(artifact_options(profile)?)
            .map_err(artifact_save_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Load a canonical Partition Forest artifact.
    #[staticmethod]
    pub fn from_bytes(state: &Bound<'_, PyBytes>) -> PyResult<Self> {
        let inner = PartitionForest::from_bytes(state.as_bytes(), LoadOptions::default())
            .map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    /// Save the standalone artifact for deployment in Python or Rust.
    #[pyo3(signature = (path, profile="production"))]
    pub fn save(&self, path: std::path::PathBuf, profile: &str) -> PyResult<()> {
        self.inner
            .save(path, artifact_options(profile)?)
            .map_err(artifact_save_error)
    }

    #[staticmethod]
    pub fn load(path: std::path::PathBuf) -> PyResult<Self> {
        let inner =
            PartitionForest::load(path, LoadOptions::default()).map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    /// Describe the canonical Production artifact returned by `to_bytes`.
    pub fn artifact_metadata(&self, py: Python<'_>) -> PyResult<PyObject> {
        let bytes = self
            .inner
            .to_bytes(ArtifactOptions::production())
            .map_err(artifact_save_error)?;
        artifact_metadata_to_object(py, &bytes)
    }

    /// Serialize the forest state for pickling as a canonical production artifact.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.to_bytes(py, "production")
    }

    /// Deserialize the production artifact from pickle state.
    pub fn __setstate__(&mut self, state: &Bound<'_, PyBytes>) -> PyResult<()> {
        *self = Self::from_bytes(state)?;
        Ok(())
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        n_estimators = 100,
        max_leaves = usize::MAX,
        boundaries_expansion_factor = 0.1,
        min_samples_xy = 0.0,
        min_samples_x = 1.0,
        min_samples_y = 1.0,
        min_gain = 0.0,
        min_volume_fraction = 0.0,
        max_depth = usize::MAX,
        min_samples_split = 2.0,
        row_subsampling_per_tree = None,
        row_subsampling_per_tree_with_replacement = true,
        col_subsample_per_node = None,
        max_candidate_split_points = None,
        x_split_backend = "histogram".to_string(),
        x_max_bins = 256,
        loss = None,
        seed = None,
        dtype_overrides = None,
        max_x_splits = None,
        max_y_splits = None,
        n_jobs = None,
        split_selection="max_gain",
        leaf_smoothing_lambda=0.0,
    ))]
    pub fn new(
        py: Python<'_>,
        n_estimators: usize,
        max_leaves: usize,
        boundaries_expansion_factor: f64,
        min_samples_xy: f64,
        min_samples_x: f64,
        min_samples_y: f64,
        min_gain: f64,
        min_volume_fraction: f64,
        max_depth: usize,
        min_samples_split: f64,
        row_subsampling_per_tree: Option<f64>,
        row_subsampling_per_tree_with_replacement: bool,
        col_subsample_per_node: Option<f64>,
        max_candidate_split_points: Option<usize>,
        x_split_backend: String,
        x_max_bins: i64,
        loss: Option<String>,
        seed: Option<usize>,
        dtype_overrides: Option<Py<PyDict>>,
        max_x_splits: Option<usize>,
        max_y_splits: Option<usize>,
        n_jobs: Option<i64>,
        split_selection: &str,
        leaf_smoothing_lambda: f64,
    ) -> PyResult<Self> {
        let x_split_backend = parse_x_split_backend(&x_split_backend)?;
        let x_max_bins = parse_max_bins("x_max_bins", x_max_bins)?;
        let loss_obj = parse_loss(loss)?;
        let dtype_overrides = parse_dtype_overrides(py, dtype_overrides)?;

        let mut inner = PartitionForest::new(
            n_estimators,
            max_leaves,
            boundaries_expansion_factor,
            min_samples_xy,
            min_samples_x,
            min_samples_y,
            min_gain,
            min_volume_fraction,
            max_depth,
            min_samples_split,
            row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement,
            col_subsample_per_node,
            loss_obj,
            seed,
            dtype_overrides,
        );
        inner.params_mut().max_candidate_split_points = max_candidate_split_points;
        inner.params_mut().x_split_backend = x_split_backend;
        inner.params_mut().x_max_bins = x_max_bins;
        partition_tree::loss::validate_leaf_smoothing(leaf_smoothing_lambda)
            .map_err(PyValueError::new_err)?;
        inner.params_mut().leaf_smoothing_lambda = leaf_smoothing_lambda;
        inner.set_split_selection(parse_split_selection(split_selection)?);
        inner.params_mut().max_x_splits = max_x_splits;
        inner.params_mut().max_y_splits = max_y_splits;
        inner.params_mut().n_jobs = partition_tree::parallelism::WorkerBudget::new(n_jobs)
            .map_err(PyValueError::new_err)?;

        Ok(Self { inner })
    }

    #[pyo3(signature = (x, y, sample_weights=None))]
    pub fn fit(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        sample_weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        let weights = native_sample_weights(sample_weights)?;
        self.inner = py
            .allow_threads(|| self.inner.fit(&x.inner, &y.inner, weights.as_deref()))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(())
    }

    fn fitted_feature_names(&self) -> PyResult<Vec<String>> {
        Ok(fitted_features(
            self.inner
                .fitted_state()
                .ok_or_else(|| PyValueError::new_err("Model is not fitted"))?
                .schema(),
        ))
    }

    pub fn predict(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<frame::PyPTFrame> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict(&x.inner))
            .map(frame::PyPTFrame::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn predict_distribution(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyConditionalDistributions> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_distribution(&x.inner))
            .map(PyConditionalDistributions::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Predict from reachable leaves or from a weighted reference population.
    #[pyo3(signature = (x, *, over, reference=None, reference_sample_weights=None))]
    fn predict_marginal(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        over: Vec<String>,
        reference: Option<&Bound<'_, PyAny>>,
        reference_sample_weights: Option<Vec<f64>>,
    ) -> PyResult<PyConditionalDistributions> {
        if let Some(reference) = reference {
            return reference_prediction(
                py,
                &self.inner,
                x,
                over,
                reference,
                reference_sample_weights,
            );
        }
        if reference_sample_weights.is_some() {
            return Err(PyValueError::new_err(
                "reference_sample_weights requires a reference",
            ));
        }
        let features = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_marginal(&features.inner, &over))
            .map(PyConditionalDistributions::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (x, *, over))]
    fn _predict_proba_marginal(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        over: Vec<String>,
    ) -> PyResult<Vec<PyPiecewiseDistribution>> {
        let features = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_proba_marginal(&features.inner, &over))
            .map(|laws| {
                laws.into_iter()
                    .map(PyPiecewiseDistribution::from)
                    .collect()
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (x, *, over))]
    fn _predict_marginal_interval_batch(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        over: Vec<String>,
    ) -> PyResult<PyIntervalBatch> {
        let features = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| {
            partition_tree::predict::IntervalBatch::from_merged(
                self.inner
                    .predict_proba_merged_segments_marginal(&features.inner, &over)?,
            )
        })
        .map(PyIntervalBatch)
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn predict_density(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.predict_density(&x.inner, &y.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn predict_interval_batch(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyIntervalBatch> {
        self._predict_marginal_interval_batch(py, x, Vec::new())
    }

    pub fn predict_proba(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyPiecewiseDistribution>> {
        self._predict_proba_marginal(py, x, Vec::new())
    }

    pub fn predict_trees_proba(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<PyPiecewiseDistribution>>> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_trees_proba(&x.inner))
            .map(|members| {
                members
                    .into_iter()
                    .map(|member| {
                        member
                            .into_iter()
                            .map(PyPiecewiseDistribution::from)
                            .collect()
                    })
                    .collect()
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Predict merged piecewise-constant segments for all samples.
    ///
    /// Returns a 4-tuple ``(densities, lows, highs, offsets)`` of Python lists.
    /// For sample ``i``, the segments occupy indices ``offsets[i]..offsets[i+1]``
    /// in the flat arrays.
    /// Representable quantized targets use physically scaled intervals;
    /// incoherent physical bounds raise ``ValueError`` before offsets are
    /// returned.
    pub fn predict_proba_merged_segments(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>)> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| {
            self.inner
                .predict_proba_merged_segments_marginal(&x.inner, &[])
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Get information about every node for each tree in the forest.
    ///
    /// Returns a list of lists of dicts — one inner list per tree.
    /// Each dict has the same schema as `PyPartitionTree.get_nodes_info`.
    pub fn get_nodes_info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let state = self
            .inner
            .fitted_state()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Model is not fitted"))?;

        let all_trees: Vec<PyObject> = state
            .members()
            .iter()
            .map(|member| -> PyResult<PyObject> {
                let research = member
                    .research_diagnostics()
                    .map_err(|error| research_inspection_error(error, "node information"))?;
                let nodes: Vec<PyObject> = research
                    .nodes()
                    .iter()
                    .map(|node| {
                        compact_research_node_to_dict(py, member.predictor(), node).map(Into::into)
                    })
                    .collect::<PyResult<_>>()?;
                Ok(PyList::new(py, nodes)?.into())
            })
            .collect::<PyResult<_>>()?;

        Ok(PyList::new(py, all_trees)?.into())
    }

    /// Get the split history for each tree in the forest.
    ///
    /// Returns a list of lists of dicts — one inner list per tree.
    /// Each dict contains: parent_index, col_name, split_kind, gain,
    /// left_child_index, right_child_index.
    pub fn get_split_history(&self, py: Python<'_>) -> PyResult<PyObject> {
        let state = self
            .inner
            .fitted_state()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Model is not fitted"))?;

        let all_trees: Vec<PyObject> = state
            .members()
            .iter()
            .map(|member| -> PyResult<PyObject> {
                let records = member
                    .research_diagnostics()
                    .map_err(|error| research_inspection_error(error, "split history"))?
                    .split_history();
                compact_split_history_to_object(py, records)
            })
            .collect::<PyResult<_>>()?;

        Ok(PyList::new(py, all_trees)?.into())
    }

    /// Compute feature importances aggregated across all trees.
    #[pyo3(signature = (normalize = true))]
    pub fn get_feature_importances(&self, normalize: bool) -> PyResult<HashMap<String, f64>> {
        self.inner
            .feature_importances(normalize)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Member-major, row-major leaf indices reachable by each row's features
    /// alone, for any target value.
    pub fn apply_x(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Vec<usize>>>> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.apply_x(&x.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Member-major, row-major leaf indices for each row's joint (x, y) position.
    pub fn apply_xy(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<Vec<usize>>>> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.apply_xy(&x.inner, &y.inner))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

fn native_sample_weights(input: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    use arrow_array::{Array, Float64Array};
    input
        .map(|values| {
            if values.is_instance_of::<frame::PyPTFrame>()
                || values.hasattr("columns")?
                || values.hasattr("schema")?
            {
                let frame = frame::PyPTFrame::from_data(values)?;
                if frame.inner.width() != 1 {
                    return Err(PyValueError::new_err(
                        "expected one numeric sample_weights column",
                    ));
                }
                let data = frame.inner.batch().column(0);
                if !data.data_type().is_numeric() || data.null_count() != 0 {
                    return Err(PyValueError::new_err(
                        "sample weights must be numeric and must not contain nulls",
                    ));
                }
                let data = arrow_cast::cast(data, &arrow_schema::DataType::Float64)
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                return Ok(data
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
                    .values()
                    .to_vec());
            }
            values
                .extract::<Vec<Option<f64>>>()?
                .into_iter()
                .map(|value| {
                    value.ok_or_else(|| {
                        PyValueError::new_err("sample weights must not contain nulls")
                    })
                })
                .collect()
        })
        .transpose()
}

fn split_history_to_object(py: Python<'_>, tree: &partition_tree::Tree) -> PyResult<PyObject> {
    let records: Vec<PyObject> = tree
        .split_history
        .iter()
        .map(|record| {
            let dict = PyDict::new(py);
            dict.set_item("parent_index", record.parent_index).unwrap();
            dict.set_item("col_name", &record.col_name).unwrap();
            dict.set_item("split_kind", record.split_kind.to_string())
                .unwrap();
            dict.set_item("gain", record.gain).unwrap();
            dict.set_item("left_child_index", record.left_child_index)
                .unwrap();
            dict.set_item("right_child_index", record.right_child_index)
                .unwrap();
            dict.into()
        })
        .collect();
    Ok(PyList::new(py, records)?.into())
}

fn tree_nodes_to_object(py: Python<'_>, tree: &partition_tree::Tree) -> PyResult<PyObject> {
    let nodes: Vec<PyObject> = tree
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| fitted_node_to_dict(py, index, node).into())
        .collect();
    Ok(PyList::new(py, nodes)?.into())
}

#[pyclass(module = "pyo3_partition_tree")]
pub struct PyPiecewiseDensityRatioDistribution {
    inner: PiecewiseDensityRatioDistribution,
}

#[pymethods]
impl PyPiecewiseDensityRatioDistribution {
    pub fn n_cells(&self) -> usize {
        self.inner.n_cells()
    }

    pub fn normalization_constant(&self) -> f64 {
        self.inner.normalization_constant()
    }

    pub fn reference_integral(&self) -> f64 {
        self.inner.reference_integral()
    }

    pub fn mean(&self) -> HashMap<String, Vec<f64>> {
        self.inner.mean_vector()
    }

    pub fn category_probabilities(&self) -> HashMap<String, Vec<f64>> {
        self.inner.category_probabilities()
    }

    pub fn cells(&self, py: Python<'_>) -> PyResult<PyObject> {
        let cells: Vec<PyObject> = self
            .inner
            .cells()
            .iter()
            .map(|cell| {
                let dict = PyDict::new(py);
                dict.set_item("conditional_mass", cell.conditional_mass)
                    .unwrap();
                dict.set_item("reference_mass", cell.reference.mass)
                    .unwrap();
                dict.set_item("mixture_weight", cell.mixture_weight)
                    .unwrap();
                dict.set_item("normalized_ratio", cell.normalized_ratio())
                    .unwrap();
                dict.set_item(
                    "reference_numeric_first_moments",
                    &cell.reference.numeric_first_moments,
                )
                .unwrap();
                dict.set_item(
                    "reference_categorical_masses",
                    &cell.reference.categorical_masses,
                )
                .unwrap();

                let partitions = PyDict::new(py);
                for (name, rule) in &cell.target_rules {
                    let info = PyDict::new(py);
                    if let Some(interval) = rule.as_any().downcast_ref::<ContinuousInterval>() {
                        info.set_item("type", "continuous").unwrap();
                        info.set_item("low", interval.low).unwrap();
                        info.set_item("high", interval.high).unwrap();
                        info.set_item("lower_closed", interval.lower_closed)
                            .unwrap();
                        info.set_item("upper_closed", interval.upper_closed)
                            .unwrap();
                    } else if let Some(interval) = rule.as_any().downcast_ref::<IntegerInterval>() {
                        info.set_item("type", "integer").unwrap();
                        info.set_item("low", interval.low).unwrap();
                        info.set_item("high", interval.high).unwrap();
                    } else if let Some(interval) =
                        rule.as_any().downcast_ref::<QuantizedContinuousInterval>()
                    {
                        info.set_item("type", "quantized_continuous").unwrap();
                        info.set_item("low", interval.low()).unwrap();
                        info.set_item("high", interval.high()).unwrap();
                        info.set_item("resolution", interval.resolution).unwrap();
                        info.set_item("lower_closed", interval.lower_closed)
                            .unwrap();
                        info.set_item("upper_closed", interval.upper_closed)
                            .unwrap();
                    } else if let Some(belongs_to) = rule.as_any().downcast_ref::<BelongsTo>() {
                        info.set_item("type", "categorical").unwrap();
                        let categories: Vec<String> = belongs_to
                            .values
                            .iter()
                            .filter_map(|index| belongs_to.domain_names.get(*index).cloned())
                            .collect();
                        info.set_item("categories", categories).unwrap();
                    }
                    partitions.set_item(name, info).unwrap();
                }
                dict.set_item("partitions", partitions).unwrap();
                dict.into()
            })
            .collect();
        Ok(PyList::new(py, cells)?.into())
    }
}

#[pyclass(module = "pyo3_partition_tree")]
pub struct PyBalancingPartitionTree {
    inner: BalancingPartitionTree,
}

#[pymethods]
impl PyBalancingPartitionTree {
    #[classattr]
    fn capabilities(py: Python<'_>) -> PyResult<PyEstimatorCapabilities> {
        capabilities::<BalancingPartitionTree>(py)
    }

    #[staticmethod]
    fn supports(form: PyOutcomeForm) -> bool {
        supports::<BalancingPartitionTree>(form)
    }

    #[staticmethod]
    #[pyo3(signature = (frame, *, role="target"))]
    fn _validate_outcomes(frame: &frame::PyPTFrame, role: &str) -> PyResult<()> {
        validate_outcomes::<BalancingPartitionTree>(frame, role)
    }

    #[getter]
    fn split_selection(&self) -> &'static str {
        split_selection_name(self.inner.split_selection)
    }

    #[setter]
    fn set_split_selection(&mut self, value: &str) -> PyResult<()> {
        let selection = parse_split_selection(value)?;
        self.inner.split_selection = selection;
        Ok(())
    }

    fn fitted_feature_names(&self) -> PyResult<Vec<String>> {
        balancing_feature_names(self.inner.schema.as_deref())
    }

    #[pyo3(signature = (profile="production"))]
    fn to_bytes<'py>(&self, py: Python<'py>, profile: &str) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .to_bytes(artifact_options(profile)?)
            .map_err(artifact_save_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[staticmethod]
    fn from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner = BalancingPartitionTree::from_bytes(state, LoadOptions::default())
            .map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (path, profile="production"))]
    fn save(&self, path: std::path::PathBuf, profile: &str) -> PyResult<()> {
        self.inner
            .save(path, artifact_options(profile)?)
            .map_err(artifact_save_error)
    }

    #[staticmethod]
    fn load(path: std::path::PathBuf) -> PyResult<Self> {
        let inner = BalancingPartitionTree::load(path, LoadOptions::default())
            .map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    fn artifact_metadata(&self, py: Python<'_>) -> PyResult<PyObject> {
        let bytes = self
            .inner
            .to_bytes(ArtifactOptions::production())
            .map_err(artifact_save_error)?;
        artifact_metadata_to_object(py, &bytes)
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.to_bytes(py, "production")
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        *self = Self::from_bytes(state)?;
        Ok(())
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        max_exploration_rounds=2, min_samples_xy=0.0,
        min_gain=0.0, max_depth=usize::MAX, row_subsampling_per_tree=None,
        row_subsampling_per_tree_with_replacement=true, col_subsample_per_node=None, max_candidate_split_points=None,
        seed=None, max_leaves=None, min_samples_x=1.0, min_samples_y=1.0,
        min_samples_split=0.0, loss=None, dtype_overrides=None,
        x_max_bins=Some(256), y_max_bins=Some(256), normalization="conditional".to_string(),
        max_x_splits=None, max_y_splits=None, n_jobs=None, split_selection="max_gain"
    ))]
    pub fn new(
        py: Python<'_>,
        max_exploration_rounds: usize,
        min_samples_xy: f64,
        min_gain: f64,
        max_depth: usize,
        row_subsampling_per_tree: Option<f64>,
        row_subsampling_per_tree_with_replacement: bool,
        col_subsample_per_node: Option<f64>,
        max_candidate_split_points: Option<usize>,
        seed: Option<u64>,
        max_leaves: Option<usize>,
        min_samples_x: f64,
        min_samples_y: f64,
        min_samples_split: f64,
        loss: Option<String>,
        dtype_overrides: Option<Py<PyDict>>,
        x_max_bins: Option<i64>,
        y_max_bins: Option<i64>,
        normalization: String,
        max_x_splits: Option<usize>,
        max_y_splits: Option<usize>,
        n_jobs: Option<i64>,
        split_selection: &str,
    ) -> PyResult<Self> {
        let loss_obj = parse_loss(loss)?;
        let mut inner = BalancingPartitionTree::with_defaults();
        inner.n_jobs = partition_tree::parallelism::WorkerBudget::new(n_jobs)
            .map_err(PyValueError::new_err)?;
        inner.max_leaves = max_leaves;
        inner.split_selection = parse_split_selection(split_selection)?;
        inner.max_x_splits = max_x_splits;
        inner.max_y_splits = max_y_splits;
        inner.max_exploration_rounds = max_exploration_rounds;
        inner.min_samples_xy = min_samples_xy;
        inner.min_samples_x = min_samples_x;
        inner.min_samples_y = min_samples_y;
        inner.min_samples_split = min_samples_split;
        inner.min_gain = min_gain;
        inner.max_depth = max_depth;
        inner.row_subsampling_per_tree = row_subsampling_per_tree;
        inner.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement;
        inner.col_subsample_per_node = col_subsample_per_node;
        inner.max_candidate_split_points = max_candidate_split_points;
        inner.normalization = normalization;
        if let Some((reference, objective)) = loss_obj {
            inner.reference_measure = reference;
            inner.loss = Some(objective);
        }
        inner.seed = seed;
        inner.dtype_overrides = parse_dtype_overrides(py, dtype_overrides)?;
        inner.x_max_bins = x_max_bins
            .map(|value| parse_max_bins("x_max_bins", value))
            .transpose()?;
        inner.y_max_bins = y_max_bins
            .map(|value| parse_max_bins("y_max_bins", value))
            .transpose()?;
        inner
            .build_config_for_validation()
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (x, y, sample_weights=None))]
    pub fn fit(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        sample_weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        let weights = native_sample_weights(sample_weights)?;
        self.inner = py
            .allow_threads(|| self.inner.fit(&x.inner, &y.inner, weights.as_deref()))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (x, *, over, reference, reference_sample_weights=None))]
    fn predict_marginal(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        over: Vec<String>,
        reference: &Bound<'_, PyAny>,
        reference_sample_weights: Option<Vec<f64>>,
    ) -> PyResult<crate::PyConditionalDistributions> {
        crate::reference_prediction(
            py,
            &self.inner,
            x,
            over,
            reference,
            reference_sample_weights,
        )
    }

    pub fn predict(&self, x: &Bound<'_, PyAny>) -> PyResult<frame::PyPTFrame> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict(&x.inner))
            .map(frame::PyPTFrame::from)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_density(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.predict_density(&x.inner, &y.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_distribution(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyConditionalDistributions> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_distribution(&x.inner))
            .map(PyConditionalDistributions::from)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_density_ratio(
        &self,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.predict_density_ratio(&x.inner, &y.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_proba(
        &self,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyPiecewiseDensityRatioDistribution>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_proba(&x.inner))
            .map(|distributions| {
                distributions
                    .into_iter()
                    .map(|inner| PyPiecewiseDensityRatioDistribution { inner })
                    .collect()
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn mutual_information(&self) -> PyResult<f64> {
        self.inner
            .mutual_information()
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Leaf indices reachable by each row's features alone, for any target value.
    pub fn apply_x(&self, x: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.apply_x(&x.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Leaf indices for each row's joint (x, y) position.
    pub fn apply_xy(
        &self,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<usize>>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.apply_xy(&x.inner, &y.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn get_leaves_info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let tree = self
            .inner
            .tree
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Model is not fitted"))?;
        let leaves: Vec<PyObject> = tree
            .leaves
            .iter()
            .map(|index| {
                let node = &tree.nodes[*index];
                let dict = fitted_node_to_dict(py, *index, node);
                dict.set_item("leaf_index", *index).unwrap();
                dict.set_item("target_volume", node.cell.target_volume())
                    .unwrap();
                dict.into()
            })
            .collect();
        Ok(PyList::new(py, leaves)?.into())
    }

    pub fn get_nodes_info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let tree = self
            .inner
            .tree
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Model is not fitted"))?;
        tree_nodes_to_object(py, tree)
    }

    pub fn get_split_history(&self, py: Python<'_>) -> PyResult<PyObject> {
        let tree = self
            .inner
            .tree
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Model is not fitted"))?;
        split_history_to_object(py, tree)
    }

    #[pyo3(signature = (normalize=true))]
    pub fn get_feature_importances(&self, normalize: bool) -> PyResult<HashMap<String, f64>> {
        self.inner
            .feature_importances(normalize)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pyclass(module = "pyo3_partition_tree")]
pub struct PyBalancingPartitionForest {
    inner: BalancingPartitionForest,
}

#[pymethods]
impl PyBalancingPartitionForest {
    #[classattr]
    fn capabilities(py: Python<'_>) -> PyResult<PyEstimatorCapabilities> {
        capabilities::<BalancingPartitionForest>(py)
    }

    #[staticmethod]
    fn supports(form: PyOutcomeForm) -> bool {
        supports::<BalancingPartitionForest>(form)
    }

    #[staticmethod]
    #[pyo3(signature = (frame, *, role="target"))]
    fn _validate_outcomes(frame: &frame::PyPTFrame, role: &str) -> PyResult<()> {
        validate_outcomes::<BalancingPartitionForest>(frame, role)
    }

    #[getter]
    fn split_selection(&self) -> &'static str {
        split_selection_name(self.inner.split_selection)
    }

    #[setter]
    fn set_split_selection(&mut self, value: &str) -> PyResult<()> {
        let selection = parse_split_selection(value)?;
        self.inner.split_selection = selection;
        Ok(())
    }

    fn fitted_feature_names(&self) -> PyResult<Vec<String>> {
        balancing_feature_names(self.inner.schema.as_deref())
    }

    #[pyo3(signature = (profile="production"))]
    fn to_bytes<'py>(&self, py: Python<'py>, profile: &str) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .to_bytes(artifact_options(profile)?)
            .map_err(artifact_save_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[staticmethod]
    fn from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner = BalancingPartitionForest::from_bytes(state, LoadOptions::default())
            .map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (path, profile="production"))]
    fn save(&self, path: std::path::PathBuf, profile: &str) -> PyResult<()> {
        self.inner
            .save(path, artifact_options(profile)?)
            .map_err(artifact_save_error)
    }

    #[staticmethod]
    fn load(path: std::path::PathBuf) -> PyResult<Self> {
        let inner = BalancingPartitionForest::load(path, LoadOptions::default())
            .map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    fn artifact_metadata(&self, py: Python<'_>) -> PyResult<PyObject> {
        let bytes = self
            .inner
            .to_bytes(ArtifactOptions::production())
            .map_err(artifact_save_error)?;
        artifact_metadata_to_object(py, &bytes)
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.to_bytes(py, "production")
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        *self = Self::from_bytes(state)?;
        Ok(())
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        n_estimators=100, max_exploration_rounds=2,
        min_samples_xy=0.0, min_gain=0.0, max_depth=usize::MAX,
        row_subsampling_per_tree=None, row_subsampling_per_tree_with_replacement=true, col_subsample_per_node=None,
        max_candidate_split_points=None, seed=None, max_leaves=None,
        min_samples_x=1.0, min_samples_y=1.0, min_samples_split=0.0,
        loss=None, dtype_overrides=None, x_max_bins=Some(256), y_max_bins=Some(256), normalization="conditional".to_string(), mean="arithmetic".to_string(),
        max_x_splits=None, max_y_splits=None, n_jobs=None, split_selection="max_gain"
    ))]
    pub fn new(
        py: Python<'_>,
        n_estimators: usize,
        max_exploration_rounds: usize,
        min_samples_xy: f64,
        min_gain: f64,
        max_depth: usize,
        row_subsampling_per_tree: Option<f64>,
        row_subsampling_per_tree_with_replacement: bool,
        col_subsample_per_node: Option<f64>,
        max_candidate_split_points: Option<usize>,
        seed: Option<usize>,
        max_leaves: Option<usize>,
        min_samples_x: f64,
        min_samples_y: f64,
        min_samples_split: f64,
        loss: Option<String>,
        dtype_overrides: Option<Py<PyDict>>,
        x_max_bins: Option<i64>,
        y_max_bins: Option<i64>,
        normalization: String,
        mean: String,
        max_x_splits: Option<usize>,
        max_y_splits: Option<usize>,
        n_jobs: Option<i64>,
        split_selection: &str,
    ) -> PyResult<Self> {
        if n_estimators == 0 {
            return Err(PyValueError::new_err("n_estimators must be positive"));
        }
        let loss_obj = parse_loss(loss)?;
        let mut inner = BalancingPartitionForest::with_defaults();
        inner.n_jobs = partition_tree::parallelism::WorkerBudget::new(n_jobs)
            .map_err(PyValueError::new_err)?;
        inner.n_estimators = n_estimators;
        inner.max_leaves = max_leaves;
        inner.split_selection = parse_split_selection(split_selection)?;
        inner.max_x_splits = max_x_splits;
        inner.max_y_splits = max_y_splits;
        inner.max_exploration_rounds = max_exploration_rounds;
        inner.min_samples_xy = min_samples_xy;
        inner.min_samples_x = min_samples_x;
        inner.min_samples_y = min_samples_y;
        inner.min_samples_split = min_samples_split;
        inner.min_gain = min_gain;
        inner.max_depth = max_depth;
        inner.row_subsampling_per_tree = row_subsampling_per_tree;
        inner.row_subsampling_per_tree_with_replacement = row_subsampling_per_tree_with_replacement;
        inner.col_subsample_per_node = col_subsample_per_node;
        inner.max_candidate_split_points = max_candidate_split_points;
        inner.normalization = normalization;
        inner.mean = mean;
        if let Some((reference, objective)) = loss_obj {
            inner.reference_measure = reference;
            inner.loss = Some(objective);
        }
        inner.seed = seed;
        inner.dtype_overrides = parse_dtype_overrides(py, dtype_overrides)?;
        inner.x_max_bins = x_max_bins
            .map(|value| parse_max_bins("x_max_bins", value))
            .transpose()?;
        inner.y_max_bins = y_max_bins
            .map(|value| parse_max_bins("y_max_bins", value))
            .transpose()?;
        inner
            .build_config_for_validation()
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (x, y, sample_weights=None))]
    pub fn fit(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        sample_weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        let weights = native_sample_weights(sample_weights)?;
        self.inner = py
            .allow_threads(|| self.inner.fit(&x.inner, &y.inner, weights.as_deref()))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (x, *, over, reference, reference_sample_weights=None))]
    fn predict_marginal(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        over: Vec<String>,
        reference: &Bound<'_, PyAny>,
        reference_sample_weights: Option<Vec<f64>>,
    ) -> PyResult<crate::PyConditionalDistributions> {
        crate::reference_prediction(
            py,
            &self.inner,
            x,
            over,
            reference,
            reference_sample_weights,
        )
    }

    pub fn predict(&self, x: &Bound<'_, PyAny>) -> PyResult<frame::PyPTFrame> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict(&x.inner))
            .map(frame::PyPTFrame::from)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_density(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.predict_density(&x.inner, &y.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_distribution(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyConditionalDistributions> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_distribution(&x.inner))
            .map(PyConditionalDistributions::from)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_density_ratio(
        &self,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.predict_density_ratio(&x.inner, &y.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_trees_density_ratio(
        &self,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.predict_trees_density_ratio(&x.inner, &y.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_proba(
        &self,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyPiecewiseDensityRatioDistribution>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_proba(&x.inner))
            .map(|distributions| {
                distributions
                    .into_iter()
                    .map(|inner| PyPiecewiseDensityRatioDistribution { inner })
                    .collect()
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_trees_proba(
        &self,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<PyPiecewiseDensityRatioDistribution>>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_trees_proba(&x.inner))
            .map(|members| {
                members
                    .into_iter()
                    .map(|distributions| {
                        distributions
                            .into_iter()
                            .map(|inner| PyPiecewiseDensityRatioDistribution { inner })
                            .collect()
                    })
                    .collect()
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn mutual_information(&self) -> PyResult<f64> {
        self.inner
            .mutual_information()
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Member-major, row-major leaf indices reachable by each row's features
    /// alone, for any target value.
    pub fn apply_x(&self, x: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Vec<usize>>>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.apply_x(&x.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Member-major, row-major leaf indices for each row's joint (x, y) position.
    pub fn apply_xy(
        &self,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<Vec<usize>>>> {
        let py = x.py();
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.apply_xy(&x.inner, &y.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn get_nodes_info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let trees = self
            .inner
            .trees
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Model is not fitted"))?;
        let nodes = trees
            .iter()
            .map(|tree| tree_nodes_to_object(py, tree))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, nodes)?.into())
    }

    pub fn get_split_history(&self, py: Python<'_>) -> PyResult<PyObject> {
        let trees = self
            .inner
            .trees
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Model is not fitted"))?;
        let histories = trees
            .iter()
            .map(|tree| split_history_to_object(py, tree))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, histories)?.into())
    }

    #[pyo3(signature = (normalize=true))]
    pub fn get_feature_importances(&self, normalize: bool) -> PyResult<HashMap<String, f64>> {
        self.inner
            .feature_importances(normalize)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
enum PiecewiseDistributionInner {
    General(PiecewiseConstantDistribution),
    Quantized(QuantizedRunDistribution),
}

#[pyclass(module = "pyo3_partition_tree")]
pub struct PyPiecewiseDistribution {
    inner: PiecewiseDistributionInner,
}

impl From<PiecewiseConstantDistribution> for PyPiecewiseDistribution {
    fn from(inner: PiecewiseConstantDistribution) -> Self {
        Self {
            inner: PiecewiseDistributionInner::General(inner),
        }
    }
}

impl From<QuantizedRunDistribution> for PyPiecewiseDistribution {
    fn from(inner: QuantizedRunDistribution) -> Self {
        Self {
            inner: PiecewiseDistributionInner::Quantized(inner),
        }
    }
}

fn validate_quantized_outcome(method: &str, y: f64) -> PyResult<()> {
    if !y.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{method} requires a finite y value; got {y}"
        )));
    }
    Ok(())
}

fn validate_quantized_probability(alpha: f64) -> PyResult<()> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "alpha must be finite and in [0, 1]; got {alpha}"
        )));
    }
    Ok(())
}

#[pymethods]
impl PyPiecewiseDistribution {
    /// Weighted mean vector across all cells.
    /// Returns a dict mapping target column names to mean values.
    pub fn mean(&self) -> PyResult<HashMap<String, Vec<f64>>> {
        Ok(match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.mean_vector(),
            PiecewiseDistributionInner::Quantized(inner) => inner.mean_vector(),
        })
    }

    /// Total mass of the distribution.
    pub fn total_mass(&self) -> f64 {
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.total_mass(),
            PiecewiseDistributionInner::Quantized(inner) => inner.total_mass(),
        }
    }

    /// Number of cells in this distribution.
    pub fn n_cells(&self) -> usize {
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.n_cells(),
            PiecewiseDistributionInner::Quantized(inner) => inner.n_cells(),
        }
    }

    /// For continuous or representable one-dimensional quantized targets:
    /// extract `(density, low, high)` segments. Quantized targets whose exact
    /// lattice widths cannot be represented coherently as physical f64 bounds
    /// raise ValueError; use `quantized_mass_segments()` in that case.
    ///
    /// Segments may overlap: for continuous targets this returns one segment
    /// per cell with no merging, and the distributions returned by
    /// `PyPartitionForest.predict_proba` concatenate the cells of every tree.
    /// The density at `y` is the **sum** of every segment covering `y`, not
    /// the first or the largest one — picking a single segment under-counts
    /// the density by roughly the number of trees and inflates the NLL, while
    /// the segments still integrate to 1. Quantized targets are merged by a
    /// lattice sweep line and are always disjoint.
    ///
    /// Forest callers that need a partition should use
    /// `PyPartitionForest.predict_proba_merged_segments()`, which returns
    /// sorted, non-overlapping intervals. Note that
    /// `partition_tree.skpro.IntervalDistribution` rejects overlapping
    /// intervals with a ValueError.
    pub fn pdf_segments(&self) -> PyResult<Vec<(f64, f64, f64)>> {
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.checked_pdf_segments(),
            PiecewiseDistributionInner::Quantized(inner) => inner.checked_pdf_segments(),
        }
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// For one-dimensional quantized targets: sparse, index-exact
    /// `(low_idx, high_idx, atom_mass)` segments with inclusive indices.
    pub fn quantized_mass_segments(&self) -> PyResult<Vec<(i64, i64, f64)>> {
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.quantized_mass_segments(),
            PiecewiseDistributionInner::Quantized(inner) => inner.quantized_mass_segments(),
        }
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// For one-dimensional quantized targets: materialize
    /// `(representative, mass, density)` for every lattice atom.
    /// Density may be positive infinity when it exceeds the finite f64 range;
    /// atom mass remains normalized.
    pub fn quantized_probabilities(&self) -> PyResult<Vec<(f64, f64, f64)>> {
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.quantized_probabilities(),
            PiecewiseDistributionInner::Quantized(inner) => inner.quantized_probabilities(),
        }
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Probability mass of the quantized lattice bin containing `y`.
    pub fn quantized_mass(&self, y: f64) -> PyResult<f64> {
        validate_quantized_outcome("quantized_mass", y)?;
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.quantized_mass(y),
            PiecewiseDistributionInner::Quantized(inner) => inner.quantized_mass(y),
        }
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Density of the quantized lattice bin containing `y`.
    /// May be positive infinity for subnormal resolutions; use
    /// `quantized_mass` when a normalized atom probability is required.
    pub fn quantized_pdf(&self, y: f64) -> PyResult<f64> {
        validate_quantized_outcome("quantized_pdf", y)?;
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.quantized_pdf(y),
            PiecewiseDistributionInner::Quantized(inner) => inner.quantized_pdf(y),
        }
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Discrete CDF over quantized lattice representatives.
    pub fn quantized_cdf(&self, y: f64) -> PyResult<f64> {
        validate_quantized_outcome("quantized_cdf", y)?;
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.quantized_cdf(y),
            PiecewiseDistributionInner::Quantized(inner) => inner.quantized_cdf(y),
        }
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Smallest quantized lattice representative whose CDF reaches `alpha`.
    pub fn quantized_quantile(&self, alpha: f64) -> PyResult<f64> {
        validate_quantized_probability(alpha)?;
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.quantized_quantile(alpha),
            PiecewiseDistributionInner::Quantized(inner) => inner.quantized_quantile(alpha),
        }
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// For categorical targets: per-column probability vectors.
    pub fn category_probabilities(&self) -> HashMap<String, Vec<f64>> {
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.category_probabilities(),
            PiecewiseDistributionInner::Quantized(_) => HashMap::new(),
        }
    }

    /// Get domain names for a categorical target column.
    pub fn categorical_domain_names(&self, col_name: &str) -> Option<Vec<String>> {
        match &self.inner {
            PiecewiseDistributionInner::General(inner) => inner.categorical_domain_names(col_name),
            PiecewiseDistributionInner::Quantized(_) => None,
        }
    }
}

#[pyclass(module = "pyo3_partition_tree")]
pub struct PyQuantizedDistributionBatch {
    resolution: f64,
    domain: (i64, i64),
    row_offsets: Py<PyArray1<usize>>,
    low_indices: Py<PyArray1<i64>>,
    high_indices: Py<PyArray1<i64>>,
    atom_masses: Py<PyArray1<f64>>,
}

impl PyQuantizedDistributionBatch {
    fn from_inner(py: Python<'_>, inner: QuantizedRunBatch) -> PyResult<Self> {
        let (resolution, domain, row_offsets, low_indices, high_indices, atom_masses) =
            inner.into_parts();
        let row_offsets = row_offsets.into_pyarray(py);
        let low_indices = low_indices.into_pyarray(py);
        let high_indices = high_indices.into_pyarray(py);
        let atom_masses = atom_masses.into_pyarray(py);
        row_offsets.call_method1("setflags", (false,))?;
        low_indices.call_method1("setflags", (false,))?;
        high_indices.call_method1("setflags", (false,))?;
        atom_masses.call_method1("setflags", (false,))?;
        Ok(Self {
            resolution,
            domain,
            row_offsets: row_offsets.unbind(),
            low_indices: low_indices.unbind(),
            high_indices: high_indices.unbind(),
            atom_masses: atom_masses.unbind(),
        })
    }

    fn with_view<T>(
        &self,
        py: Python<'_>,
        operation: impl FnOnce(QuantizedRunBatchView<'_>) -> Result<T, PredictError>,
    ) -> PyResult<T> {
        let row_offsets = self.row_offsets.bind(py).readonly();
        let low_indices = self.low_indices.bind(py).readonly();
        let high_indices = self.high_indices.bind(py).readonly();
        let atom_masses = self.atom_masses.bind(py).readonly();
        let row_offsets = row_offsets
            .as_slice()
            .map_err(|_| PyValueError::new_err("stored row_offsets array must be contiguous"))?;
        let low_indices = low_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("stored low_indices array must be contiguous"))?;
        let high_indices = high_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("stored high_indices array must be contiguous"))?;
        let atom_masses = atom_masses
            .as_slice()
            .map_err(|_| PyValueError::new_err("stored atom_masses array must be contiguous"))?;
        let view = QuantizedRunBatchView::from_parts(
            self.resolution,
            self.domain,
            row_offsets,
            low_indices,
            high_indices,
            atom_masses,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        operation(view).map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn from_arrays_with<'py>(
        py: Python<'py>,
        resolution: f64,
        domain_indices: (i64, i64),
        row_offsets: PyReadonlyArray1<'py, usize>,
        low_indices: PyReadonlyArray1<'py, i64>,
        high_indices: PyReadonlyArray1<'py, i64>,
        atom_masses: PyReadonlyArray1<'py, f64>,
        construct: impl FnOnce(
            f64,
            (i64, i64),
            Vec<usize>,
            Vec<i64>,
            Vec<i64>,
            Vec<f64>,
        ) -> Result<QuantizedRunBatch, PredictError>,
    ) -> PyResult<Self> {
        let row_offsets = row_offsets
            .as_slice()
            .map_err(|_| PyValueError::new_err("row_offsets must be a contiguous NumPy array"))?
            .to_vec();
        let low_indices = low_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("low_indices must be a contiguous NumPy array"))?
            .to_vec();
        let high_indices = high_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("high_indices must be a contiguous NumPy array"))?
            .to_vec();
        let atom_masses = atom_masses
            .as_slice()
            .map_err(|_| PyValueError::new_err("atom_masses must be a contiguous NumPy array"))?
            .to_vec();
        let inner = construct(
            resolution,
            domain_indices,
            row_offsets,
            low_indices,
            high_indices,
            atom_masses,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Self::from_inner(py, inner)
    }
}

#[pymethods]
impl PyQuantizedDistributionBatch {
    #[staticmethod]
    #[pyo3(signature = (resolution, domain_indices, row_offsets, low_indices, high_indices, atom_masses))]
    fn from_arrays<'py>(
        py: Python<'py>,
        resolution: f64,
        domain_indices: (i64, i64),
        row_offsets: PyReadonlyArray1<'py, usize>,
        low_indices: PyReadonlyArray1<'py, i64>,
        high_indices: PyReadonlyArray1<'py, i64>,
        atom_masses: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Self> {
        Self::from_arrays_with(
            py,
            resolution,
            domain_indices,
            row_offsets,
            low_indices,
            high_indices,
            atom_masses,
            QuantizedRunBatch::from_parts,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (resolution, domain_indices, row_offsets, low_indices, high_indices, atom_masses))]
    fn _from_canonical_arrays<'py>(
        py: Python<'py>,
        resolution: f64,
        domain_indices: (i64, i64),
        row_offsets: PyReadonlyArray1<'py, usize>,
        low_indices: PyReadonlyArray1<'py, i64>,
        high_indices: PyReadonlyArray1<'py, i64>,
        atom_masses: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Self> {
        Self::from_arrays_with(
            py,
            resolution,
            domain_indices,
            row_offsets,
            low_indices,
            high_indices,
            atom_masses,
            QuantizedRunBatch::from_canonical_parts,
        )
    }

    #[getter]
    fn resolution(&self) -> f64 {
        self.resolution
    }

    #[getter]
    fn domain_indices(&self) -> (i64, i64) {
        self.domain
    }

    #[getter]
    fn row_offsets(&self, py: Python<'_>) -> Py<PyArray1<usize>> {
        self.row_offsets.clone_ref(py)
    }

    #[getter]
    fn low_indices(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        self.low_indices.clone_ref(py)
    }

    #[getter]
    fn high_indices(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        self.high_indices.clone_ref(py)
    }

    #[getter]
    fn atom_masses(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.atom_masses.clone_ref(py)
    }

    #[getter]
    fn n_rows(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.row_offsets.bind(py).len()? - 1)
    }

    #[getter]
    fn nbytes(&self, py: Python<'_>) -> PyResult<usize> {
        [
            (
                self.row_offsets.bind(py).len()?,
                std::mem::size_of::<usize>(),
            ),
            (self.low_indices.bind(py).len()?, std::mem::size_of::<i64>()),
            (
                self.high_indices.bind(py).len()?,
                std::mem::size_of::<i64>(),
            ),
            (self.atom_masses.bind(py).len()?, std::mem::size_of::<f64>()),
        ]
        .into_iter()
        .try_fold(0_usize, |total, (length, element_size)| {
            let array_bytes = length.checked_mul(element_size).ok_or_else(|| {
                PyOverflowError::new_err("quantized distribution batch nbytes overflow")
            })?;
            total.checked_add(array_bytes).ok_or_else(|| {
                PyOverflowError::new_err("quantized distribution batch nbytes overflow")
            })
        })
    }

    fn take<'py>(&self, py: Python<'py>, rows: PyReadonlyArray1<'py, usize>) -> PyResult<Self> {
        let rows = rows
            .as_slice()
            .map_err(|_| PyValueError::new_err("rows must be a contiguous NumPy array"))?;
        let inner = self.with_view(py, |view| view.take(rows))?;
        Self::from_inner(py, inner)
    }

    fn quantized_mass<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values = values
            .as_slice()
            .map_err(|_| PyValueError::new_err("values must be a contiguous NumPy array"))?;
        Ok(self
            .with_view(py, |view| view.quantized_mass(values))?
            .into_pyarray(py))
    }

    fn quantized_pdf<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values = values
            .as_slice()
            .map_err(|_| PyValueError::new_err("values must be a contiguous NumPy array"))?;
        Ok(self
            .with_view(py, |view| view.quantized_pdf(values))?
            .into_pyarray(py))
    }

    fn quantized_cdf<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values = values
            .as_slice()
            .map_err(|_| PyValueError::new_err("values must be a contiguous NumPy array"))?;
        Ok(self
            .with_view(py, |view| view.quantized_cdf(values))?
            .into_pyarray(py))
    }

    fn quantized_quantile<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values = values
            .as_slice()
            .map_err(|_| PyValueError::new_err("values must be a contiguous NumPy array"))?;
        Ok(self
            .with_view(py, |view| view.quantized_quantile(values))?
            .into_pyarray(py))
    }
}

#[pymodule]
fn pyo3_partition_tree(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add("TARGET_PREFIX", partition_tree::conf::TARGET_PREFIX)?;
    m.add_function(wrap_pyfunction!(conditional::_marginal_reference, m)?)?;
    m.add_class::<PyOutcomeForm>()?;
    m.add_class::<PyEstimatorCapabilities>()?;
    m.add_class::<Domain>()?;
    m.add_class::<frame::PyPTFrame>()?;
    m.add_class::<observations::PyInterval>()?;
    m.add_class::<PyPartitionTree>()?;
    m.add_class::<PyPartitionForest>()?;
    m.add_class::<PyBalancingPartitionTree>()?;
    m.add_class::<PyBalancingPartitionForest>()?;
    m.add_class::<PyConditionalDistributions>()?;
    m.add_class::<PyIntervalBatch>()?;
    m.add_class::<PyPiecewiseDistribution>()?;
    m.add_class::<PyPiecewiseDensityRatioDistribution>()?;
    m.add_class::<PyQuantizedDistributionBatch>()?;
    m.add_class::<PyFlowPartitionTree>()?;
    // Native pickles resolve these names in this module.
    Ok(())
}

// ===========================================================================
// PyFlowPartitionTree — stacked-flow estimator (scalar continuous or quantized outcome)
// ===========================================================================

#[pyclass(module = "pyo3_partition_tree")]
pub struct PyFlowPartitionTree {
    inner: partition_tree::flow::FlowPartitionTree,
}

#[pymethods]
impl PyFlowPartitionTree {
    #[classattr]
    fn capabilities(py: Python<'_>) -> PyResult<PyEstimatorCapabilities> {
        capabilities::<partition_tree::FlowPartitionTree>(py)
    }

    #[staticmethod]
    fn supports(form: PyOutcomeForm) -> bool {
        supports::<partition_tree::FlowPartitionTree>(form)
    }

    #[staticmethod]
    #[pyo3(signature = (frame, *, role="target"))]
    fn _validate_outcomes(frame: &frame::PyPTFrame, role: &str) -> PyResult<()> {
        validate_outcomes::<partition_tree::FlowPartitionTree>(frame, role)
    }

    #[getter]
    fn split_selection(&self) -> &'static str {
        split_selection_name(self.inner.split_selection)
    }

    #[setter]
    fn set_split_selection(&mut self, value: &str) -> PyResult<()> {
        let selection = parse_split_selection(value)?;
        self.inner.split_selection = selection;
        Ok(())
    }

    #[pyo3(signature = (profile="production"))]
    pub fn to_bytes<'py>(&self, py: Python<'py>, profile: &str) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .to_bytes(artifact_options(profile)?)
            .map_err(artifact_save_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[staticmethod]
    pub fn from_bytes(state: &Bound<'_, PyBytes>) -> PyResult<Self> {
        let inner =
            partition_tree::FlowPartitionTree::from_bytes(state.as_bytes(), LoadOptions::default())
                .map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (path, profile="production"))]
    pub fn save(&self, path: std::path::PathBuf, profile: &str) -> PyResult<()> {
        self.inner
            .save(path, artifact_options(profile)?)
            .map_err(artifact_save_error)
    }

    #[staticmethod]
    pub fn load(path: std::path::PathBuf) -> PyResult<Self> {
        let inner = partition_tree::FlowPartitionTree::load(path, LoadOptions::default())
            .map_err(artifact_load_error)?;
        Ok(Self { inner })
    }

    pub fn artifact_metadata(&self, py: Python<'_>) -> PyResult<PyObject> {
        let bytes = self
            .inner
            .to_bytes(ArtifactOptions::production())
            .map_err(artifact_save_error)?;
        artifact_metadata_to_object(py, &bytes)
    }

    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.to_bytes(py, "production")
    }

    pub fn __setstate__(&mut self, state: &Bound<'_, PyBytes>) -> PyResult<()> {
        *self = Self::from_bytes(state)?;
        Ok(())
    }

    #[new]
    #[pyo3(signature = (
        n_rounds=10_000, learning_rate=default_learning_rate_py(), leaf_smoothing_lambda=0.0,
        base_cdf="affine".to_string(), base_cdf_knots=64,
        boundaries_expansion_factor=0.05, max_depth=4, max_leaves=None,
        min_samples_xy=0.0, min_samples_x=1.0, min_samples_y=1.0,
        min_gain=0.0, min_volume_fraction=0.0, validation_fraction=Some(0.15),
        early_stopping_rounds=Some(200), seed=None, row_subsampling_per_tree=None, row_subsampling_per_tree_with_replacement=false,
        col_subsample_per_node=None, max_candidate_split_points=None, min_samples_split=2.0,
        x_split_backend="histogram".to_string(), x_max_bins=256,
        n_members=5, n_exhaustive_members=1, dtype_overrides=None,
        validation_criterion="nll".to_string(),
        objective=default_split_objective_py(), leaf_density_floor=0.0,
        split_gain_mode="unconstrained".to_string(),
        max_x_splits=None, max_y_splits=None, member_pair_budget=Some(32), n_jobs=None, col_subsample_per_tree=None, split_selection="max_gain", refit=false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        py: Python<'_>,
        n_rounds: usize,
        learning_rate: PyObject,
        leaf_smoothing_lambda: f64,
        base_cdf: String,
        base_cdf_knots: usize,
        boundaries_expansion_factor: f64,
        max_depth: usize,
        max_leaves: Option<usize>,
        min_samples_xy: f64,
        min_samples_x: f64,
        min_samples_y: f64,
        min_gain: f64,
        min_volume_fraction: f64,
        validation_fraction: Option<f64>,
        early_stopping_rounds: Option<i64>,
        seed: Option<u64>,
        row_subsampling_per_tree: Option<f64>,
        row_subsampling_per_tree_with_replacement: bool,
        col_subsample_per_node: Option<f64>,
        max_candidate_split_points: Option<usize>,
        min_samples_split: f64,
        x_split_backend: String,
        x_max_bins: i64,
        n_members: usize,
        n_exhaustive_members: usize,
        dtype_overrides: Option<Py<PyDict>>,
        validation_criterion: String,
        objective: PyObject,
        leaf_density_floor: f64,
        split_gain_mode: String,
        max_x_splits: Option<usize>,
        max_y_splits: Option<usize>,
        member_pair_budget: Option<i64>,
        n_jobs: Option<i64>,
        col_subsample_per_tree: Option<f64>,
        split_selection: &str,
        refit: bool,
    ) -> PyResult<Self> {
        let dtype_overrides = parse_dtype_overrides(py, dtype_overrides)?;
        let objective = parse_split_objective(py, objective)?;
        let split_gain_mode = split_gain_mode
            .parse::<partition_tree::flow::FlowSplitGainMode>()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if split_gain_mode != partition_tree::flow::FlowSplitGainMode::Unconstrained
            && !matches!(objective, SplitObjective::Nll | SplitObjective::Mise)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "split_gain_mode is only supported for the 'nll' and 'mise' objectives; \
                 got mode {:?} with objective {:?}",
                split_gain_mode, objective
            )));
        }
        if !leaf_density_floor.is_finite() || leaf_density_floor < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "leaf_density_floor must be finite and non-negative; got {leaf_density_floor}"
            )));
        }
        if !min_gain.is_finite() || min_gain < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "min_gain must be finite and non-negative; got {min_gain}"
            )));
        }
        let base_cdf_kind = match base_cdf.as_str() {
            "marginal" => partition_tree::flow::BaseCdfKind::Marginal,
            "marginal_expanded" => partition_tree::flow::BaseCdfKind::MarginalExpanded,
            "affine" => partition_tree::flow::BaseCdfKind::Affine,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "base_cdf must be 'marginal', 'marginal_expanded', or 'affine', got '{other}'"
                )));
            }
        };
        let x_split_backend = match x_split_backend.as_str() {
            "exact" => partition_tree::x_split::XSplitBackend::Exact,
            "histogram" => partition_tree::x_split::XSplitBackend::Histogram,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Invalid x_split_backend '{other}'. Supported values are 'exact' and 'histogram'."
                )));
            }
        };
        let validation_criterion =
            partition_tree::validation::ValidationCriterion::parse(&validation_criterion)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let x_max_bins = parse_max_bins("x_max_bins", x_max_bins)?;
        if n_members < 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "n_members must be at least 1",
            ));
        }
        if n_exhaustive_members > n_members {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "n_exhaustive_members must not exceed n_members; got {n_exhaustive_members} and {n_members}"
            )));
        }
        let member_pair_budget = member_pair_budget
            .map(|budget| {
                if budget < 1 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "member_pair_budget must be at least 1 when set",
                    ));
                }
                usize::try_from(budget).map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err(
                        "member_pair_budget is too large for this platform",
                    )
                })
            })
            .transpose()?;
        let learning_rate = parse_learning_rate(py, learning_rate)?;
        learning_rate
            .validate_for_flow(leaf_smoothing_lambda, leaf_density_floor, min_samples_xy)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if n_rounds < 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "n_rounds must be at least 1; got {n_rounds}"
            )));
        }
        if !min_samples_xy.is_finite() || min_samples_xy < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "min_samples_xy must be a non-negative finite number; got {min_samples_xy}"
            )));
        }
        if !min_samples_x.is_finite() || min_samples_x < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "min_samples_x must be a non-negative finite number; got {min_samples_x}"
            )));
        }
        if !min_samples_y.is_finite() || min_samples_y < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "min_samples_y must be a non-negative finite number; got {min_samples_y}"
            )));
        }
        if !(0.0..=1.0).contains(&min_volume_fraction) || !min_volume_fraction.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "min_volume_fraction must lie in [0, 1]; got {min_volume_fraction}"
            )));
        }
        if validation_fraction.is_some_and(|value| !(0.0..0.5).contains(&value)) {
            return Err(PyValueError::new_err(
                "validation_fraction must be finite and lie in [0.0, 0.5)",
            ));
        }
        let early_stopping_rounds = early_stopping_rounds
            .map(|rounds| {
                if rounds < 1 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "early_stopping_rounds must be at least 1 when set",
                    ));
                }
                usize::try_from(rounds).map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err(
                        "early_stopping_rounds is too large for this platform",
                    )
                })
            })
            .transpose()?;
        for (name, value) in [
            ("row_subsampling_per_tree", row_subsampling_per_tree),
            ("col_subsample_per_tree", col_subsample_per_tree),
            ("col_subsample_per_node", col_subsample_per_node),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || value <= 0.0 || value > 1.0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "{name} must be a finite number in (0, 1]; got {value}"
                    )));
                }
            }
        }
        Ok(Self {
            inner: partition_tree::flow::FlowPartitionTree {
                n_jobs: partition_tree::parallelism::WorkerBudget::new(n_jobs)
                    .map_err(PyValueError::new_err)?,
                n_rounds,
                n_members,
                n_exhaustive_members,
                member_pair_budget,
                learning_rate,
                leaf_smoothing_lambda,
                leaf_density_floor,
                split_gain_mode,
                base_cdf_kind,
                base_cdf_knots,
                boundaries_expansion_factor,
                dtype_overrides,
                max_depth,
                max_leaves: max_leaves.unwrap_or(usize::MAX),
                split_selection: parse_split_selection(split_selection)?,
                max_x_splits,
                max_y_splits,
                min_samples_xy,
                min_samples_x,
                min_samples_y,
                min_samples_split,
                min_gain,
                min_volume_fraction,
                row_subsampling_per_tree,
                row_subsampling_per_tree_with_replacement,
                col_subsample_per_tree,
                col_subsample_per_node,
                max_candidate_split_points,
                x_split_backend,
                x_max_bins,
                validation_fraction,
                validation_criterion,
                objective,
                early_stopping_rounds,
                refit,
                seed,
                ..Default::default()
            },
        })
    }

    #[allow(non_snake_case)]
    #[pyo3(signature = (x, y, sample_weights=None, *, X_val=None, y_val=None))]
    pub fn fit(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        sample_weights: Option<&Bound<'_, PyAny>>,
        X_val: Option<&Bound<'_, PyAny>>,
        y_val: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if sample_weights.is_some() {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "FlowPartitionTree does not support sample_weights",
            ));
        }
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        match (X_val, y_val) {
            (Some(vx), Some(vy)) => {
                let vx = frame::PyPTFrame::from_data(vx)?;
                let vy = frame::PyPTFrame::from_data(vy)?;
                py.allow_threads(|| {
                    self.inner
                        .fit_with_validation(&x.inner, &y.inner, &vx.inner, &vy.inner)
                })
            }
            (None, None) => py.allow_threads(|| self.inner.fit_frames(&x.inner, &y.inner)),
            _ => {
                return Err(PyValueError::new_err(
                    "X_val and y_val must both be provided",
                ));
            }
        }
        .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[pyo3(signature = (x, *, over, reference, reference_sample_weights=None))]
    fn predict_marginal(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        over: Vec<String>,
        reference: &Bound<'_, PyAny>,
        reference_sample_weights: Option<Vec<f64>>,
    ) -> PyResult<crate::PyConditionalDistributions> {
        crate::reference_prediction(
            py,
            &self.inner,
            x,
            over,
            reference,
            reference_sample_weights,
        )
    }

    pub fn predict(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<frame::PyPTFrame> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict(&x.inner))
            .map(frame::PyPTFrame::from)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn predict_distribution(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyConditionalDistributions> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_distribution(&x.inner))
            .map(PyConditionalDistributions::from)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn predict_density(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        let y = frame::PyPTFrame::from_data(y)?;
        py.allow_threads(|| self.inner.predict_density(&x.inner, &y.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_proba(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyPiecewiseDistribution>> {
        let x = frame::PyPTFrame::from_data(x)?;
        let result = match self.inner.target_kind() {
            Some(FlowTargetKind::Continuous) => py
                .allow_threads(|| self.inner.predict_density_grid(&x.inner))
                .map(|rows| {
                    rows.into_iter()
                        .map(PyPiecewiseDistribution::from)
                        .collect()
                }),
            Some(FlowTargetKind::QuantizedContinuous { .. }) => py
                .allow_threads(|| self.inner.predict_quantized_proba(&x.inner))
                .map(|rows| {
                    rows.into_iter()
                        .map(PyPiecewiseDistribution::from)
                        .collect()
                }),
            None => return Err(PyValueError::new_err("Estimator is not fitted yet.")),
        };
        result.map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_quantized_proba_packed(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyQuantizedDistributionBatch> {
        let x = frame::PyPTFrame::from_data(x)?;
        let inner = py
            .allow_threads(|| self.inner.predict_quantized_proba_batch(&x.inner))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        PyQuantizedDistributionBatch::from_inner(py, inner)
    }

    pub fn predict_cdf(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_cdf(&x.inner, &y))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_log_prob(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_log_prob(&x.inner, &y))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_pdf(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_pdf(&x.inner, &y))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_pmf(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_pmf(&x.inner, &y))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_quantile_pairs(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        alphas: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_quantile_pairs(&x.inner, &alphas))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub fn predict_quantiles(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        alphas: Vec<f64>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let x = frame::PyPTFrame::from_data(x)?;
        py.allow_threads(|| self.inner.predict_quantiles(&x.inner, &alphas))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[getter]
    pub fn target_kind(&self) -> PyResult<&'static str> {
        match self.inner.target_kind() {
            Some(FlowTargetKind::Continuous) => Ok("continuous"),
            Some(FlowTargetKind::QuantizedContinuous { .. }) => Ok("quantized_continuous"),
            None => Err(pyo3::exceptions::PyValueError::new_err(
                "Estimator is not fitted yet.",
            )),
        }
    }

    #[getter]
    pub fn quantized_resolution(&self) -> PyResult<f64> {
        self.inner.quantized_resolution().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "quantized_resolution() is only available for fitted quantized-continuous targets.",
            )
        })
    }

    #[getter]
    pub fn quantized_domain_indices(&self) -> PyResult<(i64, i64)> {
        self.inner.quantized_domain_indices().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "quantized_domain_indices() is only available for fitted quantized-continuous targets.",
            )
        })
    }

    #[getter]
    pub fn quantized_domain(&self) -> PyResult<(f64, f64)> {
        self.inner.quantized_physical_domain().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "quantized_domain() is only available for fitted quantized-continuous targets.",
            )
        })
    }

    #[getter]
    pub fn n_members(&self) -> usize {
        self.inner.n_members()
    }

    #[getter]
    pub fn member_layer_counts(&self) -> Vec<usize> {
        self.inner.member_layer_counts()
    }

    pub fn fitted_learning_rates(&self) -> Vec<Vec<f64>> {
        self.inner.fitted_learning_rates()
    }

    /// Per-layer `(x_splits, y_splits)` counts in member-major order.
    pub fn fitted_split_counts(&self) -> Vec<Vec<(usize, usize)>> {
        self.inner.fitted_split_counts()
    }

    #[getter]
    pub fn validation_losses(&self) -> Vec<Vec<f64>> {
        self.inner.validation_losses()
    }

    #[getter]
    pub fn validation_criterion(&self) -> &'static str {
        self.inner.validation_criterion.as_str()
    }
}
