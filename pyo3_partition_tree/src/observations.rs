use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::builder::LargeBinaryBuilder;
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, LargeBinaryArray, ListArray, RecordBatch,
    StringArray, StructArray,
};
use arrow_pyarrow::{FromPyArrow, ToPyArrow};
use arrow_schema::{DataType, Field, Schema};
use bincode::Options;
use partition_tree::PTFrame;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use super::{PiecewiseDistributionInner, PyPiecewiseDistribution};

const OBSERVATION: &str = "pt.observation";

fn invalid(name: &str, detail: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("field {name:?}: {detail}"))
}

pub(crate) fn from_observations(
    name: &str,
    kind: &str,
    values: &Bound<'_, PyAny>,
) -> PyResult<PTFrame> {
    let array: ArrayRef = match kind {
        "class_set" => structured_observations(name, values)?,
        "piecewise" => {
            let mut out = LargeBinaryBuilder::new();
            for row in values.try_iter()? {
                let row = row?;
                if row.is_none() {
                    out.append_null();
                } else {
                    let dist: PyRef<PyPiecewiseDistribution> =
                        row.extract().map_err(|e| invalid(name, e))?;
                    let bytes = bincode::DefaultOptions::new()
                        .serialize(&dist.inner)
                        .map_err(|e| invalid(name, e))?;
                    out.append_value(bytes);
                }
            }
            Arc::new(out.finish())
        }
        _ => return Err(invalid(name, format!("unknown observation kind {kind:?}"))),
    };
    let field = Field::new(name, array.data_type().clone(), true)
        .with_metadata(HashMap::from([(OBSERVATION.into(), kind.into())]));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![array])
        .map_err(|e| invalid(name, e))?;
    PTFrame::from_batch(batch).map_err(PyValueError::new_err)
}

fn structured_observations(name: &str, values: &Bound<'_, PyAny>) -> PyResult<ArrayRef> {
    let pa = values.py().import("pyarrow")?;
    let array = pa
        .call_method1("array", (values,))
        .map_err(|e| invalid(name, e))?;
    let inferred = DataType::from_pyarrow_bound(&array.getattr("type")?)?;
    let struct_type = |members: Vec<(&str, DataType)>| {
        DataType::Struct(
            members
                .into_iter()
                .map(|(key, ty)| Field::new(key, ty, true))
                .collect(),
        )
    };
    let allowed = ["labels", "weights"];
    if let DataType::Struct(fields) = &inferred {
        for field in fields {
            if !allowed.contains(&field.name().as_str()) {
                return Err(invalid(
                    name,
                    format!("unexpected observation field {:?}", field.name()),
                ));
            }
        }
    }
    let label_type = match &inferred {
        DataType::Struct(fields) => fields.find("labels").map(|(_, f)| f.data_type().clone()),
        _ => None,
    };
    let ty = match &inferred {
        DataType::Struct(_) | DataType::Null => struct_type(vec![
            (
                "labels",
                label_type.unwrap_or_else(|| DataType::new_list(DataType::Utf8, true)),
            ),
            ("weights", DataType::new_list(DataType::Float64, true)),
        ]),
        _ => return Err(invalid(name, "expected a sequence of observation records")),
    };
    let typed = if ty == inferred {
        array
    } else {
        // Arrow aligns struct fields by name and supplies null for omitted weights.
        array
            .call_method1("cast", (ty.to_pyarrow(values.py())?,))
            .map_err(|e| invalid(name, e))?
    };
    let batch = pa.call_method1("record_batch", (vec![typed], vec![name]))?;
    let frame = super::frame::PyPTFrame::from_data(&batch)?;
    let array = frame.inner.batch().column(0);
    validate_struct(name, array)?;
    Ok(array.clone())
}

fn validate_struct(name: &str, array: &ArrayRef) -> PyResult<()> {
    let rows = array
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| invalid(name, "expected a struct array"))?;
    let column = |key| {
        rows.column_by_name(key)
            .ok_or_else(|| invalid(name, format!("missing {key}")))
    };
    let list = |key| {
        column(key)?
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| invalid(name, format!("expected list of {key}")))
    };
    let labels = list("labels")?;
    let weights = list("weights")?;
    if weights.value_type() != DataType::Float64 {
        return Err(invalid(name, "expected float64 weights"));
    }
    for i in 0..rows.len() {
        if rows.is_null(i) {
            continue;
        }
        let names = labels.value(i);

        if labels.is_null(i)
            || names.is_empty()
            || names.null_count() > 0
            || !unique_labels(names.as_ref())
        {
            return Err(invalid(
                name,
                format!("row {i} requires nonempty, unique, valid labels"),
            ));
        }
        if weights.is_valid(i) {
            let mass = weights.value(i);
            let mass = mass.as_any().downcast_ref::<Float64Array>().unwrap();
            if mass.len() != names.len()
                || mass.null_count() > 0
                || !mass.values().iter().all(|v| v.is_finite() && *v >= 0.0)
                || (mass.values().iter().sum::<f64>() - 1.0).abs() > 1e-12
            {
                return Err(invalid(
                    name,
                    format!(
                        "row {i} requires one finite nonnegative weight per label summing to one"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn unique_labels(labels: &dyn Array) -> bool {
    fn unique<T: Eq + std::hash::Hash>(iter: impl Iterator<Item = T>) -> bool {
        let mut seen = HashSet::new();
        iter.into_iter().all(|label| seen.insert(label))
    }
    arrow_array::downcast_integer_array!(
        labels => unique(labels.values().iter()),
        DataType::Boolean => unique(labels.as_any().downcast_ref::<BooleanArray>().unwrap().iter()),
        DataType::Utf8 => unique(labels.as_any().downcast_ref::<StringArray>().unwrap().iter()),
        DataType::LargeUtf8 => unique(labels.as_any().downcast_ref::<arrow_array::LargeStringArray>().unwrap().iter()),
        _ => false
    )
}

pub(crate) fn observations(frame: &PTFrame, name: &str, py: Python<'_>) -> PyResult<PyObject> {
    let batch = frame.batch();
    let schema = batch.schema_ref();
    let index = schema.index_of(name).map_err(|e| invalid(name, e))?;
    let kind = schema
        .field(index)
        .metadata()
        .get(OBSERVATION)
        .map(String::as_str);
    let array = batch.column(index);
    let semantics = partition_tree::frame::FieldSemantics::decode(schema.field(index))
        .map_err(PyValueError::new_err)?;
    match kind {
        Some("piecewise") => {
            let payloads = array
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .ok_or_else(|| invalid(name, "expected binary piecewise payloads"))?;
            let result = PyList::empty(py);
            for payload in payloads {
                if let Some(bytes) = payload {
                    let mut remaining = bytes;
                    let inner: PiecewiseDistributionInner = bincode::DefaultOptions::new()
                        .with_limit(bytes.len() as u64)
                        .deserialize_from(&mut remaining)
                        .map_err(|e| invalid(name, e))?;
                    if !remaining.is_empty() {
                        return Err(invalid(name, "trailing bytes in piecewise payload"));
                    }
                    inner.validate().map_err(|e| invalid(name, e))?;
                    result.append(Py::new(py, PyPiecewiseDistribution { inner })?)?;
                } else {
                    result.append(py.None())?;
                }
            }
            Ok(result.into_any().unbind())
        }
        _ if semantics.observation == "range" || semantics.observation == "interval" => Ok(frame
            .intervals(name)
            .map_err(PyValueError::new_err)?
            .to_data()
            .to_pyarrow(py)?
            .bind(py)
            .call_method0("to_pylist")?
            .unbind()),
        Some("class_set") => {
            validate_struct(name, array)?;
            Ok(array
                .to_data()
                .to_pyarrow(py)?
                .bind(py)
                .call_method0("to_pylist")?
                .unbind())
        }
        _ => Err(invalid(name, "expected a PT observation column")),
    }
}

impl PiecewiseDistributionInner {
    fn validate(&self) -> Result<(), String> {
        use partition_tree::rules::{
            BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval,
        };

        match self {
            Self::Quantized(dist) => {
                if !dist.total_mass().is_finite() || dist.total_mass() <= 0.0 {
                    return Err("invalid total mass".into());
                }
                // Validate tiling and normalized masses without renormalizing the stored bits.
                let checked = partition_tree::flow::QuantizedRunDistribution::new(
                    dist.target_column().to_owned(),
                    dist.resolution(),
                    dist.domain(),
                    dist.runs().to_vec(),
                )
                .map_err(|e| e.to_string())?;
                if (checked.total_mass() - 1.0).abs()
                    > 1e-12 + dist.runs().len() as f64 * f64::EPSILON
                {
                    return Err("quantized run probabilities must sum to one".into());
                }
            }
            Self::General(dist) => {
                if !dist.total_mass().is_finite() {
                    return Err("nonfinite total mass".into());
                }
                for cell in &dist.cells {
                    if !cell.mass.is_finite() || cell.mass < 0.0 {
                        return Err("invalid cell mass".into());
                    }
                    for (axis, rule) in &cell.target_rules {
                        let rule = rule.as_any();
                        let valid = if let Some(r) = rule.downcast_ref::<ContinuousInterval>() {
                            r.low <= r.high && r.domain.0 <= r.domain.1
                        } else if let Some(r) = rule.downcast_ref::<IntegerInterval>() {
                            r.low <= r.high && r.domain.0 <= r.domain.1
                        } else if let Some(r) = rule.downcast_ref::<QuantizedContinuousInterval>() {
                            r.resolution.is_finite()
                                && r.resolution > 0.0
                                && r.low_idx <= r.high_idx
                                && r.domain.0 <= r.domain.1
                        } else if let Some(r) = rule.downcast_ref::<BelongsTo>() {
                            let domain: HashSet<_> = r.domain.iter().copied().collect();
                            r.domain.len() == r.domain_names.len()
                                && domain.len() == r.domain.len()
                                && r.values.is_subset(&domain)
                        } else {
                            false
                        };
                        if !valid {
                            return Err(format!("invalid piecewise rule on {axis:?}"));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[pyclass(name = "Interval", module = "pyo3_partition_tree", frozen)]
pub struct PyInterval {
    pub(crate) array: PyObject,
}

impl PyInterval {
    pub(crate) fn normalized<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let array = self.array.bind(py);
        let dtype = DataType::from_pyarrow_bound(&array.getattr("type")?)?;
        let mut normalized = array.clone();
        if let DataType::Struct(fields) = &dtype {
            let low = fields.find("low").map(|(_, f)| f.data_type());
            let high = fields.find("high").map(|(_, f)| f.data_type());
            if matches!((low, high), (Some(a), Some(b)) if a != b && a.is_numeric() && b.is_numeric())
            {
                let integer = low.unwrap().is_integer() && high.unwrap().is_integer();
                let endpoint_type = if integer {
                    DataType::Int64
                } else {
                    DataType::Float64
                };
                let struct_type = |endpoint: DataType| {
                    DataType::Struct(
                        fields
                            .iter()
                            .map(|field| {
                                if matches!(field.name().as_str(), "low" | "high") {
                                    field.as_ref().clone().with_data_type(endpoint.clone())
                                } else {
                                    field.as_ref().clone()
                                }
                            })
                            .collect(),
                    )
                };
                let cast =
                    array.call_method1("cast", (struct_type(endpoint_type).to_pyarrow(py)?,));
                normalized = match cast {
                    Ok(array) => array,
                    Err(_) if integer => array
                        .call_method1("cast", (struct_type(DataType::UInt64).to_pyarrow(py)?,))
                        .map_err(|error| {
                            PyValueError::new_err(format!("field {name:?}: {error}"))
                        })?,
                    Err(error) => {
                        return Err(PyValueError::new_err(format!("field {name:?}: {error}")));
                    }
                };
            }
        }
        Ok(normalized)
    }
}

#[pymethods]
impl PyInterval {
    #[new]
    #[pyo3(signature = (low, high=None, *, closed=None))]
    fn new<'py>(
        low: &Bound<'py, PyAny>,
        high: Option<&Bound<'py, PyAny>>,
        closed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        let py = low.py();
        let pa = py.import("pyarrow")?;
        let array = |value: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
            let value = if value.hasattr("to_arrow")? {
                value.call_method0("to_arrow")?
            } else {
                value.clone()
            };
            let value = if value.hasattr("combine_chunks")? {
                value.call_method0("combine_chunks")?
            } else {
                value
            };
            Ok(pa.call_method1("array", (value,))?)
        };
        let packed = if let Some(high) = high {
            let mut low = array(low)?;
            let mut high = array(high)?;
            if low.len()? != high.len()? {
                return Err(PyValueError::new_err(
                    "interval bounds have different lengths",
                ));
            }
            let a = DataType::from_pyarrow_bound(&low.getattr("type")?)?;
            let b = DataType::from_pyarrow_bound(&high.getattr("type")?)?;
            let ty = if a == DataType::Null && b == DataType::Null {
                DataType::Float64
            } else if a == DataType::Null {
                b.clone()
            } else if b == DataType::Null || a == b {
                a.clone()
            } else if a.is_numeric() && b.is_numeric() {
                a.clone()
            } else {
                return Err(PyValueError::new_err("interval bounds must be numeric"));
            };
            if a == DataType::Null || a == b {
                low = low.call_method1("cast", (ty.to_pyarrow(py)?,))?;
            }
            if b == DataType::Null || a == b {
                high = high.call_method1("cast", (ty.to_pyarrow(py)?,))?;
            }
            let flags = |rule: &str| -> PyResult<(bool, bool)> {
                match rule {
                    "left" => Ok((true, false)),
                    "right" => Ok((false, true)),
                    "both" => Ok((true, true)),
                    "neither" => Ok((false, false)),
                    _ => Err(PyValueError::new_err("unknown interval closure")),
                }
            };
            let (lower, upper) = match closed {
                None => (vec![true; low.len()?], vec![false; low.len()?]),
                Some(c) if c.is_instance_of::<pyo3::types::PyString>() => {
                    let rule: String = c.extract()?;
                    let (lower, upper) = flags(&rule)?;
                    (vec![lower; low.len()?], vec![upper; low.len()?])
                }
                Some(c) => {
                    let rules: Vec<String> = array(c)?.call_method0("to_pylist")?.extract()?;
                    if rules.len() != low.len()? {
                        return Err(PyValueError::new_err(
                            "interval closures have different length",
                        ));
                    }
                    rules
                        .iter()
                        .map(|rule| flags(rule))
                        .collect::<PyResult<Vec<_>>>()?
                        .into_iter()
                        .unzip()
                }
            };
            let mask = py.import("pyarrow.compute")?.call_method1(
                "and_",
                (low.call_method0("is_null")?, high.call_method0("is_null")?),
            )?;
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("names", vec!["low", "high", "lower_closed", "upper_closed"])?;
            kwargs.set_item("mask", mask)?;
            pa.getattr("StructArray")?.call_method(
                "from_arrays",
                (vec![
                    low,
                    high,
                    pa.call_method1("array", (lower, pa.call_method0("bool_")?))?,
                    pa.call_method1("array", (upper, pa.call_method0("bool_")?))?,
                ],),
                Some(&kwargs),
            )?
        } else {
            if closed.is_some() {
                return Err(PyValueError::new_err("a struct supplies its own closures"));
            }
            let source = array(low)?;
            let ty = DataType::from_pyarrow_bound(&source.getattr("type")?)?;
            let DataType::Struct(fields) = ty else {
                return Err(PyValueError::new_err("expected interval struct"));
            };
            let names = ["low", "high", "lower_closed", "upper_closed"];
            if fields.len() != 4 {
                return Err(PyValueError::new_err(
                    "expected low, high, lower_closed and upper_closed",
                ));
            }
            let flattened = source.call_method0("flatten")?;
            let columns = names
                .iter()
                .map(|name| {
                    let (index, _) = fields.find(name).ok_or_else(|| {
                        PyValueError::new_err(format!("missing interval field {name}"))
                    })?;
                    flattened.get_item(index)
                })
                .collect::<PyResult<Vec<_>>>()?;
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("names", names)?;
            kwargs.set_item("mask", source.call_method0("is_null")?)?;
            pa.getattr("StructArray")?
                .call_method("from_arrays", (columns,), Some(&kwargs))?
        };
        Ok(Self {
            array: packed.unbind(),
        })
    }
}
