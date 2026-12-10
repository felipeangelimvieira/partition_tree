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
        "range" | "class_set" => structured_observations(name, kind, values)?,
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

fn structured_observations(
    name: &str,
    kind: &str,
    values: &Bound<'_, PyAny>,
) -> PyResult<ArrayRef> {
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
    let allowed: &[&str] = if kind == "range" {
        &["low", "high", "lower_closed", "upper_closed"]
    } else {
        &["labels", "weights"]
    };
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
    let ty = match (kind, &inferred) {
        ("range", DataType::Null) => struct_type(vec![
            ("low", DataType::Float64),
            ("high", DataType::Float64),
            ("lower_closed", DataType::Boolean),
            ("upper_closed", DataType::Boolean),
        ]),
        ("range", DataType::Struct(fields)) => {
            let low = fields.find("low").map(|(_, f)| f.data_type());
            let high = fields.find("high").map(|(_, f)| f.data_type());
            if matches!((low, high), (Some(a), Some(b))
                if a != b && a.is_numeric() && b.is_numeric())
            {
                DataType::Struct(
                    fields
                        .iter()
                        .map(|field| {
                            if matches!(field.name().as_str(), "low" | "high") {
                                field.as_ref().clone().with_data_type(DataType::Float64)
                            } else {
                                field.as_ref().clone()
                            }
                        })
                        .collect(),
                )
            } else {
                inferred.clone()
            }
        }
        ("class_set", DataType::Struct(_) | DataType::Null) => struct_type(vec![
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
    validate_struct(name, kind, array)?;
    Ok(array.clone())
}

fn validate_struct(name: &str, kind: &str, array: &ArrayRef) -> PyResult<()> {
    let rows = array
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| invalid(name, "expected a struct array"))?;
    let column = |key| {
        rows.column_by_name(key)
            .ok_or_else(|| invalid(name, format!("missing {key}")))
    };
    if kind == "range" {
        let low = column("low")?.as_ref();
        let high = column("high")?.as_ref();
        let boolean = |key| {
            column(key)?
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| invalid(name, format!("expected Boolean {key}")))
        };
        let lc = boolean("lower_closed")?;
        let hc = boolean("upper_closed")?;
        if low.data_type() != high.data_type()
            || !(low.data_type().is_integer() || low.data_type().is_floating())
        {
            return Err(invalid(
                name,
                "expected matching integer or float endpoints",
            ));
        }
        arrow_array::downcast_primitive_array!(
            (low, high) => {
                for i in 0..rows.len() {
                    if rows.is_null(i) { continue; }
                    if low.is_null(i) || high.is_null(i) || lc.is_null(i) || hc.is_null(i) {
                        return Err(invalid(name, format!("row {i} has a missing endpoint or closure")));
                    }
                    let (a, b) = (low.value(i), high.value(i));
                    if !(a < b || (a == b && lc.value(i) && hc.value(i))) {
                        return Err(invalid(name, format!("row {i} has an empty or unordered range")));
                    }
                }
            }
            _ => return Err(invalid(name, "unsupported range endpoints"))
        );
    } else {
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
        Some(kind @ ("range" | "class_set")) => {
            validate_struct(name, kind, array)?;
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
                            rule.is::<partition_tree::interaction::PairRule>()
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
