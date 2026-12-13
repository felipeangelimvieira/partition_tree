use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::PTFrame;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, UInt64Type};
use arrow_array::{Array, ArrayRef, UInt32Array};
use arrow_buffer::{NullBuffer, ScalarBuffer};
use arrow_cast::{CastOptions, cast_with_options};
use arrow_schema::{DataType, Field};

use super::{ColumnView, LogicalDType, NativeDataset};
use crate::conf::{TARGET_PREFIX, target_name};

pub struct NativeColumn {
    name: String,
    dtype: LogicalDType,
    data: Values,
    len: usize,
    validity: Option<NullBuffer>,
}

enum Values {
    Float32(ScalarBuffer<f32>),
    Float64(ScalarBuffer<f64>),
    Integer(ScalarBuffer<i64>),
    Categories {
        codes: ScalarBuffer<u32>,
        labels: Vec<String>,
    },
}

fn cast(data: &dyn Array, dtype: &DataType) -> Result<ArrayRef, String> {
    cast_with_options(
        data,
        dtype,
        &CastOptions {
            safe: false,
            ..Default::default()
        },
    )
    .map_err(|error| error.to_string())
}

impl NativeColumn {
    pub(crate) fn new(
        name: String,
        field: &Field,
        data: &ArrayRef,
        required: Option<LogicalDType>,
        labels: Option<&[String]>,
    ) -> Result<Self, String> {
        let data = Self::scalar_array(field, data)?;
        Self::from_scalar_array(name, field, &data, required, labels)
    }

    pub(crate) fn scalar_array(field: &Field, data: &ArrayRef) -> Result<ArrayRef, String> {
        let metadata = field.metadata();
        if let Some(ext) = metadata
            .get("pt.observation")
            .or_else(|| metadata.get("ARROW:extension:name"))
        {
            return Err(format!(
                "field {:?}: scalar estimator cannot use extension {ext:?}",
                field.name()
            ));
        }
        if !metadata.contains_key("pt.numpy_dtype") {
            return Ok(Arc::clone(data));
        }
        // Nonstandard NumPy floats carry their original bits and an exact f64 projection.
        let extended = data
            .as_struct_opt()
            .ok_or("expected an extended float struct")?;
        let numbers = extended
            .column_by_name("numeric")
            .and_then(|a| a.as_primitive_opt::<Float64Type>())
            .ok_or("extended float is missing its numeric representation")?;
        if numbers.null_count() > 0 {
            if let Some(row) =
                (0..extended.len()).find(|&r| extended.is_valid(r) && numbers.is_null(r))
            {
                return Err(format!(
                    "field {:?}, row {row}: value is not exactly representable as f64",
                    field.name()
                ));
            }
        }
        Ok(Arc::new(arrow_array::Float64Array::new(
            numbers.values().clone(),
            NullBuffer::union(extended.nulls(), numbers.nulls()),
        )))
    }

    pub(crate) fn from_scalar_array(
        name: String,
        field: &Field,
        data: &ArrayRef,
        required: Option<LogicalDType>,
        labels: Option<&[String]>,
    ) -> Result<Self, String> {
        let metadata = field.metadata();
        let physical = data.data_type();
        let inferred = match physical {
            DataType::Null | DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                LogicalDType::Continuous
            }
            dt if dt.is_integer() => LogicalDType::Integer,
            DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Dictionary(_, _)
            | DataType::Boolean => LogicalDType::Categorical,
            dt => return Err(format!("unsupported scalar type {dt:?}")),
        };
        let declared = match metadata.get("pt.logical_dtype").map(String::as_str) {
            None => None,
            Some("continuous") => Some(LogicalDType::Continuous),
            Some("categorical") => Some(LogicalDType::Categorical),
            Some("integer") => Some(LogicalDType::Integer),
            Some("quantized_continuous") => {
                let width = metadata
                    .get("pt.resolution")
                    .ok_or("missing quantization resolution")?
                    .parse::<f64>()
                    .map_err(|_| "invalid quantization resolution")?;
                Some(LogicalDType::quantized_continuous(width)?)
            }
            Some(other) => return Err(format!("unknown logical dtype {other:?}")),
        };
        let dtype = required.or(declared).unwrap_or_else(|| {
            if labels.is_some() {
                LogicalDType::Categorical
            } else {
                inferred
            }
        });
        if declared.is_some_and(|d| d != dtype) {
            return Err(format!(
                "declared dtype {declared:?} conflicts with required {dtype:?}"
            ));
        }
        if metadata.contains_key("pt.resolution")
            && !matches!(declared, Some(LogicalDType::QuantizedContinuous(_)))
        {
            return Err("resolution requires a quantized continuous field".into());
        }
        if let Some(measure) = metadata.get("pt.reference_measure") {
            let expected = match dtype {
                LogicalDType::Integer | LogicalDType::Categorical => "counting",
                LogicalDType::Continuous | LogicalDType::QuantizedContinuous(_) => "lebesgue",
            };
            if measure != expected {
                return Err(format!(
                    "unsupported reference measure {measure:?} for {dtype:?}"
                ));
            }
        }
        if metadata.contains_key("pt.atom_weight") {
            return Err("atomic reference measure is unsupported for scalar estimation".into());
        }

        let (values, validity) = match dtype {
            LogicalDType::Categorical => Self::categories(data, labels)?,
            LogicalDType::Integer => {
                if !physical.is_numeric() && *physical != DataType::Null {
                    return Err(format!("expected numeric values, got {physical:?}"));
                }
                if physical.is_floating() {
                    let numbers = cast(data, &DataType::Float64)?;
                    if numbers
                        .as_primitive::<Float64Type>()
                        .iter()
                        .flatten()
                        .any(|v| {
                            !v.is_finite()
                                || v.fract() != 0.0
                                || v < i64::MIN as f64
                                || v >= -(i64::MIN as f64)
                        })
                    {
                        return Err("value is not an exact i64 integer".into());
                    }
                }
                let values = cast(data, &DataType::Int64)?;
                let a = values.as_primitive::<Int64Type>();
                (Values::Integer(a.values().clone()), a.nulls().cloned())
            }
            LogicalDType::Continuous | LogicalDType::QuantizedContinuous(_) => {
                if !physical.is_numeric() && *physical != DataType::Null {
                    return Err(format!("expected numeric values, got {physical:?}"));
                }
                let loses_precision = match physical {
                    DataType::Int64 => data
                        .as_primitive::<Int64Type>()
                        .iter()
                        .flatten()
                        .any(|v| (v as f64) as i128 != i128::from(v)),
                    DataType::UInt64 => data
                        .as_primitive::<UInt64Type>()
                        .iter()
                        .flatten()
                        .any(|v| (v as f64) as i128 != i128::from(v)),
                    _ => false,
                };
                if loses_precision {
                    return Err("value is not exactly representable as f64".into());
                }
                match physical {
                    DataType::Float16 | DataType::Float32 => {
                        let values = cast(data, &DataType::Float32)?;
                        let a = values.as_primitive::<Float32Type>();
                        (Values::Float32(a.values().clone()), a.nulls().cloned())
                    }
                    _ => {
                        let values = cast(data, &DataType::Float64)?;
                        let a = values.as_primitive::<Float64Type>();
                        (Values::Float64(a.values().clone()), a.nulls().cloned())
                    }
                }
            }
        };
        let col = Self {
            name,
            dtype,
            data: values,
            len: data.len(),
            validity: validity.filter(|v| v.null_count() != 0),
        };
        if let LogicalDType::QuantizedContinuous(spec) = dtype {
            for i in 0..col.len() {
                if let Some(v) = col.get_f64(i) {
                    spec.quantize_value(v)
                        .map_err(|error| format!("row {i}: {error}"))?;
                }
            }
        }
        Ok(col)
    }

    /// Stable row order for split searches, with NaNs after numbers and nulls last.
    fn sorted_indices(&self) -> Vec<u32> {
        fn sort<T: Copy>(
            values: &[T],
            validity: Option<&NullBuffer>,
            compare: impl Fn(T, T) -> Ordering,
        ) -> Vec<u32> {
            let mut rows: Vec<u32> = (0..values.len() as u32).collect();
            if let Some(validity) = validity {
                rows.sort_by(|&a, &b| {
                    let (a, b) = (a as usize, b as usize);
                    match (validity.is_valid(a), validity.is_valid(b)) {
                        (true, true) => compare(values[a], values[b]),
                        (a, b) => b.cmp(&a),
                    }
                });
            } else {
                rows.sort_by(|&a, &b| compare(values[a as usize], values[b as usize]));
            }
            rows
        }
        match &self.data {
            Values::Float32(a) => sort(a, self.validity.as_ref(), |x, y| {
                x.partial_cmp(&y)
                    .unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
            }),
            Values::Float64(a) => sort(a, self.validity.as_ref(), |x, y| {
                x.partial_cmp(&y)
                    .unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
            }),
            Values::Integer(a) => sort(a, self.validity.as_ref(), |x, y| x.cmp(&y)),
            Values::Categories { codes, .. } => {
                sort(codes, self.validity.as_ref(), |x, y| x.cmp(&y))
            }
        }
    }

    fn categories(
        data: &ArrayRef,
        fitted: Option<&[String]>,
    ) -> Result<(Values, Option<NullBuffer>), String> {
        let value_type = match data.data_type() {
            DataType::Dictionary(_, value_type) => value_type.as_ref(),
            t => t,
        };
        if value_type == &DataType::Null {
            let (_, codes, validity) = UInt32Array::new_null(data.len()).into_parts();
            return Ok((
                Values::Categories {
                    codes,
                    labels: fitted.map(<[String]>::to_vec).unwrap_or_default(),
                },
                validity,
            ));
        }
        if !value_type.is_numeric()
            && !matches!(
                value_type,
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Boolean
            )
        {
            return Err(format!("unsupported categorical values {value_type:?}"));
        }
        let dictionary = cast(
            data,
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        )?;
        let dictionary = dictionary.as_dictionary::<Int32Type>();
        let values = dictionary.values().as_string::<i32>();
        let labels = fitted.map(<[String]>::to_vec).unwrap_or_else(|| {
            values
                .iter()
                .flatten()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(str::to_owned)
                .collect()
        });
        let index: HashMap<_, _> = labels
            .iter()
            .enumerate()
            .map(|(i, label)| (label.as_str(), i as u32))
            .collect();
        let remap: Vec<_> = values
            .iter()
            .map(|label| label.and_then(|s| index.get(s).copied()))
            .collect();
        let codes: UInt32Array = dictionary
            .keys_iter()
            .map(|key| key.and_then(|i| remap[i]))
            .collect();
        let (_, codes, validity) = codes.into_parts();
        Ok((Values::Categories { codes, labels }, validity))
    }
}

impl ColumnView for NativeColumn {
    fn name(&self) -> &str {
        &self.name
    }
    fn len(&self) -> usize {
        self.len
    }
    fn logical_dtype(&self) -> LogicalDType {
        self.dtype
    }
    #[inline]
    fn get_f64(&self, idx: usize) -> Option<f64> {
        match &self.data {
            Values::Float32(a) if !self.is_null(idx) => Some(f64::from(a[idx])),
            Values::Float64(a) if !self.is_null(idx) => Some(a[idx]),
            _ => None,
        }
    }
    #[inline]
    fn get_i64(&self, idx: usize) -> Option<i64> {
        match &self.data {
            Values::Integer(a) if !self.is_null(idx) => Some(a[idx]),
            _ => None,
        }
    }
    #[inline]
    fn get_cat(&self, idx: usize) -> Option<usize> {
        match &self.data {
            Values::Categories { codes, .. } if !self.is_null(idx) => Some(codes[idx] as usize),
            _ => None,
        }
    }
    #[inline]
    fn is_null(&self, idx: usize) -> bool {
        idx >= self.len || self.validity.as_ref().is_some_and(|v| v.is_null(idx))
    }
    fn cat_labels(&self) -> Option<&[String]> {
        match &self.data {
            Values::Categories { labels, .. } => Some(labels),
            _ => None,
        }
    }
}

impl NativeDataset {
    pub fn training(
        x: &PTFrame,
        y: &PTFrame,
        weights: Option<&[f64]>,
        overrides: &HashMap<String, LogicalDType>,
    ) -> Result<Self, String> {
        let n_rows = x.batch().num_rows();
        if n_rows != y.batch().num_rows() {
            return Err("features and targets have different row counts".into());
        }
        if n_rows == 0 || y.batch().num_columns() == 0 {
            return Err("training requires nonempty rows and at least one target column".into());
        }
        Self::prepare_training(x, Some(y), weights, overrides)
    }

    /// Presort a frame whose target axes, if any, already carry the target prefix.
    pub fn presorted(
        x: &PTFrame,
        overrides: &HashMap<String, LogicalDType>,
    ) -> Result<Self, String> {
        Self::prepare_training(x, None, None, overrides)
    }

    fn prepare_training(
        x: &PTFrame,
        y: Option<&PTFrame>,
        weights: Option<&[f64]>,
        overrides: &HashMap<String, LogicalDType>,
    ) -> Result<Self, String> {
        let n_rows = x.batch().num_rows();
        if n_rows > u32::MAX as usize {
            return Err("too many rows for u32 training indices".into());
        }
        let weights: Arc<[f64]> = match weights {
            Some(w) => {
                if w.len() != n_rows {
                    return Err(format!(
                        "sample weights have length {}, expected {n_rows}",
                        w.len()
                    ));
                }
                if w.iter().any(|v| !v.is_finite() || *v < 0.0) {
                    return Err("sample weights must contain finite nonnegative values".into());
                }
                let sum: f64 = w.iter().sum();
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(
                        "sample weights must have finite total mass greater than zero".into(),
                    );
                }
                Arc::from(w)
            }
            None => vec![1.0; n_rows].into(),
        };
        Self::prepare(x, y, Some(weights), &HashMap::new(), overrides)
    }

    /// Set distinct row weights for the joint, feature and target measures.
    pub fn with_measure_weights(mut self, weights: [Option<Vec<f64>>; 3]) -> Result<Self, String> {
        for (supplied, current) in weights.into_iter().zip([
            &mut self.weights_xy,
            &mut self.weights_x,
            &mut self.weights_y,
        ]) {
            if let Some(values) = supplied {
                if values.len() != self.n_rows || values.iter().any(|v| !v.is_finite() || *v < 0.0)
                {
                    return Err(
                        "measure weights must have one finite nonnegative value per row".into(),
                    );
                }
                *current = values.into();
            }
        }
        Ok(self)
    }

    pub fn prediction(
        x: &PTFrame,
        labels: &HashMap<String, Vec<String>>,
        overrides: &HashMap<String, LogicalDType>,
    ) -> Result<Self, String> {
        Self::prepare(x, None, None, labels, overrides)
    }

    fn prepare(
        x: &PTFrame,
        y: Option<&PTFrame>,
        weights: Option<Arc<[f64]>>,
        labels: &HashMap<String, Vec<String>>,
        overrides: &HashMap<String, LogicalDType>,
    ) -> Result<Self, String> {
        let n_rows = x.batch().num_rows();
        let mut columns = Vec::new();
        let mut col_index = HashMap::new();
        let mut sorted_indices = HashMap::new();
        for (frame, is_target) in std::iter::once((x, false)).chain(y.map(|y| (y, true))) {
            let batch = frame.batch();
            for (field, array) in batch.schema_ref().fields().iter().zip(batch.columns()) {
                let name = if is_target {
                    target_name(field.name())
                } else {
                    field.name().clone()
                };
                if !is_target && y.is_some() && name.starts_with(TARGET_PREFIX) {
                    return Err(format!("feature {name:?} uses the reserved target prefix"));
                }
                if col_index.insert(name.clone(), columns.len()).is_some() {
                    return Err(format!("duplicate prepared field {name:?}"));
                }
                let col = NativeColumn::new(
                    name.clone(),
                    field,
                    array,
                    overrides.get(&name).copied(),
                    labels.get(&name).map(Vec::as_slice),
                )
                .map_err(|e| {
                    format!(
                        "{} field {name:?}: {e}",
                        if name.starts_with(TARGET_PREFIX) {
                            "target"
                        } else {
                            "feature"
                        }
                    )
                })?;
                if weights.is_some() {
                    sorted_indices.insert(name, col.sorted_indices());
                }
                columns.push(col);
            }
        }
        if weights.is_some() {
            for name in overrides.keys() {
                if !col_index.contains_key(name) {
                    return Err(format!("dtype override references unknown column {name:?}"));
                }
            }
        }
        let weights = weights.unwrap_or_else(|| Arc::from([]));
        Ok(Self {
            columns,
            col_index,
            sorted_indices,
            weights_xy: weights.clone(),
            weights_x: weights.clone(),
            weights_y: weights,
            n_rows,
        })
    }
}
