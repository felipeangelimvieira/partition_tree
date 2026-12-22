mod interval;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::dataset_view::{ColumnView, LogicalDType, NativeColumn, QuantizedContinuousSpec};
use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Field, Schema};

/// Closed bounds in the original units of a continuous field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousSupport(f64, f64);

impl ContinuousSupport {
    pub const UNIT: Self = Self(0.0, 1.0);

    pub fn new(lower: f64, upper: f64) -> Result<Self, String> {
        if !lower.is_finite() || !upper.is_finite() || lower >= upper {
            return Err("support requires finite endpoints with lower < upper".into());
        }
        Ok(Self(lower, upper))
    }

    pub fn bounds(self) -> (f64, f64) {
        (self.0, self.1)
    }

    pub fn write_metadata(self, metadata: &mut HashMap<String, String>) {
        metadata.insert("pt.support.lower".into(), self.0.to_string());
        metadata.insert("pt.support.upper".into(), self.1.to_string());
    }

    pub(crate) fn check(self, low: f64, high: f64, row: usize) -> Result<(), String> {
        if low >= self.0 && high <= self.1 {
            Ok(())
        } else {
            Err(format!(
                "row {row}: observation outside support [{}, {}]",
                self.0, self.1
            ))
        }
    }
}

/// The interpretation of one Arrow field, shared by storage and consumers.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldSemantics {
    pub domain: Option<LogicalDType>,
    pub support: Option<ContinuousSupport>,
    pub declared: bool,
    pub observation: String,
    pub reference_measure: Option<String>,
    pub atom_weight: Option<f64>,
}

impl FieldSemantics {
    pub fn outcome_form(&self) -> crate::api::OutcomeForm {
        use crate::api::OutcomeForm;
        match self.observation.as_str() {
            "interval" => OutcomeForm::QuantizedInterval,
            "range" => OutcomeForm::ExplicitInterval,
            "class_set" => OutcomeForm::ClassSet,
            "piecewise" => OutcomeForm::Distribution,
            _ => OutcomeForm::Point,
        }
    }

    pub const METADATA_KEYS: [&'static str; 7] = [
        "pt.logical_dtype",
        "pt.resolution",
        "pt.observation",
        "pt.reference_measure",
        "pt.atom_weight",
        "pt.support.lower",
        "pt.support.upper",
    ];

    pub fn decode(field: &Field) -> Result<Self, String> {
        let metadata = field.metadata();
        let inferred = match field.data_type() {
            _ if metadata.get("pt.observation").map(String::as_str) == Some("range") => {
                Some(LogicalDType::Continuous)
            }
            _ if metadata.contains_key("pt.numpy_dtype") => Some(LogicalDType::Continuous),
            DataType::Null | DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                Some(LogicalDType::Continuous)
            }
            dt if dt.is_integer() => Some(LogicalDType::Integer),
            DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Dictionary(_, _)
            | DataType::Boolean => Some(LogicalDType::Categorical),
            _ => None,
        };
        let domain = match metadata.get("pt.logical_dtype").map(String::as_str) {
            None => inferred,
            Some("continuous") => Some(LogicalDType::Continuous),
            Some("integer") => Some(LogicalDType::Integer),
            Some("categorical") => Some(LogicalDType::Categorical),
            Some("quantized_continuous") => Some(LogicalDType::quantized_continuous(
                metadata
                    .get("pt.resolution")
                    .ok_or("missing quantization resolution")?
                    .parse()
                    .map_err(|_| "invalid quantization resolution")?,
            )?),
            Some(other) => return Err(format!("unknown logical dtype {other:?}")),
        };
        let support = match (
            metadata.get("pt.support.lower"),
            metadata.get("pt.support.upper"),
        ) {
            (None, None) => None,
            (Some(low), Some(high)) if domain == Some(LogicalDType::Continuous) => {
                Some(ContinuousSupport::new(
                    low.parse().map_err(|_| "invalid lower support endpoint")?,
                    high.parse().map_err(|_| "invalid upper support endpoint")?,
                )?)
            }
            (Some(_), Some(_)) => return Err("support requires a continuous field".into()),
            _ => return Err("support requires both endpoints".into()),
        };
        if metadata.contains_key("pt.resolution")
            && !matches!(domain, Some(LogicalDType::QuantizedContinuous(_)))
        {
            return Err("resolution requires a quantized continuous field".into());
        }
        if matches!(domain, Some(LogicalDType::QuantizedContinuous(_)))
            && metadata.contains_key("pt.observation")
        {
            return Err(
                "grid measurements require implicit interval observations without pt.observation"
                    .into(),
            );
        }
        let observation = metadata
            .get("pt.observation")
            .map(String::as_str)
            .unwrap_or("point");
        if !matches!(observation, "point" | "range" | "class_set" | "piecewise") {
            return Err(format!("unknown observation {observation:?}"));
        }
        if observation == "range"
            && !matches!(
                domain,
                Some(LogicalDType::Continuous | LogicalDType::Integer)
            )
        {
            return Err("intervals require a continuous or integer domain".into());
        }
        if observation == "point"
            && matches!(
                domain,
                Some(
                    LogicalDType::Continuous
                        | LogicalDType::Integer
                        | LogicalDType::QuantizedContinuous(_)
                )
            )
            && !field.data_type().is_numeric()
            && *field.data_type() != DataType::Null
            && !metadata.contains_key("pt.numpy_dtype")
        {
            return Err("numeric domain requires numeric physical values".into());
        }
        let reference_measure = metadata.get("pt.reference_measure").cloned();
        if let Some(measure) = reference_measure.as_deref() {
            let valid = match domain {
                Some(dtype)
                    if dtype != LogicalDType::Categorical
                        && !metadata.contains_key("pt.logical_dtype") =>
                {
                    matches!(measure, "lebesgue" | "counting" | "lebesgue_plus_zero_atom")
                }
                Some(LogicalDType::Continuous | LogicalDType::QuantizedContinuous(_)) => {
                    matches!(measure, "lebesgue" | "lebesgue_plus_zero_atom")
                }
                Some(LogicalDType::Integer | LogicalDType::Categorical) => measure == "counting",
                None => false,
            };
            if !valid {
                return Err("incompatible reference measure".into());
            }
        }
        let atom_weight = metadata
            .get("pt.atom_weight")
            .map(|v| v.parse::<f64>().map_err(|_| "invalid atom weight"))
            .transpose()?;
        if reference_measure.as_deref() == Some("lebesgue_plus_zero_atom") {
            if !atom_weight.is_some_and(|v| v.is_finite() && v > 0.) {
                return Err("a reference atom requires a positive finite weight".into());
            }
        } else if atom_weight.is_some() {
            return Err("atom weight requires a mixed reference measure".into());
        }
        Ok(Self {
            domain,
            support,
            declared: metadata.contains_key("pt.logical_dtype"),
            observation: if matches!(domain, Some(LogicalDType::QuantizedContinuous(_))) {
                "interval".into()
            } else {
                observation.into()
            },
            reference_measure,
            atom_weight,
        })
    }
}

/// An immutable table of uniquely named columns for estimator inputs and outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct PTFrame {
    batch: RecordBatch,
}

impl PTFrame {
    pub fn from_columns<N: AsRef<str>>(
        columns: impl IntoIterator<Item = (N, ArrayRef)>,
    ) -> Result<Self, String> {
        RecordBatch::try_from_iter(columns)
            .map_err(|error| error.to_string())
            .and_then(Self::from_batch)
    }

    pub fn height(&self) -> usize {
        self.batch.num_rows()
    }

    pub fn width(&self) -> usize {
        self.batch.num_columns()
    }

    pub fn column_names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.batch
            .schema_ref()
            .fields()
            .iter()
            .map(|field| field.name().as_str())
    }

    pub fn empty_with_height(rows: usize) -> Self {
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        let batch =
            RecordBatch::try_new_with_options(Arc::new(Schema::empty()), Vec::new(), &options)
                .expect("an empty schema accepts any row count");
        Self { batch }
    }

    pub fn rename(&self, name: &str, replacement: &str) -> Result<Self, String> {
        self.map_field(name, |field| field.with_name(replacement))
    }

    pub fn slice(&self, start: usize, length: usize) -> Self {
        let start = start.min(self.height());
        Self {
            batch: self.batch.slice(start, length.min(self.height() - start)),
        }
    }

    pub fn from_batch(batch: RecordBatch) -> Result<Self, String> {
        let mut names = HashSet::with_capacity(batch.num_columns());
        for (index, field) in batch.schema_ref().fields().iter().enumerate() {
            let semantics = FieldSemantics::decode(field)
                .map_err(|error| format!("field {:?}: {error}", field.name()))?;
            if matches!(semantics.domain, Some(LogicalDType::QuantizedContinuous(_))) {
                NativeColumn::new(field.name().clone(), field, batch.column(index), None, None)
                    .map_err(|error| format!("field {:?}: {error}", field.name()))?;
            }
            if semantics.observation == "range" {
                interval::validate(field.name(), batch.column(index), semantics.domain)?;
            }
            if !names.insert(field.name()) {
                return Err(format!("duplicate field {:?}", field.name()));
            }
        }
        Ok(Self { batch })
    }

    pub fn quantize(&self, resolutions: &[(&str, f64)]) -> Result<Self, String> {
        let schema = self.batch.schema_ref();
        let mut fields = schema.fields().to_vec();
        for &(name, resolution) in resolutions {
            let spec = QuantizedContinuousSpec::new(resolution)
                .map_err(|error| format!("field {name:?}, resolution {resolution}: {error}"))?;
            let index = schema.index_of(name).map_err(|e| e.to_string())?;
            let field = fields[index].as_ref();
            let semantics = FieldSemantics::decode(field)?;
            Self::validate_grid_resolution(field, Some(LogicalDType::QuantizedContinuous(spec)))?;
            match semantics.domain {
                Some(LogicalDType::QuantizedContinuous(_)) => continue,
                Some(LogicalDType::Continuous) if semantics.observation == "point" => {}
                _ => {
                    return Err(format!(
                        "field {name:?}: quantization requires a continuous point measurement"
                    ));
                }
            }
            let mut metadata = field.metadata().clone();
            metadata.insert("pt.logical_dtype".into(), "quantized_continuous".into());
            metadata.insert("pt.resolution".into(), resolution.to_string());
            fields[index] = Arc::new(field.clone().with_metadata(metadata));
        }
        let schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
        let options = RecordBatchOptions::new().with_row_count(Some(self.height()));
        Self::from_batch(
            RecordBatch::try_new_with_options(schema, self.batch.columns().to_vec(), &options)
                .map_err(|e| e.to_string())?,
        )
    }

    pub fn representatives(&self, name: &str) -> Result<arrow_array::Float64Array, String> {
        let (column, spec) = self.grid_column(name)?;
        (0..self.height())
            .map(|row| {
                column
                    .get_f64(row)
                    .map(|value| {
                        spec.quantize_value(value).and_then(|index| {
                            let value = index as f64 * spec.resolution();
                            if value.is_finite() {
                                Ok(value)
                            } else {
                                Err(format!(
                                    "field {name:?}, row {row}: representative is not representable"
                                ))
                            }
                        })
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()
            .map(arrow_array::Float64Array::from)
    }

    fn grid_column(&self, name: &str) -> Result<(NativeColumn, QuantizedContinuousSpec), String> {
        let index = self
            .batch
            .schema_ref()
            .index_of(name)
            .map_err(|e| e.to_string())?;
        let field = self.batch.schema_ref().field(index);
        let Some(LogicalDType::QuantizedContinuous(spec)) = FieldSemantics::decode(field)?.domain
        else {
            return Err(format!("field {name:?}: expected a grid column"));
        };
        Ok((
            NativeColumn::new(name.into(), field, self.batch.column(index), None, None)?,
            spec,
        ))
    }

    pub fn intervals(&self, name: &str) -> Result<arrow_array::StructArray, String> {
        let index = self
            .batch
            .schema_ref()
            .index_of(name)
            .map_err(|e| e.to_string())?;
        let field = self.batch.schema_ref().field(index);
        if matches!(
            FieldSemantics::decode(field)?.domain,
            Some(LogicalDType::QuantizedContinuous(_))
        ) {
            let (column, spec) = self.grid_column(name)?;
            let mut low = Vec::with_capacity(self.height());
            let mut high = Vec::with_capacity(self.height());
            let mut valid = Vec::with_capacity(self.height());
            for row in 0..self.height() {
                let bounds = column
                    .get_f64(row)
                    .map(|value| {
                        let index = spec.quantize_value(value)?;
                        let next = index.checked_add(1).ok_or("grid upper index overflow")?;
                        let a =
                            crate::rules::QuantizedContinuousInterval::split_boundary_from_index(
                                index,
                                spec.resolution(),
                            );
                        let b =
                            crate::rules::QuantizedContinuousInterval::split_boundary_from_index(
                                next,
                                spec.resolution(),
                            );
                        if !a.is_finite() || !b.is_finite() || a >= b {
                            return Err("grid bounds are not representable".to_string());
                        }
                        Ok((a, b))
                    })
                    .transpose()
                    .map_err(|error| format!("field {name:?}, row {row}: {error}"))?;
                valid.push(bounds.is_some());
                low.push(bounds.map(|v| v.0));
                high.push(bounds.map(|v| v.1));
            }
            let arrays: Vec<ArrayRef> = vec![
                Arc::new(arrow_array::Float64Array::from(low)),
                Arc::new(arrow_array::Float64Array::from(high)),
                Arc::new(arrow_array::BooleanArray::from(vec![true; self.height()])),
                Arc::new(arrow_array::BooleanArray::from(vec![false; self.height()])),
            ];
            let fields = ["low", "high", "lower_closed", "upper_closed"]
                .iter()
                .zip(&arrays)
                .map(|(name, array)| Arc::new(Field::new(*name, array.data_type().clone(), true)))
                .collect::<Vec<_>>();
            return Ok(arrow_array::StructArray::new(
                fields.into(),
                arrays,
                Some(arrow_buffer::NullBuffer::from(valid)),
            ));
        }
        if FieldSemantics::decode(field)?.observation != "range" {
            return Err(format!("field {name:?}: expected an interval column"));
        }
        Ok(self
            .batch
            .column(index)
            .as_any()
            .downcast_ref::<arrow_array::StructArray>()
            .ok_or_else(|| format!("field {name:?}: expected a struct array"))?
            .clone())
    }

    pub fn batch(&self) -> &RecordBatch {
        &self.batch
    }

    /// Set the closed range of a continuous coordinate, preserving other field metadata.
    pub fn with_support(&self, name: &str, support: ContinuousSupport) -> Result<Self, String> {
        let field = self
            .batch
            .schema_ref()
            .field_with_name(name)
            .map_err(|e| e.to_string())?;
        let mut metadata = field.metadata().clone();
        support.write_metadata(&mut metadata);
        self.with_field_metadata(name, metadata)
    }

    /// Replace the selected field's metadata, sharing all column buffers.
    pub fn with_field_metadata(
        &self,
        name: &str,
        metadata: HashMap<String, String>,
    ) -> Result<Self, String> {
        let field = self
            .batch
            .schema_ref()
            .field_with_name(name)
            .map_err(|e| e.to_string())?;
        let replacement = field.clone().with_metadata(metadata.clone());
        let semantics = FieldSemantics::decode(&replacement)
            .map_err(|error| format!("field {name:?}: {error}"))?;
        Self::validate_grid_resolution(field, semantics.domain)?;
        self.map_field(name, |field| field.with_metadata(metadata))
    }

    fn validate_grid_resolution(field: &Field, domain: Option<LogicalDType>) -> Result<(), String> {
        if let (
            Some(LogicalDType::QuantizedContinuous(existing)),
            Some(LogicalDType::QuantizedContinuous(requested)),
        ) = (FieldSemantics::decode(field)?.domain, domain)
        {
            if existing.resolution() != requested.resolution() {
                return Err(format!(
                    "field {:?}: quantize the original frame to change resolution",
                    field.name()
                ));
            }
        }
        Ok(())
    }

    fn map_field(&self, name: &str, update: impl FnOnce(Field) -> Field) -> Result<Self, String> {
        let schema = self.batch.schema_ref();
        let index = schema.index_of(name).map_err(|error| error.to_string())?;
        let mut fields = schema.fields().to_vec();
        fields[index] = Arc::new(update(fields[index].as_ref().clone()));
        let schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
        let batch = RecordBatch::try_new(schema, self.batch.columns().to_vec())
            .map_err(|error| error.to_string())?;
        Self::from_batch(batch)
    }

    /// Gather rows in the supplied order, including repeated indices.
    pub fn take(&self, rows: &[usize]) -> Result<Self, String> {
        if let Some(index) = rows.iter().find(|&&i| i >= self.batch.num_rows()) {
            return Err(format!(
                "row index {index} exceeds frame height {}",
                self.batch.num_rows()
            ));
        }
        let indices = arrow_array::UInt64Array::from_iter_values(rows.iter().map(|&i| i as u64));
        let columns = self
            .batch
            .columns()
            .iter()
            .map(|column| arrow_select::take::take(column.as_ref(), &indices, None))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        let options = RecordBatchOptions::new().with_row_count(Some(rows.len()));
        let batch = RecordBatch::try_new_with_options(self.batch.schema(), columns, &options)
            .map_err(|error| error.to_string())?;
        Ok(Self { batch })
    }

    /// Select columns in order, sharing their buffers and retaining the row count.
    pub fn select(&self, names: &[&str]) -> Result<Self, String> {
        let schema = self.batch.schema_ref();
        let indices = names
            .iter()
            .map(|name| schema.index_of(name))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        let batch = self
            .batch
            .project(&indices)
            .map_err(|error| error.to_string())?;
        Self::from_batch(batch)
    }
}
