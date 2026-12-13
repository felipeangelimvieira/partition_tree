use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{Field, Schema};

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
        for field in batch.schema_ref().fields() {
            if !names.insert(field.name()) {
                return Err(format!("duplicate field {:?}", field.name()));
            }
        }
        Ok(Self { batch })
    }

    pub fn batch(&self) -> &RecordBatch {
        &self.batch
    }

    /// Replace the selected field's metadata, sharing all column buffers.
    pub fn with_field_metadata(
        &self,
        name: &str,
        metadata: HashMap<String, String>,
    ) -> Result<Self, String> {
        self.map_field(name, |field| field.with_metadata(metadata))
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
