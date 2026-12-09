use arrow_array::{ArrayRef, Float64Array};
use std::sync::Arc;

pub fn floats<V: Into<Option<f64>>>(values: impl IntoIterator<Item = V>) -> ArrayRef {
    Arc::new(Float64Array::from_iter(values.into_iter().map(Into::into)))
}
