//! Shared helper backing the `apply_xy` entrypoints.
//!
//! `fit` adds the configured target prefix before joining targets onto the
//! features. `apply_xy` accepts targets in the caller's own naming, so it has to
//! apply the same prefixing — and verify the tree's full target schema is
//! actually present, since a silently missing target column would be routed as
//! a null rather than reported.

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::Schema;
use estimators::PTFrame;
use estimators::api::PredictError;
use std::sync::Arc;

use crate::conf::original_target_name;
use crate::dataset_view::{DatasetView, LogicalDType};

/// Prefix `y`'s columns as `fit` does, check it against `required_targets`, and
/// join it onto `x`.
///
/// `required_targets` holds the already-prefixed names the tree constrains,
/// as returned by [`Tree::target_schema`](crate::tree::Tree::target_schema).
///
/// Null *values* inside a target column are legal — they route through the
/// rules' `accept_none` flag. Only a missing *column* is an error.
pub(crate) fn join_targets(
    x: &PTFrame,
    y: &PTFrame,
    required_targets: &[String],
) -> Result<PTFrame, PredictError> {
    if y.height() != x.height() {
        return Err(PredictError::InvalidInput(format!(
            "apply_xy: y has {} rows but x has {}",
            y.height(),
            x.height()
        )));
    }

    let y = align_target_columns(y, required_targets)?;

    let fields = [x, &y]
        .into_iter()
        .flat_map(|frame| frame.batch().schema_ref().fields().iter().cloned());
    let columns = [x, &y]
        .into_iter()
        .flat_map(|frame| frame.batch().columns().iter().cloned())
        .collect();
    let options = RecordBatchOptions::new().with_row_count(Some(x.height()));
    let batch = RecordBatch::try_new_with_options(
        Arc::new(Schema::new(fields.collect::<Vec<_>>())),
        columns,
        &options,
    )
    .map_err(|error| PredictError::InvalidInput(error.to_string()))?;
    PTFrame::from_batch(batch).map_err(PredictError::InvalidInput)
}

/// Align one complete fitted or caller target schema without reusing a column.
pub(crate) fn align_target_columns(
    y: &PTFrame,
    required_targets: &[String],
) -> Result<PTFrame, PredictError> {
    if y.width() == required_targets.len() {
        for internal in [true, false] {
            let names = required_targets.iter().map(|target| {
                if internal {
                    target.as_str()
                } else {
                    original_target_name(target)
                }
            });
            if let Ok(aligned) = y.select(&names.collect::<Vec<_>>()) {
                let batch = aligned.batch();
                let fields = batch
                    .schema_ref()
                    .fields()
                    .iter()
                    .zip(required_targets)
                    .map(|(field, name)| field.as_ref().clone().with_name(name))
                    .collect::<Vec<_>>();
                let options = RecordBatchOptions::new().with_row_count(Some(y.height()));
                let batch = RecordBatch::try_new_with_options(
                    Arc::new(Schema::new(fields)),
                    batch.columns().to_vec(),
                    &options,
                )
                .map_err(|error| PredictError::InvalidInput(error.to_string()))?;
                return PTFrame::from_batch(batch).map_err(PredictError::InvalidInput);
            }
        }
    }
    Err(PredictError::InvalidInput(format!(
        "expected target columns {required_targets:?} or their caller names; got {:?}",
        y.column_names().collect::<Vec<_>>()
    )))
}

/// Reject targets whose logical dtype differs from the fitted tree's.
///
/// `DynRule::contains` returns `false` for a `DynValue` of the wrong variant.
/// A mismatched dtype would send every row down the same branch at a target split.
pub(crate) fn validate_target_dtypes(
    dataset: &dyn DatasetView,
    target_schema: &[(String, LogicalDType)],
) -> Result<(), PredictError> {
    for (name, expected) in target_schema {
        let column = dataset.column(name).ok_or_else(|| {
            PredictError::InvalidInput(format!("missing prediction target column '{name}'"))
        })?;
        let actual = column.logical_dtype();
        if actual != *expected {
            return Err(PredictError::InvalidInput(format!(
                "prediction target '{name}' has logical dtype {actual:?}, expected {expected:?}"
            )));
        }
    }
    Ok(())
}
