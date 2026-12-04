//! Shared helper backing the `apply_xy` entrypoints.
//!
//! `fit` adds the configured target prefix before joining targets onto the
//! features. `apply_xy` accepts targets in the caller's own naming, so it has to
//! apply the same prefixing — and verify the tree's full target schema is
//! actually present, since a silently missing target column would be routed as
//! a null rather than reported.

use estimators::api::PredictError;
use polars::prelude::*;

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
    x: &DataFrame,
    y: &DataFrame,
    required_targets: &[String],
) -> Result<DataFrame, PredictError> {
    if y.height() != x.height() {
        return Err(PredictError::InvalidInput(format!(
            "apply_xy: y has {} rows but x has {}",
            y.height(),
            x.height()
        )));
    }

    let y = align_target_columns(y, required_targets)?;

    polars::functions::concat_df_horizontal(&[x.clone(), y], true)
        .map_err(|error| PredictError::InvalidInput(error.to_string()))
}

/// Align one complete fitted or caller target schema without reusing a column.
pub(crate) fn align_target_columns(
    y: &DataFrame,
    required_targets: &[String],
) -> Result<DataFrame, PredictError> {
    if y.width() == required_targets.len() {
        for internal in [true, false] {
            let names = required_targets.iter().map(|target| {
                if internal {
                    target.as_str()
                } else {
                    original_target_name(target)
                }
            });
            if let Ok(mut aligned) = y.select(names) {
                aligned
                    .set_column_names(required_targets.iter().map(String::as_str))
                    .map_err(|error| PredictError::InvalidInput(error.to_string()))?;
                return Ok(aligned);
            }
        }
    }
    Err(PredictError::InvalidInput(format!(
        "expected target columns {required_targets:?} or their caller names; got {:?}",
        y.get_column_names()
    )))
}

/// Reject targets whose logical dtype differs from the fitted tree's.
///
/// `DynRule::contains` returns `false` for a `DynValue` of the wrong variant,
/// so a mismatched dtype makes *every* target rule fail and every row walks the
/// same branch at every target split — silently reproducing the routing defect
/// `apply_xy` exists to avoid. The mutual-information estimators already guard
/// this via `validate_target_schema`; this is the same check for the others.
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
