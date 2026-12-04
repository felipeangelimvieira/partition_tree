pub mod forest;
pub mod mutual_information_forest;
pub mod mutual_information_tree;
pub mod partition_state;
pub(crate) mod target_join;
pub mod tree;

pub use forest::{PartitionForest, PartitionForestParams};
pub use mutual_information_forest::BalancingPartitionForest;
pub use mutual_information_tree::BalancingPartitionTree;
pub use tree::{PartitionTree, PartitionTreeParams};
pub use partition_state::{
    FeatureImportances, PartitionForestFittedState, PartitionLeaf, PartitionResearchDiagnostics,
    PartitionTreeDiagnostics, PartitionTreeFittedState, PartitionTreePredictor,
    ResearchDiagnosticsError, ResearchNode,
};

use estimators::api::FitError;
use polars::prelude::{DataFrame, Float64Chunked};

pub(crate) fn validate_feature_names(x: &DataFrame) -> Result<(), FitError> {
    if let Some(name) = x
        .get_column_names()
        .into_iter()
        .find(|name| name.starts_with(crate::conf::TARGET_PREFIX))
    {
        return Err(FitError::InvalidInput(format!(
            "feature column '{name}' uses reserved target prefix '{}'",
            crate::conf::TARGET_PREFIX
        )));
    }
    Ok(())
}

pub(crate) fn sample_weight_values(
    sample_weights: Option<&Float64Chunked>,
    expected_len: usize,
) -> Result<Option<Vec<f64>>, FitError> {
    let Some(sample_weights) = sample_weights else {
        return Ok(None);
    };
    if sample_weights.len() != expected_len {
        return Err(FitError::InvalidInput(format!(
            "sample weights have length {}, expected {expected_len}",
            sample_weights.len()
        )));
    }
    let values = sample_weights
        .into_iter()
        .map(|value| {
            value.ok_or_else(|| {
                FitError::InvalidInput("sample weights must not contain nulls".to_string())
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values
        .iter()
        .any(|weight| !weight.is_finite() || *weight < 0.0)
    {
        return Err(FitError::InvalidInput(
            "sample weights must contain only finite non-negative values".to_string(),
        ));
    }
    let total = values.iter().sum::<f64>();
    if !total.is_finite() || total <= 0.0 {
        return Err(FitError::InvalidInput(
            "the sum of the sample weights must be finite and greater than zero".to_string(),
        ));
    }
    Ok(Some(values))
}
