mod builder;
mod categorical_cache;
mod config;
pub(crate) mod distribution;
mod exploration;
mod histogram;
mod histogram_growth;
mod paired_prediction;
mod reference;
pub(crate) use distribution::{EmpiricalDistributions, fitted_reference};
mod scan;

pub use builder::{BalancingTreeBuilder, BuiltBalancingTree};
pub(crate) use categorical_cache::BalancingCategoricalCache;
pub use config::{BalancingTreeBuilderConfig, CoordinateOrder};
pub(crate) use histogram::BalancingHistogramCache;
pub(crate) use paired_prediction::{
    ForestMean, PairRatioContribution, PairRatioEnsemble, member_pair_contribution,
    tree_leaf_density_ratios,
};
pub use reference::ReferencePartitionSummary;
pub(crate) use reference::{TargetReference, TargetRules, compare_atoms, intersect};
pub(crate) use scan::CoordinateScan;

pub(crate) fn validate_feature_columns(
    x: &estimators::PTFrame,
    schema: Option<&[(String, crate::LogicalDType)]>,
) -> Result<(), estimators::api::PredictError> {
    use estimators::api::PredictError;
    let schema = schema.ok_or(PredictError::NotFitted)?;
    let names = schema
        .iter()
        .map(|(name, _)| name.as_str())
        .filter(|name| !name.starts_with(crate::conf::TARGET_PREFIX));
    if x.width() == names.clone().count()
        && names
            .clone()
            .all(|name| x.batch().column_by_name(name).is_some())
    {
        return Ok(());
    }
    Err(PredictError::InvalidInput(format!(
        "expected feature columns {:?}, got {:?}",
        names.collect::<Vec<_>>(),
        x.column_names().collect::<Vec<_>>()
    )))
}
