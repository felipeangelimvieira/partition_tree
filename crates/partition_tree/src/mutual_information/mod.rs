mod builder;
mod categorical_cache;
mod config;
mod exploration;
mod histogram;
mod histogram_growth;
mod paired_prediction;
mod reference;
mod distribution;
pub(crate) use distribution::{EmpiricalDistributions, fitted_reference};
mod scan;

pub use builder::{BuiltMutualInformationTree, MutualInformationTreeBuilder};
pub(crate) use categorical_cache::MutualInformationCategoricalCache;
pub use config::{CoordinateOrder, MutualInformationBuilderConfig};
pub(crate) use histogram::MutualInformationHistogramCache;
pub(crate) use paired_prediction::{
    ForestMean, PairRatioContribution, PairRatioEnsemble, member_pair_contribution, tree_leaf_density_ratios,
};
pub use reference::ReferencePartitionSummary;
pub(crate) use reference::{TargetReference, TargetRules, compare_atoms, intersect};
pub(crate) use scan::CoordinateScan;
