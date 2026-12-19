//! Routing and conditional distribution prediction for partition trees.
//!
//! This module provides the types and methods for conditional prediction
//! from fitted partition trees:
//!
//! | Type                              | Purpose                                       |
//! |-----------------------------------|-----------------------------------------------|
//! | [`ConditionedCell`]               | Leaf cell projected to target space + mass     |
//! | [`PiecewiseConstantDistribution`] | Piecewise-constant conditional distribution    |
//! | [`MeanVector`]                    | Per-target-column mean (type alias)            |
//!
//! ## Usage
//!
//! ```rust,ignore
//! // Single-tree prediction
//! let dists = tree.predict_distributions(&dataset);
//! let means = tree.predict_mean_vectors(&dataset);
//! let df    = tree.predict_mean(&dataset);
//!
//! // Ensemble prediction
//! let ens = PiecewiseConstantDistribution::ensemble(&[&d1, &d2]);
//! let ens_mean = ens.mean_vector();
//! ```
pub mod compact_tree;
pub mod conditional;
pub mod conditioned_cell;
pub mod density_ratio_distribution;
pub mod geometric;
pub mod piecewise_distribution;

pub use compact_tree::{
    AxisId, AxisRole, AxisSpec, CompactNode, CompactRule, CompactTree, LeafId, NodeId,
    OutcomeRegion, PredictionSchema,
};
mod interval_batch;
pub use interval_batch::IntervalBatch;
mod marginal_reference;
pub use marginal_reference::MarginalReference;
mod mixture;
pub use conditional::{ConditionalDistributions, PredictDistribution};
pub use conditioned_cell::ConditionedCell;
pub use density_ratio_distribution::{
    DensityRatioCell, DensityRatioNormalization, PiecewiseDensityRatioDistribution,
    TargetReferenceSummary,
};
pub use mixture::MarginalPredict;
pub use piecewise_distribution::{MeanVector, PiecewiseConstantDistribution};

pub mod events;
pub(crate) mod sampling;
