//! # Partition Tree
//!
//! A trait-driven, extensible partition tree implementation that models
//! conditional density estimation via recursive space partitioning.
//!
//! ## Overview
//!
//! The library is built around four key extension points:
//!
//! | Trait                    | Purpose                                          |
//! |--------------------------|--------------------------------------------------|
//! | [`LossFunc`]             | Defines split gain (conditional, balanced, custom)|
//! | [`ColumnSplitSearcher`]  | Per-dtype split algorithm                        |
//! | [`DTypePlugin`]          | Dtype-specific rules and searchers               |
//! | [`DatasetView`]          | Backend-agnostic tabular data access             |
//!
//! ## Architecture
//!
//! ```text
//!   DatasetView (native columns)
//!        │
//!        ▼
//!   TreeBuilder ──► SplitSearcher ──► DTypeRegistry
//!        │               │                  │
//!        │               ▼                  ▼
//!        │          ColumnSplitSearcher   DTypePlugin
//!        │          (Continuous / Cat.)   (rules, searchers)
//!        │
//!        ▼
//!   Tree (FittedNode arena + leaves + split history)
//! ```
//!
//! ## Quick Start
//!
//! ```rust,ignore
//! use std::sync::Arc;
//! use partition_tree::{
//!     TreeBuilder, TreeBuilderConfig, SplitRestrictions,
//!     ConditionalLogLoss, DTypeRegistry, NativeDataset,
//! };
//!
//! // 1. Prepare the training columns
//! let dataset = NativeDataset::training(&x, &y, None, &Default::default())?;
//!
//! // 2. Configure and build
//! let config = TreeBuilderConfig {
//!     max_leaves: 8,
//!     boundaries_expansion_factor: 0.0,
//!     restrictions: SplitRestrictions { max_depth: 5, ..Default::default() },
//! };
//! let loss = Box::new(ConditionalLogLoss);
//! let registry = Arc::new(DTypeRegistry::default());
//! let tree = TreeBuilder::new(config, loss, registry).unwrap().build(&dataset);
//!
//! // 3. Inspect results
//! println!("{tree}");
//! ```

// ── Core modules ────────────────────────────────────────────────────────────

pub mod api;
pub mod artifact;
pub mod balancing;
mod binning;
pub mod cell;
pub mod column_split;
pub mod conf;
pub mod dataset_view;
pub mod dtype_plugin;
pub mod estimators;
pub mod flow;
pub mod frame;
mod growth;
pub mod interaction;
pub mod learning_rate;
pub mod loss;
pub mod node;
pub mod outcome_base;
pub mod parallelism;
pub mod predict;
pub mod rule;
pub mod rules;
pub mod selection;
pub mod serde;
pub mod split_result;
pub mod split_searcher;
pub mod tree;
pub mod tree_builder;
pub mod validation;
pub mod x_split;

// ── Re-exports for convenience ──────────────────────────────────────────────

pub use api::{FitError, PredictError};
pub use frame::PTFrame;
pub use selection::SplitSelection;

/// Loss function trait and built-in implementations.
pub use loss::{
    BalancedLogLoss, CellStats, ConditionalLogLoss, DensityRatioSquaredError,
    InverseWeightSquaredError, LossFunc, MeanIntegratedSquaredError, ReferenceMeasure,
    ScoreContext, SplitObjective,
};

pub use balancing::{
    BalancingTreeBuilder, BalancingTreeBuilderConfig, BuiltBalancingTree, CoordinateOrder,
    ReferencePartitionSummary,
};

pub use binning::{DEFAULT_HISTOGRAM_MAX_BINS, validate_max_bins};
pub use x_split::{XHistogramConfig, XSplitBackend};

/// Multi-dimensional partition constraint.
pub use cell::Cell;

/// Rule types and dtype-erased rule trait.
pub use rule::{DynRule, DynValue};
pub use rules::ContinuousInterval;

/// Split result types, restrictions, and priority-queue entry.
pub use split_result::{
    CandidateSplit, CategoricalSplitOp, ContinuousSplitOp, IntegerSplitOp,
    QuantizedContinuousSplitOp, SplitKind, SplitOp, SplitPoint, SplitRestrictions,
};

/// Dataset abstraction and native columnar implementation.
pub use dataset_view::{
    ColumnView, DatasetView, LogicalDType, LogicalDTypeKind, NativeColumn, NativeDataset,
    QuantizedContinuousSpec,
};

/// Construction-time tree node.
pub use node::Node;

/// Per-column split search trait and built-in implementations.
pub use column_split::{
    CategoricalColumnSplitSearcher, ColumnSplitSearcher, ContinuousColumnSplitSearcher,
    IntegerColumnSplitSearcher, QuantizedContinuousColumnSplitSearcher,
};

/// Dtype plugin trait and registry.
pub use dtype_plugin::{
    CategoricalPlugin, ContinuousPlugin, DTypePlugin, DTypeRegistry, IntegerPlugin,
    QuantizedContinuousPlugin,
};

/// Multi-column split orchestrator.
pub use split_searcher::SplitSearcher;

/// Tree builder configuration and best-first construction.
pub use tree_builder::{TreeBuilder, TreeBuilderConfig};

/// Fitted tree, nodes, split records, and leaf summaries.
pub use tree::{FittedNode, LeafInfo, SplitRecord, Tree};

/// Prediction types: conditioned cells, piecewise distributions, and mean vectors.
pub use predict::ConditionalDistributions;
pub use predict::{
    ConditionedCell, DensityRatioCell, MeanVector, PiecewiseConstantDistribution,
    PiecewiseDensityRatioDistribution, TargetReferenceSummary,
};

/// Partition tree estimator.
pub use estimators::{
    PartitionTree, PartitionTreeFittedState, PartitionTreeParams, ResearchDiagnosticsError,
};

/// Balancing tree and forest estimators.
pub use estimators::{BalancingPartitionForest, BalancingPartitionTree};

/// Partition forest estimator.
pub use estimators::{PartitionForest, PartitionForestFittedState, PartitionForestParams};

/// Stacked-flow estimator and its base-CDF configuration.
/// Members retain fitting order: an exhaustive anchor followed by random-pair
/// members. Fitted diagnostics use the same member-major order.
pub use flow::{BaseCdf, BaseCdfKind, FlowPartitionTree};
