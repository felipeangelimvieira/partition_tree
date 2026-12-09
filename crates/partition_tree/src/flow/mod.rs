//! Stacked-Flow Partition Tree: boosting by composition of conditional
//! transports (scalar continuous outcome).

pub(crate) fn flow_target_name() -> &'static str {
    static NAME: std::sync::LazyLock<String> =
        std::sync::LazyLock::new(|| crate::conf::target_name("u"));
    NAME.as_str()
}

mod conditional;
mod dataset;
mod fiber_law;
mod online_quantile;
mod outcome_base;
mod predict;
mod projected_builder;
mod projected_dataset;
mod projected_split;
mod quantized_distribution;
mod quantized_predict;
mod split_gain;
#[cfg(feature = "flow-fit-telemetry")]
mod telemetry;
#[cfg(test)]
#[path = "../../tests/support/flow_frame.rs"]
mod test_frame;
mod validation;

#[path = "../artifact/flow.rs"]
mod artifact;
pub mod base_cdf;
pub mod flow_tree;
pub mod interval_state;
pub mod layer;
pub mod member;
pub(crate) mod pair_candidates;
pub mod transport;

pub use base_cdf::{BaseCdf, BaseCdfKind};
pub use flow_tree::{FlowPartitionTree, FlowTargetKind, ValidationCriterion};
pub use layer::FlowLayer;
pub use member::FlowMember;
pub use outcome_base::{FlowOutcomeBase, QuantizedFlowBase};
pub use quantized_distribution::{
    QuantizedMassRun, QuantizedRunBatch, QuantizedRunBatchView, QuantizedRunDistribution,
};
pub(crate) use quantized_distribution::{
    checked_pdf_segments_from_mass_segments, quantized_cdf_for_runs, quantized_mean_for_runs,
    quantized_quantile_for_runs,
};
pub use split_gain::FlowSplitGainMode;
#[cfg(feature = "flow-fit-telemetry")]
pub use telemetry::FlowRoundTelemetry;
pub use transport::PiecewiseLinearMap;
