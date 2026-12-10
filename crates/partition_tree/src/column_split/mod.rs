//! Per-column split search algorithms.
//!
//! The [`ColumnSplitSearcher`] trait defines the contract for finding the best
//! split point on a single column. Three built-in implementations are provided:
//!
//! | Searcher                           | Algorithm                              |
//! |------------------------------------|----------------------------------------|
//! | [`ContinuousColumnSplitSearcher`]  | Presorted scan with moving XY pointer  |
//! | [`CategoricalColumnSplitSearcher`] | Sort-by-score prefix scan              |
//! | [`IntegerColumnSplitSearcher`]     | Presorted scan (integer thresholds)    |
//!
//! ## Extension
//!
//! To support a new dtype, implement [`ColumnSplitSearcher`] and register it
//! via a custom [`DTypePlugin`](super::dtype_plugin::DTypePlugin).
pub mod categorical;
pub mod continuous;
pub mod integer;
pub mod quantized_continuous;

#[cfg(test)]
mod volume_tests;

pub use categorical::CategoricalColumnSplitSearcher;
pub use continuous::ContinuousColumnSplitSearcher;
pub use integer::IntegerColumnSplitSearcher;
pub use quantized_continuous::QuantizedContinuousColumnSplitSearcher;

use crate::cell::Cell;
use crate::dataset_view::{ColumnView, DatasetView};
use crate::loss::LossFunc;
use crate::node::Node;
use crate::split_result::{SplitKind, SplitPoint, SplitRestrictions};

// ---------------------------------------------------------------------------
// ColumnSplitSearcher trait
// ---------------------------------------------------------------------------

/// Contract for finding the best split point on a single column.
///
/// Implementations receive:
///
/// - The current [`Node`] (with presorted indices and weights).
/// - The node's [`Cell`] (for volume computation).
/// - The [`ColumnView`] to split on.
/// - A [`SplitKind`] indicating feature vs target split.
/// - The full [`DatasetView`] (for weight arrays).
/// - A [`LossFunc`] to evaluate gain.
/// - [`SplitRestrictions`] to prune invalid candidates.
///
/// # Thread Safety
///
/// Must be `Send + Sync` because the [`SplitSearcher`](super::split_searcher::SplitSearcher)
/// dispatches column searches in parallel via `rayon`.
pub trait ColumnSplitSearcher: Send + Sync {
    /// Search for the best split point on `col` given the current `node`.
    ///
    /// Category ordering and objective scoring share this reference and normalization.
    ///
    /// Returns `None` if no valid split satisfying the restrictions is found.
    fn search(
        &self,
        node: &Node,
        cell: &Cell,
        col: &dyn ColumnView,
        split_kind: SplitKind,
        dataset: &dyn DatasetView,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        max_candidate_split_points: Option<usize>,
        context: crate::loss::ScoreContext,
    ) -> Option<SplitPoint>;
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Presorted rows put nulls last. Borrow the valid prefix and sum the missing mass.
pub(crate) fn split_nulls<'a>(
    sorted: &'a [u32],
    col: &dyn ColumnView,
    weights: &[f64],
) -> (&'a [u32], f64) {
    if sorted.last().is_none_or(|&row| !col.is_null(row as usize)) {
        return (sorted, 0.0);
    }
    let boundary = sorted.partition_point(|&row| !col.is_null(row as usize));
    let (valid, missing) = sorted.split_at(boundary);
    (
        valid,
        missing.iter().map(|&row| weights[row as usize]).sum(),
    )
}

/// Cumulative sums in iterator order, with one output per input weight.
pub(crate) fn cumsum<I>(values: I) -> Vec<f64>
where
    I: IntoIterator,
    I::Item: std::borrow::Borrow<f64>,
{
    use std::borrow::Borrow;
    let values = values.into_iter();
    let mut result = Vec::with_capacity(values.size_hint().0);
    let mut acc = 0.0;
    for value in values {
        acc += *value.borrow();
        result.push(acc);
    }
    result
}

/// Deterministically clip valid candidate split positions.
///
/// The input is assumed to already contain only valid split boundaries. When a
/// cap is provided, we keep a deterministic subset that spans the full range of
/// positions instead of taking the first `max` entries.
pub(crate) fn clip_candidate_positions(
    candidate_positions: &[usize],
    max_candidate_split_points: Option<usize>,
) -> Vec<usize> {
    let total = candidate_positions.len();

    match max_candidate_split_points {
        _ if total == 0 => Vec::new(),
        None => candidate_positions.to_vec(),
        Some(0) => Vec::new(),
        Some(max) if max >= total => candidate_positions.to_vec(),
        // With a single retained candidate, choose the middle valid position.
        Some(1) => vec![candidate_positions[total / 2]],
        Some(max) => (0..max)
            .map(|slot| {
                // Map each output slot onto the closed interval [0, total - 1]
                // so the retained candidates are spread across the full search
                // range and remain stable across runs.
                let idx = slot * (total - 1) / (max - 1);
                candidate_positions[idx]
            })
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #[test]
    fn prefix_sums_accept_weight_iterators_in_input_order() {
        let weights = [1e16_f64, 1.0, -1e16, 1.0 / 3.0, 1e-300, -0.0, 7.0];
        let rows = [0_usize, 1, 1, 2, 3, 4, 5, 6];
        let mut sum = 0.0;
        let expected: Vec<u64> = rows
            .iter()
            .map(|&row| {
                sum += weights[row];
                sum.to_bits()
            })
            .collect();
        let actual = super::cumsum(rows.iter().map(|&row| weights[row]));
        assert_eq!(
            actual.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected
        );
        assert!(super::cumsum(std::iter::empty::<f64>()).is_empty());
    }

    use super::*;

    #[test]
    fn cumsum_works() {
        let v = vec![1.0, 2.0, 3.0, 4.0];
        let cs = cumsum(&v);
        assert_eq!(cs, vec![1.0, 3.0, 6.0, 10.0]);
    }

    #[test]
    fn clip_candidate_positions_preserves_all_when_unbounded() {
        let positions = vec![1, 3, 4, 8, 10];

        assert_eq!(clip_candidate_positions(&positions, None), positions);
    }

    #[test]
    fn clip_candidate_positions_samples_evenly() {
        let positions = vec![1, 3, 4, 8, 10];

        assert_eq!(
            clip_candidate_positions(&positions, Some(3)),
            vec![1, 4, 10]
        );
        assert_eq!(clip_candidate_positions(&positions, Some(1)), vec![4]);
        assert!(clip_candidate_positions(&positions, Some(0)).is_empty());
    }
}
