//! Per-column split search algorithms.
//!
//! The [`ColumnSplitSearcher`] trait visits feasible partitions on one column.
//! Built-in providers specialize their selection loops:
//!
//! | Searcher                           | Algorithm                              |
//! |------------------------------------|----------------------------------------|
//! | [`ContinuousColumnSplitSearcher`]  | Presorted scan with moving XY pointer  |
//! | [`CategoricalColumnSplitSearcher`] | Sort-by-score prefix scan              |
//! | [`IntegerColumnSplitSearcher`]     | Presorted scan (integer thresholds)    |
//! | [`QuantizedContinuousColumnSplitSearcher`] | Presorted quantized boundaries |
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

use crate::selection::{
    CandidateView, Reducer, SelectionRequest, SelectionSummary, SplitSelection, max_gain, uniform,
};

#[derive(Clone, Copy)]
pub struct ColumnScanContext<'a> {
    pub node: &'a Node,
    pub cell: &'a Cell,
    pub col: &'a dyn ColumnView,
    pub split_kind: SplitKind,
    pub dataset: &'a dyn DatasetView,
    pub loss: &'a dyn LossFunc,
    pub restrictions: &'a SplitRestrictions,
    pub max_candidate_split_points: Option<usize>,
    pub context: crate::loss::ScoreContext,
    pub first_occurrence: bool,
}

/// A dtype provider streams feasible finite candidates. Each borrowed operation is
/// valid until the callback returns. Equivalent missing routes are visited once.
pub trait ColumnSplitSearcher: Send + Sync {
    /// Whether numeric feature search may use fitted histogram boundaries.
    fn supports_histogram(&self) -> bool {
        false
    }
    fn visit(&self, ctx: &ColumnScanContext<'_>, emit: &mut dyn FnMut(CandidateView<'_>));

    fn select(&self, ctx: &ColumnScanContext<'_>, request: SelectionRequest) -> SelectionSummary {
        fn select_plugin(
            provider: &(impl ColumnSplitSearcher + ?Sized),
            ctx: &ColumnScanContext<'_>,
            mut reducer: impl Reducer,
        ) -> SelectionSummary {
            let mut split = None;
            provider.visit(ctx, &mut |v| {
                if v.gain.is_finite() && reducer.retain(v.gain, false) {
                    split = Some(SplitPoint {
                        col_name: ctx.col.name().to_owned(),
                        split_kind: ctx.split_kind,
                        none_to_left: v.none_to_left,
                        gain: v.gain,
                        left_stats: v.left_stats,
                        right_stats: v.right_stats,
                        op: v.op.clone_box(),
                    });
                }
            });
            SelectionSummary {
                split,
                count: reducer.count(),
            }
        }
        let floor = ctx.restrictions.min_gain;
        match request.policy {
            SplitSelection::MaxGain => select_plugin(self, ctx, max_gain(floor)),
            SplitSelection::Uniform => select_plugin(self, ctx, uniform(request, floor)),
        }
    }
}

pub(crate) trait BuiltInScanner: Send + Sync {
    fn scan<const BOTH_ROUTES: bool>(
        &self,
        ctx: &ColumnScanContext<'_>,
        offer: impl FnMut(CandidateView<'_>, bool) -> bool,
    ) -> Option<SplitPoint>;
}

impl<S: BuiltInScanner> ColumnSplitSearcher for S {
    fn supports_histogram(&self) -> bool {
        true
    }
    fn visit(&self, ctx: &ColumnScanContext<'_>, emit: &mut dyn FnMut(CandidateView<'_>)) {
        self.scan::<false>(ctx, |v, _| {
            emit(v);
            false
        });
    }
    fn select(&self, ctx: &ColumnScanContext<'_>, request: SelectionRequest) -> SelectionSummary {
        let floor = ctx.restrictions.min_gain;
        match request.policy {
            SplitSelection::MaxGain => {
                let mut reducer = max_gain(floor);
                let split = self.scan::<true>(ctx, |v, tie| reducer.retain(v.gain, tie));
                SelectionSummary {
                    split,
                    count: reducer.count(),
                }
            }
            SplitSelection::Uniform => {
                let mut reducer = uniform(request, floor);
                let split = self.scan::<false>(ctx, |v, _| reducer.retain(v.gain, false));
                SelectionSummary {
                    split,
                    count: reducer.count(),
                }
            }
        }
    }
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

/// Reconstruct small complements from the independently accumulated right tail.
/// A parent and a prefix each carry summation error of order n*eps*total.
/// Recover when their difference is uncertain relative to zero or the child minimum.
pub(crate) struct RightMass {
    tolerance: f64,
    minimum: f64,
    suffix: Option<Vec<f64>>,
}

impl RightMass {
    pub(crate) fn new(total: f64, rows: usize, minimum: f64) -> Self {
        Self {
            tolerance: total * (((rows as f64) + 2.0) * (2.0 * f64::EPSILON)),
            minimum,
            suffix: None,
        }
    }

    #[inline]
    pub(crate) fn get<I: DoubleEndedIterator<Item = f64> + ExactSizeIterator>(
        &mut self,
        complement: f64,
        first_right: usize,
        missing_right: f64,
        mut weights: I,
    ) -> f64 {
        if complement > self.tolerance && (complement - self.minimum).abs() > self.tolerance {
            return complement;
        }
        match weights.len() - first_right {
            0 => missing_right,
            1 => weights.next_back().unwrap() + missing_right,
            _ => {
                let suffix = self.suffix.get_or_insert_with(|| {
                    let mut sums = vec![0.0; weights.len() + 1];
                    for (i, weight) in weights.enumerate().rev() {
                        sums[i] = sums[i + 1] + weight;
                    }
                    sums
                });
                suffix[first_right] + missing_right
            }
        }
    }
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

/// Spread retained ranks across both endpoints, or take the middle for one cut.
fn clipped_ranks(total: usize, cap: usize) -> impl Iterator<Item = usize> {
    (0..cap).map(move |i| {
        if cap == 1 {
            total / 2
        } else {
            i * (total - 1) / (cap - 1)
        }
    })
}

pub(crate) fn clip_candidate_positions(positions: &[usize], cap: Option<usize>) -> Vec<usize> {
    match cap {
        Some(cap) if cap < positions.len() => clipped_ranks(positions.len(), cap)
            .map(|i| positions[i])
            .collect(),
        _ => positions.to_vec(),
    }
}

/// Visit valid candidates in source order. The uncapped scan needs one pass.
pub(crate) fn visit_clipped<T>(
    values: impl Iterator<Item = T> + Clone,
    cap: Option<usize>,
    mut visit: impl FnMut(T),
) {
    let Some(cap) = cap else {
        values.for_each(visit);
        return;
    };
    if cap == 0 {
        return;
    }
    let total = values.clone().count();
    if cap >= total {
        values.for_each(visit);
        return;
    }
    let mut ranks = clipped_ranks(total, cap).peekable();
    for (i, value) in values.enumerate() {
        if ranks.next_if_eq(&i).is_some() {
            visit(value);
        }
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
    fn small_right_children_share_one_suffix_scan() {
        let weights = [vec![2_f64.powi(54)], vec![1.0; 128]].concat();
        let visits = std::cell::Cell::new(0);
        let mut right = super::RightMass::new(weights[0], weights.len(), 1.);
        for start in 1..weights.len() - 1 {
            let iter = weights
                .iter()
                .copied()
                .inspect(|_| visits.set(visits.get() + 1));
            assert_eq!(
                right.get(0., start, 0., iter),
                (weights.len() - start) as f64
            );
        }
        assert_eq!(visits.get(), weights.len());
    }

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
