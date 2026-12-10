//! Multi-column split orchestrator.
//!
//! The [`SplitSearcher`] is the bridge between the [`TreeBuilder`](super::tree_builder::TreeBuilder)
//! and the per-column [`ColumnSplitSearcher`](super::column_split::ColumnSplitSearcher)
//! implementations. Given a node, it:
//!
//! 1. Classifies every column as `XSplit` (feature) or `YSplit` (target).
//! 2. Looks up the appropriate [`DTypePlugin`](super::dtype_plugin::DTypePlugin) in
//!    the [`DTypeRegistry`].
//! 3. Dispatches column-level searches **in parallel** via `rayon`.
//! 4. Merges local summaries in column order using the requested policy.
use std::sync::Arc;

use rand::SeedableRng;
use rand::prelude::SliceRandom;
use rand::rngs::StdRng;
use rayon::prelude::*;

use crate::column_split::ColumnScanContext;
use crate::dataset_view::{DatasetView, LogicalDTypeKind};
use crate::dtype_plugin::DTypeRegistry;
use crate::loss::LossFunc;
use crate::node::Node;
use crate::selection::{SelectionRequest, SelectionSummary, SplitSelection};
use crate::split_result::{SplitKind, SplitPoint, SplitRestrictions};

pub trait XSplitStrategy: Send + Sync {
    fn for_children(&self, _kind: SplitKind) -> Option<Arc<dyn XSplitStrategy>> {
        None
    }

    fn supports(&self, kind: LogicalDTypeKind) -> bool;

    fn select(&self, ctx: &ColumnScanContext<'_>, request: SelectionRequest) -> SelectionSummary;
}

/// Orchestrates split search across all columns of a dataset.
///
/// Feature columns are searched as [`SplitKind::XSplit`], target columns as
/// [`SplitKind::YSplit`]. Individual column searches are parallelized via
/// `rayon::par_iter`.
pub struct SplitSearcher {
    /// Registry mapping dtype → plugin (with split searcher).
    pub registry: Arc<DTypeRegistry>,
    feature_pool: Option<std::collections::HashSet<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitKinds {
    pub allow_x: bool,
    pub allow_y: bool,
}

#[derive(Clone, Copy)]
pub struct NodeSearchContext<'a> {
    pub node: &'a Node,
    pub dataset: &'a dyn DatasetView,
    pub loss: &'a dyn LossFunc,
    pub restrictions: &'a SplitRestrictions,
    pub col_subsample_per_node: Option<usize>,
    pub max_candidate_split_points: Option<usize>,
    pub context: crate::loss::ScoreContext,
    pub x_strategy: Option<&'a dyn XSplitStrategy>,
    pub split_kinds: SplitKinds,
    pub selection: SelectionRequest,
}

impl SplitKinds {
    pub const ALL: Self = Self {
        allow_x: true,
        allow_y: true,
    };

    pub(crate) fn from_limits(
        max_x_splits: Option<usize>,
        x_splits: usize,
        max_y_splits: Option<usize>,
        y_splits: usize,
    ) -> Self {
        Self {
            allow_x: max_x_splits.map_or(true, |limit| x_splits < limit),
            allow_y: max_y_splits.map_or(true, |limit| y_splits < limit),
        }
    }

    pub(crate) fn any(self) -> bool {
        self.allow_x || self.allow_y
    }

    pub(crate) fn allows(self, kind: SplitKind) -> bool {
        match kind {
            SplitKind::XSplit => self.allow_x,
            SplitKind::YSplit => self.allow_y,
        }
    }
}

/// Count of eligible columns to draw, or None when every column is eligible.
pub(crate) fn sampled_feature_count(fraction: Option<f64>, available: usize) -> Option<usize> {
    fraction
        .map(|fraction| (fraction * available as f64).ceil() as usize)
        .filter(|&count| count < available)
}

impl SplitSearcher {
    pub fn new(registry: Arc<DTypeRegistry>) -> Self {
        Self {
            registry,
            feature_pool: None,
        }
    }

    pub(crate) fn sample_tree_features(
        &mut self,
        dataset: &dyn DatasetView,
        fraction: Option<f64>,
        rng: &mut StdRng,
    ) -> usize {
        let mut features = dataset.feature_columns();
        if let Some(count) = sampled_feature_count(fraction, features.len()) {
            features.shuffle(rng);
            features.truncate(count);
            self.feature_pool = Some(features.iter().map(|c| c.name().to_owned()).collect());
        }
        features.len()
    }

    fn includes_feature(&self, name: &str) -> bool {
        self.feature_pool
            .as_ref()
            .is_none_or(|pool| pool.contains(name))
    }

    /// Sample or maximize across admitted candidates in the eligible columns.
    /// Uniform requests replay for the same seed, node, eligible kinds and input order.
    /// Maximum gain uses the caller's RNG only for established feature subsampling.
    pub fn select(&self, ctx: NodeSearchContext<'_>, rng: &mut StdRng) -> SelectionSummary {
        let NodeSearchContext {
            node,
            dataset,
            loss,
            restrictions,
            col_subsample_per_node,
            max_candidate_split_points,
            context,
            x_strategy,
            split_kinds,
            selection,
        } = ctx;
        let selection = selection
            .for_index(u64::from(split_kinds.allow_x) | (u64::from(split_kinds.allow_y) << 1));
        let mut local_rng;
        let rng = if selection.policy == SplitSelection::Uniform && col_subsample_per_node.is_some()
        {
            local_rng = StdRng::seed_from_u64(selection.for_index(u64::MAX - 1).seed);
            &mut local_rng
        } else {
            rng
        };
        // Collect all (column, split_kind) pairs to search
        let mut columns = dataset.columns();
        columns.retain(|c| c.is_target() || self.includes_feature(c.name()));

        let search_tasks: Vec<(&dyn crate::dataset_view::ColumnView, SplitKind)> =
            if let Some(max_f) = col_subsample_per_node {
                // Separate features and targets
                let mut features: Vec<(&dyn crate::dataset_view::ColumnView, SplitKind)> =
                    Vec::new();
                let mut targets: Vec<(&dyn crate::dataset_view::ColumnView, SplitKind)> =
                    Vec::new();

                for col in &columns {
                    if col.is_target() {
                        if split_kinds.allow_y {
                            targets.push((*col, SplitKind::YSplit));
                        }
                    } else if split_kinds.allow_x {
                        features.push((*col, SplitKind::XSplit));
                    }
                }

                // Shuffle and subsample feature columns
                features.shuffle(rng);
                features.truncate(max_f);
                features.extend(targets);
                features
            } else {
                columns
                    .into_iter()
                    .map(|col| {
                        let kind = if col.is_target() {
                            SplitKind::YSplit
                        } else {
                            SplitKind::XSplit
                        };
                        (col, kind)
                    })
                    .filter(|(_, kind)| split_kinds.allows(*kind))
                    .collect()
            };

        let summaries: Vec<_> = search_tasks
            .par_iter()
            .enumerate()
            .filter_map(|(index, &(col, split_kind))| {
                let provider = self.registry.get(col.logical_dtype())?.split_searcher();
                let ctx = ColumnScanContext {
                    node,
                    cell: &node.cell,
                    col,
                    split_kind,
                    dataset,
                    loss,
                    restrictions,
                    max_candidate_split_points,
                    context,
                    first_occurrence: false,
                };
                let request = selection.for_index(index as u64);
                let summary = if split_kind == SplitKind::XSplit
                    && provider.supports_histogram()
                    && let Some(strategy) =
                        x_strategy.filter(|strategy| strategy.supports(col.logical_dtype().kind()))
                {
                    strategy.select(&ctx, request)
                } else {
                    provider.select(&ctx, request)
                };
                Some(summary)
            })
            .collect();
        selection.merge(summaries)
    }

    pub(crate) fn choose_candidate(candidates: Vec<SplitPoint>) -> Option<SplitPoint> {
        candidates.into_iter().max_by(|a, b| {
            a.gain
                .partial_cmp(&b.gain)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PTFrame;
    use crate::cell::Cell;
    use crate::column_split::{ColumnSplitSearcher, ContinuousColumnSplitSearcher};
    use crate::conf::target_name;
    use crate::dataset_view::{LogicalDTypeKind, NativeDataset};
    use crate::loss::ConditionalLogLoss;
    use crate::rule::DynRule;
    use crate::rules::ContinuousInterval;
    use arrow_array::{ArrayRef, Float64Array, StringArray};
    use rand::SeedableRng;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RecordingXStrategy {
        calls: AtomicUsize,
    }

    impl XSplitStrategy for RecordingXStrategy {
        fn supports(&self, kind: LogicalDTypeKind) -> bool {
            matches!(
                kind,
                LogicalDTypeKind::Continuous
                    | LogicalDTypeKind::Integer
                    | LogicalDTypeKind::QuantizedContinuous
            )
        }

        fn select(
            &self,
            ctx: &ColumnScanContext<'_>,
            request: SelectionRequest,
        ) -> SelectionSummary {
            self.calls.fetch_add(1, Ordering::Relaxed);
            ContinuousColumnSplitSearcher::new().select(ctx, request)
        }
    }

    fn make_test_setup() -> (NativeDataset, Node, SplitSearcher) {
        let df = PTFrame::from_columns([
            (
                "x1".to_owned(),
                Arc::new(Float64Array::from(vec![1.0_f64, 3.0, 2.0, 5.0, 4.0])) as ArrayRef,
            ),
            (
                target_name("y1"),
                Arc::new(Float64Array::from(vec![10.0_f64, 30.0, 20.0, 50.0, 40.0])) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&df, &Default::default()).unwrap();

        let cell = Cell::new()
            .with_rule(
                "x1",
                Box::new(ContinuousInterval::new(
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    true,
                    true,
                    Some((f64::NEG_INFINITY, f64::INFINITY)),
                    true,
                )) as Box<dyn DynRule>,
            )
            .with_rule(
                target_name("y1").as_str(),
                Box::new(ContinuousInterval::new(
                    0.0,
                    60.0,
                    true,
                    true,
                    Some((0.0, 60.0)),
                    true,
                )) as Box<dyn DynRule>,
            );

        let node = Node::root(&dataset, cell);
        let registry = Arc::new(DTypeRegistry::default());
        let searcher = SplitSearcher::new(registry);

        (dataset, node, searcher)
    }

    #[test]
    fn x_strategy_dispatches_only_supported_numeric_x_tasks() {
        let categorical = (
            "x_cat".to_owned(),
            Arc::new(StringArray::from(vec!["a", "a", "b", "b", "b"])) as ArrayRef,
        );
        let df = PTFrame::from_columns([
            (
                "x_numeric".to_owned(),
                Arc::new(Float64Array::from(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0])) as ArrayRef,
            ),
            categorical.into(),
            (
                target_name("y"),
                Arc::new(Float64Array::from(vec![10.0_f64, 11.0, 40.0, 41.0, 42.0])) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&df, &Default::default()).unwrap();
        let cell = Cell::new().with_rule(
            target_name("y").as_str(),
            Box::new(ContinuousInterval::new(
                0.0,
                60.0,
                true,
                true,
                Some((0.0, 60.0)),
                true,
            )) as Box<dyn DynRule>,
        );
        let node = Node::root(&dataset, cell);
        let searcher = SplitSearcher::new(Arc::new(DTypeRegistry::default()));
        let strategy = RecordingXStrategy {
            calls: AtomicUsize::new(0),
        };
        let loss = ConditionalLogLoss;
        let restrictions = SplitRestrictions::default();
        let mut rng = StdRng::seed_from_u64(42);

        searcher
            .select(
                crate::split_searcher::NodeSearchContext {
                    node: &node,
                    dataset: &dataset,
                    loss: &loss,
                    restrictions: &restrictions,
                    col_subsample_per_node: None,
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
                    x_strategy: Some(&strategy),
                    split_kinds: crate::split_searcher::SplitKinds::ALL,
                    selection: Default::default(),
                },
                &mut rng,
            )
            .split;

        let supported_numeric_x_tasks = dataset
            .feature_columns()
            .into_iter()
            .filter(|col| strategy.supports(col.logical_dtype().kind()))
            .count();
        assert_eq!(supported_numeric_x_tasks, 1);
        assert_eq!(
            strategy.calls.load(Ordering::Relaxed),
            supported_numeric_x_tasks,
            "the numeric X task should use the strategy while categorical X and numeric Y fall through"
        );
    }

    #[test]
    fn finds_best_split_across_columns() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let (dataset, node, searcher) = make_test_setup();
        let loss = ConditionalLogLoss;
        let restrictions = SplitRestrictions::default();
        let mut rng = StdRng::seed_from_u64(42);

        let result = searcher
            .select(
                crate::split_searcher::NodeSearchContext {
                    node: &node,
                    dataset: &dataset,
                    loss: &loss,
                    restrictions: &restrictions,
                    col_subsample_per_node: None,
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(5.0),
                    x_strategy: None,
                    split_kinds: crate::split_searcher::SplitKinds::ALL,
                    selection: Default::default(),
                },
                &mut rng,
            )
            .split;

        assert!(result.is_some(), "should find a valid split");
        let split = result.unwrap();
        assert!(split.gain > 0.0);
    }

    #[test]
    fn find_best_split_with_col_subsample_per_node_finds_split() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        // Setup has 1 feature (x1) and 1 target (target y1).
        // col_subsample_per_node=Some(1) keeps the only feature → should still find a split.
        let (dataset, node, searcher) = make_test_setup();
        let loss = ConditionalLogLoss;
        let restrictions = SplitRestrictions::default();
        let mut rng = StdRng::seed_from_u64(42);

        let result = searcher
            .select(
                crate::split_searcher::NodeSearchContext {
                    node: &node,
                    dataset: &dataset,
                    loss: &loss,
                    restrictions: &restrictions,
                    col_subsample_per_node: Some(1),
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(5.0),
                    x_strategy: None,
                    split_kinds: crate::split_searcher::SplitKinds::ALL,
                    selection: Default::default(),
                },
                &mut rng,
            )
            .split;

        assert!(
            result.is_some(),
            "should find a split even with col_subsample_per_node=1"
        );
        assert!(result.unwrap().gain > 0.0);
    }

    #[test]
    fn x_only_search_never_dispatches_target_columns() {
        let (dataset, node, searcher) = make_test_setup();
        let mut rng = StdRng::seed_from_u64(42);
        let split = searcher
            .select(
                NodeSearchContext {
                    node: &node,
                    dataset: &dataset,
                    loss: &ConditionalLogLoss,
                    restrictions: &SplitRestrictions::default(),
                    col_subsample_per_node: None,
                    max_candidate_split_points: None,
                    context: crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
                    x_strategy: None,
                    split_kinds: SplitKinds {
                        allow_x: true,
                        allow_y: false,
                    },
                    selection: Default::default(),
                },
                &mut rng,
            )
            .split
            .unwrap();
        assert_eq!(split.split_kind, SplitKind::XSplit);
        assert!(!split.col_name.starts_with(crate::conf::TARGET_PREFIX));
    }

    #[test]
    fn col_subsample_per_node_always_includes_targets() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        // With a multi-feature dataset, col_subsample_per_node=1 selects only 1 feature
        // but target columns should still be searchable (YSplit).
        let df = PTFrame::from_columns([
            (
                "x1".to_owned(),
                Arc::new(Float64Array::from(vec![1.0_f64, 3.0, 2.0, 5.0, 4.0])) as ArrayRef,
            ),
            (
                "x2".to_owned(),
                Arc::new(Float64Array::from(vec![10.0_f64, 20.0, 30.0, 40.0, 50.0])) as ArrayRef,
            ),
            (
                target_name("y1"),
                Arc::new(Float64Array::from(vec![10.0_f64, 30.0, 20.0, 50.0, 40.0])) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&df, &Default::default()).unwrap();

        let cell = Cell::new()
            .with_rule(
                "x1",
                Box::new(ContinuousInterval::new(
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    true,
                    true,
                    Some((f64::NEG_INFINITY, f64::INFINITY)),
                    true,
                )) as Box<dyn DynRule>,
            )
            .with_rule(
                "x2",
                Box::new(ContinuousInterval::new(
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    true,
                    true,
                    Some((f64::NEG_INFINITY, f64::INFINITY)),
                    true,
                )) as Box<dyn DynRule>,
            )
            .with_rule(
                target_name("y1").as_str(),
                Box::new(ContinuousInterval::new(
                    0.0,
                    60.0,
                    true,
                    true,
                    Some((0.0, 60.0)),
                    true,
                )) as Box<dyn DynRule>,
            );

        let node = Node::root(&dataset, cell);
        let registry = Arc::new(DTypeRegistry::default());
        let searcher = SplitSearcher::new(registry);
        let loss = ConditionalLogLoss;
        let restrictions = SplitRestrictions::default();

        // Run many iterations — with col_subsample_per_node=1, only 1 of 2 features
        // is chosen per call, but the target is always included.
        // Over many runs, if targets are excluded, we'd see only XSplits.
        let mut saw_ysplit = false;
        for seed in 0..50 {
            let mut rng = StdRng::seed_from_u64(seed);
            if let Some(split) = searcher
                .select(
                    crate::split_searcher::NodeSearchContext {
                        node: &node,
                        dataset: &dataset,
                        loss: &loss,
                        restrictions: &restrictions,
                        col_subsample_per_node: Some(1),
                        max_candidate_split_points: None,
                        context: crate::ReferenceMeasure::Geometric.context(5.0),
                        x_strategy: None,
                        split_kinds: crate::split_searcher::SplitKinds::ALL,
                        selection: Default::default(),
                    },
                    &mut rng,
                )
                .split
            {
                if split.split_kind == SplitKind::YSplit {
                    saw_ysplit = true;
                    break;
                }
            }
        }

        assert!(
            saw_ysplit,
            "target columns should always be included: expected at least one YSplit"
        );
    }
}
