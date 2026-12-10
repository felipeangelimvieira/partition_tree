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
//! 4. Returns the split with the highest gain across all columns.
use std::sync::Arc;

use rand::prelude::SliceRandom;
use rand::rngs::StdRng;
use rayon::prelude::*;

use crate::cell::Cell;
use crate::column_split::categorical::{CategoricalColumnSplitSearcher, CategoricalTieKey};
use crate::dataset_view::{ColumnView, DatasetView, LogicalDTypeKind};
use crate::dtype_plugin::DTypeRegistry;
use crate::loss::LossFunc;
use crate::node::Node;
use crate::split_result::{SplitKind, SplitPoint, SplitRestrictions};

pub(crate) trait XSplitStrategy: Send + Sync {
    fn for_children(&self, _kind: SplitKind) -> Option<Arc<dyn XSplitStrategy>> {
        None
    }

    fn supports(&self, kind: LogicalDTypeKind) -> bool;

    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        node: &Node,
        cell: &Cell,
        col: &dyn ColumnView,
        dataset: &dyn DatasetView,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        max_candidate_split_points: Option<usize>,
        context: crate::loss::ScoreContext,
    ) -> Option<SplitPoint>;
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum SplitTiePolicy {
    #[default]
    Ordinary,
    Balancing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SplitKinds {
    pub allow_x: bool,
    pub allow_y: bool,
}

impl SplitKinds {
    pub(crate) const ALL: Self = Self {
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

    /// Find the best split across **all** columns for the given node.
    ///
    /// When `col_subsample_per_node` is `Some(k)`, only `k` randomly chosen feature
    /// columns are considered (target columns are always included).
    ///
    /// Every candidate uses the supplied reference and joint normalization.
    ///
    /// Returns `None` when no column produces a valid split that satisfies
    /// the [`SplitRestrictions`].
    pub fn find_best_split(
        &self,
        node: &Node,
        dataset: &dyn DatasetView,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        col_subsample_per_node: Option<usize>,
        max_candidate_split_points: Option<usize>,
        rng: &mut StdRng,
        context: crate::loss::ScoreContext,
    ) -> Option<SplitPoint> {
        self.find_best_split_with_tie_policy(
            node,
            dataset,
            loss,
            restrictions,
            col_subsample_per_node,
            max_candidate_split_points,
            rng,
            context,
            SplitTiePolicy::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_best_split_with_tie_policy(
        &self,
        node: &Node,
        dataset: &dyn DatasetView,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        col_subsample_per_node: Option<usize>,
        max_candidate_split_points: Option<usize>,
        rng: &mut StdRng,
        context: crate::loss::ScoreContext,
        tie_policy: SplitTiePolicy,
    ) -> Option<SplitPoint> {
        self.find_best_split_with_x_strategy_and_tie_policy(
            node,
            dataset,
            loss,
            restrictions,
            col_subsample_per_node,
            max_candidate_split_points,
            rng,
            context,
            None,
            tie_policy,
            SplitKinds::ALL,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    pub(crate) fn find_best_split_with_x_strategy(
        &self,
        node: &Node,
        dataset: &dyn DatasetView,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        col_subsample_per_node: Option<usize>,
        max_candidate_split_points: Option<usize>,
        rng: &mut StdRng,
        context: crate::loss::ScoreContext,
        x_strategy: Option<&dyn XSplitStrategy>,
    ) -> Option<SplitPoint> {
        self.find_best_split_with_x_strategy_and_kinds(
            node,
            dataset,
            loss,
            restrictions,
            col_subsample_per_node,
            max_candidate_split_points,
            rng,
            context,
            x_strategy,
            SplitKinds::ALL,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_best_split_with_x_strategy_and_kinds(
        &self,
        node: &Node,
        dataset: &dyn DatasetView,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        col_subsample_per_node: Option<usize>,
        max_candidate_split_points: Option<usize>,
        rng: &mut StdRng,
        context: crate::loss::ScoreContext,
        x_strategy: Option<&dyn XSplitStrategy>,
        split_kinds: SplitKinds,
    ) -> Option<SplitPoint> {
        self.find_best_split_with_x_strategy_and_tie_policy(
            node,
            dataset,
            loss,
            restrictions,
            col_subsample_per_node,
            max_candidate_split_points,
            rng,
            context,
            x_strategy,
            SplitTiePolicy::default(),
            split_kinds,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_best_split_with_x_strategy_and_tie_policy(
        &self,
        node: &Node,
        dataset: &dyn DatasetView,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        col_subsample_per_node: Option<usize>,
        max_candidate_split_points: Option<usize>,
        rng: &mut StdRng,
        context: crate::loss::ScoreContext,
        x_strategy: Option<&dyn XSplitStrategy>,
        tie_policy: SplitTiePolicy,
        split_kinds: SplitKinds,
    ) -> Option<SplitPoint> {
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

        let candidates = self.search_tasks(
            &search_tasks,
            node,
            dataset,
            loss,
            restrictions,
            max_candidate_split_points,
            context,
            x_strategy,
            tie_policy,
        );

        // Return the split with the highest gain.
        if tie_policy == SplitTiePolicy::Balancing {
            Self::choose_balancing_candidate(candidates, node, dataset)
        } else {
            Self::choose_candidate(candidates)
        }
    }

    /// Return the per-column winners for feature columns only.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn x_split_candidates_with_strategy(
        &self,
        node: &Node,
        dataset: &dyn DatasetView,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        col_subsample_per_node: Option<usize>,
        max_candidate_split_points: Option<usize>,
        rng: &mut StdRng,
        context: crate::loss::ScoreContext,
        x_strategy: Option<&dyn XSplitStrategy>,
    ) -> Vec<SplitPoint> {
        let mut features: Vec<(&dyn ColumnView, SplitKind)> = dataset
            .feature_columns()
            .into_iter()
            .filter(|column| self.includes_feature(column.name()))
            .map(|column| (column, SplitKind::XSplit))
            .collect();
        if let Some(col_subsample_per_node) = col_subsample_per_node {
            features.shuffle(rng);
            features.truncate(col_subsample_per_node);
        }
        self.search_tasks(
            &features,
            node,
            dataset,
            loss,
            restrictions,
            max_candidate_split_points,
            context,
            x_strategy,
            SplitTiePolicy::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn search_tasks(
        &self,
        tasks: &[(&dyn ColumnView, SplitKind)],
        node: &Node,
        dataset: &dyn DatasetView,
        loss: &dyn LossFunc,
        restrictions: &SplitRestrictions,
        max_candidate_split_points: Option<usize>,
        context: crate::loss::ScoreContext,
        x_strategy: Option<&dyn XSplitStrategy>,
        tie_policy: SplitTiePolicy,
    ) -> Vec<SplitPoint> {
        tasks
            .par_iter()
            .filter_map(|(col, split_kind)| {
                if *split_kind == SplitKind::XSplit {
                    if let Some(strategy) =
                        x_strategy.filter(|strategy| strategy.supports(col.logical_dtype().kind()))
                    {
                        return strategy.search(
                            node,
                            &node.cell,
                            *col,
                            dataset,
                            loss,
                            restrictions,
                            max_candidate_split_points,
                            context,
                        );
                    }
                }
                if tie_policy == SplitTiePolicy::Balancing
                    && col.logical_dtype().kind() == LogicalDTypeKind::Categorical
                {
                    return CategoricalColumnSplitSearcher.search_with_tie_key(
                        node,
                        &node.cell,
                        *col,
                        *split_kind,
                        dataset,
                        loss,
                        restrictions,
                        max_candidate_split_points,
                        context,
                        CategoricalTieKey::FirstOccurrence,
                    );
                }
                let plugin = self.registry.get(col.logical_dtype())?;
                plugin.split_searcher().search(
                    node,
                    &node.cell,
                    *col,
                    *split_kind,
                    dataset,
                    loss,
                    restrictions,
                    max_candidate_split_points,
                    context,
                )
            })
            .collect()
    }

    fn choose_balancing_candidate(
        candidates: Vec<SplitPoint>,
        node: &Node,
        dataset: &dyn DatasetView,
    ) -> Option<SplitPoint> {
        let coordinate_order = crate::balancing::CoordinateOrder::interleaved(dataset);
        let column_positions: std::collections::HashMap<&str, usize> = coordinate_order
            .columns
            .into_iter()
            .enumerate()
            .map(|(position, name)| {
                let name = dataset.column(&name).unwrap().name();
                (name, position)
            })
            .collect();
        let canonical = |split: &SplitPoint| {
            let column = dataset.column(&split.col_name).unwrap();
            let (mut left, mut right): (Vec<u32>, Vec<u32>) = node.sorted.sorted_xy
                [&split.col_name]
                .iter()
                .copied()
                .partition(|&row| split.op.go_left(column, row as usize, split.none_to_left));
            left.sort_unstable();
            right.sort_unstable();
            if (right.as_slice(), left.as_slice()) < (left.as_slice(), right.as_slice()) {
                (right, left)
            } else {
                (left, right)
            }
        };
        candidates.into_iter().max_by(|left, right| {
            left.gain
                .total_cmp(&right.gain)
                .then_with(|| {
                    column_positions[&right.col_name.as_str()]
                        .cmp(&column_positions[&left.col_name.as_str()])
                })
                .then_with(|| canonical(right).cmp(&canonical(left)))
        })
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
    use crate::dataset_view::{ColumnView, LogicalDTypeKind, NativeDataset};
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

        fn search(
            &self,
            node: &Node,
            cell: &Cell,
            col: &dyn ColumnView,
            dataset: &dyn DatasetView,
            loss: &dyn LossFunc,
            restrictions: &SplitRestrictions,
            max_candidate_split_points: Option<usize>,
            context: crate::loss::ScoreContext,
        ) -> Option<SplitPoint> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            ContinuousColumnSplitSearcher::new().search(
                node,
                cell,
                col,
                SplitKind::XSplit,
                dataset,
                loss,
                restrictions,
                max_candidate_split_points,
                context,
            )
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

        searcher.find_best_split_with_x_strategy(
            &node,
            &dataset,
            &loss,
            &restrictions,
            None,
            None,
            &mut rng,
            crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
            Some(&strategy),
        );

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

        let result = searcher.find_best_split(
            &node,
            &dataset,
            &loss,
            &restrictions,
            None,
            None,
            &mut rng,
            crate::ReferenceMeasure::Geometric.context(5.0),
        );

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

        let result = searcher.find_best_split(
            &node,
            &dataset,
            &loss,
            &restrictions,
            Some(1),
            None,
            &mut rng,
            crate::ReferenceMeasure::Geometric.context(5.0),
        );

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
        let candidates = searcher.x_split_candidates_with_strategy(
            &node,
            &dataset,
            &ConditionalLogLoss,
            &SplitRestrictions::default(),
            None,
            None,
            &mut rng,
            crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
            None,
        );
        assert!(!candidates.is_empty());
        assert!(candidates.iter().all(|split| {
            split.split_kind == SplitKind::XSplit
                && !split.col_name.starts_with(crate::conf::TARGET_PREFIX)
        }));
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
            if let Some(split) = searcher.find_best_split(
                &node,
                &dataset,
                &loss,
                &restrictions,
                Some(1),
                None,
                &mut rng,
                crate::ReferenceMeasure::Geometric.context(5.0),
            ) {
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
