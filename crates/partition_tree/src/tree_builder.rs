//! Best-first partition tree construction.
//!
//! The [`TreeBuilder`] grows a partition tree using a max-heap priority queue
//! keyed by split gain. At each iteration it:
//!
//! 1. Pops the node with the highest gain.
//! 2. Creates left / right children (cells + propagated indices).
//! 3. Searches for the best split on each child.
//! 4. Pushes viable children back into the heap.
//!
//! The loop terminates when:
//! - The heap is empty (no more valid splits), or
//! - The [`max_leaves`](TreeBuilderConfig::max_leaves) limit is reached.
//!
//! ## Configuration
//!
//! See [`TreeBuilderConfig`] for tunable parameters and
//! [`SplitRestrictions`] for per-split constraints.
use std::collections::BinaryHeap;
use std::sync::Arc;

use crate::api::FitError;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::cell::Cell;
use crate::dataset_view::DatasetView;
use crate::dtype_plugin::DTypeRegistry;
use crate::loss::LossFunc;
use crate::node::Node;
use crate::split_result::{CandidateSplit, SplitRestrictions};
use crate::split_searcher::{SplitKinds, SplitSearcher, XSplitStrategy, sampled_feature_count};
use crate::tree::{FittedNode, SplitRecord, Tree};
use crate::x_split::histogram::HistogramXSplitStrategy;
use crate::x_split::{XHistogramConfig, XSplitBackend};

/// Configuration for tree building.
///
/// # Defaults
///
/// | Field                         | Default        |
/// |-------------------------------|----------------|
/// | `max_leaves`                  | `usize::MAX`   |
/// | `max_x_splits`                | `None`         |
/// | `max_y_splits`                | `None`         |
/// | `boundaries_expansion_factor` | `0.1`          |
/// | `restrictions`                | see [`SplitRestrictions::default`] |
pub struct TreeBuilderConfig {
    pub split_selection: crate::selection::SplitSelection,
    pub reference: crate::ReferenceMeasure,
    /// Maximum number of leaf nodes.
    pub max_leaves: usize,
    /// Maximum committed feature-side splits in the whole tree.
    /// `None` leaves feature-side growth uncapped.
    pub max_x_splits: Option<usize>,
    /// Maximum committed target-side splits in the whole tree.
    /// `None` leaves target-side growth uncapped.
    pub max_y_splits: Option<usize>,
    /// Expansion factor for target column boundaries.
    pub boundaries_expansion_factor: f64,
    /// Split restrictions (min samples, max depth, etc.).
    pub restrictions: SplitRestrictions,
    /// Fraction of rows to bootstrap-sample for the root node.
    /// `None` means use all rows (default).
    pub row_subsampling_per_tree: Option<f64>,
    /// Whether bootstrap sampling is done with replacement (`true`, default)
    /// or without replacement (`false`).
    pub row_subsampling_per_tree_with_replacement: bool,
    /// Fraction of features available throughout one tree.
    pub col_subsample_per_tree: Option<f64>,
    /// Fraction of *feature* columns to consider at each split. `None` means
    /// use all features (default). Target columns are always included.
    pub col_subsample_per_node: Option<f64>,
    /// Maximum number of candidate split points evaluated per column during a
    /// split search. `None` means evaluate every valid candidate.
    pub max_candidate_split_points: Option<usize>,
    /// RNG seed for reproducible bootstrap / feature subsampling.
    /// `None` uses OS entropy.
    pub seed: Option<u64>,
    /// How X splits (splits on feature columns) search for their threshold.
    /// `Histogram` (default) scans bin boundaries for numeric features.
    /// `Exact` scans every distinct value.
    pub x_split_backend: XSplitBackend,
    /// Histogram X split configuration. Used only when `x_split_backend` is
    /// [`XSplitBackend::Histogram`].
    pub x_histogram: XHistogramConfig,
}

pub(crate) fn validate_sampling_fraction(name: &str, value: Option<f64>) -> Result<(), FitError> {
    if let Some(value) = value {
        if !value.is_finite() || value <= 0.0 || value > 1.0 {
            return Err(FitError::InvalidInput(format!(
                "{name} must be a finite number in (0, 1]; got {value}"
            )));
        }
    }
    Ok(())
}

impl Default for TreeBuilderConfig {
    fn default() -> Self {
        Self {
            split_selection: Default::default(),
            reference: crate::ReferenceMeasure::Geometric,
            max_leaves: usize::MAX,
            max_x_splits: None,
            max_y_splits: None,
            boundaries_expansion_factor: 0.1,
            restrictions: SplitRestrictions::default(),
            row_subsampling_per_tree: None,
            row_subsampling_per_tree_with_replacement: true,
            col_subsample_per_tree: None,
            col_subsample_per_node: None,
            max_candidate_split_points: None,
            seed: None,
            x_split_backend: XSplitBackend::default(),
            x_histogram: XHistogramConfig::default(),
        }
    }
}

/// Best-first partition tree builder.
///
/// Owns the loss function and dtype registry (shared via `Arc`). Call
/// [`build`](TreeBuilder::build) with a [`DatasetView`] to produce a
/// fitted [`Tree`].
///
/// # Example
///
/// ```rust,ignore
/// let builder = TreeBuilder::new(config, loss, registry).unwrap();
/// let tree = builder.build(&dataset);
/// ```
pub struct TreeBuilder {
    config: TreeBuilderConfig,
    loss: Box<dyn LossFunc>,
    pub registry: Arc<DTypeRegistry>,
}

impl TreeBuilder {
    pub fn new(
        config: TreeBuilderConfig,
        loss: Box<dyn LossFunc>,
        registry: Arc<DTypeRegistry>,
    ) -> Result<Self, FitError> {
        config
            .reference
            .validate_loss(Some(loss.as_ref()))
            .map_err(FitError::InvalidInput)?;
        Ok(Self {
            config,
            loss,
            registry,
        })
    }

    /// Build a partition tree from the dataset.
    ///
    /// Returns a `Tree` containing the fitted nodes and leaf indices.
    pub fn build(&self, dataset: &dyn DatasetView) -> Tree {
        self.build_impl(dataset, None)
    }

    #[allow(dead_code)]
    pub(crate) fn build_with_x_strategy(
        &self,
        dataset: &dyn DatasetView,
        strategy: &dyn XSplitStrategy,
    ) -> Tree {
        self.build_impl(dataset, Some(strategy))
    }

    fn build_impl(&self, dataset: &dyn DatasetView, strategy: Option<&dyn XSplitStrategy>) -> Tree {
        // Bins are fitted on the whole dataset, not on the bootstrap sample:
        // bin edges discretize the feature axis and are meant to be shared by
        // every tree grown from this dataset.
        let fitted_histogram = match (strategy, self.config.x_split_backend) {
            (None, XSplitBackend::Histogram) => Some(
                HistogramXSplitStrategy::fit(dataset, self.config.x_histogram.max_bins)
                    .expect("valid histogram X split configuration"),
            ),
            _ => None,
        };
        let strategy = strategy.or(fitted_histogram.as_ref().map(|s| s as &dyn XSplitStrategy));

        let mut split_searcher = SplitSearcher::new(Arc::clone(&self.registry));
        let context = self
            .config
            .reference
            .context(dataset.weights_xy().iter().sum());

        // Create RNG from seed (or OS entropy)
        let mut rng = match self.config.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };

        let selection = crate::selection::SelectionRequest {
            policy: self.config.split_selection,
            seed: match self.config.split_selection {
                crate::selection::SplitSelection::MaxGain => 0,
                crate::selection::SplitSelection::Uniform => rand::Rng::random(&mut rng.clone()),
            },
        };

        // 1. Create root cell from DTypeRegistry defaults
        let root_cell = self.create_root_cell(dataset);

        // 2. Create root node (with optional bootstrap sampling)
        let root_node = match self.config.row_subsampling_per_tree {
            Some(row_subsampling_per_tree) => Node::root_bootstrap(
                dataset,
                root_cell,
                row_subsampling_per_tree,
                self.config.row_subsampling_per_tree_with_replacement,
                &mut rng,
            ),
            None => Node::root(dataset, root_cell),
        };

        // Resolve col_subsample_per_node fraction to an absolute column count
        let n_features = split_searcher.sample_tree_features(
            dataset,
            self.config.col_subsample_per_tree,
            &mut rng,
        );
        let node_feature_count =
            sampled_feature_count(self.config.col_subsample_per_node, n_features);

        // Arena of nodes (index-based)
        let mut nodes: Vec<FittedNode> = Vec::new();
        let mut build_nodes: Vec<Option<Node>> = Vec::new(); // parallel arena for builder state
        let mut split_history: Vec<SplitRecord> = Vec::new();

        // Push root as the first node
        let root_fitted = FittedNode {
            cell: root_node.cell.clone(),
            w_xy: root_node.w_xy,
            w_x: root_node.w_x,
            w_y: root_node.w_y,
            depth: root_node.depth,
            parent: None,
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        };
        nodes.push(root_fitted);
        build_nodes.push(Some(root_node));
        let mut node_strategies: Vec<Option<Arc<dyn XSplitStrategy>>> = vec![None];

        // 3. Priority queue
        let mut heap: BinaryHeap<CandidateSplit> = BinaryHeap::new();
        let mut x_splits = 0_usize;
        let mut y_splits = 0_usize;
        let mut split_kinds = SplitKinds::from_limits(
            self.config.max_x_splits,
            x_splits,
            self.config.max_y_splits,
            y_splits,
        );

        // Try to find a split for root
        if split_kinds.any()
            && self
                .config
                .restrictions
                .can_split(nodes[0].w_xy, nodes[0].depth)
        {
            if let Some(split) = split_searcher
                .select(
                    crate::split_searcher::NodeSearchContext {
                        node: build_nodes[0].as_ref().unwrap(),
                        dataset,
                        loss: self.loss.as_ref(),
                        restrictions: &self.config.restrictions,
                        col_subsample_per_node: node_feature_count,
                        max_candidate_split_points: self.config.max_candidate_split_points,
                        context,
                        x_strategy: node_strategies[0].as_deref().or(strategy),
                        split_kinds,
                        selection: selection.for_index(0 as u64),
                    },
                    &mut rng,
                )
                .split
            {
                heap.push(CandidateSplit {
                    node_index: 0,
                    split,
                });
            }
        }

        let mut n_leaves = 1_usize;

        // 4. Best-first loop
        while let Some(candidate) = heap.pop() {
            // Check if we've reached the max leaves limit.
            // Each split turns one leaf into a non-leaf and adds two new leaves
            // (net gain of 1 leaf).
            if n_leaves >= self.config.max_leaves {
                break;
            }

            let parent_idx = candidate.node_index;

            // Take the builder node out of the arena (it won't be needed after)
            let parent_build_node = match build_nodes[parent_idx].take() {
                Some(n) => n,
                None => continue, // already split
            };

            let split = &candidate.split;
            let parent_strategy = node_strategies[parent_idx].take();
            let child_strategy = parent_strategy
                .as_deref()
                .or(strategy)
                .and_then(|strategy| strategy.for_children(split.split_kind));
            node_strategies.push(child_strategy.clone());
            node_strategies.push(child_strategy);

            // Create child cells via the dtype-erased SplitOp
            let (left_cell, right_cell) = parent_build_node.cell.apply_split(
                &split.col_name,
                split.op.as_ref(),
                split.none_to_left,
            );

            // Propagate sorted indices
            let (left_build, right_build) =
                parent_build_node.into_children(split, dataset, left_cell, right_cell);

            // Allocate child indices
            let left_idx = nodes.len();
            let right_idx = left_idx + 1;

            // Create fitted nodes
            let left_fitted = FittedNode {
                cell: left_build.cell.clone(),
                w_xy: left_build.w_xy,
                w_x: left_build.w_x,
                w_y: left_build.w_y,
                depth: left_build.depth,
                parent: Some(parent_idx),
                left_child: None,
                right_child: None,
                is_leaf: true,
                split_col: None,
                split_kind: None,
            };
            let right_fitted = FittedNode {
                cell: right_build.cell.clone(),
                w_xy: right_build.w_xy,
                w_x: right_build.w_x,
                w_y: right_build.w_y,
                depth: right_build.depth,
                parent: Some(parent_idx),
                left_child: None,
                right_child: None,
                is_leaf: true,
                split_col: None,
                split_kind: None,
            };

            nodes.push(left_fitted);
            nodes.push(right_fitted);

            // Update parent
            nodes[parent_idx].left_child = Some(left_idx);
            nodes[parent_idx].right_child = Some(right_idx);
            nodes[parent_idx].is_leaf = false;
            nodes[parent_idx].split_col = Some(split.col_name.clone());
            nodes[parent_idx].split_kind = Some(split.split_kind);

            // Record the split
            split_history.push(SplitRecord {
                parent_index: parent_idx,
                col_name: split.col_name.clone(),
                split_kind: split.split_kind,
                gain: split.gain,
                left_child_index: left_idx,
                right_child_index: right_idx,
            });

            match split.split_kind {
                crate::split_result::SplitKind::XSplit => x_splits += 1,
                crate::split_result::SplitKind::YSplit => y_splits += 1,
            }

            // n_leaves: we removed 1 leaf (parent) and added 2 (children)
            n_leaves += 1;

            // Store build nodes
            build_nodes.push(Some(left_build));
            build_nodes.push(Some(right_build));

            let remaining_kinds = SplitKinds::from_limits(
                self.config.max_x_splits,
                x_splits,
                self.config.max_y_splits,
                y_splits,
            );
            if remaining_kinds != split_kinds {
                split_kinds = remaining_kinds;
                heap.clear();
                if !split_kinds.any() {
                    break;
                }
                for leaf_idx in 0..build_nodes.len() {
                    let Some(leaf_node) = build_nodes[leaf_idx].as_ref() else {
                        continue;
                    };
                    if self
                        .config
                        .restrictions
                        .can_split(nodes[leaf_idx].w_xy, nodes[leaf_idx].depth)
                        && let Some(leaf_split) = split_searcher
                            .select(
                                crate::split_searcher::NodeSearchContext {
                                    node: leaf_node,
                                    dataset,
                                    loss: self.loss.as_ref(),
                                    restrictions: &self.config.restrictions,
                                    col_subsample_per_node: node_feature_count,
                                    max_candidate_split_points: self
                                        .config
                                        .max_candidate_split_points,
                                    context,
                                    x_strategy: node_strategies[leaf_idx].as_deref().or(strategy),
                                    split_kinds,
                                    selection: selection.for_index(leaf_idx as u64),
                                },
                                &mut rng,
                            )
                            .split
                    {
                        heap.push(CandidateSplit {
                            node_index: leaf_idx,
                            split: leaf_split,
                        });
                    }
                }
                continue;
            }

            // Search for best splits on children and push to heap
            for child_idx in [left_idx, right_idx] {
                let child_node = build_nodes[child_idx].as_ref().unwrap();
                if self
                    .config
                    .restrictions
                    .can_split(nodes[child_idx].w_xy, nodes[child_idx].depth)
                {
                    if let Some(child_split) = split_searcher
                        .select(
                            crate::split_searcher::NodeSearchContext {
                                node: child_node,
                                dataset,
                                loss: self.loss.as_ref(),
                                restrictions: &self.config.restrictions,
                                col_subsample_per_node: node_feature_count,
                                max_candidate_split_points: self.config.max_candidate_split_points,
                                context,
                                x_strategy: node_strategies[child_idx].as_deref().or(strategy),
                                split_kinds,
                                selection: selection.for_index(child_idx as u64),
                            },
                            &mut rng,
                        )
                        .split
                    {
                        heap.push(CandidateSplit {
                            node_index: child_idx,
                            split: child_split,
                        });
                    }
                }
            }
        }

        // 5. Collect leaf indices
        let leaves: Vec<usize> = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.is_leaf)
            .map(|(i, _)| i)
            .collect();

        Tree {
            nodes,
            leaves,
            split_history,
        }
    }

    /// Build the root cell with default rules for all columns.
    fn create_root_cell(&self, dataset: &dyn DatasetView) -> Cell {
        let mut cell = Cell::new();
        for col in dataset.columns() {
            let dtype = col.logical_dtype();
            let plugin = self.registry.get_or_panic(dtype);
            let rule = plugin.default_rule(col, self.config.boundaries_expansion_factor);
            cell.set_rule(col.name(), rule);
        }
        cell
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PTFrame;
    use crate::conf::target_name;
    use crate::dataset_view::NativeDataset;
    use crate::loss::ConditionalLogLoss;
    use crate::split_result::SplitKind;
    use crate::x_split::{XHistogramConfig, XSplitBackend};
    use arrow_array::{ArrayRef, Float64Array};

    fn make_dataset() -> NativeDataset {
        let df = PTFrame::from_columns([
            (
                "x1".to_owned(),
                Arc::new(Float64Array::from(vec![
                    1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                ])) as ArrayRef,
            ),
            (
                target_name("y1"),
                Arc::new(Float64Array::from(vec![
                    10.0_f64, 10.0, 10.0, 10.0, 50.0, 50.0, 50.0, 50.0,
                ])) as ArrayRef,
            ),
        ])
        .unwrap();
        NativeDataset::presorted(&df, &Default::default()).unwrap()
    }

    #[test]
    fn builds_a_tree_with_leaves() {
        let dataset = make_dataset();
        let config = TreeBuilderConfig {
            max_leaves: 10,
            boundaries_expansion_factor: 0.1,
            restrictions: SplitRestrictions {
                min_samples_xy: 1.0,
                min_samples_x: 1.0,
                min_samples_y: 1.0,
                min_gain: 0.0,
                min_volume_fraction: 0.0,
                max_depth: 5,
                min_samples_split: 2.0,
            },
            ..Default::default()
        };
        let loss = Box::new(ConditionalLogLoss);
        let registry = Arc::new(DTypeRegistry::default());
        let builder = TreeBuilder::new(config, loss, registry).unwrap();

        let tree = builder.build(&dataset);

        assert!(tree.n_leaves() >= 2, "tree should have at least 2 leaves");
        assert!(
            tree.nodes.len() >= 3,
            "tree should have at least 3 nodes (root + 2 children)"
        );
        assert!(!tree.split_history.is_empty(), "should have split history");
    }

    #[test]
    fn build_and_none_strategy_impl_are_bit_identical() {
        let dataset = make_dataset();
        let config = TreeBuilderConfig {
            max_leaves: 10,
            boundaries_expansion_factor: 0.1,
            restrictions: SplitRestrictions::default(),
            seed: Some(42),
            ..Default::default()
        };
        let builder = TreeBuilder::new(
            config,
            Box::new(ConditionalLogLoss),
            Arc::new(DTypeRegistry::default()),
        )
        .unwrap();

        let public_tree = builder.build(&dataset);
        let impl_tree = builder.build_impl(&dataset, None);

        assert_eq!(
            public_tree.split_history.len(),
            impl_tree.split_history.len()
        );
        for (public, direct) in public_tree
            .split_history
            .iter()
            .zip(&impl_tree.split_history)
        {
            assert_eq!(public.parent_index, direct.parent_index);
            assert_eq!(public.col_name, direct.col_name);
            assert_eq!(public.split_kind, direct.split_kind);
            assert_eq!(public.gain.to_bits(), direct.gain.to_bits());
            assert_eq!(public.left_child_index, direct.left_child_index);
            assert_eq!(public.right_child_index, direct.right_child_index);
        }

        assert_eq!(public_tree.nodes.len(), impl_tree.nodes.len());
        for (public, direct) in public_tree.nodes.iter().zip(&impl_tree.nodes) {
            assert_eq!(public.w_xy.to_bits(), direct.w_xy.to_bits());
            assert_eq!(public.w_x.to_bits(), direct.w_x.to_bits());
            assert_eq!(public.w_y.to_bits(), direct.w_y.to_bits());
            assert_eq!(public.depth, direct.depth);
            assert_eq!(public.parent, direct.parent);
            assert_eq!(public.left_child, direct.left_child);
            assert_eq!(public.right_child, direct.right_child);
            assert_eq!(public.is_leaf, direct.is_leaf);
            assert_eq!(public.split_col, direct.split_col);
            assert_eq!(public.split_kind, direct.split_kind);
            assert_eq!(
                public.cell.target_volume().to_bits(),
                direct.cell.target_volume().to_bits()
            );
        }
        assert_eq!(public_tree.leaves, impl_tree.leaves);
    }

    #[test]
    fn respects_max_leaves() {
        let dataset = make_dataset();
        let config = TreeBuilderConfig {
            max_leaves: 2,
            boundaries_expansion_factor: 0.1,
            restrictions: SplitRestrictions::default(),
            ..Default::default()
        };
        let loss = Box::new(ConditionalLogLoss);
        let registry = Arc::new(DTypeRegistry::default());
        let builder = TreeBuilder::new(config, loss, registry).unwrap();

        let tree = builder.build(&dataset);

        assert!(tree.n_leaves() <= 2, "should respect max_leaves=2");
    }

    #[test]
    fn respects_max_depth() {
        let dataset = make_dataset();
        let config = TreeBuilderConfig {
            max_leaves: 100,
            boundaries_expansion_factor: 0.1,
            restrictions: SplitRestrictions {
                max_depth: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let loss = Box::new(ConditionalLogLoss);
        let registry = Arc::new(DTypeRegistry::default());
        let builder = TreeBuilder::new(config, loss, registry).unwrap();

        let tree = builder.build(&dataset);

        for node in &tree.nodes {
            assert!(node.depth <= 1, "no node should exceed max_depth=1");
        }
    }

    #[test]
    fn single_value_column_produces_no_split() {
        let df = PTFrame::from_columns([
            (
                "x1".to_owned(),
                Arc::new(Float64Array::from(vec![1.0_f64, 1.0, 1.0, 1.0])) as ArrayRef,
            ),
            (
                target_name("y1"),
                Arc::new(Float64Array::from(vec![10.0_f64, 10.0, 10.0, 10.0])) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&df, &Default::default()).unwrap();

        let config = TreeBuilderConfig::default();
        let loss = Box::new(ConditionalLogLoss);
        let registry = Arc::new(DTypeRegistry::default());
        let builder = TreeBuilder::new(config, loss, registry).unwrap();

        let tree = builder.build(&dataset);

        assert_eq!(tree.n_leaves(), 1, "no valid splits possible");
        assert_eq!(tree.nodes.len(), 1, "only root node");
    }

    /// Set `min_volume_fraction` above 0.5 so that every binary target split
    /// is rejected: since left + right = parent volume = domain volume (all splits
    /// start from the root), both children cannot simultaneously hold more than
    /// 50 % of the domain's target volume. No `YSplit` should appear in the split
    /// history.
    #[test]
    fn respects_min_target_volume() {
        let dataset = make_dataset();
        // Any fraction > 0.5 makes every binary YSplit invalid because the two
        // children must partition the root (domain) volume, so at least one of
        // them is always < 50 % of it.
        let min_frac = 0.6_f64;

        let config = TreeBuilderConfig {
            max_leaves: 100,
            boundaries_expansion_factor: 0.1,
            restrictions: SplitRestrictions {
                min_volume_fraction: min_frac,
                ..Default::default()
            },
            ..Default::default()
        };
        let loss = Box::new(ConditionalLogLoss);
        let registry = Arc::new(DTypeRegistry::default());
        let builder = TreeBuilder::new(config, loss, registry).unwrap();

        let tree = builder.build(&dataset);

        // No target-space split should appear in the history.
        let y_splits: Vec<_> = tree
            .split_history
            .iter()
            .filter(|r| r.split_kind == SplitKind::YSplit)
            .collect();

        assert!(
            y_splits.is_empty(),
            "expected no YSplits with min_volume_fraction={min_frac}, found {} YSplit(s)",
            y_splits.len()
        );

        // Safety net: for any YSplit that somehow appeared, each child must hold
        // at least `min_frac` of the total target domain volume.
        for rec in &tree.split_history {
            if rec.split_kind == SplitKind::YSplit {
                let domain_vol = tree.nodes[rec.parent_index].cell.target_domain_volume();
                let lv = tree.nodes[rec.left_child_index].cell.target_volume();
                let rv = tree.nodes[rec.right_child_index].cell.target_volume();
                assert!(
                    lv >= min_frac * domain_vol,
                    "left child fraction {:.4} < {min_frac}",
                    lv / domain_vol
                );
                assert!(
                    rv >= min_frac * domain_vol,
                    "right child fraction {:.4} < {min_frac}",
                    rv / domain_vol
                );
            }
        }
    }

    #[test]
    fn build_with_row_subsampling_per_tree_produces_valid_tree() {
        let dataset = make_dataset();
        let config = TreeBuilderConfig {
            max_leaves: 10,
            boundaries_expansion_factor: 0.1,
            restrictions: SplitRestrictions::default(),
            row_subsampling_per_tree: Some(0.5),
            row_subsampling_per_tree_with_replacement: true,
            col_subsample_per_tree: None,
            col_subsample_per_node: None,
            max_candidate_split_points: None,
            seed: Some(42),
            ..Default::default()
        };
        let loss = Box::new(ConditionalLogLoss);
        let registry = Arc::new(DTypeRegistry::default());
        let builder = TreeBuilder::new(config, loss, registry).unwrap();

        let tree = builder.build(&dataset);

        assert!(
            tree.n_leaves() >= 1,
            "tree with row_subsampling_per_tree should have at least 1 leaf"
        );
        // The tree must have valid structure
        for node in &tree.nodes {
            if node.is_leaf {
                assert!(node.left_child.is_none());
                assert!(node.right_child.is_none());
            }
        }
    }

    #[test]
    fn build_with_col_subsample_per_node_produces_valid_tree() {
        let dataset = make_dataset();
        let config = TreeBuilderConfig {
            max_leaves: 10,
            boundaries_expansion_factor: 0.1,
            restrictions: SplitRestrictions::default(),
            row_subsampling_per_tree: None,
            row_subsampling_per_tree_with_replacement: true,
            col_subsample_per_node: Some(0.5),
            max_candidate_split_points: None,
            seed: Some(42),
            ..Default::default()
        };
        let loss = Box::new(ConditionalLogLoss);
        let registry = Arc::new(DTypeRegistry::default());
        let builder = TreeBuilder::new(config, loss, registry).unwrap();

        let tree = builder.build(&dataset);

        assert!(
            tree.n_leaves() >= 1,
            "tree with col_subsample_per_node should have at least 1 leaf"
        );
        assert!(!tree.split_history.is_empty(), "should still find splits");
    }

    #[test]
    fn same_seed_produces_same_tree() {
        let dataset = make_dataset();

        let build_tree = |seed: u64| {
            let config = TreeBuilderConfig {
                max_leaves: 10,
                boundaries_expansion_factor: 0.1,
                restrictions: SplitRestrictions::default(),
                row_subsampling_per_tree: Some(0.7),
                row_subsampling_per_tree_with_replacement: true,
                col_subsample_per_node: Some(0.5),
                max_candidate_split_points: None,
                seed: Some(seed),
                ..Default::default()
            };
            let loss = Box::new(ConditionalLogLoss);
            let registry = Arc::new(DTypeRegistry::default());
            TreeBuilder::new(config, loss, registry)
                .unwrap()
                .build(&dataset)
        };

        let tree_a = build_tree(42);
        let tree_b = build_tree(42);

        assert_eq!(
            tree_a.split_history.len(),
            tree_b.split_history.len(),
            "same seed should produce same number of splits"
        );
        for (a, b) in tree_a.split_history.iter().zip(tree_b.split_history.iter()) {
            assert_eq!(a.col_name, b.col_name, "split columns should match");
            assert!(
                (a.gain - b.gain).abs() < 1e-12,
                "split gains should match: {} vs {}",
                a.gain,
                b.gain
            );
        }
    }

    #[test]
    fn different_seeds_can_produce_different_trees() {
        let dataset = make_dataset();

        let build_tree = |seed: u64| {
            let config = TreeBuilderConfig {
                max_leaves: 10,
                boundaries_expansion_factor: 0.1,
                restrictions: SplitRestrictions::default(),
                row_subsampling_per_tree: Some(0.5),
                row_subsampling_per_tree_with_replacement: true,
                col_subsample_per_node: Some(0.5),
                max_candidate_split_points: None,
                seed: Some(seed),
                ..Default::default()
            };
            let loss = Box::new(ConditionalLogLoss);
            let registry = Arc::new(DTypeRegistry::default());
            TreeBuilder::new(config, loss, registry)
                .unwrap()
                .build(&dataset)
        };

        // Try multiple seed pairs; at least one pair should differ
        let mut found_different = false;
        for s in 0..20 {
            let tree_a = build_tree(s);
            let tree_b = build_tree(s + 1000);

            let same = tree_a.split_history.len() == tree_b.split_history.len()
                && tree_a
                    .split_history
                    .iter()
                    .zip(tree_b.split_history.iter())
                    .all(|(a, b)| a.col_name == b.col_name && (a.gain - b.gain).abs() < 1e-12);

            if !same {
                found_different = true;
                break;
            }
        }

        assert!(
            found_different,
            "different seeds with row_subsampling_per_tree + col_subsample_per_node should produce \
             different trees for at least one seed pair"
        );
    }

    #[test]
    fn max_candidate_split_points_zero_disables_splits() {
        let dataset = make_dataset();
        let config = TreeBuilderConfig {
            max_candidate_split_points: Some(0),
            ..Default::default()
        };
        let loss = Box::new(ConditionalLogLoss);
        let registry = Arc::new(DTypeRegistry::default());
        let builder = TreeBuilder::new(config, loss, registry).unwrap();

        let tree = builder.build(&dataset);

        assert_eq!(tree.n_leaves(), 1, "no candidates means no split");
        assert!(
            tree.split_history.is_empty(),
            "split history should stay empty"
        );
    }

    // -- affine invariance of tree structure -------------------------------

    /// Deterministic LCG so the regression data does not depend on `rand`.
    struct Lcg(u64);
    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    /// `y = 2*x0 + heteroscedastic noise` — strong, clean X-dependence.
    fn make_scale_data() -> (Vec<f64>, Vec<f64>) {
        let n = 600;
        let mut rng = Lcg(0x1234_5678);
        let mut x0 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.next_f64();
            let u2 = rng.next_f64();
            let xv = 10.0 * u;
            let noise = (u2 - 0.5) * (0.5 + 0.3 * xv);
            x0.push(xv);
            y.push(2.0 * xv + noise);
        }
        (x0, y)
    }

    fn fit_scale(x0: &[f64], target: &[f64]) -> Tree {
        let df = PTFrame::from_columns([
            (
                "x0".to_owned(),
                Arc::new(Float64Array::from(x0.to_vec())) as ArrayRef,
            ),
            (
                target_name("t"),
                Arc::new(Float64Array::from(target.to_vec())) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&df, &Default::default()).unwrap();

        let config = TreeBuilderConfig {
            max_leaves: 12,
            boundaries_expansion_factor: 0.0,
            restrictions: SplitRestrictions {
                max_depth: 6,
                ..Default::default()
            },
            seed: Some(0),
            ..Default::default()
        };
        let loss = Box::new(ConditionalLogLoss);
        let registry = Arc::new(DTypeRegistry::default());
        TreeBuilder::new(config, loss, registry)
            .unwrap()
            .build(&dataset)
    }

    fn kind_sequence(tree: &Tree) -> Vec<SplitKind> {
        tree.split_history.iter().map(|r| r.split_kind).collect()
    }

    fn count_xsplits(tree: &Tree) -> usize {
        tree.split_history
            .iter()
            .filter(|r| r.split_kind == SplitKind::XSplit)
            .count()
    }

    fn count_ysplits(tree: &Tree) -> usize {
        tree.split_history
            .iter()
            .filter(|r| r.split_kind == SplitKind::YSplit)
            .count()
    }

    fn fit_scale_with_split_budgets(
        x0: &[f64],
        target: &[f64],
        max_x_splits: Option<usize>,
        max_y_splits: Option<usize>,
    ) -> Tree {
        let df = PTFrame::from_columns([
            (
                "x0".to_owned(),
                Arc::new(Float64Array::from(x0.to_vec())) as ArrayRef,
            ),
            (
                target_name("t"),
                Arc::new(Float64Array::from(target.to_vec())) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = NativeDataset::presorted(&df, &Default::default()).unwrap();
        let config = TreeBuilderConfig {
            max_leaves: 12,
            max_x_splits,
            max_y_splits,
            boundaries_expansion_factor: 0.0,
            restrictions: SplitRestrictions {
                max_depth: 6,
                ..Default::default()
            },
            seed: Some(0),
            ..Default::default()
        };
        TreeBuilder::new(
            config,
            Box::new(ConditionalLogLoss),
            Arc::new(DTypeRegistry::default()),
        )
        .unwrap()
        .build(&dataset)
    }

    #[test]
    fn split_budgets_leave_the_other_tree_builder_side_enabled() {
        let (x0, y) = make_scale_data();
        let y_only = fit_scale_with_split_budgets(&x0, &y, Some(0), None);
        let x_only = fit_scale_with_split_budgets(&x0, &y, None, Some(0));
        let neither = fit_scale_with_split_budgets(&x0, &y, Some(0), Some(0));

        assert_eq!(count_xsplits(&y_only), 0);
        assert!(count_ysplits(&y_only) > 0);
        assert_eq!(count_ysplits(&x_only), 0);
        assert!(count_xsplits(&x_only) > 0);
        assert!(neither.split_history.is_empty());
    }

    #[test]
    fn tree_builder_split_budgets_are_global_per_kind() {
        let (x0, y) = make_scale_data();
        let x_capped = fit_scale_with_split_budgets(&x0, &y, Some(1), None);
        let y_capped = fit_scale_with_split_budgets(&x0, &y, None, Some(1));

        assert_eq!(count_xsplits(&x_capped), 1);
        assert!(count_ysplits(&x_capped) > 0);
        assert_eq!(count_ysplits(&y_capped), 1);
        assert!(count_xsplits(&y_capped) > 0);
    }

    /// The `ConditionalLogLoss` split gain is invariant under an affine rescale
    /// of a continuous target, so the fitted tree structure MUST be identical
    /// when the target is multiplied by a constant. This failed before the
    /// `target_volume()` `.max(1.0)` clamp bug was fixed: narrowing the target
    /// domain below unit width suppressed X-splits entirely.
    #[test]
    fn tree_structure_is_affine_invariant_in_target_scale() {
        let (x0, y) = make_scale_data();

        // Reference fit at unit scale.
        let reference = fit_scale(&x0, &y);
        let ref_seq = kind_sequence(&reference);
        let ref_xsplits = count_xsplits(&reference);
        let ref_gains: Vec<f64> = reference.split_history.iter().map(|r| r.gain).collect();

        for &c in &[0.01_f64, 1.0, 100.0, 1000.0] {
            let scaled: Vec<f64> = y.iter().map(|v| v * c).collect();
            let tree = fit_scale(&x0, &scaled);

            assert_eq!(
                count_xsplits(&tree),
                ref_xsplits,
                "X-split count changed under scale c={c}: got {}, expected {}",
                count_xsplits(&tree),
                ref_xsplits
            );
            assert_eq!(
                kind_sequence(&tree),
                ref_seq,
                "split-kind sequence changed under scale c={c}"
            );
            for (i, r) in tree.split_history.iter().enumerate() {
                assert!(
                    (r.gain - ref_gains[i]).abs() <= 1e-9 * ref_gains[i].abs().max(1e-6),
                    "gain at split {i} changed under scale c={c}: {} vs {}",
                    r.gain,
                    ref_gains[i]
                );
            }
        }
    }

    /// Concrete reproduction: on the `y = 2*x0 + noise` data, fitting on the
    /// width-1 affine target must still select X-splits (it selected zero
    /// before the fix).
    #[test]
    fn narrow_target_domain_still_selects_x_splits() {
        let (x0, y) = make_scale_data();
        let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
        let ymax = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let u_aff: Vec<f64> = y.iter().map(|v| (v - ymin) / (ymax - ymin)).collect();

        let tree_narrow = fit_scale(&x0, &u_aff);
        let wide: Vec<f64> = u_aff.iter().map(|v| v * 1000.0).collect();
        let tree_wide = fit_scale(&x0, &wide);

        assert!(
            count_xsplits(&tree_narrow) > 0,
            "width-1 affine target must produce X-splits, found none"
        );
        assert_eq!(
            count_xsplits(&tree_narrow),
            count_xsplits(&tree_wide),
            "width-1 and width-1000 fits must have the same X-split count"
        );
    }
    // ── Histogram X split backend ──────────────────────────────────────

    fn make_step_dataset(n: usize, step_at: f64) -> PTFrame {
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let target: Vec<f64> = x
            .iter()
            .map(|&v| if v < step_at { 10.0 } else { 50.0 })
            .collect();
        PTFrame::from_columns([
            (
                "x1".to_owned(),
                Arc::new(Float64Array::from(x.to_vec())) as ArrayRef,
            ),
            (
                target_name("y1"),
                Arc::new(Float64Array::from(target.to_vec())) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    fn fit_with_backend(dataset: &NativeDataset, backend: XSplitBackend, max_bins: usize) -> Tree {
        let config = TreeBuilderConfig {
            max_leaves: 8,
            seed: Some(7),
            x_split_backend: backend,
            x_histogram: XHistogramConfig { max_bins },
            ..Default::default()
        };
        TreeBuilder::new(
            config,
            Box::new(ConditionalLogLoss),
            Arc::new(DTypeRegistry::default()),
        )
        .unwrap()
        .build(dataset)
    }

    #[test]
    fn histogram_backend_matches_exact_when_bins_cover_every_distinct_value() {
        let df = make_step_dataset(32, 10.0);
        let dataset = NativeDataset::presorted(&df, &Default::default()).unwrap();

        let exact = fit_with_backend(&dataset, XSplitBackend::Exact, 256);
        let histogram = fit_with_backend(&dataset, XSplitBackend::Histogram, 256);

        assert_eq!(exact.n_leaves(), histogram.n_leaves());
        assert_eq!(exact.split_history.len(), histogram.split_history.len());
        for (a, b) in exact.split_history.iter().zip(&histogram.split_history) {
            assert_eq!(a.parent_index, b.parent_index);
            assert_eq!(a.col_name, b.col_name);
            assert_eq!(a.split_kind, b.split_kind);
            assert!(
                (a.gain - b.gain).abs() <= 1e-9 * a.gain.abs().max(1.0),
                "gain mismatch on {}: exact {} vs histogram {}",
                a.col_name,
                a.gain,
                b.gain
            );
        }
    }

    #[test]
    fn coarse_max_bins_costs_gain_on_the_first_x_split() {
        let df = make_step_dataset(64, 10.0);
        let dataset = NativeDataset::presorted(&df, &Default::default()).unwrap();

        let exact = fit_with_backend(&dataset, XSplitBackend::Exact, 256);
        let coarse = fit_with_backend(&dataset, XSplitBackend::Histogram, 2);

        let first_x_gain = |tree: &Tree| {
            tree.split_history
                .iter()
                .find(|s| s.col_name == "x1")
                .map(|s| s.gain)
                .expect("the step data must produce an x1 split")
        };

        assert!(
            first_x_gain(&coarse) < first_x_gain(&exact),
            "two bins cannot reach the exact threshold, so the gain must be strictly worse: \
             coarse {} vs exact {}",
            first_x_gain(&coarse),
            first_x_gain(&exact)
        );
    }
}
