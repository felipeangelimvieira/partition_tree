use std::collections::{BTreeMap, BinaryHeap, HashSet, VecDeque};
use std::sync::Arc;

use rand::SeedableRng;
use rand::prelude::SliceRandom;
use rand::rngs::StdRng;
use rayon::prelude::*;

use crate::cell::Cell;
use crate::dataset_view::{DatasetView, LogicalDType};
use crate::dtype_plugin::DTypeRegistry;
use crate::loss::LossFunc;
use crate::node::Node;
use crate::rules::{ContinuousInterval, IntegerInterval};
use crate::split_result::{SplitKind, SplitPoint};
use crate::split_searcher::SplitKinds;
use crate::tree::{FittedNode, SplitRecord, Tree};

use super::exploration::{
    ExplorationCandidate, GainCandidate, GainSelection, ascending_joint_rows,
    best_exploration_split, scan_categorical_candidates, scan_numeric_candidates,
};
use super::histogram_growth::{HistogramGrowth, HistogramLayout, HistogramLeaf};
use super::{
    BalancingCategoricalCache, BalancingHistogramCache, BalancingTreeBuilderConfig, CoordinateOrder,
};

pub struct BuiltBalancingTree {
    pub tree: Tree,
    pub coordinate_order: CoordinateOrder,
}

pub struct BalancingTreeBuilder {
    pub config: BalancingTreeBuilderConfig,
    pub loss: Box<dyn LossFunc>,
    pub registry: Arc<DTypeRegistry>,
}

/// A leaf that is eligible for an exploration split, recorded without paying
/// for the search.
///
/// The builder consumes at most `max_exploration_rounds` of these per tree,
/// so searching at enqueue time did ~60x more work than needed. The RNG-fed
/// `eligible_order` is still sampled eagerly: `sampled_order` advances the
/// per-tree RNG once per leaf, and moving that to pop time would change
/// seeded results.
struct PendingExploration {
    node_index: usize,
    cursor: usize,
    eligible_order: CoordinateOrder,
}

/// The build state of a leaf: per-column sorted lists, or per-family
/// histograms when [`HistogramLayout`] covers every coordinate. One build
/// uses one kind throughout.
enum LeafState {
    Sorted(Node),
    Histograms(HistogramLeaf),
}

impl LeafState {
    fn cell(&self) -> &Cell {
        match self {
            Self::Sorted(node) => &node.cell,
            Self::Histograms(leaf) => &leaf.cell,
        }
    }

    fn fitted(&self, parent: Option<usize>) -> FittedNode {
        let (w_xy, w_x, w_y, depth) = match self {
            Self::Sorted(node) => (node.w_xy, node.w_x, node.w_y, node.depth),
            Self::Histograms(leaf) => (leaf.w_xy, leaf.w_x, leaf.w_y, leaf.depth),
        };
        FittedNode {
            cell: self.cell().clone(),
            w_xy,
            w_x,
            w_y,
            depth,
            parent,
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        }
    }
}

impl BalancingTreeBuilder {
    pub fn build(&self, dataset: &dyn DatasetView) -> Result<BuiltBalancingTree, String> {
        self.config.validate()?;
        let histogram_cache =
            BalancingHistogramCache::fit(dataset, self.config.x_max_bins, self.config.y_max_bins)?;
        let categorical_cache = BalancingCategoricalCache::fit(dataset);
        self.build_impl(dataset, &histogram_cache, &categorical_cache, true)
    }

    pub(crate) fn build_with_caches(
        &self,
        dataset: &dyn DatasetView,
        histogram_cache: &BalancingHistogramCache,
        categorical_cache: &BalancingCategoricalCache,
    ) -> Result<BuiltBalancingTree, String> {
        self.config.validate()?;
        self.build_impl(dataset, histogram_cache, categorical_cache, true)
    }

    /// `histogram_growth` permits histogram leaf state; it is taken when
    /// every coordinate is binned.
    fn build_impl(
        &self,
        dataset: &dyn DatasetView,
        histogram_cache: &BalancingHistogramCache,
        categorical_cache: &BalancingCategoricalCache,
        histogram_growth: bool,
    ) -> Result<BuiltBalancingTree, String> {
        if dataset.n_rows() == 0 {
            return Err("balancing growth requires at least one row".to_string());
        }
        if dataset.feature_columns().is_empty() {
            return Err("balancing growth requires at least one feature column".to_string());
        }
        if dataset.target_columns().is_empty() {
            return Err("balancing growth requires at least one target column".to_string());
        }
        for (name, weights) in [
            ("XY", dataset.weights_xy()),
            ("X", dataset.weights_x()),
            ("Y", dataset.weights_y()),
        ] {
            if weights.len() != dataset.n_rows() {
                return Err(format!(
                    "{name} weights have length {}, expected {}",
                    weights.len(),
                    dataset.n_rows()
                ));
            }
            if weights
                .iter()
                .any(|weight| !weight.is_finite() || *weight < 0.0)
            {
                return Err(format!(
                    "{name} weights must contain only finite non-negative values"
                ));
            }
        }
        let dataset_size = dataset.weights_xy().iter().sum::<f64>();
        if !dataset_size.is_finite() || dataset_size <= 0.0 {
            return Err("sample weights must have positive finite total mass".to_string());
        }

        let mut rng = match self.config.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_os_rng(),
        };
        let selection = crate::selection::SelectionRequest {
            policy: self.config.split_selection,
            seed: match self.config.split_selection {
                crate::selection::SplitSelection::MaxGain => 0,
                crate::selection::SplitSelection::Uniform => rand::Rng::random(&mut rng.clone()),
            },
        };
        let order = CoordinateOrder::interleaved(dataset);
        let root_cell = self.create_root_cell(dataset)?;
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
        let score_context = self.config.reference.context(root_node.w_xy);
        let growth = histogram_growth
            .then(|| HistogramLayout::new(&order, histogram_cache))
            .flatten()
            .map(|layout| HistogramGrowth {
                layout,
                dataset,
                order: &order,
                restrictions: &self.config.restrictions,
                max_candidate_split_points: self.config.max_candidate_split_points,
                score_context,
                loss: self.loss.as_ref(),
            });
        let root = match &growth {
            Some(growth) => LeafState::Histograms(growth.root(root_node)),
            None => LeafState::Sorted(root_node),
        };

        let mut nodes = vec![root.fitted(None)];
        let mut build_nodes = vec![Some(root)];
        let mut split_history = Vec::new();
        let mut leaf_count = 1_usize;
        let mut exploration_rounds = 0_usize;

        let mut x_splits = 0;
        let mut y_splits = 0;
        let remaining_kinds = |x, y| {
            SplitKinds::from_limits(self.config.max_x_splits, x, self.config.max_y_splits, y)
        };
        let mut kinds = remaining_kinds(x_splits, y_splits);
        let leaf_cap = self.config.max_leaves.unwrap_or(usize::MAX);
        let mut gain_queue = BinaryHeap::new();
        let mut conditional = BTreeMap::new();
        let mut exploration_queue: VecDeque<PendingExploration> = VecDeque::new();
        self.enqueue_leaf_candidates(
            0,
            0,
            build_nodes[0].as_mut().unwrap(),
            growth.as_ref(),
            dataset,
            score_context,
            &order,
            histogram_cache,
            categorical_cache,
            &mut rng,
            &mut gain_queue,
            &mut conditional,
            selection.for_index(0),
            kinds,
            &mut exploration_queue,
        );

        while leaf_count < leaf_cap && kinds.any() {
            while gain_queue.peek().is_some_and(|candidate| {
                !nodes[candidate.node_index].is_leaf || !kinds.allows(candidate.split.split_kind)
            }) {
                gain_queue.pop();
            }

            let positive_gain = gain_queue
                .peek()
                .is_some_and(|candidate| candidate.split.gain > 0.0);
            let candidate = if positive_gain {
                let candidate = gain_queue.pop().unwrap();
                // Positive gain always chooses the split. It only spends the
                // global fallback budget when it is below the configured
                // exploitation threshold.
                if candidate.split.gain < self.config.restrictions.min_gain {
                    if exploration_rounds == self.config.max_exploration_rounds {
                        break;
                    }
                    exploration_rounds += 1;
                }
                candidate
            } else {
                // With no positive-gain split anywhere, retain the original
                // level-order, cyclic-coordinate exploration policy.
                if exploration_rounds == self.config.max_exploration_rounds {
                    break;
                }
                let candidate = loop {
                    let Some(pending) = exploration_queue.pop_front() else {
                        break None;
                    };
                    if !nodes[pending.node_index].is_leaf {
                        continue;
                    }
                    let leaf = build_nodes[pending.node_index]
                        .as_mut()
                        .expect("leaf nodes keep their build state");
                    let found = match leaf {
                        LeafState::Sorted(node) => self.sorted_exploration_split(
                            node,
                            dataset,
                            &pending,
                            kinds,
                            histogram_cache,
                            categorical_cache,
                            score_context,
                        ),
                        LeafState::Histograms(leaf) => growth
                            .as_ref()
                            .expect("histogram leaves come from histogram growth")
                            .exploration_split(
                                leaf,
                                &pending.eligible_order,
                                pending.cursor,
                                kinds,
                            ),
                    };
                    let Some(found) = found else {
                        continue;
                    };
                    let eligible_coordinate =
                        &pending.eligible_order.columns[found.coordinate_position];
                    let global_position = order
                        .columns
                        .iter()
                        .position(|name| name == eligible_coordinate)
                        .expect("eligible coordinate must belong to stored order");
                    break Some(GainCandidate {
                        node_index: pending.node_index,
                        coordinate_position: global_position,
                        split: found.split,
                        canonical_children: found.canonical_children,
                    });
                };
                let Some(candidate) = candidate else {
                    break;
                };
                exploration_rounds += 1;
                candidate
            };

            match candidate.split.split_kind {
                SplitKind::XSplit => x_splits += 1,
                SplitKind::YSplit => y_splits += 1,
            }
            conditional.remove(&candidate.node_index);
            let remaining = remaining_kinds(x_splits, y_splits);
            if remaining != kinds {
                gain_queue.extend(
                    std::mem::take(&mut conditional)
                        .into_values()
                        .filter(|c| remaining.allows(c.split.split_kind)),
                );
            }
            kinds = remaining;
            let child_cursor = order.next_opposite_cursor(candidate.coordinate_position);
            let children = self.execute_split(
                candidate.node_index,
                candidate.split,
                dataset,
                growth.as_ref(),
                &mut nodes,
                &mut build_nodes,
                &mut split_history,
            )?;
            leaf_count += 1;
            for child_index in [children.0, children.1] {
                self.enqueue_leaf_candidates(
                    child_index,
                    child_cursor,
                    build_nodes[child_index].as_mut().unwrap(),
                    growth.as_ref(),
                    dataset,
                    score_context,
                    &order,
                    histogram_cache,
                    categorical_cache,
                    &mut rng,
                    &mut gain_queue,
                    &mut conditional,
                    selection.for_index(child_index as u64),
                    kinds,
                    &mut exploration_queue,
                );
            }
        }

        let leaves = nodes
            .iter()
            .enumerate()
            .filter_map(|(index, node)| node.is_leaf.then_some(index))
            .collect();
        Ok(BuiltBalancingTree {
            tree: Tree {
                nodes,
                leaves,
                split_history,
            },
            coordinate_order: order,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn sorted_exploration_split(
        &self,
        node: &Node,
        dataset: &dyn DatasetView,
        pending: &PendingExploration,
        kinds: SplitKinds,
        histogram_cache: &BalancingHistogramCache,
        categorical_cache: &BalancingCategoricalCache,
        score_context: crate::ScoreContext,
    ) -> Option<ExplorationCandidate> {
        let ascending_rows = ascending_joint_rows(node);
        best_exploration_split(
            node,
            dataset,
            &ascending_rows,
            self.registry.as_ref(),
            &pending.eligible_order,
            pending.cursor,
            kinds,
            &self.config.restrictions,
            self.config.max_candidate_split_points,
            histogram_cache,
            categorical_cache,
            score_context,
            self.loss.as_ref(),
        )
    }

    fn sampled_order(
        &self,
        order: &CoordinateOrder,
        cursor: usize,
        dataset: &dyn DatasetView,
        rng: &mut StdRng,
    ) -> (CoordinateOrder, usize) {
        let Some(fraction) = self.config.col_subsample_per_node else {
            return (order.clone(), cursor);
        };
        let features = dataset.feature_columns();
        let Some(keep_count) =
            crate::split_searcher::sampled_feature_count(Some(fraction), features.len())
        else {
            return (order.clone(), cursor);
        };
        let mut feature_names: Vec<String> = features
            .into_iter()
            .map(|column| column.name().to_string())
            .collect();
        feature_names.shuffle(rng);
        feature_names.truncate(keep_count);
        let selected: HashSet<String> = feature_names.into_iter().collect();
        let global_cursor = cursor % order.columns.len();
        let mut columns = Vec::new();
        let mut kinds = Vec::new();
        let mut global_positions = Vec::new();
        for (position, (column, kind)) in order.columns.iter().zip(&order.kinds).enumerate() {
            if *kind == SplitKind::YSplit || selected.contains(column) {
                columns.push(column.clone());
                kinds.push(*kind);
                global_positions.push(position);
            }
        }
        let eligible_cursor = global_positions
            .iter()
            .position(|&position| position >= global_cursor)
            .unwrap_or(0);
        (CoordinateOrder { columns, kinds }, eligible_cursor)
    }

    fn create_root_cell(&self, dataset: &dyn DatasetView) -> Result<Cell, String> {
        let mut cell = Cell::new();
        for column in dataset.columns() {
            let plugin = self.registry.get(column.logical_dtype()).ok_or_else(|| {
                format!("no dtype plugin registered for column '{}'", column.name())
            })?;
            // The balancing tree root is always unbounded. The estimator ratios out the
            // reference measure, so an infinite target volume never enters a
            // score -- there is no measure to explode, and hence no need for
            // an expansion factor to tame one.
            let rule = match column.logical_dtype() {
                LogicalDType::Continuous => Box::new(ContinuousInterval::new(
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    true,
                    true,
                    Some((f64::NEG_INFINITY, f64::INFINITY)),
                    true,
                )) as Box<dyn crate::DynRule>,
                LogicalDType::Integer => Box::new(IntegerInterval::new(
                    i64::MIN,
                    i64::MAX,
                    Some((i64::MIN, i64::MAX)),
                    true,
                )) as Box<dyn crate::DynRule>,
                LogicalDType::Categorical | LogicalDType::QuantizedContinuous(_) => {
                    plugin.default_rule(column, 0.0)
                }
            };
            cell.set_rule(column.name(), rule);
        }
        Ok(cell)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_split(
        &self,
        parent_index: usize,
        split: SplitPoint,
        dataset: &dyn DatasetView,
        growth: Option<&HistogramGrowth>,
        nodes: &mut Vec<FittedNode>,
        build_nodes: &mut Vec<Option<LeafState>>,
        split_history: &mut Vec<SplitRecord>,
    ) -> Result<(usize, usize), String> {
        let parent = build_nodes[parent_index]
            .take()
            .ok_or_else(|| format!("node {parent_index} has already been split"))?;
        let (left_cell, right_cell) =
            parent
                .cell()
                .apply_split(&split.col_name, split.op.as_ref(), split.none_to_left);
        let (left, right) = match parent {
            LeafState::Sorted(node) => {
                let (left, right) = node.into_children(&split, dataset, left_cell, right_cell);
                (LeafState::Sorted(left), LeafState::Sorted(right))
            }
            LeafState::Histograms(leaf) => {
                let (left, right) = growth
                    .expect("histogram leaves come from histogram growth")
                    .split(leaf, &split, left_cell, right_cell);
                (LeafState::Histograms(left), LeafState::Histograms(right))
            }
        };
        let left_index = nodes.len();
        let right_index = left_index + 1;
        nodes.push(left.fitted(Some(parent_index)));
        nodes.push(right.fitted(Some(parent_index)));
        nodes[parent_index].left_child = Some(left_index);
        nodes[parent_index].right_child = Some(right_index);
        nodes[parent_index].is_leaf = false;
        nodes[parent_index].split_col = Some(split.col_name.clone());
        nodes[parent_index].split_kind = Some(split.split_kind);
        split_history.push(SplitRecord {
            parent_index,
            col_name: split.col_name,
            split_kind: split.split_kind,
            gain: split.gain,
            left_child_index: left_index,
            right_child_index: right_index,
        });
        build_nodes.push(Some(left));
        build_nodes.push(Some(right));
        Ok((left_index, right_index))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_leaf_candidates(
        &self,
        node_index: usize,
        cursor: usize,
        leaf: &mut LeafState,
        growth: Option<&HistogramGrowth>,
        dataset: &dyn DatasetView,
        score_context: crate::ScoreContext,
        order: &CoordinateOrder,
        histogram_cache: &BalancingHistogramCache,
        categorical_cache: &BalancingCategoricalCache,
        rng: &mut StdRng,
        gain_queue: &mut BinaryHeap<GainCandidate>,
        conditional: &mut BTreeMap<usize, GainCandidate>,
        selection: crate::selection::SelectionRequest,
        kinds: SplitKinds,
        exploration_queue: &mut VecDeque<PendingExploration>,
    ) {
        if !kinds.any() {
            return;
        }
        let candidates = match leaf {
            LeafState::Sorted(node) => {
                if !self.config.restrictions.can_split(node.w_xy, node.depth) {
                    return;
                }
                let (eligible_order, eligible_cursor) =
                    self.sampled_order(order, cursor, dataset, rng);
                let ascending_rows = ascending_joint_rows(node);
                let candidate = self.best_gain_splits(
                    node_index,
                    order,
                    &eligible_order,
                    kinds,
                    selection,
                    |eligible_position, request| {
                        self.sorted_coordinate_candidates(
                            node,
                            dataset,
                            &ascending_rows,
                            eligible_position,
                            &eligible_order,
                            score_context,
                            histogram_cache,
                            categorical_cache,
                            request,
                        )
                    },
                );
                (candidate, eligible_order, eligible_cursor)
            }
            LeafState::Histograms(leaf) => {
                let growth = growth.expect("histogram leaves come from histogram growth");
                if !self.config.restrictions.can_split(leaf.w_xy, leaf.depth) {
                    growth.release_bins(leaf, false);
                    return;
                }
                let (eligible_order, eligible_cursor) =
                    self.sampled_order(order, cursor, dataset, rng);
                let candidate = self.best_gain_splits(
                    node_index,
                    order,
                    &eligible_order,
                    kinds,
                    selection,
                    |eligible_position, request| {
                        let global_position =
                            global_position(order, &eligible_order, eligible_position);
                        growth.best_gain(
                            leaf,
                            &eligible_order,
                            eligible_position,
                            global_position,
                            request,
                        )
                    },
                );
                growth.release_bins(leaf, candidate.0.is_some());
                (candidate, eligible_order, eligible_cursor)
            }
        };
        let (candidates, eligible_order, eligible_cursor) = candidates;
        gain_queue.extend(candidates.0);
        if let Some(alternate) = candidates.1 {
            conditional.insert(node_index, alternate);
        }
        exploration_queue.push_back(PendingExploration {
            node_index,
            cursor: eligible_cursor,
            eligible_order,
        });
    }

    /// Per-coordinate candidates of a sorted-list leaf: the O(1)-per-op scan
    /// for numeric coordinates, the reference path for categorical ones.
    #[allow(clippy::too_many_arguments)]
    fn sorted_coordinate_candidates(
        &self,
        node: &Node,
        dataset: &dyn DatasetView,
        ascending_rows: &[u32],
        eligible_position: usize,
        eligible_order: &CoordinateOrder,
        score_context: crate::ScoreContext,
        histogram_cache: &BalancingHistogramCache,
        categorical_cache: &BalancingCategoricalCache,
        request: crate::selection::SelectionRequest,
    ) -> (Option<ExplorationCandidate>, u64) {
        let name = &eligible_order.columns[eligible_position];
        let column = dataset.column(name).unwrap();
        let kind = eligible_order.kinds[eligible_position];
        let mut found = GainSelection::new(
            super::exploration::Winner::new(dataset, ascending_rows, column),
            request,
            self.config.restrictions.min_gain,
        );
        let marginal = match kind {
            SplitKind::XSplit => &node.sorted.sorted_x[name],
            SplitKind::YSplit => &node.sorted.sorted_y[name],
        };
        let both_routes = request.policy == crate::selection::SplitSelection::MaxGain
            || [marginal, &node.sorted.sorted_xy[name]]
                .iter()
                .any(|rows| rows.last().is_some_and(|&row| column.is_null(row as usize)));
        let offer = |boundary: super::exploration::Boundary<'_>,
                     none_to_left,
                     left_stats,
                     right_stats,
                     gain,
                     _| {
            if both_routes || none_to_left {
                found.offer(
                    boundary,
                    crate::selection::CandidateView {
                        op: boundary.op(),
                        none_to_left,
                        left_stats,
                        right_stats,
                        gain,
                    },
                );
            }
        };
        if column.logical_dtype() == LogicalDType::Categorical {
            scan_categorical_candidates(
                node,
                dataset,
                ascending_rows,
                column,
                kind,
                &self.config.restrictions,
                self.config.max_candidate_split_points,
                categorical_cache,
                true,
                score_context,
                self.loss.as_ref(),
                offer,
            );
        } else {
            scan_numeric_candidates(
                node,
                dataset,
                column,
                kind,
                &self.config.restrictions,
                self.config.max_candidate_split_points,
                histogram_cache,
                score_context,
                self.loss.as_ref(),
                offer,
            );
        }
        found.finish(kind, eligible_position)
    }

    /// Keep a conditional winner for the other kind when a budget can expire.
    fn best_gain_splits(
        &self,
        node_index: usize,
        order: &CoordinateOrder,
        eligible_order: &CoordinateOrder,
        kinds: SplitKinds,
        selection: crate::selection::SelectionRequest,
        coordinate: impl Fn(
            usize,
            crate::selection::SelectionRequest,
        ) -> (Option<ExplorationCandidate>, u64)
        + Sync,
    ) -> (Option<GainCandidate>, Option<GainCandidate>) {
        let scan = |position: usize| {
            let global = global_position(order, eligible_order, position);
            let (candidate, count) = coordinate(position, selection.for_index(global as u64));
            candidate.map(|c| {
                (
                    GainCandidate {
                        node_index,
                        coordinate_position: global,
                        split: c.split,
                        canonical_children: c.canonical_children,
                    },
                    count,
                )
            })
        };
        let positions = 0..eligible_order.columns.len();
        if selection.policy == crate::selection::SplitSelection::MaxGain
            && (!kinds.allow_x
                || !kinds.allow_y
                || self.config.max_x_splits.is_none() && self.config.max_y_splits.is_none())
        {
            return (
                positions
                    .into_par_iter()
                    .filter(|&p| kinds.allows(eligible_order.kinds[p]))
                    .filter_map(scan)
                    .map(|(c, _)| c)
                    .max(),
                None,
            );
        }
        let summaries: Vec<_> = positions
            .into_par_iter()
            .map(|p| {
                kinds
                    .allows(eligible_order.kinds[p])
                    .then(|| scan(p))
                    .flatten()
            })
            .collect();
        let mut sides: [Option<GainCandidate>; 2] = [None, None];
        let mut counts = [0u64; 2];
        let mut rng = StdRng::seed_from_u64(selection.for_index(u64::MAX).seed);
        for (c, count) in summaries.into_iter().flatten() {
            let side = usize::from(c.split.split_kind == SplitKind::YSplit);
            let keep = if count > 0 {
                crate::selection::merge_sample_count(&mut counts[side], count, &mut rng)
            } else {
                counts[side] == 0 && sides[side].as_ref().is_none_or(|old| &c > old)
            };
            if keep {
                sides[side] = Some(c);
            }
        }
        let [x, y] = sides;
        let (x, y) = match (x, y) {
            (Some(x), Some(y)) => (x, y),
            (x, y) => return (x.or(y), None),
        };
        let y_first = if counts[1] + counts[0] == 0 {
            y > x
        } else {
            let [mut x_count, y_count] = counts;
            crate::selection::merge_sample_count(&mut x_count, y_count, &mut rng)
        };
        let (winner, other) = if y_first { (y, x) } else { (x, y) };
        let bounded = match winner.split.split_kind {
            SplitKind::XSplit => self.config.max_x_splits.is_some(),
            SplitKind::YSplit => self.config.max_y_splits.is_some(),
        };
        (Some(winner), bounded.then_some(other))
    }
}

/// Position in `order` of the coordinate at `eligible_position` of
/// `eligible_order`.
fn global_position(
    order: &CoordinateOrder,
    eligible_order: &CoordinateOrder,
    eligible_position: usize,
) -> usize {
    order
        .columns
        .iter()
        .position(|name| name == &eligible_order.columns[eligible_position])
        .unwrap()
}

#[cfg(test)]
mod tests {
    use crate::PTFrame;
    use crate::conf::target_name;
    use crate::dataset_view::NativeDataset;
    use arrow_array::{ArrayRef, Float64Array, Int64Array};
    use rand::Rng;

    use super::*;

    use crate::loss::{BalancedLogLoss, InverseWeightSquaredError};
    use crate::split_result::SplitRestrictions;

    /// Features: continuous with nulls, integer with nulls and few values,
    /// continuous with heavy ties. Target: continuous with nulls, or a 0/1
    /// integer like a binary treatment.
    fn frame(n: usize, seed: u64, integer_target: bool) -> PTFrame {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut x1 = Vec::with_capacity(n);
        let mut x2 = Vec::with_capacity(n);
        let mut x3 = Vec::with_capacity(n);
        let mut y_float = Vec::with_capacity(n);
        let mut y_int = Vec::with_capacity(n);
        for _ in 0..n {
            let a: f64 = rng.random();
            let b: i64 = rng.random_range(0..6);
            let c = (rng.random::<f64>() * 5.0).round() / 2.0;
            x1.push((rng.random::<f64>() > 0.1).then_some(a));
            x2.push((rng.random::<f64>() > 0.1).then_some(b));
            x3.push(c);
            let signal = a + 0.2 * b as f64 + 0.3 * rng.random::<f64>();
            y_float.push((rng.random::<f64>() > 0.1).then_some(signal));
            y_int.push(i64::from(signal + 0.2 * rng.random::<f64>() > 1.0));
        }
        let target = if integer_target {
            Arc::new(Int64Array::from(y_int)) as ArrayRef
        } else {
            Arc::new(Float64Array::from(y_float)) as ArrayRef
        };
        PTFrame::from_columns(vec![
            ("x1", Arc::new(Float64Array::from(x1)) as ArrayRef),
            ("x2", Arc::new(Int64Array::from(x2)) as ArrayRef),
            ("x3", Arc::new(Float64Array::from(x3)) as ArrayRef),
            (target_name("y").as_str(), target),
        ])
        .unwrap()
    }

    fn builder(
        config: BalancingTreeBuilderConfig,
        loss: Box<dyn LossFunc>,
    ) -> BalancingTreeBuilder {
        BalancingTreeBuilder {
            config,
            loss,
            registry: Arc::new(DTypeRegistry::default()),
        }
    }

    fn build(
        builder: &BalancingTreeBuilder,
        dataset: &dyn DatasetView,
        histogram_growth: bool,
    ) -> Tree {
        builder.config.validate().unwrap();
        let histogram_cache = BalancingHistogramCache::fit(
            dataset,
            builder.config.x_max_bins,
            builder.config.y_max_bins,
        )
        .unwrap();
        let categorical_cache = BalancingCategoricalCache::fit(dataset);
        if histogram_growth {
            assert!(
                HistogramLayout::new(&CoordinateOrder::interleaved(dataset), &histogram_cache)
                    .is_some(),
                "fixture must take histogram growth"
            );
        }
        builder
            .build_impl(
                dataset,
                &histogram_cache,
                &categorical_cache,
                histogram_growth,
            )
            .unwrap()
            .tree
    }

    fn sorted_rules(cell: &Cell) -> Vec<(String, String)> {
        let mut rules: Vec<_> = cell
            .rules
            .iter()
            .map(|(name, rule)| (name.clone(), format!("{rule:?}")))
            .collect();
        rules.sort();
        rules
    }

    /// Every split record and every `FittedNode` field agree; masses and
    /// gains bit-for-bit when `exact`.
    ///
    /// Otherwise masses and gains agree to a relative 1e-12, and the trees may
    /// part at a split whose gain ties another candidate's to that tolerance:
    /// summation order alone then decides the winner. Returns whether they
    /// parted; everything up to that split is checked.
    fn assert_same_tree(label: &str, actual: &Tree, expected: &Tree, exact: bool) -> bool {
        let close = |actual: f64, expected: f64| {
            if exact {
                actual.to_bits() == expected.to_bits()
            } else {
                let scale = actual.abs().max(expected.abs()).max(1.0);
                (actual - expected).abs() <= 1e-12 * scale
            }
        };
        let assert_same_node = |index: usize| {
            let (a, e) = (&actual.nodes[index], &expected.nodes[index]);
            assert_eq!(
                sorted_rules(&a.cell),
                sorted_rules(&e.cell),
                "{label}: node {index} cell"
            );
            for (what, a, e) in [
                ("w_xy", a.w_xy, e.w_xy),
                ("w_x", a.w_x, e.w_x),
                ("w_y", a.w_y, e.w_y),
            ] {
                assert!(close(a, e), "{label}: node {index} {what}: {a} != {e}");
            }
            assert_eq!(
                (a.depth, a.parent),
                (e.depth, e.parent),
                "{label}: node {index} depth/parent"
            );
        };
        assert_same_node(0);
        for (index, (a, e)) in actual
            .split_history
            .iter()
            .zip(&expected.split_history)
            .enumerate()
        {
            let same_split = (
                a.parent_index,
                &a.col_name,
                a.split_kind,
                a.left_child_index,
            ) == (
                e.parent_index,
                &e.col_name,
                e.split_kind,
                e.left_child_index,
            ) && [a.left_child_index, a.right_child_index]
                .iter()
                .all(|&child| {
                    sorted_rules(&actual.nodes[child].cell)
                        == sorted_rules(&expected.nodes[child].cell)
                });
            if !same_split && !exact {
                let scale = a.gain.abs().max(e.gain.abs()).max(1.0);
                assert!(
                    (a.gain - e.gain).abs() <= 1e-12 * scale,
                    "{label}: split {index} parts on a gain gap: {} vs {}",
                    a.gain,
                    e.gain
                );
                return true;
            }
            assert!(same_split, "{label}: split {index}: {a:?} != {e:?}");
            assert!(
                close(a.gain, e.gain),
                "{label}: split {index} gain: {} != {}",
                a.gain,
                e.gain
            );
            assert_same_node(a.left_child_index);
            assert_same_node(a.right_child_index);
        }
        assert_eq!(
            actual.split_history.len(),
            expected.split_history.len(),
            "{label}: split count"
        );
        assert_eq!(
            actual.nodes.len(),
            expected.nodes.len(),
            "{label}: node count"
        );
        for (index, (a, e)) in actual.nodes.iter().zip(&expected.nodes).enumerate() {
            assert_eq!(
                (
                    a.left_child,
                    a.right_child,
                    a.is_leaf,
                    &a.split_col,
                    a.split_kind
                ),
                (
                    e.left_child,
                    e.right_child,
                    e.is_leaf,
                    &e.split_col,
                    e.split_kind
                ),
                "{label}: node {index} structure"
            );
        }
        assert_eq!(actual.leaves, expected.leaves, "{label}: leaves");
        false
    }

    fn configs(n: usize) -> Vec<(&'static str, BalancingTreeBuilderConfig)> {
        let floor = (0.8 * (n as f64).sqrt()).round();
        let benchmark = BalancingTreeBuilderConfig {
            max_leaves: Some(10_000),
            max_exploration_rounds: 2,
            restrictions: SplitRestrictions {
                min_gain: 1e-6,
                min_samples_x: floor,
                min_samples_y: floor,
                min_samples_xy: 1.24,
                min_samples_split: 0.0,
                ..SplitRestrictions::default()
            },
            row_subsampling_per_tree: Some(1.0),
            row_subsampling_per_tree_with_replacement: true,
            x_max_bins: Some(1024),
            y_max_bins: Some(1024),
            seed: Some(3),
            ..BalancingTreeBuilderConfig::default()
        };
        vec![
            ("benchmark", benchmark.clone()),
            (
                "coarse bins, sampled features, no bootstrap",
                BalancingTreeBuilderConfig {
                    x_max_bins: Some(7),
                    y_max_bins: Some(5),
                    col_subsample_per_node: Some(0.5),
                    row_subsampling_per_tree: None,
                    ..benchmark.clone()
                },
            ),
            (
                "clipped candidates, depth cap, unfloored",
                BalancingTreeBuilderConfig {
                    max_candidate_split_points: Some(4),
                    restrictions: SplitRestrictions {
                        max_depth: 5,
                        ..BalancingTreeBuilderConfig::default().restrictions
                    },
                    seed: Some(11),
                    ..benchmark.clone()
                },
            ),
            (
                "exploration under a high gain floor",
                BalancingTreeBuilderConfig {
                    max_leaves: Some(12),
                    restrictions: SplitRestrictions {
                        min_gain: 1.0,
                        ..benchmark.restrictions.clone()
                    },
                    seed: Some(5),
                    ..benchmark
                },
            ),
        ]
    }

    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    struct LeftJointGain;
    #[typetag::serde(name = "BalancingLeftJointGain")]
    impl LossFunc for LeftJointGain {
        fn cell_loss(&self, _: &crate::CellStats, _: crate::ScoreContext) -> f64 {
            0.
        }
        fn gain(
            &self,
            _: &crate::CellStats,
            left: &crate::CellStats,
            _: &crate::CellStats,
            _: crate::ScoreContext,
        ) -> f64 {
            left.w_xy
        }
        fn clone_box(&self) -> Box<dyn LossFunc> {
            Box::new(self.clone())
        }
    }

    #[test]
    fn uniform_balancing_preserves_admission_fallback_and_each_kind_budget() {
        let name = target_name("y");
        let frame = PTFrame::from_columns([
            (
                "x",
                Arc::new(Int64Array::from_iter_values(0..10)) as ArrayRef,
            ),
            (
                name.as_str(),
                Arc::new(Int64Array::from_iter_values(0..10)) as ArrayRef,
            ),
        ])
        .unwrap();
        let data = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let fit = |bins, seed, floor, rounds, x_cap, y_cap, leaves| {
            BalancingTreeBuilder {
                config: BalancingTreeBuilderConfig {
                    x_max_bins: bins,
                    y_max_bins: bins,
                    seed: Some(seed),
                    max_leaves: Some(leaves),
                    max_exploration_rounds: rounds,
                    max_x_splits: x_cap,
                    max_y_splits: y_cap,
                    split_selection: crate::selection::SplitSelection::Uniform,
                    restrictions: SplitRestrictions {
                        min_gain: floor,
                        ..BalancingTreeBuilderConfig::default().restrictions
                    },
                    ..Default::default()
                },
                loss: Box::new(LeftJointGain),
                registry: Arc::new(DTypeRegistry::default()),
            }
            .build(&data)
            .unwrap()
            .tree
        };
        for bins in [None, Some(16)] {
            let mut observed = std::collections::BTreeSet::new();
            for seed in 0..64 {
                let t = fit(bins, seed, 7., 0, None, None, 2);
                observed.insert((
                    t.split_history[0].col_name.clone(),
                    t.split_history[0].gain as usize,
                ));
            }
            assert_eq!(observed.len(), 6);
            assert!(observed.iter().all(|(_, g)| (7..=9).contains(g)));
            assert!(fit(bins, 0, 10., 0, None, None, 3).split_history.is_empty());
            let fallback = fit(bins, 0, 10., 1, None, None, 3);
            assert_eq!(fallback.split_history.len(), 1);
            assert_eq!(fallback.split_history[0].gain, 9.);
            for (cap_x, cap_y, kind) in [
                (Some(1), None, SplitKind::XSplit),
                (None, Some(1), SplitKind::YSplit),
            ] {
                for seed in 0..16 {
                    let t = fit(bins, seed, 0., 0, cap_x, cap_y, 6);
                    let replay = fit(bins, seed, 0., 0, cap_x, cap_y, 6);
                    assert_eq!(
                        format!("{:?}", t.split_history),
                        format!("{:?}", replay.split_history)
                    );
                    assert_eq!(t.split_history.len(), 5);
                    assert!(
                        t.split_history
                            .iter()
                            .filter(|s| s.split_kind == kind)
                            .count()
                            <= 1
                    );
                }
            }
        }
    }

    /// Histogram growth and sorted-list growth build the same trees on every
    /// fixture, loss and configuration; bit-identically when the weights are
    /// integers.
    #[test]
    fn histogram_growth_builds_the_sorted_list_trees() {
        let n = 240;
        let mut splits = 0;
        let mut exploration_splits = 0;
        let mut fractional_builds = 0;
        let mut parted = 0;
        for integer_target in [false, true] {
            let frame = frame(n, 17, integer_target);
            let mut rng = StdRng::seed_from_u64(29);
            let mut integer_weights = || {
                (0..n)
                    .map(|_| f64::from(rng.random_range(1..=3_u8)))
                    .collect::<Vec<_>>()
            };
            let integer = NativeDataset::presorted(&frame, &Default::default())
                .unwrap()
                .with_measure_weights([
                    Some(integer_weights()),
                    Some(integer_weights()),
                    Some(integer_weights()),
                ])
                .unwrap();
            let mut fractional_weights = || {
                (0..n)
                    .map(|_| 0.25 + rng.random::<f64>())
                    .collect::<Vec<_>>()
            };
            let fractional = NativeDataset::presorted(&frame, &Default::default())
                .unwrap()
                .with_measure_weights([
                    Some(fractional_weights()),
                    Some(fractional_weights()),
                    Some(fractional_weights()),
                ])
                .unwrap();
            let unit = NativeDataset::presorted(&frame, &Default::default()).unwrap();
            for (weights, dataset, exact) in [
                ("unit", &unit, true),
                ("integer", &integer, true),
                ("fractional", &fractional, false),
            ] {
                for (config_label, config) in configs(n) {
                    let losses: [(&str, Box<dyn LossFunc>); 2] = [
                        ("balanced log", Box::new(BalancedLogLoss)),
                        ("inverse weight", Box::new(InverseWeightSquaredError)),
                    ];
                    for (loss_label, loss) in losses {
                        let label = format!(
                            "integer_target={integer_target} weights={weights} config={config_label} loss={loss_label}"
                        );
                        let builder = builder(config.clone(), loss);
                        let expected = build(&builder, dataset, false);
                        let actual = build(&builder, dataset, true);
                        if !exact {
                            fractional_builds += 1;
                        }
                        if assert_same_tree(&label, &actual, &expected, exact) {
                            parted += 1;
                        }
                        splits += expected.split_history.len();
                        // The gain queue holds only positive gains, so a
                        // non-positive one is an exploration split.
                        exploration_splits += expected
                            .split_history
                            .iter()
                            .filter(|split| split.gain <= 0.0)
                            .count();
                    }
                }
            }
        }
        assert!(
            splits > 1000,
            "fixtures must grow real trees, got {splits} splits"
        );
        assert!(
            exploration_splits > 0,
            "fixtures must take exploration splits"
        );
        assert!(
            2 * parted < fractional_builds,
            "{parted} of {fractional_builds} fractional builds part at a tie"
        );
    }

    /// Integer columns, such as an integer-encoded binary treatment, are
    /// binned, so a build over them takes histogram growth.
    #[test]
    fn integer_and_continuous_coordinates_take_histogram_growth() {
        let frame = frame(50, 1, true);
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let order = CoordinateOrder::interleaved(&dataset);
        let binned = BalancingHistogramCache::fit(&dataset, Some(1024), Some(1024)).unwrap();
        assert!(HistogramLayout::new(&order, &binned).is_some());
        let exact_target = BalancingHistogramCache::fit(&dataset, Some(1024), None).unwrap();
        assert!(HistogramLayout::new(&order, &exact_target).is_none());
    }
}
