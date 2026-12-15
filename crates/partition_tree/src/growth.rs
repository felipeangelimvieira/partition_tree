//! Fitted arena and global split budgets shared by the tree schedulers.
use std::collections::BinaryHeap;

use crate::cell::Cell;
use crate::node::Node;
use crate::split_result::{CandidateSplit, SplitKind, SplitPoint};
use crate::split_searcher::SplitKinds;
use crate::tree::{FittedNode, SplitRecord, Tree};
use crate::tree_builder::TreeBuilderConfig;

pub(crate) struct GrowingTree {
    pub(crate) nodes: Vec<FittedNode>,
    history: Vec<SplitRecord>,
    remaining_x: usize,
    remaining_y: usize,
}

impl GrowingTree {
    pub(crate) fn new(root: FittedNode, max_x: Option<usize>, max_y: Option<usize>) -> Self {
        Self {
            nodes: vec![root],
            history: Vec::new(),
            remaining_x: max_x.unwrap_or(usize::MAX),
            remaining_y: max_y.unwrap_or(usize::MAX),
        }
    }

    pub(crate) fn kinds(&self) -> SplitKinds {
        SplitKinds {
            allow_x: self.remaining_x > 0,
            allow_y: self.remaining_y > 0,
        }
    }

    pub(crate) fn leaf_count(&self) -> usize {
        self.history.len() + 1
    }

    pub(crate) fn commit(
        &mut self,
        parent_index: usize,
        split: SplitPoint,
        left: FittedNode,
        right: FittedNode,
    ) -> (usize, usize) {
        let left_index = self.nodes.len();
        let right_index = left_index + 1;
        self.nodes.push(left);
        self.nodes.push(right);
        let parent = &mut self.nodes[parent_index];
        parent.left_child = Some(left_index);
        parent.right_child = Some(right_index);
        parent.is_leaf = false;
        parent.split_col = Some(split.col_name.clone());
        parent.split_kind = Some(split.split_kind);
        self.history.push(SplitRecord {
            parent_index,
            col_name: split.col_name,
            split_kind: split.split_kind,
            gain: split.gain,
            left_child_index: left_index,
            right_child_index: right_index,
        });
        match split.split_kind {
            SplitKind::XSplit => self.remaining_x -= 1,
            SplitKind::YSplit => self.remaining_y -= 1,
        }
        (left_index, right_index)
    }

    pub(crate) fn finish(self) -> Tree {
        let leaves = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.is_leaf.then_some(i))
            .collect();
        Tree {
            nodes: self.nodes,
            leaves,
            split_history: self.history,
        }
    }
}

pub(crate) fn best_first<S, E>(
    root: Node,
    state: S,
    config: &TreeBuilderConfig,
    mut select: impl FnMut(usize, &Node, &S, SplitKinds) -> Result<Option<SplitPoint>, E>,
    mut propagate: impl FnMut(
        Node,
        S,
        &SplitPoint,
        Cell,
        Cell,
        bool,
    ) -> Result<((Node, S), (Node, S)), E>,
) -> Result<Tree, E> {
    let mut tree = GrowingTree::new(root.fitted(None), config.max_x_splits, config.max_y_splits);
    let mut states = vec![Some((root, state))];
    let mut heap = BinaryHeap::new();
    let mut kinds = tree.kinds();
    let mut search_from = 0;
    while kinds.any() && tree.leaf_count() < config.max_leaves {
        for (index, state) in states.iter().enumerate().skip(search_from) {
            if let Some((node, local)) = state
                && config.restrictions.can_split(node.w_xy, node.depth)
                && let Some(split) = select(index, node, local, kinds)?
            {
                heap.push(CandidateSplit {
                    node_index: index,
                    split,
                });
            }
        }
        let Some(candidate) = heap.pop() else {
            break;
        };
        let index = candidate.node_index;
        let (parent, local) = states[index]
            .take()
            .expect("each queued proposal belongs to a live leaf");
        let split = candidate.split;
        let (left_cell, right_cell) =
            parent
                .cell
                .apply_split(&split.col_name, split.op.as_ref(), split.none_to_left);
        let need_x = tree.leaf_count() + 1 < config.max_leaves
            && tree.remaining_x > usize::from(split.split_kind == SplitKind::XSplit);
        let (left, right) = propagate(parent, local, &split, left_cell, right_cell, need_x)?;
        let (left_index, _) = tree.commit(
            index,
            split,
            left.0.fitted(Some(index)),
            right.0.fitted(Some(index)),
        );
        states.push(Some(left));
        states.push(Some(right));
        search_from = left_index;
        let remaining = tree.kinds();
        if remaining != kinds {
            kinds = remaining;
            heap.clear();
            search_from = 0;
        }
    }
    Ok(tree.finish())
}
