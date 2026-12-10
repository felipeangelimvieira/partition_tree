//! Chronological binary cuts and count-scale node masses, shared by fitted ensembles.
use crate::{
    Cell, DynRule,
    artifact::{
        LoadError, SaveError,
        model::invalid_artifact,
        wire::{LoadBudget, WireVec},
    },
    rules::{BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval, Rule},
    split_result::SplitKind,
    tree::{FittedNode, SplitRecord, Tree},
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
pub(crate) fn index(n: usize) -> Result<u32, SaveError> {
    u32::try_from(n).map_err(|_| SaveError::not_representable("axis or node index exceeds u32"))
}
#[derive(Serialize, Deserialize)]
enum Threshold {
    Continuous(f64),
    Integer(i64),
    Quantized(i64),
    Categories(WireVec<u32>),
}
#[derive(Serialize, Deserialize)]
struct Split {
    parent: u32,
    axis: u32,
    cut: Threshold,
    missing_left: bool,
    gain: f64,
}
#[derive(Serialize, Deserialize)]
struct Mass {
    w_xy: f64,
    w_x: f64,
    w_y: f64,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct GrowthTreeV0 {
    nodes: WireVec<Mass>,
    splits: WireVec<Split>,
}

impl Threshold {
    fn encode(left: &dyn DynRule, right: &dyn DynRule) -> Result<Self, SaveError> {
        let rule = left.as_any();
        if let Some(r) = rule.downcast_ref::<ContinuousInterval>() {
            return Ok(Self::Continuous(r.high));
        }
        if let Some(r) = right.as_any().downcast_ref::<IntegerInterval>() {
            return Ok(Self::Integer(r.low));
        }
        if let Some(r) = rule.downcast_ref::<QuantizedContinuousInterval>() {
            return Ok(Self::Quantized(r.high_idx));
        }
        if let Some(r) = rule.downcast_ref::<BelongsTo>() {
            let mut ids = r
                .values
                .iter()
                .copied()
                .map(index)
                .collect::<Result<Vec<_>, _>>()?;
            ids.sort_unstable();
            return Ok(Self::Categories(ids.into()));
        }
        Err(SaveError::not_representable("unsupported split rule"))
    }
    fn children(
        self,
        rule: &dyn DynRule,
        missing_left: bool,
        budget: &mut LoadBudget,
    ) -> Result<[Box<dyn DynRule>; 2], LoadError> {
        let r = rule.as_any();
        let (l, h): (Box<dyn DynRule>, Box<dyn DynRule>) = match self {
            Self::Continuous(t) => {
                let p = r
                    .downcast_ref::<ContinuousInterval>()
                    .filter(|p| {
                        t.is_finite() && t > p.low && (t < p.high || t == p.high && p.upper_closed)
                    })
                    .ok_or_else(invalid_cut)?;
                let (l, h) = p.split(t, Some(missing_left));
                (Box::new(l), Box::new(h))
            }
            Self::Integer(t) => {
                let p = r
                    .downcast_ref::<IntegerInterval>()
                    .filter(|p| p.low < t && t <= p.high)
                    .ok_or_else(invalid_cut)?;
                let (l, h) = p.split(t, Some(missing_left));
                (Box::new(l), Box::new(h))
            }
            Self::Quantized(t) => {
                let p = r
                    .downcast_ref::<QuantizedContinuousInterval>()
                    .filter(|p| {
                        i128::from(t) > i128::from(p.low_idx) + i128::from(!p.lower_closed)
                            && i128::from(t) <= i128::from(p.high_idx) - i128::from(!p.upper_closed)
                    })
                    .ok_or_else(invalid_cut)?;
                let (l, h) = p.split_at_index(t, Some(missing_left));
                (Box::new(l), Box::new(h))
            }
            Self::Categories(ids) => {
                let p = r.downcast_ref::<BelongsTo>().ok_or_else(invalid_cut)?;
                if ids.is_empty()
                    || ids.len() > p.values.len()
                    || !ids.windows(2).all(|w| w[0] < w[1])
                    || !ids.iter().all(|v| p.values.contains(&(*v as usize)))
                {
                    return Err(invalid_cut());
                }
                budget.charge_items::<usize>(ids.len().saturating_mul(4))?;
                let (l, h) = p.split_subset(
                    ids.into_inner().into_iter().map(|v| v as usize).collect(),
                    Some(missing_left),
                );
                (Box::new(l), Box::new(h))
            }
        };
        Ok([l, h])
    }
}

fn invalid_cut() -> LoadError {
    invalid_artifact("split.cut", "threshold must partition the parent axis")
}
impl GrowthTreeV0 {
    pub(crate) fn encode(tree: &Tree, ids: &HashMap<&str, u32>) -> Result<Self, SaveError> {
        let nodes = tree
            .nodes
            .iter()
            .map(|n| Mass {
                w_xy: n.w_xy,
                w_x: n.w_x,
                w_y: n.w_y,
            })
            .collect::<Vec<_>>();
        let splits = tree
            .split_history
            .iter()
            .map(|r| {
                let child_rule = |i: usize| {
                    tree.nodes
                        .get(i)
                        .and_then(|n| n.cell.get_rule(&r.col_name))
                        .ok_or_else(|| SaveError::not_representable("split lacks its child's rule"))
                };
                let left = child_rule(r.left_child_index)?;
                Ok(Split {
                    parent: index(r.parent_index)?,
                    axis: *ids
                        .get(r.col_name.as_str())
                        .ok_or_else(|| SaveError::not_representable("unknown split axis"))?,
                    cut: Threshold::encode(left, child_rule(r.right_child_index)?)?,
                    missing_left: left.accept_none(),
                    gain: r.gain,
                })
            })
            .collect::<Result<Vec<_>, SaveError>>()?;
        Ok(Self {
            nodes: nodes.into(),
            splits: splits.into(),
        })
    }
}

pub(crate) fn cell_clone_cost(cell: &Cell) -> u64 {
    cell.rules.iter().fold(0u64, |sum, (name, rule)| {
        sum.saturating_add(rule_clone_cost(name, rule.as_ref()))
    })
}

pub(crate) fn rule_clone_cost(name: &str, rule: &dyn DynRule) -> u64 {
    // Includes the rule box, hash table bucket, owned name and category membership set.
    let categories = rule
        .as_any()
        .downcast_ref::<BelongsTo>()
        .map_or(0, |r| r.values.capacity() as u64);
    256u64
        .saturating_add(name.len() as u64)
        .saturating_add(categories.saturating_mul(32))
}
impl Mass {
    fn node(
        self,
        cell: Cell,
        depth: usize,
        parent: Option<usize>,
    ) -> Result<FittedNode, LoadError> {
        if ![self.w_xy, self.w_x, self.w_y]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
        {
            return Err(invalid_artifact("stage.nodes", "invalid node mass"));
        }
        Ok(FittedNode {
            cell,
            w_xy: self.w_xy,
            w_x: self.w_x,
            w_y: self.w_y,
            depth,
            parent,
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        })
    }
}
impl GrowthTreeV0 {
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub(crate) fn decode<'a>(
        self,
        root: Cell,
        inherited_rule: impl Fn(&str) -> Option<&'a dyn DynRule>,
        axis: impl Fn(u32) -> Option<(&'a str, SplitKind)>,
        budget: &mut LoadBudget,
    ) -> Result<Tree, LoadError> {
        let n = self.nodes.len();
        if n == 0
            || self
                .splits
                .len()
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                != Some(n)
        {
            return Err(invalid_artifact(
                "stage.nodes",
                "binary split count disagrees with node count",
            ));
        }
        budget.charge_items::<FittedNode>(n)?;

        budget.charge_items::<usize>(n)?;
        budget.charge_items::<SplitRecord>(self.splits.len())?;
        let mut tree = Tree {
            nodes: Vec::with_capacity(n),
            leaves: Vec::with_capacity(n / 2 + 1),
            split_history: Vec::with_capacity(self.splits.len()),
        };

        let mut masses = self.nodes.into_inner().into_iter();
        let node = masses.next().unwrap().node(root, 0, None)?;
        tree.nodes.push(node);

        for split in self.splits.into_inner() {
            let parent = split.parent as usize;
            let left = tree.nodes.len();
            let (name, kind) =
                axis(split.axis).ok_or_else(|| invalid_artifact("split.axis", "unknown axis"))?;
            let node = tree
                .nodes
                .get_mut(parent)
                .filter(|n| n.is_leaf)
                .ok_or_else(|| invalid_artifact("stage.split.parent", "expected a live leaf"))?;
            let cell_cost = cell_clone_cost(&node.cell);
            let (rule, split_cost) = match node.cell.get_rule(name) {
                Some(rule) => (rule, cell_cost),
                None => {
                    let rule = inherited_rule(name).ok_or_else(|| {
                        invalid_artifact("stage.split.axis", "missing parent rule")
                    })?;
                    (rule, rule_clone_cost(name, rule).saturating_mul(2))
                }
            };
            if !split.gain.is_finite() || split.missing_left && !rule.accept_none() {
                return Err(invalid_artifact(
                    "stage.split",
                    "invalid gain or missing route",
                ));
            }

            budget.charge_bytes(
                cell_cost
                    .saturating_mul(2)
                    .saturating_add(split_cost)
                    .saturating_add(2 * name.len() as u64),
            )?;
            let children = split
                .cut
                .children(rule, split.missing_left, budget)?
                .map(|child| node.cell.clone().with_rule(name, child));
            node.is_leaf = false;
            node.left_child = Some(left);
            node.right_child = Some(left + 1);
            node.split_col = Some(name.to_owned());
            node.split_kind = Some(kind);
            let depth = node.depth + 1;
            tree.split_history.push(SplitRecord {
                parent_index: parent,
                col_name: name.to_owned(),
                split_kind: kind,
                gain: split.gain,
                left_child_index: left,
                right_child_index: left + 1,
            });
            for cell in children {
                let node = masses.next().unwrap().node(cell, depth, Some(parent))?;
                tree.nodes.push(node);
            }
        }
        tree.leaves.extend(
            tree.nodes
                .iter()
                .enumerate()
                .filter_map(|(i, n)| n.is_leaf.then_some(i)),
        );
        Ok(tree)
    }
}
