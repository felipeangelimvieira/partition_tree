//! Categorical column split searcher.
//!
//! Handles categorical columns using a sort-by-score
//! prefix scan algorithm.
use std::collections::HashSet;

use super::{clip_candidate_positions, cumsum};
use crate::loss::CellStats;
use crate::split_result::{CategoricalSplitOp, SplitKind, SplitOp, SplitPoint};

// ---------------------------------------------------------------------------
// CategoricalColumnSplitSearcher
// ---------------------------------------------------------------------------

/// Sort-and-scan split search for categorical columns.
///
/// ## Algorithm
///
/// 1. Accumulate per-category statistics $(a_c, b_c)$ from the node's
///    `sorted_xy` and `sorted_x` (or `sorted_y`) indices.
/// 2. Compute the score $r_c = a_c / b_c$ for each active category.
/// 3. Sort categories by $r_c$ ascending.
/// 4. Scan **prefix splits**: for $t = 0 \ldots m-2$, the left child gets
///    categories $[0 \ldots t]$ and the right gets $[t+1 \ldots m-1]$.
/// 5. Evaluate gain at each prefix; return the best.
///
/// Both `none_to_left = true` and `false` are tried.
///
/// ## Complexity
///
/// $O(n + m \log m)$ where $n$ is the node's sample count and $m$ is the
/// number of active categories.
#[derive(Debug, Clone)]
pub struct CategoricalColumnSplitSearcher;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum CategoricalTieKey {
    #[default]
    CategoryCode,
    FirstOccurrence,
}

impl super::BuiltInScanner for CategoricalColumnSplitSearcher {
    fn scan<const BOTH_ROUTES: bool>(
        &self,
        ctx: &super::ColumnScanContext<'_>,
        mut offer: impl FnMut(crate::selection::CandidateView<'_>, bool) -> bool,
    ) -> Option<SplitPoint> {
        let super::ColumnScanContext {
            node,
            cell,
            col,
            split_kind,
            dataset,
            loss,
            restrictions,
            max_candidate_split_points,
            context,
            ..
        } = *ctx;
        let tie_key = if ctx.first_occurrence {
            CategoricalTieKey::FirstOccurrence
        } else {
            CategoricalTieKey::CategoryCode
        };
        let col_name = col.name();
        let weights_xy = dataset.weights_xy();
        let weights_x = dataset.weights_x();
        let weights_y = dataset.weights_y();

        let sxy = node.sorted.sorted_xy.get(col_name)?;

        // 0) Accumulate per-category stats from node indices
        let mut map_a: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();

        let mut missing_xy = 0.0;
        let mut missing_marginal = 0.0;
        let mut has_nulls = false;
        for &idx in sxy {
            if let Some(cat) = col.get_cat(idx as usize) {
                *map_a.entry(cat).or_insert(0.0) += weights_xy[idx as usize];
            } else {
                has_nulls = true;
                missing_xy += weights_xy[idx as usize];
            }
        }

        let mut map_b: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();

        // Minimum sample restrictions use raw marginal weights for either reference.
        let mut map_wy: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();

        match split_kind {
            SplitKind::XSplit => {
                let sx = node.sorted.sorted_x.get(col_name)?;
                for &idx in sx {
                    if let Some(cat) = col.get_cat(idx as usize) {
                        *map_b.entry(cat).or_insert(0.0) += weights_x[idx as usize];
                    } else {
                        has_nulls = true;
                        missing_marginal += weights_x[idx as usize];
                    }
                }
            }
            SplitKind::YSplit => {
                let sy = node.sorted.sorted_y.get(col_name)?;
                for &idx in sy {
                    if let Some(cat) = col.get_cat(idx as usize) {
                        *map_wy.entry(cat).or_insert(0.0) += weights_y[idx as usize];
                    } else {
                        has_nulls = true;
                        missing_marginal += weights_y[idx as usize];
                    }
                }
                if context.reference == crate::ReferenceMeasure::Empirical {
                    map_b.clone_from(&map_wy);
                } else {
                    for &idx in sy {
                        if let Some(cat) = col.get_cat(idx as usize) {
                            map_b.entry(cat).or_insert(1.0);
                        }
                    }
                }
            }
        }

        // Build active category list with (cat, a_c, b_c, r_c, wy_c)
        let mut cats: Vec<(usize, f64, f64, f64, f64)> = Vec::new();
        for (&cat, &b) in &map_b {
            if b <= 0.0 {
                continue;
            }
            let a = map_a.remove(&cat).unwrap_or(0.0);
            let r = a / b;
            let wy = *map_wy.get(&cat).unwrap_or(&0.0);
            cats.push((cat, a, b, r, wy));
        }

        if cats.len() < 2 {
            return None;
        }

        let mut first_occurrence = std::collections::HashMap::<usize, usize>::new();
        if tie_key == CategoricalTieKey::FirstOccurrence {
            for row in 0..dataset.n_rows() {
                if let Some(category) = col.get_cat(row) {
                    first_occurrence.entry(category).or_insert(row);
                }
            }
        }

        // 1) Sort by r_c ascending. Ordinary callers retain category-code
        // ordering; balancing trees may request stable first-occurrence ordering.
        cats.sort_by(|a, b| {
            a.3.partial_cmp(&b.3)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| match tie_key {
                    CategoricalTieKey::CategoryCode => a.0.cmp(&b.0),
                    CategoricalTieKey::FirstOccurrence => first_occurrence[&a.0]
                        .cmp(&first_occurrence[&b.0])
                        .then_with(|| a.0.cmp(&b.0)),
                })
        });

        // 2) Prefix sums
        let a_pref = cumsum(cats.iter().map(|c| c.1));
        let b_pref = cumsum(cats.iter().map(|c| c.2));
        let wy_pref = cumsum(cats.iter().map(|c| c.4));
        let a_total = *a_pref.last().unwrap();
        let b_total = *b_pref.last().unwrap();
        let wy_total = *wy_pref.last().unwrap();

        // Parent stats
        let vol_parent = cell.target_volume();
        let parent_stats = CellStats::new(node.w_xy, node.w_x, node.w_y, vol_parent);

        let domain_volume = cell.target_continuous_domain_volume();
        let fixed_target_volumes = cell
            .split_keeps_target_cell(col_name)
            .then_some((vol_parent, vol_parent));
        let fixed_continuous_volumes = cell
            .split_keeps_target_cell(col_name)
            .then(|| cell.target_continuous_volume().map(|v| (v, v)));

        let mut best = None;
        let mut best_gain = f64::NEG_INFINITY;
        let mut best_canonical_children: Option<(Vec<u32>, Vec<u32>)> = None;
        let valid_candidate_positions: Vec<usize> = (0..cats.len() - 1).collect();
        let candidate_positions =
            clip_candidate_positions(&valid_candidate_positions, max_candidate_split_points);

        if candidate_positions.is_empty() {
            return None;
        }

        // Try both none_to_left options
        for &none_to_left in &[true, false] {
            let mut cat_op = CategoricalSplitOp {
                subset_left: HashSet::with_capacity(cats.len()),
            };
            let mut prefix_end = 0;
            // 3) Scan prefix splits
            for &t in &candidate_positions {
                while prefix_end <= t {
                    cat_op.subset_left.insert(cats[prefix_end].0);
                    prefix_end += 1;
                }
                if !BOTH_ROUTES && !has_nulls && !none_to_left {
                    continue;
                }
                let a_left = a_pref[t] + if none_to_left { missing_xy } else { 0.0 };
                let b_left = b_pref[t] + if none_to_left { missing_marginal } else { 0.0 };
                // Levels without a positive ordering mass always route right.
                let a_right = if map_a.is_empty() {
                    (a_total - a_pref[t]) + if none_to_left { 0.0 } else { missing_xy }
                } else {
                    node.w_xy - a_left
                };
                let b_right =
                    (b_total - b_pref[t]) + if none_to_left { 0.0 } else { missing_marginal };
                let wy_left = wy_pref[t] + if none_to_left { missing_marginal } else { 0.0 };
                let wy_right =
                    (wy_total - wy_pref[t]) + if none_to_left { 0.0 } else { missing_marginal };

                let (
                    w_xy_left,
                    w_xy_right,
                    w_x_left,
                    w_x_right,
                    w_y_left,
                    w_y_right,
                    vol_left,
                    vol_right,
                ) = match split_kind {
                    SplitKind::XSplit => {
                        let (vl, vr) = fixed_target_volumes.unwrap_or_else(|| {
                            cell.child_target_volumes(col_name, &cat_op, none_to_left)
                        });
                        (a_left, a_right, b_left, b_right, node.w_y, node.w_y, vl, vr)
                    }
                    SplitKind::YSplit => {
                        // For Y-split on categorical target: w_x unchanged,
                        // volumes come from the rule split (category counts).
                        //
                        // `w_y` is the *empirical* Y-weight (Σ weights_y), not
                        // `b_left`/`b_right`: under a geometric Y-measure those
                        // are category counts, and feeding them to `w_y` turns
                        // `min_samples_y` into a minimum-categories-per-child
                        // rule. Under an empirical reference the two coincide.
                        let (vl, vr) = fixed_target_volumes.unwrap_or_else(|| {
                            cell.child_target_volumes(col_name, &cat_op, none_to_left)
                        });
                        (
                            a_left, a_right, node.w_x, node.w_x, wy_left, wy_right, vl, vr,
                        )
                    }
                };

                let left_stats = CellStats::new(w_xy_left, w_x_left, w_y_left, vol_left);
                let right_stats = CellStats::new(w_xy_right, w_x_right, w_y_right, vol_right);

                if !restrictions.is_valid_children(
                    &left_stats,
                    &right_stats,
                    node.depth,
                    domain_volume,
                    fixed_continuous_volumes.unwrap_or_else(|| {
                        cell.child_target_continuous_volumes(col_name, &cat_op, none_to_left)
                    }),
                ) {
                    continue;
                }

                let gain = loss.gain(&parent_stats, &left_stats, &right_stats, context);
                if !gain.is_finite() {
                    continue;
                }

                let canonical_children = if BOTH_ROUTES
                    && gain >= best_gain
                    && tie_key == CategoricalTieKey::FirstOccurrence
                {
                    let (mut left, mut right): (Vec<u32>, Vec<u32>) = sxy
                        .iter()
                        .copied()
                        .partition(|&row| cat_op.go_left(col, row as usize, none_to_left));
                    left.sort_unstable();
                    right.sort_unstable();
                    Some(
                        if (right.as_slice(), left.as_slice()) < (left.as_slice(), right.as_slice())
                        {
                            (right, left)
                        } else {
                            (left, right)
                        },
                    )
                } else {
                    None
                };
                let prefer_tie = gain.total_cmp(&best_gain).is_eq()
                    && canonical_children.as_ref().is_some_and(|children| {
                        best_canonical_children
                            .as_ref()
                            .is_none_or(|best| children < best)
                    });
                if offer(
                    crate::selection::CandidateView {
                        op: &cat_op,
                        gain,
                        none_to_left,
                        left_stats,
                        right_stats,
                    },
                    prefer_tie,
                ) {
                    best_gain = gain;
                    best_canonical_children = canonical_children;
                    best = Some((t, none_to_left, gain, left_stats, right_stats));
                }
            }
        }

        best.map(
            |(end, none_to_left, gain, left_stats, right_stats)| SplitPoint {
                op: Box::new(CategoricalSplitOp {
                    subset_left: cats[..=end].iter().map(|cat| cat.0).collect(),
                }),
                col_name: col_name.to_owned(),
                split_kind,
                none_to_left,
                gain,
                left_stats,
                right_stats,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::conf::target_name;
    use crate::{Cell, ColumnSplitSearcher, DatasetView, Node, SplitRestrictions};
    use std::sync::Arc;

    use crate::PTFrame;

    use arrow_array::{ArrayRef, StringArray};

    use super::*;
    use crate::dataset_view::NativeDataset;
    use crate::dtype_plugin::DTypeRegistry;
    use crate::loss::BalancedLogLoss;

    fn tied_categorical_setup() -> (NativeDataset, Node) {
        let x = (
            "x".to_owned(),
            Arc::new(StringArray::from(vec!["c", "a", "b", "c", "a", "b"])) as ArrayRef,
        );
        let y = (
            target_name("y"),
            Arc::new(StringArray::from(vec!["n", "n", "n", "y", "y", "y"])) as ArrayRef,
        );
        let frame = PTFrame::from_columns([x.into(), y.into()]).unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let registry = Arc::new(DTypeRegistry::default());
        let mut cell = Cell::new();
        for column in dataset.columns() {
            cell.set_rule(
                column.name(),
                registry
                    .get_or_panic(column.logical_dtype())
                    .default_rule(column, 0.0),
            );
        }
        let node = Node::root(&dataset, cell);
        (dataset, node)
    }

    #[test]
    fn target_prefix_order_uses_the_configured_reference() {
        let (dataset, original) = tied_categorical_setup();
        let dataset = dataset
            .with_measure_weights([
                Some(vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]),
                None,
                Some(vec![1.0, 1.0, 1.0, 4.0, 4.0, 4.0]),
            ])
            .unwrap();
        let node = Node::root(&dataset, original.cell);
        let column = dataset.column(&target_name("y")).unwrap();
        for (reference, left_row, left_y) in [
            (crate::ReferenceMeasure::Geometric, 0, 3.0),
            (crate::ReferenceMeasure::Empirical, 3, 12.0),
        ] {
            let split = CategoricalColumnSplitSearcher
                .select(
                    &crate::column_split::ColumnScanContext {
                        node: &node,
                        cell: &node.cell,
                        col: column,
                        split_kind: SplitKind::YSplit,
                        dataset: &dataset,
                        loss: &crate::SplitObjective::Nll,
                        restrictions: &SplitRestrictions::default(),
                        max_candidate_split_points: None,
                        context: reference.context(node.w_xy),
                        first_occurrence: false,
                    },
                    Default::default(),
                )
                .split
                .unwrap();
            assert!(split.op.go_left(column, left_row, split.none_to_left));
            assert_eq!(split.left_stats.w_y, left_y);
        }
    }

    #[test]
    fn default_tie_key_keeps_category_code_ordering() {
        let (dataset, node) = tied_categorical_setup();
        let column = dataset.column("x").unwrap();
        let split = CategoricalColumnSplitSearcher
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col: column,
                    split_kind: SplitKind::XSplit,
                    dataset: &dataset,
                    loss: &BalancedLogLoss,
                    restrictions: &SplitRestrictions::default(),
                    max_candidate_split_points: Some(1),
                    context: crate::ReferenceMeasure::Empirical.context(6.0),
                    first_occurrence: false,
                },
                Default::default(),
            )
            .split
            .unwrap();

        assert!(split.op.go_left(column, 1, split.none_to_left));
        assert!(!split.op.go_left(column, 0, split.none_to_left));
    }

    #[test]
    fn first_occurrence_tie_key_starts_with_first_observed_level() {
        let (dataset, node) = tied_categorical_setup();
        let column = dataset.column("x").unwrap();
        let split = CategoricalColumnSplitSearcher
            .select(
                &crate::column_split::ColumnScanContext {
                    node: &node,
                    cell: &node.cell,
                    col: column,
                    split_kind: SplitKind::XSplit,
                    dataset: &dataset,
                    loss: &BalancedLogLoss,
                    restrictions: &SplitRestrictions::default(),
                    max_candidate_split_points: Some(1),
                    context: crate::ReferenceMeasure::Empirical.context(6.0),
                    first_occurrence: true,
                },
                Default::default(),
            )
            .split
            .unwrap();

        assert!(split.op.go_left(column, 0, split.none_to_left));
        assert!(!split.op.go_left(column, 2, split.none_to_left));
    }
}
