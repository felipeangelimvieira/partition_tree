//! Example: `apply_x` vs `apply_xy` for leaf indices.
//!
//! The two entrypoints answer different questions:
//!   * `apply_x(x)` — which leaves can these features reach, for **any**
//!     target value? A tree that splits on the target reaches one leaf per
//!     target-space region, so a row usually maps to several leaves. This is
//!     the set that backs `predict_proba`.
//!   * `apply_xy(x, y)` — which single leaf does this **(x, y) pair** land in?
//!     Target splits route deterministically, so each row maps to one leaf.
//!
//! Either call can still fan out when a *feature* column the tree splits on is
//! missing from the frame — the tree cannot evaluate that split, so it explores
//! both children. Scenario 3 below shows this.
//!
//! For `PartitionForest`, both return `Vec<Vec<Vec<usize>>>`:
//!   outer = per-tree, middle = per-row, inner = leaf indices.

use arrow_array::{ArrayRef, Float64Array};
use estimators::PTFrame;
use estimators::api::Estimator;
use partition_tree::{PartitionForest, PartitionTree};
use std::sync::Arc;

fn main() {
    // ── 1. Build a dataset where the target depends on *both* x1 and x2 ─
    //
    //  x1 ∈ {1, 2, 3, 4}  (cycles every 4 rows)
    //  x2 ∈ {10, 20, 30}   (cycles every 3 rows)
    //  y  = x1 * 10 + x2   → the tree must split on both features.
    let n = 300;
    let x1: Vec<Option<f64>> = (0..n).map(|i| Some((i % 4 + 1) as f64)).collect();
    let x2: Vec<Option<f64>> = (0..n).map(|i| Some(((i % 3 + 1) * 10) as f64)).collect();
    let y: Vec<Option<f64>> = (0..n)
        .map(|i| Some((i % 4 + 1) as f64 * 10.0 + ((i % 3 + 1) * 10) as f64))
        .collect();

    let x = PTFrame::from_columns([
        ("x1", Arc::new(Float64Array::from(x1)) as ArrayRef),
        ("x2", Arc::new(Float64Array::from(x2)) as ArrayRef),
    ])
    .unwrap();

    let y_df = PTFrame::from_columns([("y", Arc::new(Float64Array::from(y)) as ArrayRef)]).unwrap();

    // ── 2. Fit a PartitionTree ──────────────────────────────────────────
    let mut model = PartitionTree::new(
        /* max_leaves */ 16,
        /* boundaries_expansion_factor */ 0.0,
        /* min_samples_xy */ 0.0,
        /* min_samples_x */ 0.0,
        /* min_samples_y */ 0.0,
        /* min_gain */ 0.0,
        /* min_volume_fraction */ 0.0,
        /* max_depth */ 8,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ None,
        /* row_subsampling_per_tree_with_replacement */ false,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(42),
        /* dtype_overrides */ std::collections::HashMap::new(),
    );

    let fitted = model.fit(&x, &y_df, None).expect("fit failed");

    // Show the tree structure so we can see which columns are split on.
    println!("{:#?}\n", fitted.fitted_state().unwrap().predictor().tree());

    // ── 3. apply_x: every leaf the features can reach ───────────────────
    // All feature splits are evaluated, but each *target* split fans out into
    // both children — one leaf per target-space region.
    let leaf_indices_full = fitted.apply_x(&x).expect("apply_x failed");

    println!("=== apply_x with all feature columns ===");
    println!("Number of rows: {}", leaf_indices_full.len());
    for (i, leaves) in leaf_indices_full.iter().enumerate().take(10) {
        println!("  row {i}: leaf indices = {leaves:?}");
    }

    let max_leaves_per_row = leaf_indices_full.iter().map(Vec::len).max().unwrap_or(0);
    println!("Most leaves reached by a single row: {max_leaves_per_row}\n");

    // ── 3b. apply_xy: the one leaf the (x, y) pair lands in ─────────────
    let leaf_indices_xy = fitted.apply_xy(&x, &y_df).expect("apply_xy failed");

    println!("=== apply_xy with all feature columns and the targets ===");
    for (i, leaves) in leaf_indices_xy.iter().enumerate().take(10) {
        println!("  row {i}: leaf indices = {leaves:?}");
    }

    let all_single = leaf_indices_xy.iter().all(|v| v.len() == 1);
    println!("All rows reach exactly one leaf: {all_single}");

    // The joint leaf is always one of the leaves the features alone can reach.
    let subset_holds = leaf_indices_xy
        .iter()
        .zip(&leaf_indices_full)
        .all(|(xy, x_only)| xy.iter().all(|leaf| x_only.contains(leaf)));
    println!("Every apply_xy leaf is in the apply_x set: {subset_holds}\n");

    // ── 4. apply_x with a subset of columns ─────────────────────────────
    // Drop "x1" so that any split on x1 cannot be evaluated either. The tree
    // explores both children at those splits too, widening the result further.
    let x_subset = x.select(&["x2"]).unwrap();

    let leaf_indices_subset = fitted
        .apply_x(&x_subset)
        .expect("apply_x with subset failed");

    println!("=== apply_x with subset of feature columns (only x2) ===");
    println!("Number of rows: {}", leaf_indices_subset.len());
    for (i, leaves) in leaf_indices_subset.iter().enumerate().take(10) {
        println!("  row {i}: leaf indices = {leaves:?}");
    }

    let widened = leaf_indices_subset
        .iter()
        .zip(&leaf_indices_full)
        .any(|(subset, full)| subset.len() > full.len());
    println!("Dropping x1 widened the reachable set for some row: {widened}");

    // ══════════════════════════════════════════════════════════════════════
    // PartitionForest — apply_x / apply_xy
    // ══════════════════════════════════════════════════════════════════════
    //
    // Both return Vec<Vec<Vec<usize>>>:
    //   [tree_index][row_index] -> Vec<leaf_indices>

    println!("\n\n=== PartitionForest: apply_x / apply_xy ===\n");

    // ── 5. Fit a PartitionForest ────────────────────────────────────────
    let mut forest = PartitionForest::new(
        /* n_estimators */ 5,
        /* max_leaves */ 16,
        /* boundaries_expansion_factor */ 0.0,
        /* min_samples_xy */ 0.0,
        /* min_samples_x */ 0.0,
        /* min_samples_y */ 0.0,
        /* min_gain */ 0.0,
        /* min_volume_fraction */ 0.0,
        /* max_depth */ 8,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ Some(0.8),
        /* row_subsampling_per_tree_with_replacement */ true,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(42),
        /* dtype_overrides */ std::collections::HashMap::new(),
    );

    let fitted_forest = forest.fit(&x, &y_df, None).expect("forest fit failed");

    // ── 6. Forest apply_x with all features ────────────────────────────
    // One Vec<Vec<usize>> per tree; each inner Vec has one entry per row.
    let forest_leaves_full = fitted_forest.apply_x(&x).expect("forest apply_x failed");

    println!("=== forest apply_x with all feature columns ===");
    println!("Number of trees: {}", forest_leaves_full.len());
    for (tree_idx, tree_leaves) in forest_leaves_full.iter().enumerate() {
        println!("  tree {tree_idx} — first 5 rows: {:?}", &tree_leaves[..5]);
    }

    let forest_leaves_xy = fitted_forest
        .apply_xy(&x, &y_df)
        .expect("forest apply_xy failed");
    let all_single_forest = forest_leaves_xy
        .iter()
        .all(|tree| tree.iter().all(|v| v.len() == 1));
    println!("apply_xy reaches exactly one leaf per row, per tree: {all_single_forest}\n");

    // ── 7. Forest apply_x with a subset of columns ──────────────────────
    // Dropping "x1" causes splits on x1 to fan out into multiple leaves too.
    let forest_leaves_subset = fitted_forest
        .apply_x(&x_subset)
        .expect("forest apply_x with subset failed");

    println!("=== forest apply_x with subset of feature columns (only x2) ===");
    for (tree_idx, tree_leaves) in forest_leaves_subset.iter().enumerate() {
        let multi_count = tree_leaves.iter().filter(|v| v.len() > 1).count();
        println!(
            "  tree {tree_idx} — rows with multiple leaves: {multi_count}/{} — first 5 rows: {:?}",
            tree_leaves.len(),
            &tree_leaves[..5]
        );
    }
}
