//! Regression tests for `min_samples_y` on **categorical targets**.
//!
//! `min_samples_y` is documented as a minimum *sample weight* (`w_y`) per
//! child. For a categorical Y-split under a loss with a geometric Y-measure
//! (`uses_empirical_y_measure() == false`, e.g. the default
//! `ConditionalLogLoss`), the per-category measure `b_c` is the Lebesgue
//! volume of one category (`1.0`). Feeding those prefix sums into the
//! children's `w_y` silently turned the restriction into a
//! *minimum-categories-per-child* rule: a Y-split was admissible only when
//! `2 * min_samples_y <= n_categories`, regardless of how many samples each
//! class held. With `k` classes and `min_samples_y >= k / 2` the target
//! partition was never split, leaving an exactly uniform density.

use estimators::api::Estimator;
use partition_tree::estimators::PartitionTree;
use polars::prelude::*;
use std::collections::HashMap;

/// `n_per_class` rows for each of `k` classes; feature `x` is perfectly
/// informative, so a working tree must split the target.
fn synthetic(k: usize, n_per_class: usize) -> (DataFrame, DataFrame) {
    let labels: Vec<String> = (0..k).map(|c| format!("c{c}")).collect();
    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<&str> = Vec::new();
    for c in 0..k {
        for i in 0..n_per_class {
            xs.push(c as f64 + (i as f64) / (n_per_class as f64) * 0.5);
            ys.push(labels[c].as_str());
        }
    }

    let x = DataFrame::new(vec![Column::new("x".into(), xs)]).unwrap();

    let cats = FrozenCategories::new(labels.iter().map(|s| s.as_str())).unwrap();
    let y_cat: Series = Series::new("label".into(), ys)
        .cast(&DataType::from_frozen_categories(cats))
        .unwrap();
    let y = DataFrame::new(vec![y_cat.into()]).unwrap();

    (x, y)
}

fn fit(k: usize, n_per_class: usize, min_samples_y: f64) -> (PartitionTree, DataFrame) {
    let (x, y) = synthetic(k, n_per_class);
    let mut est = PartitionTree::new(
        /* max_leaves */ 101,
        /* boundaries_expansion_factor */ 0.1,
        /* min_samples_xy */ 1.0,
        /* min_samples_x */ 1.0,
        min_samples_y,
        /* min_gain */ 0.0,
        /* min_volume_fraction */ 0.0,
        /* max_depth */ usize::MAX,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ None,
        /* row_subsampling_per_tree_with_replacement */ true,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(0),
        HashMap::new(),
    );
    let fitted = est.fit(&x, &y, None).unwrap();
    (fitted, x)
}

/// Largest spread of any class probability across rows.
/// `0.0` means every row got the same (uniform) distribution.
fn proba_spread(fitted: &PartitionTree, x: &DataFrame) -> f64 {
    let dists = fitted.predict_proba(x).unwrap();
    let per_row: Vec<Vec<f64>> = dists
        .iter()
        .map(|d| {
            let probs = d.category_probabilities();
            assert_eq!(probs.len(), 1, "expected exactly one categorical target");
            probs.values().next().unwrap().clone()
        })
        .collect();
    let k = per_row[0].len();
    (0..k)
        .map(|c| {
            let col: Vec<f64> = per_row.iter().map(|r| r[c]).collect();
            let max = col.iter().cloned().fold(f64::MIN, f64::max);
            let min = col.iter().cloned().fold(f64::MAX, f64::min);
            max - min
        })
        .fold(0.0, f64::max)
}

/// The originally reported failure: 6 classes × 100 samples, `min_samples_y=5`.
/// Every class holds 20× the requested minimum, yet no Y-split was accepted.
#[test]
fn min_samples_y_5_with_6_classes_and_100_samples_each_splits_target() {
    let (fitted, x) = fit(6, 100, 5.0);
    let spread = proba_spread(&fitted, &x);
    assert!(
        spread > 0.5,
        "class probabilities are constant across rows (spread = {spread:e}); \
         the target partition was never split"
    );
}

/// `min_samples_y` must not depend on the number of categories. Before the
/// fix, `k = 6` and `k = 8` produced a uniform density while `k >= 10` worked,
/// the threshold being exactly `2 * min_samples_y <= k`.
#[test]
fn min_samples_y_is_independent_of_category_count() {
    for k in [2usize, 4, 6, 8, 10, 14] {
        let (fitted, x) = fit(k, 100, 5.0);
        let spread = proba_spread(&fitted, &x);
        assert!(
            spread > 0.5,
            "k={k}: spread = {spread:e} with 100 samples per class and min_samples_y=5"
        );
    }
}

/// ...and it must not depend on the *threshold* while samples stay plentiful.
#[test]
fn min_samples_y_below_class_size_never_blocks_the_root_split() {
    for msy in [1.0f64, 2.0, 3.0, 4.0, 5.0, 10.0, 50.0, 100.0] {
        let (fitted, x) = fit(6, 100, msy);
        let spread = proba_spread(&fitted, &x);
        assert!(
            spread > 0.5,
            "min_samples_y={msy}: spread = {spread:e} with 100 samples per class"
        );
    }
}

/// Positive control: the restriction must still bite on genuine sample
/// scarcity, otherwise the fix would just be disabling it. With 6 classes ×
/// 20 rows the root holds `w_y = 120`, so no split can give both children
/// `w_y >= 61`, while the balanced 3|3 split satisfies `w_y >= 60`.
#[test]
fn min_samples_y_still_blocks_when_the_y_marginal_is_too_small() {
    let (fitted, x) = fit(6, 20, 61.0);
    let blocked = proba_spread(&fitted, &x);
    assert_eq!(
        blocked, 0.0,
        "min_samples_y=61 must block every split of a w_y=120 root, got spread {blocked:e}"
    );

    let (fitted, x) = fit(6, 20, 60.0);
    let allowed = proba_spread(&fitted, &x);
    assert!(
        allowed > 0.0,
        "min_samples_y=60 must admit the balanced 60|60 split, got spread {allowed:e}"
    );
}
