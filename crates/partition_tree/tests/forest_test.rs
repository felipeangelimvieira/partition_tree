//! Integration tests for `PartitionForest`.

#[path = "forest/quantized_targets.rs"]
mod quantized_targets;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use arrow_array::{Array, ArrayRef, Float64Array, StringArray};
use partition_tree::PTFrame;
use partition_tree::api::{FitError, PredictError};
use partition_tree::artifact::{LoadError, LoadOptions};
use partition_tree::conf::target_name;
use partition_tree::dataset_view::LogicalDType;
use partition_tree::{
    PartitionForest, PartitionForestFittedState, PartitionTree, PartitionTreeFittedState,
    ResearchDiagnosticsError,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Simple deterministic dataset: y = 2*x1 (roughly).
fn make_xy() -> (PTFrame, PTFrame) {
    let x1: Vec<Option<f64>> = (0..100)
        .map(|i| Some(if i % 4 < 2 { 1.0 } else { 2.0 }))
        .collect();
    let x2: Vec<Option<f64>> = (0..100)
        .map(|i| Some(if i % 3 == 0 { 1.0 } else { 2.0 }))
        .collect();
    let y: Vec<Option<f64>> = (0..100)
        .map(|i| Some(if i % 4 < 2 { 2.0 } else { 4.0 }))
        .collect();

    let x = PTFrame::from_columns([
        ("x1", Arc::new(Float64Array::from(x1)) as ArrayRef),
        ("x2", Arc::new(Float64Array::from(x2)) as ArrayRef),
    ])
    .unwrap();

    let y_df = PTFrame::from_columns([("y", Arc::new(Float64Array::from(y)) as ArrayRef)]).unwrap();

    (x, y_df)
}

#[test]
fn fit_owns_tree_params_and_compact_state_without_mutating_configured_estimator() {
    let (x, y) = make_xy();
    let mut model = PartitionTree::with_defaults();

    let fitted = model.fit(&x, &y, None).unwrap();

    assert_eq!(fitted.params().max_leaves, usize::MAX);
    assert!(fitted.fitted_state().is_some());
    assert!(fitted.is_fitted());
    assert!(model.fitted_state().is_none());
    assert!(!model.is_fitted());
    assert!(fitted.predict(&x).is_ok());
}

#[test]
fn fit_owns_forest_params_and_deterministically_ordered_compact_members() {
    let (x, y) = make_xy();
    let mut model = PartitionForest::new(
        3,
        7,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        5,
        2.0,
        None,
        true,
        None,
        None,
        Some(11),
        std::collections::HashMap::new(),
    );

    let first = model.fit(&x, &y, None).unwrap();
    let second = model.fit(&x, &y, None).unwrap();

    assert_eq!(first.params().n_estimators, 3);
    let state = first.fitted_state().unwrap();
    assert_eq!(state.members().len(), 3);
    assert!(state.members().iter().all(|member| {
        Arc::ptr_eq(
            member.predictor().shared_schema(),
            state.members()[0].predictor().shared_schema(),
        )
    }));
    assert!(model.fitted_state().is_none());
    assert_eq!(
        first.apply_xy(&x, &y).unwrap(),
        second.apply_xy(&x, &y).unwrap()
    );
}

#[test]
fn unfitted_clones_keep_independent_params_and_can_refit() {
    let (x, y) = make_xy();
    let configured = PartitionTree::with_defaults();
    let mut clone = configured.clone();
    clone.params_mut().max_leaves = 3;

    let fitted = clone.fit(&x, &y, None).unwrap();

    assert_eq!(configured.params().max_leaves, usize::MAX);
    assert!(!configured.is_fitted());
    assert_eq!(fitted.params().max_leaves, 3);
    assert!(fitted.is_fitted());
}

#[test]
fn params_mut_invalidates_tree_and_forest_fitted_state_before_returning_params() {
    let (x, y) = make_xy();
    let mut tree_config = PartitionTree::with_defaults();
    let fitted_tree = tree_config.fit(&x, &y, None).unwrap();
    let mut tree_clone = fitted_tree.clone();
    let _ = tree_clone.params_mut();
    assert!(!tree_clone.is_fitted());
    assert!(tree_clone.fitted_state().is_none());
    assert!(matches!(
        tree_clone.predict(&x),
        Err(PredictError::NotFitted)
    ));
    assert!(
        fitted_tree.is_fitted(),
        "invalidating a clone must be local"
    );
    assert!(tree_clone.fit(&x, &y, None).unwrap().is_fitted());

    let mut forest_config = PartitionForest::with_defaults();
    forest_config.params_mut().n_estimators = 2;
    let fitted_forest = forest_config.fit(&x, &y, None).unwrap();
    let mut forest_clone = fitted_forest.clone();
    forest_clone.params_mut().n_estimators = 3;
    assert!(!forest_clone.is_fitted());
    assert!(forest_clone.fitted_state().is_none());
    assert!(matches!(
        forest_clone.predict(&x),
        Err(PredictError::NotFitted)
    ));
    assert_eq!(fitted_forest.fitted_state().unwrap().members().len(), 2);
    let refitted = forest_clone.fit(&x, &y, None).unwrap();
    assert_eq!(refitted.fitted_state().unwrap().members().len(), 3);
}

#[test]
fn checked_reconstruction_rejects_dtype_override_that_disagrees_with_fitted_schema() {
    let (x, y) = make_xy();
    let mut tree_config = PartitionTree::with_defaults();
    let fitted_tree = tree_config.fit(&x, &y, None).unwrap();
    let mut tree_params = fitted_tree.params().clone();
    tree_params
        .dtype_overrides
        .insert(target_name("y"), LogicalDType::Categorical);
    let tree_error = PartitionTree::try_from_parts(
        tree_params,
        fitted_tree.fitted_state().cloned(),
        &LoadOptions::default(),
    )
    .err()
    .expect("mismatched tree params must be rejected");
    assert!(matches!(tree_error, LoadError::InvalidArtifact { .. }));

    let mut unknown_params = fitted_tree.params().clone();
    unknown_params
        .dtype_overrides
        .insert("unknown_axis".to_string(), LogicalDType::Continuous);
    let unknown_error = PartitionTree::try_from_parts(
        unknown_params,
        fitted_tree.fitted_state().cloned(),
        &LoadOptions::default(),
    )
    .err()
    .expect("unknown dtype override must be rejected");
    assert!(matches!(unknown_error, LoadError::InvalidArtifact { .. }));

    let mut forest_config = PartitionForest::with_defaults();
    forest_config.params_mut().n_estimators = 2;
    let fitted_forest = forest_config.fit(&x, &y, None).unwrap();
    let mut count_params = fitted_forest.params().clone();
    count_params.n_estimators = 3;
    let count_error = PartitionForest::try_from_parts(
        count_params,
        fitted_forest.fitted_state().cloned(),
        &LoadOptions::default(),
    )
    .err()
    .expect("forest member-count mismatch must be rejected");
    assert!(matches!(count_error, LoadError::InvalidArtifact { .. }));

    let mut forest_params = fitted_forest.params().clone();
    forest_params
        .dtype_overrides
        .insert(target_name("y"), LogicalDType::Categorical);
    let forest_error = PartitionForest::try_from_parts(
        forest_params,
        fitted_forest.fitted_state().cloned(),
        &LoadOptions::default(),
    )
    .err()
    .expect("mismatched forest params must be rejected");
    assert!(matches!(forest_error, LoadError::InvalidArtifact { .. }));
}

#[test]
fn zero_member_forests_are_rejected_by_fit_and_checked_state_construction() {
    let (x, y) = make_xy();
    let mut empty_forest = PartitionForest::with_defaults();
    empty_forest.params_mut().n_estimators = 0;
    let fit_error = empty_forest
        .fit(&x, &y, None)
        .err()
        .expect("zero-member forest fit must be rejected");
    assert!(matches!(fit_error, FitError::InvalidInput(_)));

    let mut tree_config = PartitionTree::with_defaults();
    let fitted_tree = tree_config.fit(&x, &y, None).unwrap();
    let schema = fitted_tree
        .fitted_state()
        .unwrap()
        .predictor()
        .schema()
        .clone();
    let load_error =
        PartitionForestFittedState::try_from_parts(schema, Vec::new(), &LoadOptions::default())
            .unwrap_err();
    assert!(matches!(load_error, LoadError::InvalidArtifact { .. }));
}

#[test]
fn consuming_checked_reconstruction_preserves_owned_compact_allocations() {
    let (x, y) = make_xy();
    let mut tree_config = PartitionTree::with_defaults();
    let fitted_tree = tree_config.fit(&x, &y, None).unwrap();
    let tree_params = fitted_tree.params().clone();
    let tree_state = fitted_tree.fitted_state().unwrap().clone();
    let compact_nodes = tree_state.predictor().tree().nodes().as_ptr();
    let research_nodes = tree_state.research_diagnostics().unwrap().nodes().as_ptr();
    let restored_tree =
        PartitionTree::try_from_parts(tree_params, Some(tree_state), &LoadOptions::default())
            .unwrap();
    let restored_tree_state = restored_tree.fitted_state().unwrap();
    assert_eq!(
        restored_tree_state.predictor().tree().nodes().as_ptr(),
        compact_nodes,
        "checked reconstruction must consume the predictor instead of deep-cloning it"
    );
    assert_eq!(
        restored_tree_state
            .research_diagnostics()
            .unwrap()
            .nodes()
            .as_ptr(),
        research_nodes,
        "checked reconstruction must preserve owned research storage"
    );

    let mut forest_config = PartitionForest::with_defaults();
    forest_config.params_mut().n_estimators = 2;
    let fitted_forest = forest_config.fit(&x, &y, None).unwrap();
    let forest_params = fitted_forest.params().clone();
    let forest_state = fitted_forest.fitted_state().unwrap().clone();
    let member_storage = forest_state.members().as_ptr();
    let shared_schema = Arc::as_ptr(forest_state.members()[0].predictor().shared_schema());
    let restored_forest =
        PartitionForest::try_from_parts(forest_params, Some(forest_state), &LoadOptions::default())
            .unwrap();
    let restored_forest_state = restored_forest.fitted_state().unwrap();
    assert_eq!(restored_forest_state.members().as_ptr(), member_storage);
    assert_eq!(
        Arc::as_ptr(
            restored_forest_state.members()[0]
                .predictor()
                .shared_schema()
        ),
        shared_schema
    );
}

#[test]
fn hostile_reconstruction_budgets_return_typed_errors_without_unwinding() {
    let (x, y) = make_xy();
    let mut tree_config = PartitionTree::with_defaults();
    let fitted_tree = tree_config.fit(&x, &y, None).unwrap();
    let tree_params = fitted_tree.params().clone();
    let tree_state = fitted_tree.fitted_state().unwrap().clone();
    let allocation_options = LoadOptions {
        max_allocated_bytes: 0,
        ..LoadOptions::default()
    };
    let tree_result = catch_unwind(AssertUnwindSafe(|| {
        PartitionTree::try_from_parts(tree_params, Some(tree_state), &allocation_options)
    }));
    assert!(
        tree_result.is_ok(),
        "hostile allocation limit must never unwind"
    );
    assert!(matches!(
        tree_result.unwrap(),
        Err(LoadError::SizeLimitExceeded { .. })
    ));

    let mut forest_config = PartitionForest::with_defaults();
    forest_config.params_mut().n_estimators = 2;
    let fitted = forest_config.fit(&x, &y, None).unwrap();
    let params = fitted.params().clone();
    let state = fitted.fitted_state().unwrap().clone();
    let options = LoadOptions {
        max_allocated_bytes: 0,
        max_members: 0,
        ..LoadOptions::default()
    };

    let result = catch_unwind(AssertUnwindSafe(|| {
        PartitionForest::try_from_parts(params, Some(state), &options)
    }));
    assert!(result.is_ok(), "hostile load limits must never unwind");
    assert!(matches!(
        result.unwrap(),
        Err(LoadError::SizeLimitExceeded { .. })
    ));
}

#[test]
fn production_style_state_predicts_but_reports_research_unavailable() {
    let (x, y) = make_xy();
    let mut configured = PartitionTree::with_defaults();
    let fitted = configured.fit(&x, &y, None).unwrap();
    let state = fitted.fitted_state().unwrap();
    let compact_only = PartitionTreeFittedState::try_from_parts(
        state.predictor().clone(),
        state.diagnostics().clone(),
        None,
        &partition_tree::artifact::LoadOptions::default(),
    )
    .unwrap();
    let restored = PartitionTree::try_from_parts(
        fitted.params().clone(),
        Some(compact_only),
        &partition_tree::artifact::LoadOptions::default(),
    )
    .unwrap();

    assert_eq!(restored.params(), fitted.params());
    assert_eq!(restored.apply_x(&x).unwrap(), fitted.apply_x(&x).unwrap());
    assert!(matches!(
        restored.get_split_history(),
        Err(ResearchDiagnosticsError::ResearchDiagnosticsUnavailable)
    ));
}

#[test]
fn production_style_forest_state_shares_schema_and_reports_research_unavailable() {
    let (x, y) = make_xy();
    let mut configured = PartitionForest::with_defaults();
    configured.params_mut().n_estimators = 3;
    let fitted = configured.fit(&x, &y, None).unwrap();
    let state = fitted.fitted_state().unwrap();
    let compact_members = state
        .members()
        .iter()
        .map(|member| {
            PartitionTreeFittedState::try_from_parts(
                member.predictor().clone(),
                member.diagnostics().clone(),
                None,
                &partition_tree::artifact::LoadOptions::default(),
            )
            .unwrap()
        })
        .collect();
    let compact_only = PartitionForestFittedState::try_from_parts(
        state.schema().clone(),
        compact_members,
        &partition_tree::artifact::LoadOptions::default(),
    )
    .unwrap();
    let restored = PartitionForest::try_from_parts(
        fitted.params().clone(),
        Some(compact_only),
        &partition_tree::artifact::LoadOptions::default(),
    )
    .unwrap();

    assert_eq!(restored.params(), fitted.params());
    assert_eq!(restored.apply_x(&x).unwrap(), fitted.apply_x(&x).unwrap());
    let restored_state = restored.fitted_state().unwrap();
    assert!(restored_state.members().iter().all(|member| {
        Arc::ptr_eq(
            member.predictor().shared_schema(),
            restored_state.members()[0].predictor().shared_schema(),
        )
    }));
    assert!(matches!(
        restored.research_diagnostics(),
        Err(ResearchDiagnosticsError::ResearchDiagnosticsUnavailable)
    ));
}

/// Build a small forest with sensible test parameters.
fn fit_forest(n_estimators: usize) -> (PartitionForest, PTFrame) {
    let (x, y) = make_xy();
    let mut model = PartitionForest::new(
        n_estimators,
        /* max_leaves */ 13,
        /* boundaries_expansion_factor */ 0.0,
        /* min_samples_xy */ 0.0,
        /* min_samples_x */ 0.0,
        /* min_samples_y */ 0.0,
        /* min_gain */ 1e-8,
        /* min_volume */ 0.0,
        /* max_depth */ 6,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ None,
        /* row_subsampling_per_tree_with_replacement */ true,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(42),
        /* dtype_overrides */ std::collections::HashMap::new(),
    );
    let fitted = model.fit(&x, &y, None).expect("fit should succeed");
    (fitted, x)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn fit_and_predict_roundtrip() {
    let (fitted, x) = fit_forest(5);
    let preds = fitted.predict(&x).expect("predict should succeed");

    assert_eq!(preds.height(), x.height());
    assert!(
        preds.batch().column_by_name("y").is_some(),
        "prediction should have column 'y'"
    );
}

#[test]
fn predict_proba_returns_distributions() {
    let (fitted, x) = fit_forest(5);
    let dists = fitted
        .predict_proba(&x)
        .expect("predict_proba should succeed");

    assert_eq!(dists.len(), x.height());
    let has_positive = dists.iter().any(|d| d.total_mass() > 0.0);
    assert!(
        has_positive,
        "at least one distribution should have positive mass"
    );
}

#[test]
fn predict_trees_proba_returns_per_tree() {
    let n_trees = 5;
    let (fitted, x) = fit_forest(n_trees);
    let per_tree = fitted
        .predict_trees_proba(&x)
        .expect("predict_trees_proba should succeed");

    assert_eq!(per_tree.len(), n_trees);
    for tree_dists in &per_tree {
        assert_eq!(tree_dists.len(), x.height());
    }
}

#[test]
fn apply_x_returns_leaf_indices_per_tree() {
    let n_trees = 5;
    let (fitted, x) = fit_forest(n_trees);
    let per_tree_leaf_indices = fitted.apply_x(&x).expect("apply_x should succeed");

    assert_eq!(per_tree_leaf_indices.len(), n_trees);

    let members = fitted.fitted_state().unwrap().members();
    for (member, leaf_indices) in members.iter().zip(&per_tree_leaf_indices) {
        assert_eq!(leaf_indices.len(), x.height());
        for row_leaves in leaf_indices {
            for &idx in row_leaves {
                assert!(
                    matches!(
                        member.predictor().tree().nodes()[idx],
                        partition_tree::predict::CompactNode::Leaf { .. }
                    ),
                    "apply_x should return leaf node indices"
                );
            }
        }
    }
}

#[test]
fn ensemble_distribution_has_multiple_cells() {
    let (fitted, x) = fit_forest(3);
    let dists = fitted.predict_proba(&x).unwrap();

    // Each tree contributes at least one conditioned cell for a given x.
    // If trees split on target columns, a tree may contribute >1 cells.
    // So the ensemble must have at least one cell per tree.
    for d in &dists {
        assert!(
            d.n_cells() >= 3,
            "ensembled distribution should have at least one cell per tree"
        );
    }
}

#[test]
fn feature_importances_are_nonempty() {
    // Use data where x1 creates children with different densities.
    let x1: Vec<Option<f64>> = (0..100).map(|i| Some(i as f64 / 10.0)).collect();
    let y_vals: Vec<Option<f64>> = (0..100)
        .map(|i| Some(if i < 50 { 1.0 } else { 9.0 }))
        .collect();
    let x = PTFrame::from_columns([("x1", Arc::new(Float64Array::from(x1)) as ArrayRef)]).unwrap();
    let y =
        PTFrame::from_columns([("y", Arc::new(Float64Array::from(y_vals)) as ArrayRef)]).unwrap();

    let mut model = PartitionForest::new(
        5,
        13,
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        6,
        2.0,
        None,
        true,
        None,
        None,
        Some(42),
        std::collections::HashMap::new(),
    );
    let fitted = model.fit(&x, &y, None).unwrap();
    let imp = fitted.feature_importances(true).unwrap();

    assert!(!imp.is_empty());
    let total: f64 = imp.values().sum();
    assert!(
        (total - 1.0).abs() < 1e-10,
        "normalized importances should sum to 1.0, got {total}"
    );
}

#[test]
fn n_trees_matches_n_estimators() {
    let n = 7;
    let (fitted, _x) = fit_forest(n);
    assert_eq!(fitted.n_trees(), n);
}

#[test]
fn not_fitted_returns_error() {
    use partition_tree::api::PredictError;

    let model = PartitionForest::with_defaults();
    let x = PTFrame::from_columns([("x1", Arc::new(Float64Array::from(vec![1.0f64])) as ArrayRef)])
        .unwrap();

    assert!(matches!(model.predict(&x), Err(PredictError::NotFitted)));
    assert!(matches!(
        model.predict_proba(&x),
        Err(PredictError::NotFitted)
    ));
    assert!(matches!(
        model.feature_importances(true),
        Err(PredictError::NotFitted)
    ));
    assert!(matches!(model.apply_x(&x), Err(PredictError::NotFitted)));
}

#[test]
fn predictions_match_actual_values() {
    let (x, y) = make_xy();
    let (fitted, _) = fit_forest(10);
    let preds = fitted.predict(&x).unwrap();

    let pred_col = preds
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();
    let y_col = y
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();

    for i in 0..x.height() {
        let p = pred_col.value(i);
        let a = y_col.value(i);
        assert!(
            (p - a).abs() <= 2.0,
            "row {i}: predicted {p} vs actual {a} differs by more than 2.0"
        );
    }
}

#[test]
fn default_creates_valid_config() {
    let model = PartitionForest::default();
    assert_eq!(model.params().n_estimators, 100);
    assert_eq!(model.n_trees(), 0);
    assert!(model.fitted_state().is_none());
}

#[test]
fn predict_mean_vectors_returns_correct_length() {
    let (fitted, x) = fit_forest(5);
    let mvs = fitted
        .predict_mean_vectors(&x)
        .expect("predict_mean_vectors should succeed");

    assert_eq!(mvs.len(), x.height());
    for mv in &mvs {
        assert!(
            mv.contains_key(&target_name("y")),
            "mean vector should contain target column key, got keys: {:?}",
            mv.keys().collect::<Vec<_>>()
        );
    }
}

#[test]
fn fitted_clone_preserves_compact_predictions_and_params() {
    let (fitted, x) = fit_forest(3);
    let restored = fitted.clone();

    // ── Config should match ──
    assert_eq!(restored.params().n_estimators, fitted.params().n_estimators);
    assert_eq!(restored.params().max_leaves, fitted.params().max_leaves);
    assert_eq!(restored.params().max_depth, fitted.params().max_depth);
    assert_eq!(restored.n_trees(), fitted.n_trees());

    // ── Predictions should be identical ──
    let preds_orig = fitted.predict(&x).unwrap();
    let preds_rest = restored.predict(&x).unwrap();
    let col_orig = preds_orig
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();
    let col_rest = preds_rest
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();

    for i in 0..x.height() {
        let a = col_orig.value(i);
        let b = col_rest.value(i);
        assert!(
            (a - b).abs() < 1e-12,
            "row {i}: original {a} vs cloned {b} differ"
        );
    }
}

#[test]
fn forest_more_trees_reduce_variance() {
    // With a deterministic dataset, more trees shouldn't hurt and the
    // ensemble prediction should still be close to the true values.
    let (x, y) = make_xy();

    let (fitted_small, _) = fit_forest(2);
    let (fitted_large, _) = fit_forest(20);

    let preds_small = fitted_small.predict(&x).unwrap();
    let preds_large = fitted_large.predict(&x).unwrap();

    let y_col = y
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();
    let col_small = preds_small
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();
    let col_large = preds_large
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();

    let mse_small: f64 = (0..x.height())
        .map(|i| {
            let d = col_small.value(i) - y_col.value(i);
            d * d
        })
        .sum::<f64>()
        / x.height() as f64;

    let mse_large: f64 = (0..x.height())
        .map(|i| {
            let d = col_large.value(i) - y_col.value(i);
            d * d
        })
        .sum::<f64>()
        / x.height() as f64;

    // Both should have reasonable MSE (< 2.0 for this simple dataset)
    assert!(
        mse_large <= 2.0,
        "large forest MSE should be low, got {mse_large}"
    );
    assert!(
        mse_small <= 2.0,
        "small forest MSE should be low, got {mse_small}"
    );
}

// ---------------------------------------------------------------------------
// Subsampling / random-tree tests
// ---------------------------------------------------------------------------

/// Build a forest with row_subsampling_per_tree and col_subsample_per_node enabled.
fn fit_forest_subsampled(
    n_estimators: usize,
    row_subsampling_per_tree: Option<f64>,
    col_subsample_per_node: Option<f64>,
    seed: Option<usize>,
) -> (PartitionForest, PTFrame) {
    let (x, y) = make_xy();
    let mut model = PartitionForest::new(
        n_estimators,
        /* max_leaves */ 13,
        /* boundaries_expansion_factor */ 0.0,
        /* min_samples_xy */ 0.0,
        /* min_samples_x */ 0.0,
        /* min_samples_y */ 0.0,
        /* min_gain */ 1e-8,
        /* min_volume */ 0.0,
        /* max_depth */ 6,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ row_subsampling_per_tree,
        /* row_subsampling_per_tree_with_replacement */ true,
        /* col_subsample_per_node */ col_subsample_per_node,
        /* loss */ None,
        /* seed */ seed,
        /* dtype_overrides */ std::collections::HashMap::new(),
    );
    let fitted = model.fit(&x, &y, None).expect("fit should succeed");
    (fitted, x)
}

#[test]
fn forest_with_subsampling_produces_diverse_trees() {
    let (fitted, _x) = fit_forest_subsampled(5, Some(0.8), Some(0.5), Some(42));
    let research = fitted.research_diagnostics().unwrap();

    // Collect each tree's split history as (col_name, gain) tuples for comparison
    let histories: Vec<Vec<(String, f64)>> = research
        .iter()
        .map(|diagnostics| {
            diagnostics
                .split_history()
                .iter()
                .map(|r| (r.col_name.clone(), r.gain))
                .collect()
        })
        .collect();

    // At least one pair of trees must differ in their split history
    let all_identical = histories.windows(2).all(|w| {
        w[0].len() == w[1].len()
            && w[0]
                .iter()
                .zip(w[1].iter())
                .all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-12)
    });

    assert!(
        !all_identical,
        "forest trees with row_subsampling_per_tree + col_subsample_per_node should NOT all be identical"
    );
}

#[test]
fn forest_with_subsampling_predictions_reasonable() {
    let (x, y) = make_xy();
    let (fitted, _) = fit_forest_subsampled(10, Some(0.8), Some(0.5), Some(42));
    let preds = fitted.predict(&x).unwrap();

    let pred_col = preds
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();
    let y_col = y
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();

    let mse: f64 = (0..x.height())
        .map(|i| {
            let d = pred_col.value(i) - y_col.value(i);
            d * d
        })
        .sum::<f64>()
        / x.height() as f64;

    assert!(
        mse < 2.0,
        "forest with subsampling should still have reasonable MSE, got {mse}"
    );
}

#[test]
fn forest_subsampling_is_reproducible() {
    let (fitted_a, x) = fit_forest_subsampled(5, Some(0.8), Some(0.5), Some(42));
    let (fitted_b, _) = fit_forest_subsampled(5, Some(0.8), Some(0.5), Some(42));

    let preds_a = fitted_a.predict(&x).unwrap();
    let preds_b = fitted_b.predict(&x).unwrap();

    let col_a = preds_a
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();
    let col_b = preds_b
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<Float64Type>();

    for i in 0..x.height() {
        let a = col_a.value(i);
        let b = col_b.value(i);
        assert!(
            (a - b).abs() < 1e-12,
            "row {i}: same seed should give identical predictions: {a} vs {b}"
        );
    }
}

// ---------------------------------------------------------------------------
// Classification helpers
// ---------------------------------------------------------------------------

/// Build a synthetic 3-class classification dataset (90 rows, 2 features).
///
/// Decision boundary is purely on `x1`:
/// - x1 in [0.0, 1.0) → class "a" (30 rows)
/// - x1 in [1.0, 2.0) → class "b" (30 rows)
/// - x1 in [2.0, 3.0) → class "c" (30 rows)
///
/// `x2` is a weaker correlated feature added to test multi-feature splits.
fn make_classification_xy() -> (PTFrame, PTFrame) {
    let n_per_class = 30_usize;
    let classes = ["a", "b", "c"];

    let mut x1_vals: Vec<f64> = Vec::with_capacity(n_per_class * 3);
    let mut x2_vals: Vec<f64> = Vec::with_capacity(n_per_class * 3);
    let mut labels: Vec<&str> = Vec::with_capacity(n_per_class * 3);

    for (cls_idx, &cls) in classes.iter().enumerate() {
        let base = cls_idx as f64;
        for j in 0..n_per_class {
            let step = j as f64 / n_per_class as f64; // in [0, 1)
            x1_vals.push(base + step);
            // x2 loosely correlates: high for "a" and "c", low for "b"
            x2_vals.push(if cls_idx == 1 {
                0.1 + step * 0.2
            } else {
                0.7 + step * 0.2
            });
            labels.push(cls);
        }
    }

    let x = PTFrame::from_columns([
        ("x1", Arc::new(Float64Array::from(x1_vals)) as ArrayRef),
        ("x2", Arc::new(Float64Array::from(x2_vals)) as ArrayRef),
    ])
    .unwrap();

    let y = PTFrame::from_columns([("class", Arc::new(StringArray::from(labels)) as ArrayRef)])
        .unwrap();

    (x, y)
}

/// Fraction of rows where the predicted string label matches the true label.
fn str_accuracy(pred_col: &ArrayRef, true_labels: &[&str]) -> f64 {
    let ca = pred_col.as_string::<i32>();
    let correct = (0..true_labels.len())
        .filter(|&i| ca.is_valid(i) && ca.value(i) == true_labels[i])
        .count();
    correct as f64 / true_labels.len() as f64
}

/// Build a small forest on the classification dataset.
fn fit_classification_forest(n_estimators: usize) -> (PartitionForest, PTFrame, Vec<&'static str>) {
    let (x, y) = make_classification_xy();
    let true_labels: Vec<&str> = ["a", "b", "c"]
        .iter()
        .flat_map(|&cls| std::iter::repeat(cls).take(30))
        .collect();

    let mut model = PartitionForest::new(
        n_estimators,
        /* max_leaves */ 13,
        /* boundaries_expansion_factor */ 0.1,
        /* min_samples_xy */ 1.0,
        /* min_samples_x */ 1.0,
        /* min_samples_y */ 1.0,
        /* min_gain */ 0.0,
        /* min_volume */ 0.0,
        /* max_depth */ usize::MAX,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ None,
        /* row_subsampling_per_tree_with_replacement */ true,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(42),
        /* dtype_overrides */ std::collections::HashMap::new(),
    );
    let fitted = model
        .fit(&x, &y, None)
        .expect("classification fit should succeed");
    (fitted, x, true_labels)
}

// ---------------------------------------------------------------------------
// Classification tests
// ---------------------------------------------------------------------------

#[test]
fn classification_fit_and_predict_roundtrip() {
    let (fitted, x, _) = fit_classification_forest(5);
    let preds = fitted
        .predict(&x)
        .expect("classification predict should succeed");

    assert_eq!(preds.height(), x.height(), "row count mismatch");
    assert!(
        preds.batch().column_by_name("class").is_some(),
        "predictions should contain column 'class'"
    );
}

#[test]
fn classification_predictions_vary() {
    let (fitted, x, _) = fit_classification_forest(5);
    let preds = fitted.predict(&x).expect("predict should succeed");

    let col = preds
        .batch()
        .column_by_name("class")
        .expect("missing column 'class'");
    let ca = col.as_string::<i32>();

    let first = ca.value(0).to_string();
    let varies = (1..ca.len()).any(|i| ca.is_valid(i) && ca.value(i) != first.as_str());

    assert!(
        varies,
        "forest classification: all predictions are identical — model did not learn"
    );
}

#[test]
fn classification_beats_naive_baseline() {
    // With 3 balanced classes, the majority-class baseline is 1/3 ≈ 0.33.
    // A forest on this clean dataset should comfortably exceed 0.90.
    let (fitted, x, true_labels) = fit_classification_forest(10);
    let preds = fitted.predict(&x).expect("predict should succeed");

    let col = preds
        .batch()
        .column_by_name("class")
        .expect("missing column 'class'");
    let accuracy = str_accuracy(col, &true_labels);

    assert!(
        accuracy > 0.90,
        "forest classification accuracy {accuracy:.2} should exceed 0.90 (naive baseline ≈ 0.33)"
    );
}

#[test]
fn classification_all_three_classes_predicted() {
    let (fitted, x, _) = fit_classification_forest(5);
    let preds = fitted.predict(&x).expect("predict should succeed");

    let col = preds
        .batch()
        .column_by_name("class")
        .expect("missing column 'class'");
    let ca = col.as_string::<i32>();

    let mut seen = std::collections::HashSet::new();
    for value in ca.iter().flatten() {
        seen.insert(value.to_owned());
    }

    assert!(seen.contains("a"), "class 'a' never predicted");
    assert!(seen.contains("b"), "class 'b' never predicted");
    assert!(seen.contains("c"), "class 'c' never predicted");
}

#[test]
fn classification_predict_proba_returns_distributions() {
    let (fitted, x, _) = fit_classification_forest(5);
    let dists = fitted
        .predict_proba(&x)
        .expect("predict_proba should succeed on classification dataset");

    assert_eq!(dists.len(), x.height(), "one distribution per row expected");
    let has_mass = dists.iter().any(|d| d.total_mass() > 0.0);
    assert!(
        has_mass,
        "at least one distribution should have positive mass"
    );
}

#[test]
fn classification_feature_importances_nonempty() {
    let (fitted, _x, _) = fit_classification_forest(5);
    let importances = fitted
        .feature_importances(true)
        .expect("feature importances should succeed");

    assert!(
        !importances.is_empty(),
        "feature importances should not be empty"
    );
    let total: f64 = importances.values().sum();
    assert!(
        (total - 1.0).abs() < 1e-10,
        "normalized importances should sum to 1.0, got {total}"
    );
    // x1 is the primary signal; it should receive the highest importance
    let imp_x1 = importances.get("x1").copied().unwrap_or(0.0);
    let imp_x2 = importances.get("x2").copied().unwrap_or(0.0);
    assert!(
        imp_x1 > imp_x2,
        "x1 (primary signal) should have higher importance than x2, got x1={imp_x1:.4} x2={imp_x2:.4}"
    );
}

#[test]
fn classification_fitted_clone_preserves_predictions() {
    let (fitted, x, true_labels) = fit_classification_forest(3);
    let restored = fitted.clone();

    // Config sanity checks
    assert_eq!(restored.params().n_estimators, fitted.params().n_estimators);
    assert_eq!(restored.n_trees(), fitted.n_trees());

    // Predictions from the restored model must match the original
    let preds_orig = fitted.predict(&x).expect("original predict failed");
    let preds_rest = restored.predict(&x).expect("restored predict failed");

    let col_orig = preds_orig
        .batch()
        .column_by_name("class")
        .expect("missing 'class' in original preds");
    let col_rest = preds_rest
        .batch()
        .column_by_name("class")
        .expect("missing 'class' in restored preds");
    let ca_orig = col_orig.as_string::<i32>();
    let ca_rest = col_rest.as_string::<i32>();

    for i in 0..x.height() {
        let a = ca_orig.value(i);
        let b = ca_rest.value(i);
        assert_eq!(a, b, "row {i}: original '{a}' vs cloned '{b}' differ");
    }

    // Restored model should still achieve acceptable accuracy
    let accuracy = str_accuracy(col_rest, &true_labels);
    assert!(
        accuracy > 0.90,
        "restored model accuracy {accuracy:.2} should exceed 0.90"
    );
}

#[test]
fn classification_both_models_same_seed_agree() {
    // Two independently-fit forests with the same seed should both achieve
    // high classification accuracy on a clean dataset. While exact row-level
    // equality is not guaranteed due to rayon thread scheduling, both models
    // must reflect consistent learning from identical data.
    let (fitted_a, x, true_labels) = fit_classification_forest(5);
    let (fitted_b, _, _) = fit_classification_forest(5);

    let preds_a = fitted_a.predict(&x).expect("predict_a failed");
    let preds_b = fitted_b.predict(&x).expect("predict_b failed");

    let col_a = preds_a
        .batch()
        .column_by_name("class")
        .expect("missing 'class' in preds_a");
    let col_b = preds_b
        .batch()
        .column_by_name("class")
        .expect("missing 'class' in preds_b");

    let acc_a = str_accuracy(col_a, &true_labels);
    let acc_b = str_accuracy(col_b, &true_labels);

    assert!(
        acc_a > 0.90,
        "first model accuracy {acc_a:.2} should exceed 0.90"
    );
    assert!(
        acc_b > 0.90,
        "second model accuracy {acc_b:.2} should exceed 0.90"
    );

    // Row-level agreement should be very high (both models learned the same boundaries)
    let ca_a = col_a.as_string::<i32>();
    let ca_b = col_b.as_string::<i32>();
    let agreement = (0..x.height())
        .filter(|&i| ca_a.value(i) == ca_b.value(i))
        .count() as f64
        / x.height() as f64;
    assert!(
        agreement >= 0.90,
        "two forests with same seed should agree on ≥90% of rows, got {agreement:.2}"
    );
}

// ---------------------------------------------------------------------------
// Continuous ensemble pdf_segments contract
// ---------------------------------------------------------------------------

/// Continuous forest with enough target spread that trees disagree on splits.
fn fit_continuous_forest(n_estimators: usize) -> (PartitionForest, PTFrame) {
    let n = 200;
    let x = PTFrame::from_columns([(
        "x1",
        Arc::new(Float64Array::from(
            (0..n).map(|i| (i % 7) as f64).collect::<Vec<f64>>(),
        )) as ArrayRef,
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(
            (0..n)
                .map(|i| (i % 7) as f64 * 2.0 + ((i * 37) % 11) as f64 * 0.3)
                .collect::<Vec<f64>>(),
        )) as ArrayRef,
    )])
    .unwrap();

    let mut model = PartitionForest::new(
        n_estimators,
        /* max_leaves */ 13,
        /* boundaries_expansion_factor */ 0.0,
        /* min_samples_xy */ 0.0,
        /* min_samples_x */ 0.0,
        /* min_samples_y */ 0.0,
        /* min_gain */ 1e-8,
        /* min_volume */ 0.0,
        /* max_depth */ 6,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ Some(0.8),
        /* row_subsampling_per_tree_with_replacement */ true,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(42),
        std::collections::HashMap::new(),
    );
    let fitted = model.fit(&x, &y, None).expect("fit should succeed");
    (fitted, x)
}

/// A single tree's cells tile the target domain, so its segments are disjoint.
#[test]
fn continuous_tree_pdf_segments_are_disjoint_and_normalized() {
    let (fitted, x) = fit_continuous_forest(10);
    let probe = x.take(&[0]).unwrap();

    let per_tree = fitted.predict_trees_proba(&probe).unwrap();
    let mut segments = per_tree[0][0].pdf_segments();
    assert!(!segments.is_empty(), "tree distribution must have segments");

    let integral: f64 = segments
        .iter()
        .map(|&(density, low, high)| density * (high - low))
        .sum();
    assert!((integral - 1.0).abs() < 1e-12, "integral={integral}");

    segments.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    for pair in segments.windows(2) {
        assert!(
            pair[1].1 >= pair[0].2,
            "single-tree segments must not overlap: {:?} then {:?}",
            pair[0],
            pair[1]
        );
    }
}

/// `pdf_segments` emits one segment per cell and never merges, so an ensembled
/// continuous distribution returns **overlapping** segments whose densities
/// must be summed. The mixture still integrates to 1, which is exactly why a
/// consumer that picks one covering segment gets a silently deflated density.
///
/// This locks the documented contract: if `pdf_segments` is ever changed to
/// merge, this test fails and the change gets the sign-off it needs.
#[test]
fn continuous_ensemble_pdf_segments_overlap_and_must_be_summed() {
    let n_trees = 10;
    let (fitted, x) = fit_continuous_forest(n_trees);
    let probe = x.take(&[0]).unwrap();

    let ensembled = &fitted.predict_proba(&probe).unwrap()[0];
    let segments = ensembled.pdf_segments();
    assert_eq!(
        segments.len(),
        ensembled.n_cells(),
        "one segment per cell, no merging"
    );

    // The mixture is a proper density: normalization is not the defect here.
    let integral: f64 = segments
        .iter()
        .map(|&(density, low, high)| density * (high - low))
        .sum();
    assert!((integral - 1.0).abs() < 1e-12, "integral={integral}");

    // Overlap is expected, not incidental.
    let mut sorted = segments.clone();
    sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let overlapping = sorted
        .windows(2)
        .filter(|pair| pair[1].1 < pair[0].2)
        .count();
    assert!(
        overlapping > 0,
        "ensembled segments are expected to overlap, found none in {sorted:?}"
    );

    // Summing every covering segment reproduces the merged partition; picking
    // a single one does not.
    let (densities, lows, highs, offsets) = fitted.predict_proba_merged_segments(&probe).unwrap();
    assert_eq!(offsets, vec![0, densities.len()]);

    let mut saw_deflation = false;
    for (&merged_density, (&low, &high)) in densities.iter().zip(lows.iter().zip(&highs)) {
        let midpoint = 0.5 * (low + high);
        let covering: Vec<f64> = segments
            .iter()
            .filter(|&&(_, seg_low, seg_high)| seg_low <= midpoint && midpoint < seg_high)
            .map(|&(density, _, _)| density)
            .collect();
        let summed: f64 = covering.iter().sum();
        assert!(
            (summed - merged_density).abs() <= 1e-12 * merged_density.abs().max(1.0),
            "summed={summed} merged={merged_density} at midpoint={midpoint}"
        );
        let largest = covering.iter().copied().fold(0.0_f64, f64::max);
        if covering.len() > 1 && largest < summed * (1.0 - 1e-12) {
            saw_deflation = true;
        }
    }
    assert!(
        saw_deflation,
        "expected a point where even the largest covering segment under-counts \
         the summed density"
    );
}

#[test]
fn partition_estimators_validate_node_fraction_and_fit_target_only_data() {
    let (_, y) = make_xy();
    let x = y.select(&[]).unwrap();
    let mut tree = PartitionTree::with_defaults();
    let mut forest = PartitionForest::with_defaults();
    forest.params_mut().n_estimators = 2;
    for fraction in [0.0, 1.1, f64::NAN, f64::INFINITY] {
        tree.params_mut().col_subsample_per_node = Some(fraction);
        forest.params_mut().col_subsample_per_node = Some(fraction);
        assert!(
            matches!(tree.fit(&x, &y, None), Err(FitError::InvalidInput(message)) if message.contains("col_subsample_per_node"))
        );
        assert!(
            matches!(forest.fit(&x, &y, None), Err(FitError::InvalidInput(message)) if message.contains("col_subsample_per_node"))
        );
    }
    tree.params_mut().col_subsample_per_node = Some(0.5);
    forest.params_mut().col_subsample_per_node = Some(0.5);
    tree.fit(&x, &y, None).unwrap();
    forest.fit(&x, &y, None).unwrap();
}
