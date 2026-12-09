//! Tests for the explicit leaf-assignment entrypoints `apply_x` / `apply_xy`.
//!
//! `apply_x` answers "which leaves can this x reach, for any y" — it must
//! explore both subtrees at every target split.
//! `apply_xy` answers "which leaf does this (x, y) pair land in" — it routes
//! deterministically on the target, including honouring `accept_none` when the
//! caller deliberately supplies a null y.

use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray};
use estimators::PTFrame;
use estimators::api::{Estimator, PredictError};
use partition_tree::conf::target_name;
use partition_tree::dataset_view::{DatasetView, NativeDataset};
use partition_tree::predict::{AxisRole, CompactNode};
use partition_tree::rule::DynValue;
use partition_tree::{PartitionForest, PartitionTree};
use std::collections::HashMap;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Deterministic pseudo-random continuous dataset with a real x→y signal.
fn make_xy(n: usize) -> (PTFrame, PTFrame) {
    let mut state = 12_345_u64;
    let mut rnd = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f64) / ((1_u64 << 31) as f64)
    };

    let x1: Vec<f64> = (0..n).map(|_| rnd()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rnd()).collect();
    let y: Vec<f64> = (0..n).map(|i| 2.0 * x1[i] + 0.5 * rnd()).collect();

    let x = PTFrame::from_columns([
        ("x1", Arc::new(Float64Array::from(x1)) as ArrayRef),
        ("x2", Arc::new(Float64Array::from(x2)) as ArrayRef),
    ])
    .unwrap();
    let y_df = PTFrame::from_columns([("y", Arc::new(Float64Array::from(y)) as ArrayRef)]).unwrap();
    (x, y_df)
}

fn tree_model(max_leaves: usize, max_depth: usize) -> PartitionTree {
    PartitionTree::new(
        max_leaves,
        /* boundaries_expansion_factor */ 0.1,
        /* min_samples_xy */ 0.0,
        /* min_samples_x */ 0.0,
        /* min_samples_y */ 0.0,
        /* min_gain */ 1e-8,
        /* min_volume_fraction */ 0.0,
        max_depth,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ None,
        /* row_subsampling_per_tree_with_replacement */ true,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(42),
        HashMap::new(),
    )
}

/// Fit a tree that is guaranteed to contain target splits.
fn fit_tree_with_y_splits() -> (PartitionTree, PTFrame, PTFrame) {
    let (x, y) = make_xy(400);
    let fitted = tree_model(32, 8).fit(&x, &y, None).expect("fit failed");
    assert!(
        n_y_splits(&fitted) > 0,
        "test fixture must produce a tree with target splits"
    );
    (fitted, x, y)
}

fn n_y_splits(fitted: &PartitionTree) -> usize {
    let predictor = fitted.fitted_state().expect("fitted").predictor();
    predictor
        .tree()
        .nodes()
        .iter()
        .filter(|node| {
            let CompactNode::Split { axis, .. } = node else {
                return false;
            };
            predictor.schema().axis(*axis).unwrap().role == AxisRole::Target
        })
        .count()
}

fn y_values(y: &PTFrame) -> Vec<f64> {
    y.batch()
        .column_by_name("y")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .iter()
        .flatten()
        .collect()
}

/// Does `leaf`'s target rule set contain the scalar value `value`?
fn leaf_contains_y(fitted: &PartitionTree, leaf: usize, value: f64) -> bool {
    let predictor = fitted.fitted_state().unwrap().predictor();
    predictor
        .leaf_path_constraints()
        .unwrap()
        .into_iter()
        .find(|(node_id, _)| usize::try_from(*node_id).ok() == Some(leaf))
        .unwrap()
        .1
        .iter()
        .filter(|(axis, _)| predictor.schema().axis(*axis).unwrap().role == AxisRole::Target)
        .all(|(_, rule)| rule.contains(Some(&DynValue::Continuous(value))).unwrap())
}

// ---------------------------------------------------------------------------
// apply_x — must return every leaf reachable by x
// ---------------------------------------------------------------------------

#[test]
fn apply_x_leaf_count_matches_predict_proba_cell_count() {
    let (fitted, x, _) = fit_tree_with_y_splits();

    let applied = fitted.apply_x(&x).expect("apply_x failed");
    let dists = fitted.predict_proba(&x).expect("predict_proba failed");

    assert_eq!(applied.len(), x.height());
    for row in 0..x.height() {
        assert_eq!(
            applied[row].len(),
            dists[row].cells.len(),
            "row {row}: apply_x returned {:?} but predict_proba has {} cells",
            applied[row],
            dists[row].cells.len()
        );
    }
}

#[test]
fn apply_x_returns_multiple_leaves_when_tree_splits_on_target() {
    let (fitted, x, _) = fit_tree_with_y_splits();
    let applied = fitted.apply_x(&x).expect("apply_x failed");

    assert!(
        applied.iter().all(|leaves| leaves.len() > 1),
        "a tree with target splits must reach >1 leaf for every x"
    );
}

#[test]
fn integer_observations_route_through_fitted_continuous_splits() {
    let (fitted, _, _) = fit_tree_with_y_splits();
    let numeric = PTFrame::from_columns([(
        "x1",
        Arc::new(Float64Array::from(vec![0.0, 1.0])) as ArrayRef,
    )])
    .unwrap();
    let integers =
        PTFrame::from_columns([("x1", Arc::new(Int64Array::from(vec![0_i64, 1])) as ArrayRef)])
            .unwrap();
    let expected = fitted.apply_x(&numeric).unwrap();
    assert_ne!(expected[0], expected[1]);
    assert_eq!(fitted.apply_x(&integers).unwrap(), expected);
}

#[test]
fn string_observations_route_through_fitted_categorical_splits() {
    let (x, y) = make_xy(400);
    let labels: Vec<_> = x
        .batch()
        .column_by_name("x1")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .iter()
        .flatten()
        .map(|x| if x < 0.5 { "low" } else { "high" })
        .collect();
    let dict = |labels: Vec<&str>| {
        let data = labels
            .into_iter()
            .map(Some)
            .collect::<arrow_array::DictionaryArray<arrow_array::types::Int32Type>>();
        PTFrame::from_columns([("group", Arc::new(data) as ArrayRef)]).unwrap()
    };
    let training = dict(labels);
    let fitted = tree_model(32, 8).fit(&training, &y, None).unwrap();
    let strings = PTFrame::from_columns([(
        "group",
        Arc::new(StringArray::from(vec!["high", "low"])) as ArrayRef,
    )])
    .unwrap();
    let categorical = dict(vec!["high", "low"]);
    let expected = fitted.apply_x(&categorical).unwrap();
    assert_ne!(expected[0], expected[1]);
    assert_eq!(fitted.apply_x(&strings).unwrap(), expected);
}

#[test]
fn apply_x_returns_distinct_leaf_nodes() {
    let (fitted, x, _) = fit_tree_with_y_splits();
    let tree = fitted.fitted_state().unwrap().predictor().tree();
    let applied = fitted.apply_x(&x).expect("apply_x failed");

    for (row, leaves) in applied.iter().enumerate() {
        assert!(!leaves.is_empty(), "row {row} reached no leaf");
        for &idx in leaves {
            assert!(
                matches!(tree.nodes()[idx], CompactNode::Leaf { .. }),
                "index {idx} is not a leaf"
            );
        }
        let mut sorted = leaves.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), leaves.len(), "row {row} has duplicate leaves");
    }
}

// ---------------------------------------------------------------------------
// Correctness invariants relating apply_x and apply_xy
// ---------------------------------------------------------------------------

/// The load-bearing correctness check: the leaves `apply_x` returns must
/// partition the target space, so the observed y lands in exactly one of them —
/// and that one is precisely what `apply_xy` selects. This proves `apply_x`
/// returns *all* and *only* the correct leaves, not merely "more than one".
#[test]
fn apply_x_leaves_partition_the_target_space() {
    let (fitted, x, y) = fit_tree_with_y_splits();
    let applied_x = fitted.apply_x(&x).expect("apply_x failed");
    let applied_xy = fitted.apply_xy(&x, &y).expect("apply_xy failed");
    let ys = y_values(&y);

    for row in 0..x.height() {
        let matching: Vec<usize> = applied_x[row]
            .iter()
            .copied()
            .filter(|&leaf| leaf_contains_y(&fitted, leaf, ys[row]))
            .collect();

        assert_eq!(
            matching.len(),
            1,
            "row {row}: y={} matched {} of apply_x's leaves {:?}, expected exactly 1",
            ys[row],
            matching.len(),
            applied_x[row]
        );
        assert_eq!(
            applied_xy[row], matching,
            "row {row}: apply_xy disagrees with the partitioning leaf"
        );
    }
}

#[test]
fn apply_xy_is_a_subset_of_apply_x() {
    let (fitted, x, y) = fit_tree_with_y_splits();
    let applied_x = fitted.apply_x(&x).expect("apply_x failed");
    let applied_xy = fitted.apply_xy(&x, &y).expect("apply_xy failed");

    for row in 0..x.height() {
        for leaf in &applied_xy[row] {
            assert!(
                applied_x[row].contains(leaf),
                "row {row}: apply_xy leaf {leaf} not in apply_x set {:?}",
                applied_x[row]
            );
        }
    }
}

#[test]
fn apply_xy_returns_exactly_one_leaf_when_x_and_y_are_complete() {
    let (fitted, x, y) = fit_tree_with_y_splits();
    let applied = fitted.apply_xy(&x, &y).expect("apply_xy failed");

    for (row, leaves) in applied.iter().enumerate() {
        assert_eq!(
            leaves.len(),
            1,
            "row {row} reached {leaves:?}, expected one"
        );
    }
}

// ---------------------------------------------------------------------------
// Null-y handling: deliberate nulls must stay routable
// ---------------------------------------------------------------------------

fn null_y(n: usize) -> PTFrame {
    PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(vec![None::<f64>; n])) as ArrayRef,
    )])
    .unwrap()
}

/// A caller may deliberately pass a null y. `apply_xy` must honour the rules'
/// `accept_none` routing rather than falling back to exploring both subtrees.
#[test]
fn apply_xy_with_all_null_y_routes_deterministically() {
    let (fitted, x, _) = fit_tree_with_y_splits();
    let applied = fitted
        .apply_xy(&x, &null_y(x.height()))
        .expect("apply_xy with null y failed");

    for (row, leaves) in applied.iter().enumerate() {
        assert_eq!(
            leaves.len(),
            1,
            "row {row}: null y must still route to a single leaf, got {leaves:?}"
        );
    }
}

/// Cardinality alone does not pin the behaviour: always walking right would
/// also yield one leaf per row. This asserts the *direction* — that a null y
/// follows each target rule's `accept_none` flag, which is the whole reason
/// `apply_xy` keeps the target column in its lookup.
#[test]
fn apply_xy_with_null_y_follows_the_accept_none_flag() {
    let (fitted, x, _) = fit_tree_with_y_splits();
    let predictor = fitted.fitted_state().unwrap().predictor();
    let tree = predictor.tree();
    let applied = fitted
        .apply_xy(&x, &null_y(x.height()))
        .expect("apply_xy with null y failed");

    // The fitted tree must exercise both settings, or this proves nothing.
    let mut accepting = 0_usize;
    let mut rejecting = 0_usize;
    for node in tree.nodes() {
        let CompactNode::Split { axis, rule, .. } = node else {
            continue;
        };
        if predictor.schema().axis(*axis).unwrap().role != AxisRole::Target {
            continue;
        }
        if rule.contains(None).unwrap() {
            accepting += 1;
        } else {
            rejecting += 1;
        }
    }
    assert!(
        accepting > 0 && rejecting > 0,
        "fixture must contain target splits with accept_none both true ({accepting}) \
         and false ({rejecting})"
    );

    // Walk each row by hand, honouring accept_none, and require agreement.
    for (row, leaves) in applied.iter().enumerate() {
        let mut idx = 0_usize;
        loop {
            let CompactNode::Split {
                axis,
                rule,
                left,
                right,
            } = &tree.nodes()[idx]
            else {
                break;
            };
            let axis = predictor.schema().axis(*axis).unwrap();
            let value = if axis.role == AxisRole::Target {
                None
            } else {
                x.batch()
                    .column_by_name(&axis.name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
                    .iter()
                    .nth(row)
                    .flatten()
                    .map(DynValue::Continuous)
            };
            idx = usize::try_from(if rule.contains(value.as_ref()).unwrap() {
                *left
            } else {
                *right
            })
            .unwrap();
        }
        assert_eq!(
            leaves,
            &vec![idx],
            "row {row}: null-y routing disagrees with the accept_none walk"
        );
    }
}

/// Null handling is per row, not per column: a y column that is null for some
/// rows and populated for others must route each row on its own value.
#[test]
fn apply_xy_null_handling_is_row_level() {
    let (fitted, x, y) = fit_tree_with_y_splits();
    let n = x.height();
    let ys = y_values(&y);

    // Null out the odd rows only.
    let mixed: Vec<Option<f64>> = ys
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 2 == 0 { Some(v) } else { None })
        .collect();
    let mixed_y =
        PTFrame::from_columns([("y", Arc::new(Float64Array::from(mixed)) as ArrayRef)]).unwrap();

    let full = fitted.apply_xy(&x, &y).expect("apply_xy full");
    let nulls = fitted.apply_xy(&x, &null_y(n)).expect("apply_xy null");
    let mixed_out = fitted.apply_xy(&x, &mixed_y).expect("apply_xy mixed");

    for row in 0..n {
        if row % 2 == 0 {
            assert_eq!(
                mixed_out[row], full[row],
                "row {row} has a real y and must match the fully-populated result"
            );
        } else {
            assert_eq!(
                mixed_out[row], nulls[row],
                "row {row} is null and must match the all-null result"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Degenerate and boundary trees
// ---------------------------------------------------------------------------

#[test]
fn root_only_tree_returns_the_root_for_both_entrypoints() {
    let (x, y) = make_xy(50);
    let fitted = tree_model(1, 8).fit(&x, &y, None).expect("fit failed");

    let tree = fitted.fitted_state().unwrap().predictor().tree();
    assert_eq!(tree.nodes().len(), 1, "expected a root-only tree");

    let ax = fitted.apply_x(&x).expect("apply_x failed");
    let axy = fitted.apply_xy(&x, &y).expect("apply_xy failed");

    assert_eq!(ax, vec![vec![0_usize]; x.height()]);
    assert_eq!(axy, vec![vec![0_usize]; x.height()]);
}

/// When the frame carries no target column at all, `columns()` and
/// `feature_columns()` coincide, so the two entrypoints must agree exactly.
///
/// Balancing estimators pass a feature-only frame to `predict_leaves_x`
/// when computing conditional distributions.
#[test]
fn both_entrypoints_agree_when_the_frame_has_no_target_column() {
    let (fitted, x, _) = fit_tree_with_y_splits();
    let predictor = fitted.fitted_state().unwrap().predictor();
    let tree = predictor.tree();

    // An x-only frame contains feature columns.
    let dataset = NativeDataset::prediction(&x, &HashMap::new(), &HashMap::new()).unwrap();
    assert_eq!(
        dataset.columns().len(),
        dataset.feature_columns().len(),
        "fixture frame must contain no target column"
    );

    let by_x = tree.predict_leaves_x(predictor.schema(), &dataset).unwrap();
    let by_xy = tree
        .predict_leaves_xy(predictor.schema(), &dataset)
        .unwrap();

    assert_eq!(by_x, by_xy);
    // And with target splits present but unroutable, both must fan out.
    assert!(by_x.iter().all(|leaves| leaves.len() > 1));
}

#[test]
fn prediction_reports_unknown_and_omitted_feature_names() {
    let (forest, x, y) = fit_forest(2);
    let tree = tree_model(8, 4).fit(&x, &y, None).unwrap();
    let query = x.rename("x1", "typo").unwrap();

    for result in [
        tree.predict_proba(&query).map(|_| ()),
        forest.predict_proba(&query).map(|_| ()),
        tree.apply_xy(&query, &y).map(|_| ()),
        forest.apply_xy(&query, &y).map(|_| ()),
    ] {
        let Err(PredictError::InvalidInput(message)) = result else {
            panic!("expected an invalid feature name, got {result:?}");
        };
        assert!(
            message.contains("typo") && message.contains("x1"),
            "{message}"
        );
    }
}

#[test]
fn ordinary_prediction_requires_all_fitted_features_in_any_order() {
    let (forest, x, y) = fit_forest(2);
    let tree = tree_model(8, 4).fit(&x, &y, None).unwrap();
    let reordered = x.select(&["x2", "x1"]).unwrap();
    assert_eq!(tree.predict(&reordered).unwrap(), tree.predict(&x).unwrap());
    assert_eq!(
        forest.predict(&reordered).unwrap(),
        forest.predict(&x).unwrap()
    );

    let partial = x.select(&["x2"]).unwrap();
    for result in [
        tree.predict(&partial).map(|_| ()),
        tree.predict_distribution(&partial).map(|_| ()),
        tree.predict_density(&partial, &y).map(|_| ()),
        forest.predict(&partial).map(|_| ()),
        forest.predict_distribution(&partial).map(|_| ()),
        forest.predict_trees_proba(&partial).map(|_| ()),
        forest.predict_proba_merged_segments(&partial).map(|_| ()),
    ] {
        assert!(
            matches!(result, Err(PredictError::InvalidInput(ref msg)) if msg.contains("x1")),
            "{result:?}"
        );
    }
    assert_eq!(forest.apply_x(&partial).unwrap()[0].len(), x.height());
    assert_eq!(forest.apply_xy(&partial, &y).unwrap()[0].len(), x.height());
}

/// A missing *feature* column also forces both-subtree exploration. The two
/// mechanisms compose: dropping x1 can only widen the reachable leaf set.
#[test]
fn missing_feature_column_widens_both_entrypoints() {
    let (fitted, x, y) = fit_tree_with_y_splits();
    let x_subset = x.select(&["x2"]).unwrap();

    let full_x = fitted.apply_x(&x).expect("apply_x full");
    let subset_x = fitted.apply_x(&x_subset).expect("apply_x subset");
    let subset_xy = fitted.apply_xy(&x_subset, &y).expect("apply_xy subset");

    assert!(
        subset_x
            .iter()
            .zip(&full_x)
            .all(|(subset, full)| subset.len() >= full.len()),
        "dropping a split feature can only widen the reachable set"
    );
    assert!(
        subset_x
            .iter()
            .zip(&full_x)
            .any(|(subset, full)| subset.len() > full.len()),
        "dropping a split feature must widen the reachable set for some row"
    );

    for row in 0..x.height() {
        for leaf in &full_x[row] {
            assert!(
                subset_x[row].contains(leaf),
                "row {row}: apply_x(full) leaf {leaf} missing from the subset result"
            );
        }
        for leaf in &subset_xy[row] {
            assert!(
                subset_x[row].contains(leaf),
                "row {row}: apply_xy leaf {leaf} not in apply_x set"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

#[test]
fn apply_xy_rejects_a_missing_target_column() {
    let (fitted, x, _) = fit_tree_with_y_splits();
    let wrong = PTFrame::from_columns([(
        "not_the_target",
        Arc::new(Float64Array::from(vec![0.0_f64; x.height()])) as ArrayRef,
    )])
    .unwrap();

    match fitted.apply_xy(&x, &wrong) {
        Err(PredictError::InvalidInput(message)) => {
            assert!(
                message.contains(&target_name("y")),
                "error should name the missing target column, got: {message}"
            );
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn apply_xy_rejects_a_row_count_mismatch() {
    let (fitted, x, _) = fit_tree_with_y_splits();
    let short = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(vec![0.0_f64; x.height() - 1])) as ArrayRef,
    )])
    .unwrap();

    assert!(
        matches!(
            fitted.apply_xy(&x, &short),
            Err(PredictError::InvalidInput(_))
        ),
        "a y with the wrong number of rows must be rejected"
    );
}

/// A y of the wrong logical dtype must be rejected, not routed.
///
/// `DynRule::contains` returns `false` for a `DynValue` of the wrong variant,
/// so an unchecked dtype mismatch makes every target rule fail and every row
/// walk the same branch — silently reproducing the very defect `apply_xy`
/// exists to avoid.
#[test]
fn apply_xy_rejects_a_target_of_the_wrong_dtype() {
    let (x, y) = make_xy(300);
    let integer_y = PTFrame::from_columns([(
        "y",
        Arc::new(Int64Array::from(
            y_values(&y).iter().map(|v| *v as i64).collect::<Vec<i64>>(),
        )) as ArrayRef,
    )])
    .unwrap();

    // Fit on an integer target, then apply with the same values as floats.
    let fitted = tree_model(24, 6)
        .fit(&x, &integer_y, None)
        .expect("fit failed");
    let float_y = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(
            y_values(&y)
                .iter()
                .map(|v| *v as i64 as f64)
                .collect::<Vec<f64>>(),
        )) as ArrayRef,
    )])
    .unwrap();

    match fitted.apply_xy(&x, &float_y) {
        Err(PredictError::InvalidInput(message)) => {
            assert!(
                message.contains("logical dtype"),
                "error should name the dtype mismatch, got: {message}"
            );
        }
        other => panic!("expected InvalidInput for a mistyped target, got {other:?}"),
    }

    // The matching dtype is still accepted.
    assert!(fitted.apply_xy(&x, &integer_y).is_ok());
}

#[test]
fn forest_apply_xy_rejects_a_target_of_the_wrong_dtype() {
    let (fitted, x, _) = fit_forest(3);
    let wrong = PTFrame::from_columns([(
        "y",
        Arc::new(Int64Array::from(vec![0_i64; x.height()])) as ArrayRef,
    )])
    .unwrap();

    assert!(
        matches!(
            fitted.apply_xy(&x, &wrong),
            Err(PredictError::InvalidInput(_))
        ),
        "forest apply_xy must reject a mistyped target"
    );
}

#[test]
fn forest_apply_xy_rejects_a_missing_target_column() {
    let (fitted, x, _) = fit_forest(3);
    let wrong = PTFrame::from_columns([(
        "not_the_target",
        Arc::new(Float64Array::from(vec![0.0_f64; x.height()])) as ArrayRef,
    )])
    .unwrap();

    match fitted.apply_xy(&x, &wrong) {
        Err(PredictError::InvalidInput(message)) => {
            assert!(message.contains(&target_name("y")), "{message}");
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn both_entrypoints_require_a_fitted_tree() {
    let (x, y) = make_xy(20);
    let model = tree_model(8, 4);

    assert!(matches!(model.apply_x(&x), Err(PredictError::NotFitted)));
    assert!(matches!(
        model.apply_xy(&x, &y),
        Err(PredictError::NotFitted)
    ));
}

// ---------------------------------------------------------------------------
// Forest
// ---------------------------------------------------------------------------

fn fit_forest(n_estimators: usize) -> (PartitionForest, PTFrame, PTFrame) {
    let (x, y) = make_xy(400);
    let mut model = PartitionForest::new(
        n_estimators,
        /* max_leaves */ 32,
        /* boundaries_expansion_factor */ 0.1,
        /* min_samples_xy */ 0.0,
        /* min_samples_x */ 0.0,
        /* min_samples_y */ 0.0,
        /* min_gain */ 1e-8,
        /* min_volume */ 0.0,
        /* max_depth */ 8,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ None,
        /* row_subsampling_per_tree_with_replacement */ true,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(42),
        HashMap::new(),
    );
    let fitted = model.fit(&x, &y, None).expect("forest fit failed");
    (fitted, x, y)
}

#[test]
fn forest_apply_x_and_xy_hold_the_same_invariants_per_tree() {
    let n_trees = 4;
    let (fitted, x, y) = fit_forest(n_trees);

    let ax = fitted.apply_x(&x).expect("forest apply_x failed");
    let axy = fitted.apply_xy(&x, &y).expect("forest apply_xy failed");
    let ys = y_values(&y);

    assert_eq!(ax.len(), n_trees);
    assert_eq!(axy.len(), n_trees);

    let members = fitted.fitted_state().expect("fitted forest").members();
    for (t, member) in members.iter().enumerate() {
        let predictor = member.predictor();
        let tree = predictor.tree();
        assert_eq!(ax[t].len(), x.height());
        assert_eq!(axy[t].len(), x.height());

        for row in 0..x.height() {
            assert_eq!(
                axy[t][row].len(),
                1,
                "tree {t} row {row}: apply_xy returned {:?}",
                axy[t][row]
            );
            for &idx in &ax[t][row] {
                assert!(
                    matches!(tree.nodes()[idx], CompactNode::Leaf { .. }),
                    "tree {t}: {idx} is not a leaf"
                );
            }
            for leaf in &axy[t][row] {
                assert!(
                    ax[t][row].contains(leaf),
                    "tree {t} row {row}: apply_xy leaf {leaf} not in apply_x set"
                );
            }

            // Same partition property the single-tree test asserts: exactly one
            // reachable leaf holds the observed y, and it is what apply_xy picks.
            let matching: Vec<usize> = ax[t][row]
                .iter()
                .copied()
                .filter(|&leaf| {
                    predictor
                        .leaf_path_constraints()
                        .unwrap()
                        .into_iter()
                        .find(|(node_id, _)| usize::try_from(*node_id).ok() == Some(leaf))
                        .unwrap()
                        .1
                        .iter()
                        .filter(|(axis, _)| {
                            predictor.schema().axis(*axis).unwrap().role == AxisRole::Target
                        })
                        .all(|(_, rule)| {
                            rule.contains(Some(&DynValue::Continuous(ys[row]))).unwrap()
                        })
                })
                .collect();
            assert_eq!(
                matching, axy[t][row],
                "tree {t} row {row}: apply_x leaves do not partition the target space"
            );
        }
    }
}

#[test]
fn forest_entrypoints_require_a_fitted_forest() {
    let (x, y) = make_xy(20);
    let model = PartitionForest::new(
        3,
        8,
        0.1,
        0.0,
        0.0,
        0.0,
        1e-8,
        0.0,
        4,
        2.0,
        None,
        true,
        None,
        None,
        Some(1),
        HashMap::new(),
    );

    assert!(matches!(model.apply_x(&x), Err(PredictError::NotFitted)));
    assert!(matches!(
        model.apply_xy(&x, &y),
        Err(PredictError::NotFitted)
    ));
}
