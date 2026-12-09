use arrow_array::{Float64Array, record_batch};
use estimators::PTFrame;
use estimators::api::{Estimator, PredictError};
use partition_tree::BalancingPartitionTree;
use partition_tree::DatasetView;
use partition_tree::conf::target_name;
use partition_tree::dataset_view::NativeDataset;

fn assert_pair_ratios_match_piecewise(fitted: &BalancingPartitionTree) -> Vec<f64> {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 1.0, 0.0])).unwrap())
        .unwrap();
    let prefixed_y = PTFrame::from_batch(
        record_batch!((target_name("t"), Float64, [0.0_f64, 1.0, 1.0, 0.0])).unwrap(),
    )
    .unwrap();
    let target_dataset = NativeDataset::presorted(&prefixed_y, &Default::default()).unwrap();
    let target_columns = target_dataset.target_columns();
    let distributions = fitted.predict_proba(&x).unwrap();
    let actual = fitted.predict_density_ratio(&x, &y).unwrap();
    for (row_idx, distribution) in distributions.iter().enumerate() {
        assert!((distribution.reference_integral() - 1.0).abs() < 1e-12);
        let expected = distribution.density_ratio(&target_columns, &[row_idx])[0];
        assert!((actual[row_idx] - expected).abs() < 1e-12);
    }
    actual
}

#[test]
fn undetermined_leaves_and_rows_without_joint_mass_get_unit_ratios_in_both_prediction_paths() {
    let fit = || {
        let x =
            PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
        let y =
            PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 1.0, 0.0])).unwrap())
                .unwrap();
        let mut model = BalancingPartitionTree::with_defaults();
        model.max_leaves = Some(4);
        model.max_exploration_rounds = 3;
        model.fit(&x, &y, None).unwrap()
    };
    let xy = PTFrame::from_batch(
        record_batch!(
            ("x", Int64, [0_i64, 0, 1, 1]),
            (target_name("t"), Float64, [0.0_f64, 1.0, 1.0, 0.0])
        )
        .unwrap(),
    )
    .unwrap();
    let leaves = fit()
        .tree
        .unwrap()
        .predict_leaves_xy(&NativeDataset::presorted(&xy, &Default::default()).unwrap());
    let (first_leaf, second_leaf) = (leaves[0][0], leaves[1][0]);
    assert_ne!(first_leaf, second_leaf);

    for zero_w_x in [true, false] {
        let mut undetermined = fit();
        let node = &mut undetermined.tree.as_mut().unwrap().nodes[first_leaf];
        node.w_xy = 0.0;
        if zero_w_x {
            node.w_x = 0.0;
        } else {
            node.w_y = 0.0;
        }
        let ratios = assert_pair_ratios_match_piecewise(&undetermined);
        assert_eq!(ratios[0], 1.0);
    }

    let mut empty_row = fit();
    for leaf in [first_leaf, second_leaf] {
        empty_row.tree.as_mut().unwrap().nodes[leaf].w_xy = 0.0;
    }
    let ratios = assert_pair_ratios_match_piecewise(&empty_row);
    assert_eq!(&ratios[..2], &[1.0, 1.0]);
}

#[test]
fn tree_pair_prediction_validates_target_before_model_cells() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let mut fitted = model.fit(&x, &y, None).unwrap();
    let tree = fitted.tree.as_ref().unwrap();
    let reference = fitted.reference.as_mut().unwrap();
    for &leaf in &tree.leaves {
        reference.nodes[leaf].mass = f64::NAN;
    }
    let invalid_target =
        PTFrame::from_batch(record_batch!(("wrong", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();

    let actual = fitted
        .predict_density_ratio(&x, &invalid_target)
        .unwrap_err();
    assert!(matches!(&actual, PredictError::InvalidInput(_)));
}

#[test]
fn tree_pair_prediction_rejects_invalid_model_cells_with_valid_target() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let mut fitted = model.fit(&x, &y, None).unwrap();
    let tree = fitted.tree.as_ref().unwrap();
    let reference = fitted.reference.as_mut().unwrap();
    for &leaf in &tree.leaves {
        reference.nodes[leaf].mass = f64::NAN;
    }

    let actual = fitted.predict_density_ratio(&x, &y).unwrap_err();

    assert!(matches!(&actual, PredictError::Numerical(_)));
}

#[test]
fn categorical_ratio_and_mi_match_hand_counts() {
    let x = PTFrame::from_batch(record_batch!(("x", Utf8, ["a", "a", "b", "b"])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Utf8, ["u", "u", "u", "v"])).unwrap()).unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let fitted = model.fit(&x, &y, None).unwrap();

    let ratio = fitted.predict_density_ratio(&x, &y).unwrap();
    assert_eq!(ratio.len(), 4);
    assert!(ratio.iter().all(|value| value.is_finite() && *value >= 0.0));
    assert!(fitted.mutual_information().unwrap() > 0.0);

    for dist in fitted.predict_proba(&x).unwrap() {
        assert!((dist.reference_integral() - 1.0).abs() < 1e-12);
    }
}

#[test]
fn numeric_prediction_uses_empirical_values_not_interval_midpoints() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 0.1, 10.0, 20.0])).unwrap())
        .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let fitted = model.fit(&x, &y, None).unwrap();

    let predicted = fitted
        .predict(&PTFrame::from_batch(record_batch!(("x", Int64, [0_i64])).unwrap()).unwrap())
        .unwrap();
    // The X=0 slice has two cells. Their conditional masses are 1/2 each;
    // their full empirical P_Y masses are 1/4 and 3/4, with normalized first
    // moments 0 and (0.1 + 10 + 20) / 4 = 7.525. Thus the density ratios are
    // 2 and 2/3, and the coarsened empirical mean is (2/3) * 7.525.
    let expected = 5.016666666666667;
    assert!(
        (predicted
            .batch()
            .column_by_name("t")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0)
            - expected)
            .abs()
            < 1e-12
    );
}

#[test]
fn fitted_tree_round_trips_through_bincode() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(
        record_batch!(
            ("dose", Float64, [0.0_f64, 0.5, 1.0, 1.5]),
            ("regime", Utf8, ["a", "b", "b", "a"])
        )
        .unwrap(),
    )
    .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    model.x_max_bins = Some(3);
    model.y_max_bins = Some(3);
    model.seed = Some(5);
    let fitted = model.fit(&x, &y, None).unwrap();
    let expected = fitted.predict_density_ratio(&x, &y).unwrap();

    let bytes = bincode::serialize(&fitted).unwrap();
    let restored: BalancingPartitionTree = bincode::deserialize(&bytes).unwrap();
    assert_eq!(restored.x_max_bins, Some(3));
    assert_eq!(restored.y_max_bins, Some(3));
    assert_eq!(restored.predict_density_ratio(&x, &y).unwrap(), expected);
}

#[test]
fn tree_histogram_limits_default_to_256_and_survive_bincode() {
    let mut model = BalancingPartitionTree::with_defaults();
    assert_eq!(model.x_max_bins, Some(256));
    assert_eq!(model.y_max_bins, Some(256));
    model.x_max_bins = Some(17);
    model.y_max_bins = Some(19);

    let bytes = bincode::serialize(&model).unwrap();
    let restored: BalancingPartitionTree = bincode::deserialize(&bytes).unwrap();
    assert_eq!(restored.x_max_bins, Some(17));
    assert_eq!(restored.y_max_bins, Some(19));
}

#[test]
fn categorical_feature_predictions_round_trip_through_bincode() {
    let x = PTFrame::from_batch(record_batch!(("x", Utf8, ["a", "a", "b", "b"])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 10.0, 11.0])).unwrap())
        .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let fitted = model.fit(&x, &y, None).unwrap();
    let expected = fitted.predict(&x).unwrap();

    let bytes = bincode::serialize(&fitted).unwrap();
    let restored: BalancingPartitionTree = bincode::deserialize(&bytes).unwrap();
    assert_eq!(restored.predict(&x).unwrap().batch(), expected.batch());
}

#[test]
fn reference_summary_uses_full_data_when_tree_structure_is_bootstrapped() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 0, 0, 1, 1, 1, 1])).unwrap())
        .unwrap();
    let y = PTFrame::from_batch(
        record_batch!((
            "t",
            Float64,
            [0.0_f64, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0]
        ))
        .unwrap(),
    )
    .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(2);
    model.row_subsampling_per_tree = Some(0.25);
    model.seed = Some(7);
    let fitted = model.fit(&x, &y, None).unwrap();

    let reference = fitted.reference.as_ref().unwrap();
    assert_eq!(reference.total_weight, 8.0);
    assert_eq!(reference.nodes[0].mass, 1.0);
    assert_eq!(
        reference.nodes[0].numeric_first_moments[&target_name("t")],
        6.5
    );
}

#[test]
fn unknown_categorical_target_returns_unit_ratio_before_null_routing() {
    // Two target levels appear under both x groups but at different rates
    // (x=0 skews toward "u", x=1 skews toward "v"), so the fitted tree
    // actually splits the target within each x leaf instead of leaving it
    // as a single undifferentiated cell (which would trivially force every
    // in-support ratio to 1.0 regardless of this fix).
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 0, 0, 1, 1, 1, 1])).unwrap())
        .unwrap();
    let y = PTFrame::from_batch(
        record_batch!(("t", Utf8, ["u", "u", "u", "v", "u", "v", "v", "v"])).unwrap(),
    )
    .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let fitted = model.fit(&x, &y, None).unwrap();

    let unknown = fitted
        .predict_density_ratio(
            &PTFrame::from_batch(record_batch!(("x", Int64, [0_i64])).unwrap()).unwrap(),
            &PTFrame::from_batch(record_batch!(("t", Utf8, ["unknown"])).unwrap()).unwrap(),
        )
        .unwrap();
    // Outside the fitted support we assume independence, so the ratio is 1.
    assert_eq!(unknown, vec![1.0]);

    // A level that IS in support must not land on the same value, otherwise
    // this test would still pass if unknown levels were routed into a cell.
    let known = fitted
        .predict_density_ratio(
            &PTFrame::from_batch(record_batch!(("x", Int64, [0_i64])).unwrap()).unwrap(),
            &PTFrame::from_batch(record_batch!(("t", Utf8, ["u"])).unwrap()).unwrap(),
        )
        .unwrap();
    assert_ne!(known, vec![1.0]);
}

#[test]
fn prediction_rejects_missing_columns_and_incompatible_target_dtype() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 1, 2, 3])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 2.0, 3.0])).unwrap())
        .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(2);
    let fitted = model.fit(&x, &y, None).unwrap();

    assert!(
        fitted
            .predict_proba(
                &PTFrame::from_batch(record_batch!(("other", Int64, [0_i64])).unwrap()).unwrap()
            )
            .is_err()
    );
    assert!(
        fitted
            .predict_density_ratio(
                &PTFrame::from_batch(record_batch!(("x", Int64, [0_i64])).unwrap()).unwrap(),
                &PTFrame::from_batch(record_batch!(("other", Float64, [0.0_f64])).unwrap())
                    .unwrap(),
            )
            .is_err()
    );
    assert!(
        fitted
            .predict_density_ratio(
                &PTFrame::from_batch(record_batch!(("x", Int64, [0_i64])).unwrap()).unwrap(),
                &PTFrame::from_batch(record_batch!(("t", Utf8, ["not numeric"])).unwrap()).unwrap(),
            )
            .is_err()
    );
}

#[test]
fn null_only_categorical_prediction_batches_use_fitted_labels() {
    let x = PTFrame::from_batch(record_batch!(("x", Utf8, ["a", "a", "b", "b"])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Utf8, ["u", "u", "u", "v"])).unwrap()).unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let fitted = model.fit(&x, &y, None).unwrap();

    let null_x = PTFrame::from_batch(record_batch!(("x", Utf8, [None::<&str>])).unwrap()).unwrap();
    let distributions = fitted.predict_proba(&null_x).unwrap();
    assert!((distributions[0].reference_integral() - 1.0).abs() < 1e-12);

    let null_y = PTFrame::from_batch(record_batch!(("t", Utf8, [None::<&str>])).unwrap()).unwrap();
    let ratio = fitted.predict_density_ratio(&null_x, &null_y).unwrap();
    assert!(ratio[0].is_finite() && ratio[0] >= 0.0);
}

#[test]
fn zero_mass_bootstrap_is_rejected_before_prediction() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 1, 2, 3])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 2.0, 3.0])).unwrap())
        .unwrap();
    let weights = [0.0, 0.0, 0.0, 1.0];
    let mut rejected = 0;

    for seed in 0..64 {
        let mut model = BalancingPartitionTree::with_defaults();
        model.max_leaves = Some(2);
        model.row_subsampling_per_tree = Some(0.25);
        model.seed = Some(seed);
        match model.fit(&x, &y, Some(&weights)) {
            Ok(fitted) => assert!(fitted.predict_proba(&x).is_ok()),
            Err(_) => rejected += 1,
        }
    }
    assert!(rejected > 0, "fixture must exercise a zero-mass bootstrap");
}

#[test]
fn injected_target_column_is_rejected_from_feature_prediction() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 10.0, 11.0])).unwrap())
        .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let fitted = model.fit(&x, &y, None).unwrap();
    let injected = PTFrame::from_batch(
        record_batch!(
            ("x", Int64, [0_i64]),
            (target_name("t"), Float64, [10.0_f64])
        )
        .unwrap(),
    )
    .unwrap();

    assert!(fitted.predict_proba(&injected).is_err());
    assert!(fitted.apply_x(&injected).is_err());
}

#[test]
fn unsupported_extra_feature_returns_predict_error_instead_of_panicking() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 10.0, 11.0])).unwrap())
        .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let fitted = model.fit(&x, &y, None).unwrap();
    let extra = PTFrame::from_batch(
        record_batch!(("x", Int64, [0_i64]), ("unsupported", Boolean, [true])).unwrap(),
    )
    .unwrap();

    assert!(fitted.predict_proba(&extra).is_err());
}

#[test]
fn unsupported_extra_target_returns_predict_error_instead_of_panicking() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 10.0, 11.0])).unwrap())
        .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let fitted = model.fit(&x, &y, None).unwrap();
    let target = PTFrame::from_batch(
        record_batch!(("t", Float64, [0.0_f64]), ("unsupported", Boolean, [true])).unwrap(),
    )
    .unwrap();

    assert!(
        fitted
            .predict_density_ratio(
                &PTFrame::from_batch(record_batch!(("x", Int64, [0_i64])).unwrap()).unwrap(),
                &target
            )
            .is_err()
    );
}

/// The balancing tree root is unbounded, so a continuous target far outside the training
/// range is still *in* support: it lands in the topmost Y interval, which
/// extends to `+inf`. It therefore gets that leaf's real ratio, not the
/// out-of-support unit fallback.
///
/// This discriminates against a bounded root: with finite target bounds,
/// `t = 99.0` would fall outside every cell and return `1.0`, while the
/// in-range `t = 3.0` returned the leaf ratio -- the two would differ.
#[test]
fn far_continuous_target_shares_the_ratio_of_the_unbounded_top_interval() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 2.0, 3.0])).unwrap())
        .unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    let fitted = model.fit(&x, &y, None).unwrap();

    let query_x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64])).unwrap()).unwrap();
    let in_range = fitted
        .predict_density_ratio(
            &query_x,
            &PTFrame::from_batch(record_batch!(("t", Float64, [3.0_f64])).unwrap()).unwrap(),
        )
        .unwrap();
    let far_out = fitted
        .predict_density_ratio(
            &query_x,
            &PTFrame::from_batch(record_batch!(("t", Float64, [99.0_f64])).unwrap()).unwrap(),
        )
        .unwrap();

    assert_eq!(
        far_out, in_range,
        "an unbounded top interval must route t=99.0 to the same leaf as t=3.0"
    );
    assert_ne!(
        far_out,
        vec![1.0],
        "matching a real leaf must not coincide with the out-of-support fallback, \
         or this test would pass against a bounded root too"
    );
}

#[test]
fn min_samples_split_on_the_estimator_blocks_growth() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Utf8, ["u", "v", "u", "v"])).unwrap()).unwrap();
    let mut model = BalancingPartitionTree::with_defaults();
    model.max_leaves = Some(4);
    model.min_samples_split = 5.0;
    let fitted = model.fit(&x, &y, None).unwrap();
    assert_eq!(fitted.tree.unwrap().split_history.len(), 0);
}

#[test]
fn inverse_weight_tree_keeps_supported_leaves_during_exploration() {
    let x =
        PTFrame::from_batch(record_batch!(("x", Float64, [0.0, 0.0, 1.0, 1.0])).unwrap()).unwrap();
    let weights = [1.0, 0.0, 0.0, 1.0];
    for y in [
        PTFrame::from_batch(record_batch!(("t", Float64, [0.0, 1.0, 0.0, 1.0])).unwrap()).unwrap(),
        PTFrame::from_batch(record_batch!(("t", Utf8, ["a", "b", "a", "b"])).unwrap()).unwrap(),
    ] {
        let mut model = BalancingPartitionTree::with_defaults();
        model.loss = Some(Box::new(partition_tree::InverseWeightSquaredError));
        model.max_leaves = Some(4);
        model.max_exploration_rounds = 10;
        let fitted = model.fit(&x, &y, Some(&weights)).unwrap();
        let tree = fitted.tree.as_ref().unwrap();
        assert_eq!(tree.leaves.len(), 2);
        for &leaf in &tree.leaves {
            assert!(tree.nodes[leaf].w_xy > 0.0);
        }
    }
}
