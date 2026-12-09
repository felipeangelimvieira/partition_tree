use arrow_array::{ArrayRef, Float64Array, record_batch};
use estimators::PTFrame;
use estimators::api::{Estimator, PredictError};
use partition_tree::conf::target_name;
use partition_tree::dataset_view::NativeDataset;
use partition_tree::rules::ContinuousInterval;
use partition_tree::{BalancingPartitionForest, BalancingPartitionTree, DatasetView};
use std::sync::Arc;

#[test]
fn bootstrap_members_share_one_prediction_reference_measure() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 0, 1, 1, 1, 1, 1])).unwrap())
        .unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 0, 1, 0, 1, 1, 1, 1])).unwrap())
        .unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 5;
    forest.row_subsampling_per_tree = Some(0.75);
    forest.max_leaves = Some(4);
    forest.seed = Some(7);
    let fitted = forest.fit(&x, &y, None).unwrap();

    for reference in fitted.references.as_ref().unwrap() {
        assert_eq!(reference.total_weight, 8.0);
        assert!((reference.nodes[0].mass - 1.0).abs() < 1e-12);
    }
    for dist in fitted.predict_proba(&x).unwrap() {
        assert!((dist.reference_integral() - 1.0).abs() < 1e-12);
    }
    assert_eq!(fitted.n_trees(), 5);
}

#[test]
fn forest_mi_is_mean_log_ensemble_ratio_on_training_pairs() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 0, 1, 1, 1, 1, 1])).unwrap())
        .unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 0, 1, 0, 1, 1, 1, 1])).unwrap())
        .unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 5;
    forest.max_leaves = Some(4);
    forest.row_subsampling_per_tree = Some(0.75);
    forest.seed = Some(7);
    let fitted = forest.fit(&x, &y, None).unwrap();
    let ratios = fitted.predict_density_ratio(&x, &y).unwrap();
    let expected = ratios.iter().map(|ratio| ratio.ln()).sum::<f64>() / ratios.len() as f64;
    assert!((fitted.mutual_information().unwrap() - expected).abs() < 1e-12);

    let mean_member_mi = fitted
        .trees
        .as_ref()
        .unwrap()
        .iter()
        .map(|tree| {
            let root = tree.root();
            tree.leaf_nodes()
                .into_iter()
                .filter(|node| node.w_xy > 0.0 && node.w_x > 0.0 && node.w_y > 0.0)
                .map(|node| {
                    let p_xy = node.w_xy / root.w_xy;
                    let p_x = node.w_x / root.w_x;
                    let p_y = node.w_y / root.w_y;
                    p_xy * (p_xy / (p_x * p_y)).ln()
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        / fitted.n_trees() as f64;
    assert!((expected - mean_member_mi).abs() > 1e-6);
}

#[test]
fn forest_mi_uses_training_sample_weights() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 0, 1, 1, 1, 1, 1])).unwrap())
        .unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 0, 1, 0, 1, 1, 1, 1])).unwrap())
        .unwrap();
    let weight_values = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let weights = weight_values;
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 5;
    forest.max_leaves = Some(4);
    forest.row_subsampling_per_tree = Some(0.75);
    forest.seed = Some(7);
    let fitted = forest.fit(&x, &y, Some(&weights)).unwrap();
    let ratios = fitted.predict_density_ratio(&x, &y).unwrap();
    let total_weight = weight_values.iter().sum::<f64>();
    let weighted_expected = ratios
        .iter()
        .zip(weight_values)
        .map(|(ratio, weight)| weight * ratio.ln())
        .sum::<f64>()
        / total_weight;
    let unweighted = ratios.iter().map(|ratio| ratio.ln()).sum::<f64>() / ratios.len() as f64;

    assert!((weighted_expected - unweighted).abs() > 1e-6);
    assert!((fitted.mutual_information().unwrap() - weighted_expected).abs() < 1e-12);
}

#[test]
fn forest_mi_ignores_unsupported_zero_weight_training_pairs() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 1, 0, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
    let weights = [1.0, 1.0, 0.0, 0.0];
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 2;
    forest.max_leaves = Some(4);
    forest.seed = Some(7);

    let fitted = forest.fit(&x, &y, Some(&weights)).unwrap();
    let ratios = fitted.predict_density_ratio(&x, &y).unwrap();

    assert!(ratios[0].is_finite() && ratios[0] > 0.0);
    assert!(ratios[1].is_finite() && ratios[1] > 0.0);
    assert!(ratios[2] <= 0.0 || !ratios[2].is_finite());
    assert!(ratios[3] <= 0.0 || !ratios[3].is_finite());
    let expected = (ratios[0].ln() + ratios[1].ln()) / 2.0;
    assert!((fitted.mutual_information().unwrap() - expected).abs() < 1e-12);
}

#[test]
fn forest_mi_does_not_predict_unsupported_zero_weight_feature_rows() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 0, 1])).unwrap()).unwrap();
    let weights = [1.0, 1.0, 0.0, 0.0];
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 2;
    forest.max_leaves = Some(4);
    forest.seed = Some(7);

    let fitted = forest.fit(&x, &y, Some(&weights)).unwrap();

    assert!(fitted.mutual_information().unwrap().abs() < 1e-12);
}

#[test]
fn parallel_members_preserve_member_index_seed_order() {
    let x = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(
            (0..24).map(f64::from).collect::<Vec<_>>(),
        )) as ArrayRef,
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "t",
        Arc::new(Float64Array::from(
            (0..24)
                .map(|index| ((index * 7) % 24) as f64)
                .collect::<Vec<_>>(),
        )) as ArrayRef,
    )])
    .unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 4;
    forest.row_subsampling_per_tree = Some(0.75);
    forest.max_leaves = Some(4);
    forest.x_max_bins = Some(3);
    forest.y_max_bins = Some(4);
    forest.seed = Some(11);
    let fitted = forest.fit(&x, &y, None).unwrap();

    for (member_index, forest_tree) in fitted.trees.as_ref().unwrap().iter().enumerate() {
        let mut tree = BalancingPartitionTree::with_defaults();
        tree.row_subsampling_per_tree = forest.row_subsampling_per_tree;
        tree.max_leaves = forest.max_leaves;
        tree.x_max_bins = forest.x_max_bins;
        tree.y_max_bins = forest.y_max_bins;
        tree.seed = Some((11 + member_index) as u64);
        let fitted_tree = tree.fit(&x, &y, None).unwrap();
        assert_eq!(
            bincode::serialize(forest_tree).unwrap(),
            bincode::serialize(fitted_tree.tree.as_ref().unwrap()).unwrap()
        );
    }
}

#[test]
fn one_member_forest_matches_tree_in_all_four_numeric_modes() {
    let x = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(
            (0..18).map(f64::from).collect::<Vec<_>>(),
        )) as ArrayRef,
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "t",
        Arc::new(Float64Array::from(
            (0..18)
                .map(|index| ((index * 7) % 18) as f64)
                .collect::<Vec<_>>(),
        )) as ArrayRef,
    )])
    .unwrap();

    for (x_max_bins, y_max_bins) in [
        (None, None),
        (Some(3), None),
        (None, Some(3)),
        (Some(3), Some(4)),
    ] {
        let mut forest = BalancingPartitionForest::with_defaults();
        forest.n_estimators = 1;
        forest.max_leaves = Some(7);
        forest.max_exploration_rounds = 6;
        forest.x_max_bins = x_max_bins;
        forest.y_max_bins = y_max_bins;
        forest.seed = Some(41);
        let fitted_forest = forest.fit(&x, &y, None).unwrap();

        let mut tree = BalancingPartitionTree::with_defaults();
        tree.max_leaves = forest.max_leaves;
        tree.max_exploration_rounds = forest.max_exploration_rounds;
        tree.x_max_bins = x_max_bins;
        tree.y_max_bins = y_max_bins;
        tree.seed = forest.seed.map(u64::try_from).transpose().unwrap();
        let fitted_tree = tree.fit(&x, &y, None).unwrap();

        assert_eq!(
            bincode::serialize(&fitted_forest.trees.as_ref().unwrap()[0]).unwrap(),
            bincode::serialize(fitted_tree.tree.as_ref().unwrap()).unwrap(),
        );
    }
}

#[test]
fn zero_mass_bootstrap_member_fails_during_fit() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 1, 2, 3])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 2.0, 3.0])).unwrap())
        .unwrap();
    let weights = [0.0, 0.0, 0.0, 1.0];
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 64;
    forest.max_leaves = Some(2);
    forest.row_subsampling_per_tree = Some(0.25);
    forest.seed = Some(0);

    let error = match forest.fit(&x, &y, Some(&weights)) {
        Ok(_) => panic!("fixture must include a zero-mass bootstrap member"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("bootstrap sample"));
}

#[test]
fn prediction_schema_checks_match_the_tree_contract() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 10.0, 11.0])).unwrap())
        .unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 2;
    forest.max_leaves = Some(4);
    let fitted = forest.fit(&x, &y, None).unwrap();

    assert!(
        fitted
            .predict_proba(
                &PTFrame::from_batch(record_batch!(("other", Int64, [0_i64])).unwrap()).unwrap()
            )
            .is_err()
    );
    assert!(
        fitted
            .predict_proba(
                &PTFrame::from_batch(
                    record_batch!(("x", Int64, [0_i64]), ("extra", Boolean, [true])).unwrap()
                )
                .unwrap()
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
fn fitted_forest_round_trips_and_supports_forest_apis() {
    let x =
        PTFrame::from_batch(record_batch!(("signal", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0, 10.0, 11.0])).unwrap())
        .unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 3;
    forest.max_leaves = Some(4);
    forest.x_max_bins = Some(3);
    forest.y_max_bins = Some(3);
    forest.seed = Some(5);
    let fitted = forest.fit(&x, &y, None).unwrap();
    let expected_ratios = fitted.predict_density_ratio(&x, &y).unwrap();

    assert_eq!(fitted.predict_trees_proba(&x).unwrap().len(), 3);
    assert_eq!(fitted.apply_x(&x).unwrap().len(), 3);
    assert_eq!(fitted.predict(&x).unwrap().height(), x.height());
    let importances = fitted.feature_importances(true).unwrap();
    assert!(
        importances
            .values()
            .all(|gain| gain.is_finite() && *gain >= 0.0)
    );
    if !importances.is_empty() {
        assert!((importances.values().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    let bytes = bincode::serialize(&fitted).unwrap();
    let restored: BalancingPartitionForest = bincode::deserialize(&bytes).unwrap();
    assert_eq!(restored.x_max_bins, Some(3));
    assert_eq!(restored.y_max_bins, Some(3));
    assert_eq!(
        restored.predict_density_ratio(&x, &y).unwrap(),
        expected_ratios
    );
}

#[test]
fn forest_histogram_limits_default_to_256_and_survive_bincode() {
    let mut model = BalancingPartitionForest::with_defaults();
    assert_eq!(model.x_max_bins, Some(256));
    assert_eq!(model.y_max_bins, Some(256));
    model.x_max_bins = Some(23);
    model.y_max_bins = Some(29);

    let bytes = bincode::serialize(&model).unwrap();
    let restored: BalancingPartitionForest = bincode::deserialize(&bytes).unwrap();
    assert_eq!(restored.x_max_bins, Some(23));
    assert_eq!(restored.y_max_bins, Some(29));
}

#[test]
fn per_tree_density_ratios_preserve_member_and_aligned_row_order() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 3;
    forest.max_leaves = Some(4);
    forest.seed = Some(5);
    let fitted = forest.fit(&x, &y, None).unwrap();

    let ratios = fitted.predict_trees_density_ratio(&x, &y).unwrap();
    let distributions = fitted.predict_trees_proba(&x).unwrap();
    let prefixed_y =
        PTFrame::from_batch(record_batch!((target_name("t"), Int64, [0_i64, 1, 1, 0])).unwrap())
            .unwrap();
    let target_dataset = NativeDataset::presorted(&prefixed_y, &Default::default()).unwrap();
    let target_columns = target_dataset.target_columns();

    assert_eq!(ratios.len(), fitted.n_trees());
    assert_eq!(ratios.len(), distributions.len());
    for (member_ratios, member_distributions) in ratios.iter().zip(&distributions) {
        assert_eq!(member_ratios.len(), x.height());
        assert_eq!(member_ratios.len(), member_distributions.len());
        for (row_index, (ratio, distribution)) in
            member_ratios.iter().zip(member_distributions).enumerate()
        {
            let expected = distribution.density_ratio(&target_columns, &[row_index])[0];
            assert!((ratio - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn forest_direct_pair_ratios_equal_piecewise_ensemble_evaluation() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 0, 1, 1, 1, 2, 2])).unwrap())
        .unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 2, 0, 1, 2, 0, 2])).unwrap())
        .unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 5;
    forest.max_leaves = Some(7);
    forest.row_subsampling_per_tree = Some(0.75);
    forest.seed = Some(17);
    let mut fitted = forest.fit(&x, &y, None).unwrap();

    // A non-unit member normalizer exercises the direct accumulation of all
    // reachable leaves rather than only the usual fitted normalization.
    let first_tree = fitted.trees.as_mut().unwrap().first_mut().unwrap();
    let first_leaf = first_tree.leaves[0];
    first_tree.nodes[first_leaf].w_xy *= 0.5;

    let distributions = fitted.predict_proba(&x).unwrap();
    let prefixed_y = PTFrame::from_batch(
        record_batch!((target_name("t"), Int64, [0_i64, 1, 2, 0, 1, 2, 0, 2])).unwrap(),
    )
    .unwrap();
    let target_dataset = NativeDataset::presorted(&prefixed_y, &Default::default()).unwrap();
    let target_columns = target_dataset.target_columns();
    let expected: Vec<f64> = distributions
        .iter()
        .enumerate()
        .map(|(row_idx, distribution)| distribution.density_ratio(&target_columns, &[row_idx])[0])
        .collect();
    let actual = fitted.predict_density_ratio(&x, &y).unwrap();

    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12);
    }
}

#[test]
fn forest_direct_pair_ratios_preserve_matching_overflow_from_piecewise_ensemble() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Float64, [0.0_f64, 1.0])).unwrap()).unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 1;
    forest.max_leaves = Some(2);
    forest.max_exploration_rounds = 2;
    let mut fitted = forest.fit(&x, &y, None).unwrap();

    let tree = &mut fitted.trees.as_mut().unwrap()[0];
    assert_eq!(tree.leaves.len(), 2);
    let reference = &mut fitted.references.as_mut().unwrap()[0];
    for &leaf in &tree.leaves {
        tree.nodes[leaf].w_xy = tree.nodes[leaf].w_x;
        tree.nodes[leaf].cell.set_rule(
            target_name("t"),
            Box::new(ContinuousInterval::new(
                f64::NEG_INFINITY,
                f64::INFINITY,
                true,
                true,
                None,
                true,
            )),
        );
        reference.nodes[leaf].mass = 3e-309;
    }

    let query_x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64])).unwrap()).unwrap();
    let query_y = PTFrame::from_batch(record_batch!(("t", Float64, [0.5_f64])).unwrap()).unwrap();
    let distributions = fitted.predict_proba(&query_x).unwrap();
    let prefixed_y =
        PTFrame::from_batch(record_batch!((target_name("t"), Float64, [0.5_f64])).unwrap())
            .unwrap();
    let target_dataset = NativeDataset::presorted(&prefixed_y, &Default::default()).unwrap();
    let target_columns = target_dataset.target_columns();
    let expected = distributions[0].density_ratio(&target_columns, &[0])[0];
    assert!(expected.is_infinite() && expected.is_sign_positive());

    let actual = fitted.predict_density_ratio(&query_x, &query_y).unwrap();
    assert!(actual[0].is_infinite() && actual[0].is_sign_positive());
}

#[test]
fn forest_member_pair_prediction_validates_target_before_model_cells() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 3;
    forest.max_leaves = Some(4);
    let mut fitted = forest.fit(&x, &y, None).unwrap();
    for (tree, reference) in fitted
        .trees
        .as_ref()
        .unwrap()
        .iter()
        .zip(fitted.references.as_mut().unwrap())
    {
        for &leaf in &tree.leaves {
            reference.nodes[leaf].mass = f64::NAN;
        }
    }
    let invalid_target =
        PTFrame::from_batch(record_batch!(("wrong", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();

    let actual = fitted
        .predict_trees_density_ratio(&x, &invalid_target)
        .unwrap_err();
    assert!(matches!(&actual, PredictError::InvalidInput(_)));
}

#[test]
fn forest_pair_predictions_reject_invalid_model_cells_with_valid_target() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 3;
    forest.max_leaves = Some(4);
    let mut fitted = forest.fit(&x, &y, None).unwrap();
    for (tree, reference) in fitted
        .trees
        .as_ref()
        .unwrap()
        .iter()
        .zip(fitted.references.as_mut().unwrap())
    {
        for &leaf in &tree.leaves {
            reference.nodes[leaf].mass = f64::NAN;
        }
    }

    let member_error = fitted.predict_trees_density_ratio(&x, &y).unwrap_err();
    let ensemble_error = fitted.predict_density_ratio(&x, &y).unwrap_err();

    assert!(matches!(&member_error, PredictError::Numerical(_)));
    assert!(matches!(&ensemble_error, PredictError::Numerical(_)));
}

#[test]
fn forest_pair_prediction_validates_target_before_ensemble_cells() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 3;
    forest.max_leaves = Some(4);
    let mut fitted = forest.fit(&x, &y, None).unwrap();
    let smallest_subnormal = f64::from_bits(1);
    for (tree, reference) in fitted
        .trees
        .as_ref()
        .unwrap()
        .iter()
        .zip(fitted.references.as_mut().unwrap())
    {
        for &leaf in &tree.leaves {
            reference.nodes[leaf].mass = smallest_subnormal;
        }
    }
    let invalid_target =
        PTFrame::from_batch(record_batch!(("wrong", Int64, [0_i64, 1, 1, 0])).unwrap()).unwrap();

    let actual = fitted
        .predict_density_ratio(&x, &invalid_target)
        .unwrap_err();
    assert!(matches!(&actual, PredictError::InvalidInput(_)));
}

#[test]
fn forest_unknown_categorical_targets_use_unit_ratio_for_every_member() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("t", Utf8, ["a", "b", "b", "a"])).unwrap()).unwrap();
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 3;
    forest.max_leaves = Some(4);
    forest.seed = Some(23);
    let fitted = forest.fit(&x, &y, None).unwrap();

    let unknown_y = PTFrame::from_batch(
        record_batch!(("t", Utf8, ["unseen", "unseen", "unseen", "unseen"])).unwrap(),
    )
    .unwrap();
    assert_eq!(
        fitted.predict_density_ratio(&x, &unknown_y).unwrap(),
        vec![1.0; x.height()]
    );
    assert_eq!(
        fitted.predict_trees_density_ratio(&x, &unknown_y).unwrap(),
        vec![vec![1.0; x.height()]; fitted.n_trees()]
    );
}

#[test]
fn forest_gives_unit_ratios_to_undetermined_leaves_and_rows_without_joint_mass() {
    let x =
        PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1, 0, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(
        record_batch!(("t", Float64, [0.0_f64, 1.0, 1.0, 0.0, 0.0, 1.0])).unwrap(),
    )
    .unwrap();
    let prefixed_y = PTFrame::from_batch(
        record_batch!((
            target_name("t"),
            Float64,
            [0.0_f64, 1.0, 1.0, 0.0, 0.0, 1.0]
        ))
        .unwrap(),
    )
    .unwrap();
    let xy = PTFrame::from_batch(
        record_batch!(
            ("x", Int64, [0_i64, 0, 1, 1, 0, 1]),
            (
                target_name("t"),
                Float64,
                [0.0_f64, 1.0, 1.0, 0.0, 0.0, 1.0]
            )
        )
        .unwrap(),
    )
    .unwrap();
    let target_dataset = NativeDataset::presorted(&prefixed_y, &Default::default()).unwrap();
    let target_columns = target_dataset.target_columns();
    let fit = || {
        let mut forest = BalancingPartitionForest::with_defaults();
        forest.n_estimators = 2;
        forest.max_leaves = Some(4);
        forest.seed = Some(3);
        forest.fit(&x, &y, None).unwrap()
    };
    let check = |fitted: &BalancingPartitionForest| {
        let distributions = fitted.predict_proba(&x).unwrap();
        let actual = fitted.predict_density_ratio(&x, &y).unwrap();
        for (row_idx, distribution) in distributions.iter().enumerate() {
            assert!((distribution.reference_integral() - 1.0).abs() < 1e-12);
            let expected = distribution.density_ratio(&target_columns, &[row_idx])[0];
            assert!((actual[row_idx] - expected).abs() < 1e-12);
        }
        actual
    };

    for zero_w_x in [true, false] {
        let mut fitted = fit();
        for tree in fitted.trees.as_mut().unwrap() {
            let leaf = tree
                .predict_leaves_xy(&NativeDataset::presorted(&xy, &Default::default()).unwrap())[0]
                [0];
            let node = &mut tree.nodes[leaf];
            node.w_xy = 0.0;
            if zero_w_x {
                node.w_x = 0.0;
            } else {
                node.w_y = 0.0;
            }
        }
        assert_eq!(check(&fitted)[0], 1.0);
    }

    let mut fitted = fit();
    for tree in fitted.trees.as_mut().unwrap() {
        for leaf in tree
            .predict_leaves_x(&NativeDataset::presorted(&x, &Default::default()).unwrap())[0]
            .clone()
        {
            tree.nodes[leaf].w_xy = 0.0;
        }
    }
    let ratios = check(&fitted);
    assert_eq!(&ratios[..2], &[1.0, 1.0]);
}
