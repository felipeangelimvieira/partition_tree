#[path = "support/flow_frame.rs"]
mod flow_frame;
use arrow_array::cast::AsArray;
use flow_frame::floats;
use partition_tree::conf::target_name;
use partition_tree::{PTFrame, PredictDistribution};
use std::panic::{AssertUnwindSafe, catch_unwind};

use partition_tree::api::{FitError, PredictError};
use partition_tree::cell::Cell;
use partition_tree::flow::{
    BaseCdfKind, FlowLayer, FlowPartitionTree, FlowSplitGainMode, ValidationCriterion,
};
use partition_tree::parallelism::WorkerBudget;
use partition_tree::rules::ContinuousInterval;
use partition_tree::split_result::SplitKind;
use partition_tree::{FittedNode, Tree};

use serde::Serialize;

fn nonlinear_flow_data(n: usize, seed: u64) -> (PTFrame, PTFrame) {
    let mut state = seed
        .wrapping_mul(2862933555777941757)
        .wrapping_add(3037000493);
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    let mut x0 = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut outcomes = Vec::with_capacity(n);
    for _ in 0..n {
        let a = 2.0 * next() - 1.0;
        let b = 2.0 * next() - 1.0;
        let noise = (next() - 0.5) * (0.15 + 0.8 * a.abs());
        x0.push(a);
        x1.push(b);
        outcomes.push(1.5 * a + 0.9 * b * b + 0.4 * (3.0 * a).sin() + noise);
    }
    (
        PTFrame::from_columns([("x0", floats(x0)), ("x1", floats(x1))]).unwrap(),
        PTFrame::from_columns([("y", floats(outcomes))]).unwrap(),
    )
}

#[test]
fn conditional_affine_queries_use_the_original_outcome_scale() {
    let x = PTFrame::from_columns([("x", floats([0.0, 1.0]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats([-2.0, 2.0]))]).unwrap();
    let mut model = FlowPartitionTree {
        n_rounds: 1,
        n_members: 1,
        max_depth: 0,
        base_cdf_kind: BaseCdfKind::Affine,
        boundaries_expansion_factor: 0.0,
        validation_fraction: Some(0.0),
        early_stopping_rounds: None,
        ..Default::default()
    };
    model.fit_frames(&x, &y).unwrap();
    let law = model.predict_distribution(&x).unwrap();
    let probes = PTFrame::from_columns([("y", floats([-9.0, 0.0]))]).unwrap();
    let cdf = law.cdf(&probes).unwrap();
    assert_eq!(cdf[0], 0.0);
    assert!((cdf[1] - 0.5).abs() < f64::EPSILON);
    let density = model.predict_density(&x, &probes).unwrap();
    assert_eq!(law.density(&probes).unwrap(), density);
    assert_eq!(density, [0.0, 0.25]);
    assert_eq!(law.quantile(&[0.0, 1.0]).unwrap().batch(), y.batch());
}

fn categorical_flow_data(n: usize) -> (PTFrame, PTFrame) {
    let labels = [
        "amber", "blue", "coral", "denim", "ecru", "fawn", "green", "hazel",
    ];
    let category_values = (0..n)
        .map(|row| labels[(row * 5 + row / labels.len()) % labels.len()])
        .collect::<Vec<_>>();
    let category = std::sync::Arc::new(arrow_array::StringArray::from(category_values))
        as arrow_array::ArrayRef;
    let outcomes = (0..n)
        .map(|row| {
            let category = (row * 5 + row / labels.len()) % labels.len();
            category as f64 + 0.05 * ((row % 7) as f64 - 3.0)
        })
        .collect::<Vec<_>>();
    (
        PTFrame::from_columns([("category", category)]).unwrap(),
        PTFrame::from_columns([("y", floats(outcomes))]).unwrap(),
    )
}

fn canonical_bytes(value: &(impl Serialize + ?Sized)) -> Vec<u8> {
    serde_json::to_vec(&serde_json::to_value(value).unwrap()).unwrap()
}

fn member_layer_bytes(estimator: &FlowPartitionTree) -> Vec<Vec<u8>> {
    estimator
        .members
        .iter()
        .map(|member| canonical_bytes(&member.layers))
        .collect()
}

fn first_y_threshold(layer: &FlowLayer) -> f64 {
    let split = layer
        .tree
        .split_history
        .iter()
        .find(|split| split.split_kind == SplitKind::YSplit)
        .expect("fixture must produce a Y split");
    layer.tree.nodes[split.left_child_index]
        .cell
        .get_rule(&target_name("u"))
        .expect("Y-split left child must constrain target__u")
        .as_any()
        .downcast_ref::<ContinuousInterval>()
        .expect("flow target must use a continuous interval")
        .high
}

fn one_member(estimator: &FlowPartitionTree, member: usize) -> FlowPartitionTree {
    let mut singleton = estimator.clone();
    singleton.members = vec![estimator.members[member].clone()];
    singleton
}

fn predicted_means(estimator: &FlowPartitionTree, query: &PTFrame) -> Vec<f64> {
    estimator
        .predict(query)
        .unwrap()
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .iter()
        .map(Option::unwrap)
        .collect()
}

#[test]
fn fitted_ensemble_predictions_form_one_coherent_mixture_law() {
    let (x, y) = nonlinear_flow_data(240, 73);
    let mut estimator = FlowPartitionTree {
        n_rounds: 5,
        n_members: 5,
        base_cdf_kind: BaseCdfKind::Affine,
        learning_rate: 0.6.into(),
        max_depth: 2,
        max_leaves: 4,
        min_samples_xy: 3.0,
        min_samples_x: 3.0,
        seed: Some(79),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    let query = PTFrame::from_columns([
        ("x0", floats([-0.8, 0.0, 0.8])),
        ("x1", floats([0.2, -0.2, 0.6])),
    ])
    .unwrap();

    for (&x0, &x1) in [-0.8, 0.0, 0.8].iter().zip([0.2, -0.2, 0.6].iter()) {
        let outcomes = [-6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0];
        let repeated_query = PTFrame::from_columns([
            ("x0", floats(vec![x0; outcomes.len()])),
            ("x1", floats(vec![x1; outcomes.len()])),
        ])
        .unwrap();
        let cdf = estimator.predict_cdf(&repeated_query, &outcomes).unwrap();
        assert!(
            cdf.iter().all(|value| (0.0..=1.0).contains(value)),
            "CDF left [0, 1]: {cdf:?}"
        );
        assert!(
            cdf.windows(2).all(|window| window[0] <= window[1]),
            "CDF is not monotone: {cdf:?}"
        );
    }

    for alpha in [0.05, 0.25, 0.5, 0.75, 0.95] {
        let quantiles = estimator.predict_quantiles(&query, &[alpha]).unwrap();
        let outcomes = quantiles.iter().map(|row| row[0]).collect::<Vec<_>>();
        let recovered = estimator.predict_cdf(&query, &outcomes).unwrap();
        assert!(
            recovered.iter().all(|value| (*value - alpha).abs() < 1e-9),
            "CDF/quantile inversion failed at {alpha}: {recovered:?}"
        );
    }

    for distribution in estimator.predict_density_grid(&query).unwrap() {
        let mass: f64 = distribution
            .pdf_segments()
            .iter()
            .map(|(density, low, high)| density * (high - low))
            .sum();
        assert!((mass - 1.0).abs() < 1e-12, "density mass {mass}");
    }

    let ensemble_means = predicted_means(&estimator, &query);
    let comparison_outcomes = [-1.0, 0.25, 1.5];
    let ensemble_cdf = estimator.predict_cdf(&query, &comparison_outcomes).unwrap();
    let member_cdfs = (0..estimator.n_members())
        .map(|member| {
            one_member(&estimator, member)
                .predict_cdf(&query, &comparison_outcomes)
                .unwrap()
        })
        .collect::<Vec<_>>();
    let member_means = (0..estimator.n_members())
        .map(|member| predicted_means(&one_member(&estimator, member), &query))
        .collect::<Vec<_>>();
    for row in 0..query.height() {
        let expected_cdf =
            member_cdfs.iter().map(|cdf| cdf[row]).sum::<f64>() / member_cdfs.len() as f64;
        assert!(
            (ensemble_cdf[row] - expected_cdf).abs() < 1e-12,
            "row {row}: fitted ensemble CDF {} != member CDF average {expected_cdf}",
            ensemble_cdf[row]
        );
        let expected =
            member_means.iter().map(|means| means[row]).sum::<f64>() / member_means.len() as f64;
        assert!(
            (ensemble_means[row] - expected).abs() < 1e-9,
            "row {row}: ensemble mean {} != member mean average {expected}",
            ensemble_means[row]
        );
    }
}

#[test]
fn five_members_fit_exactly_five_ordered_complete_paths() {
    let (x, y) = nonlinear_flow_data(180, 19);
    let mut estimator = FlowPartitionTree {
        n_rounds: 3,
        n_members: 5,
        seed: Some(31),
        ..Default::default()
    };

    estimator.fit_frames(&x, &y).unwrap();

    assert_eq!(estimator.n_members(), 5);

    assert_eq!(estimator.member_layer_counts(), vec![3; 5]);
    assert_eq!(
        estimator
            .members
            .iter()
            .map(|member| member.layers.len())
            .sum::<usize>(),
        estimator.n_members() * estimator.n_rounds,
        "without early stopping, every member must retain exactly n_rounds layers"
    );
}

#[test]
fn seventeen_members_fit_anchor_and_random_pair_paths() {
    let (x, y) = nonlinear_flow_data(180, 211);
    let mut estimator = FlowPartitionTree {
        n_rounds: 2,
        n_members: 17,
        seed: Some(223),
        ..Default::default()
    };

    estimator.fit_frames(&x, &y).unwrap();

    assert_eq!(estimator.n_members(), 17);
    assert_eq!(estimator.member_layer_counts(), vec![2; 17]);
}

#[test]
fn n_exhaustive_members_selects_which_members_use_random_pairs() {
    let (x, y) = nonlinear_flow_data(180, 211);
    let fit = |n_exhaustive_members, member_pair_budget| {
        let mut estimator = FlowPartitionTree {
            n_rounds: 2,
            n_members: 3,
            n_exhaustive_members,
            member_pair_budget,
            seed: Some(223),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        member_layer_bytes(&estimator)
    };

    let leading_block = fit(2, Some(32));
    assert_eq!(
        leading_block[0], leading_block[1],
        "exhaustive members share one deterministic trajectory without subsampling"
    );
    assert_ne!(leading_block[1], leading_block[2]);

    let default_block = fit(1, Some(32));
    assert_ne!(
        fit(0, Some(32))[0],
        default_block[0],
        "a zero-wide exhaustive block makes member zero a random-pair member"
    );
    assert_eq!(fit(3, Some(32)), fit(0, None));

    let mut oversized = FlowPartitionTree {
        n_members: 2,
        n_exhaustive_members: 3,
        ..Default::default()
    };
    assert!(matches!(
        oversized.fit_frames(&x, &y),
        Err(FitError::InvalidInput(_))
    ));
}

#[test]
fn fitted_random_pair_ensemble_bincode_round_trip_preserves_diagnostics_and_cdf() {
    let (x, y) = nonlinear_flow_data(180, 71);
    let mut estimator = FlowPartitionTree {
        n_rounds: 3,
        n_members: 3,
        seed: Some(73),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    let query = PTFrame::from_columns([
        ("x0", floats([-0.75, 0.0, 0.75])),
        ("x1", floats([0.5, -0.25, 0.25])),
    ])
    .unwrap();
    let ys = [-2.0, 0.0, 2.0];

    let bytes = bincode::serialize(&estimator).unwrap();
    let restored: FlowPartitionTree = bincode::deserialize(&bytes).unwrap();

    assert_eq!(
        restored.member_layer_counts(),
        estimator.member_layer_counts()
    );
    assert_eq!(
        restored.predict_cdf(&query, &ys).unwrap(),
        estimator.predict_cdf(&query, &ys).unwrap()
    );
}

#[test]
fn nonfinite_training_outcomes_return_typed_errors_for_every_base_without_panicking() {
    let x = PTFrame::from_columns([(
        "x0",
        floats((0..32).map(|row| row as f64).collect::<Vec<_>>()),
    )])
    .unwrap();

    for base_cdf_kind in [
        BaseCdfKind::Marginal,
        BaseCdfKind::MarginalExpanded,
        BaseCdfKind::Affine,
    ] {
        for bad_outcome in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut outcomes = (0..32).map(|row| row as f64).collect::<Vec<_>>();
            outcomes[7] = bad_outcome;
            let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
            let mut estimator = FlowPartitionTree {
                n_rounds: 1,
                max_depth: 0,
                max_leaves: 1,
                base_cdf_kind,
                ..Default::default()
            };

            let outcome = catch_unwind(AssertUnwindSafe(|| estimator.fit_frames(&x, &y)));

            let Ok(Err(FitError::InvalidInput(message))) = outcome else {
                panic!(
                    "base {base_cdf_kind:?} accepted or panicked on non-finite training outcome {bad_outcome}: {outcome:?}"
                );
            };
            assert!(message.contains("finite"), "unexpected error: {message}");
        }
    }
}

#[test]
fn nonfinite_prediction_inputs_return_typed_errors_for_every_base_without_panicking() {
    let (x, y) = nonlinear_flow_data(64, 151);
    let query = PTFrame::from_columns([("x0", floats([0.0])), ("x1", floats([0.0]))]).unwrap();

    for base_cdf_kind in [
        BaseCdfKind::Marginal,
        BaseCdfKind::MarginalExpanded,
        BaseCdfKind::Affine,
    ] {
        let mut estimator = FlowPartitionTree {
            n_rounds: 1,
            max_depth: 0,
            max_leaves: 1,
            base_cdf_kind,
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();

        for bad_outcome in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                estimator.predict_cdf(&query, &[bad_outcome])
            }));
            assert!(
                matches!(outcome, Ok(Err(PredictError::InvalidInput(ref message))) if message.contains("finite")),
                "base {base_cdf_kind:?} accepted or panicked on CDF outcome {bad_outcome}: {outcome:?}"
            );
        }

        for bad_probability in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                estimator.predict_quantiles(&query, &[bad_probability])
            }));
            assert!(
                matches!(outcome, Ok(Err(PredictError::InvalidInput(ref message))) if message.contains("finite")),
                "base {base_cdf_kind:?} accepted or panicked on quantile probability {bad_probability}: {outcome:?}"
            );
        }
    }
}

#[test]
fn malformed_fitted_member_map_returns_numerical_instead_of_panicking() {
    let (x, y) = nonlinear_flow_data(120, 97);
    let mut estimator = FlowPartitionTree {
        n_rounds: 2,
        seed: Some(101),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    estimator.members[0].layers[0].eta = f64::NAN;
    let query = PTFrame::from_columns([("x0", floats([0.0])), ("x1", floats([0.0]))]).unwrap();

    let outcome = catch_unwind(AssertUnwindSafe(|| estimator.predict_cdf(&query, &[0.0])));

    assert!(matches!(outcome, Ok(Err(PredictError::Numerical(_)))));
}

#[test]
fn fitted_member_without_retained_layers_is_rejected_as_malformed_state() {
    let (x, y) = nonlinear_flow_data(120, 103);
    let mut estimator = FlowPartitionTree {
        n_rounds: 2,
        seed: Some(107),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    estimator.members[0].layers.clear();
    let query = PTFrame::from_columns([("x0", floats([0.0])), ("x1", floats([0.0]))]).unwrap();

    let outcome = catch_unwind(AssertUnwindSafe(|| estimator.predict_cdf(&query, &[0.0])));

    assert!(
        matches!(outcome, Ok(Err(PredictError::Numerical(ref message))) if message.contains("no retained layers")),
        "unexpected malformed-member outcome: {outcome:?}"
    );
}

#[test]
fn malformed_fitted_tree_returns_numerical_instead_of_panicking() {
    let (x, y) = nonlinear_flow_data(120, 131);
    let mut estimator = FlowPartitionTree {
        n_rounds: 2,
        seed: Some(137),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    estimator.members[0].layers[0].tree.leaves = vec![usize::MAX];
    let query = PTFrame::from_columns([("x0", floats([0.0])), ("x1", floats([0.0]))]).unwrap();

    let outcome = catch_unwind(AssertUnwindSafe(|| estimator.predict_cdf(&query, &[0.0])));

    assert!(matches!(outcome, Ok(Err(PredictError::Numerical(_)))));
}

fn three_slice_layer(first_cut: f64, second_cut: f64, masses: [f64; 3]) -> FlowLayer {
    let target_rule = |low, high| {
        Box::new(ContinuousInterval::new(
            low,
            high,
            true,
            true,
            Some((0.0, 1.0)),
            false,
        ))
    };
    let root = FittedNode {
        cell: Cell::new().with_rule(&target_name("u"), target_rule(0.0, 1.0)),
        w_xy: 1.0,
        w_x: 1.0,
        w_y: 1.0,
        depth: 0,
        parent: None,
        left_child: Some(1),
        right_child: Some(4),
        is_leaf: false,
        split_col: Some(target_name("u")),
        split_kind: Some(SplitKind::YSplit),
    };
    let left_branch = FittedNode {
        cell: Cell::new().with_rule(&target_name("u"), target_rule(0.0, second_cut)),
        w_xy: masses[0] + masses[1],
        w_x: 1.0,
        w_y: 1.0,
        depth: 1,
        parent: Some(0),
        left_child: Some(2),
        right_child: Some(3),
        is_leaf: false,
        split_col: Some(target_name("u")),
        split_kind: Some(SplitKind::YSplit),
    };
    let first = FittedNode {
        cell: Cell::new().with_rule(&target_name("u"), target_rule(0.0, first_cut)),
        w_xy: masses[0],
        w_x: 1.0,
        w_y: 1.0,
        depth: 2,
        parent: Some(1),
        left_child: None,
        right_child: None,
        is_leaf: true,
        split_col: None,
        split_kind: None,
    };
    let second = FittedNode {
        cell: Cell::new().with_rule(&target_name("u"), target_rule(first_cut, second_cut)),
        w_xy: masses[1],
        w_x: 1.0,
        w_y: 1.0,
        depth: 2,
        parent: Some(1),
        left_child: None,
        right_child: None,
        is_leaf: true,
        split_col: None,
        split_kind: None,
    };
    let third = FittedNode {
        cell: Cell::new().with_rule(&target_name("u"), target_rule(second_cut, 1.0)),
        w_xy: masses[2],
        w_x: 1.0,
        w_y: 1.0,
        depth: 1,
        parent: Some(0),
        left_child: None,
        right_child: None,
        is_leaf: true,
        split_col: None,
        split_kind: None,
    };
    FlowLayer::new(
        Tree {
            nodes: vec![root, left_branch, first, second, third],
            leaves: vec![2, 3, 4],
            split_history: Vec::new(),
        },
        1.0,
        0.0,
        0.0,
    )
}

#[test]
fn later_malformed_layer_is_caught_after_earlier_layer_map_construction() {
    let (x, y) = nonlinear_flow_data(120, 139);
    let mut estimator = FlowPartitionTree {
        n_rounds: 2,
        seed: Some(149),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    estimator.members[0].layers[0] = three_slice_layer(0.25, 0.75, [1.0, 1.0, 1.0]);
    estimator.members[0].layers[1].tree.leaves = vec![usize::MAX];
    let query = PTFrame::from_columns([("x0", floats([0.0])), ("x1", floats([0.0]))]).unwrap();

    let outcome = catch_unwind(AssertUnwindSafe(|| estimator.predict_cdf(&query, &[0.0])));

    let Ok(Err(PredictError::Numerical(message))) = outcome else {
        panic!("unexpected later-layer outcome: {outcome:?}");
    };
    assert!(
        message.contains("map construction or scalar transport panicked"),
        "expected the protected direct member boundary to trap the later layer panic, got: {message}"
    );
}

#[test]
fn random_pair_members_follow_independent_multilayer_trajectories() {
    let n_per_mode = 30_usize;
    let mut outcomes = Vec::with_capacity(2 * n_per_mode);
    for row in 0..n_per_mode {
        outcomes.push(0.1 * row as f64 / (n_per_mode - 1) as f64);
    }
    for row in 0..n_per_mode {
        outcomes.push(0.9 + 0.1 * row as f64 / (n_per_mode - 1) as f64);
    }
    let x = PTFrame::from_columns([("x0", floats(vec![0.0; outcomes.len()]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
    let mut estimator = FlowPartitionTree {
        n_rounds: 2,
        n_members: 3,
        base_cdf_kind: BaseCdfKind::Affine,
        boundaries_expansion_factor: 0.0,
        learning_rate: 0.5.into(),
        max_depth: 1,
        max_leaves: 2,
        seed: Some(47),
        ..Default::default()
    };

    estimator.fit_frames(&x, &y).unwrap();

    let negative_threshold = first_y_threshold(&estimator.members[1].layers[0]);
    let positive_threshold = first_y_threshold(&estimator.members[2].layers[0]);
    assert_ne!(
        negative_threshold.to_bits(),
        positive_threshold.to_bits(),
        "random-pair members selected the same first-layer threshold"
    );
    assert_ne!(
        canonical_bytes(&estimator.members[1].layers[1].tree),
        canonical_bytes(&estimator.members[2].layers[1].tree),
        "different first-layer random-pair splits did not create independent second-layer trees"
    );
}

#[test]
fn seeded_parallel_mixed_fits_serialize_to_identical_ordered_members() {
    for (rows, n_members, col_subsample_per_node) in [(240, 11, Some(0.5)), (6_000, 2, None)] {
        let (x, y) = nonlinear_flow_data(rows, 37);
        for leaf_smoothing_lambda in [0.0, 1.0] {
            let fit = |workers| {
                let mut estimator = FlowPartitionTree {
                    n_jobs: WorkerBudget::new(Some(workers)).unwrap(),
                    n_rounds: 5,
                    n_members,
                    row_subsampling_per_tree: Some(0.8),
                    col_subsample_per_node,
                    leaf_smoothing_lambda,
                    split_gain_mode: FlowSplitGainMode::SmoothingAware,
                    seed: Some(53),
                    ..Default::default()
                };
                estimator.fit_frames(&x, &y).unwrap();
                estimator
            };

            let first = fit(4);
            let serial = fit(1);
            let members = bincode::serialize(&first.members).unwrap();
            assert_eq!(members, bincode::serialize(&fit(4).members).unwrap());
            assert_eq!(members, bincode::serialize(&serial.members).unwrap());
            assert_eq!(first.validation_losses(), serial.validation_losses());
            assert_eq!(predicted_means(&first, &x), predicted_means(&serial, &x));

            let query = x.slice(0, 3);
            let outcomes = [-2.0, 0.0, 2.0];
            let probabilities = [0.1, 0.5, 0.9];
            let bytes = bincode::serialize(&first).unwrap();
            let restored: FlowPartitionTree = bincode::deserialize(&bytes).unwrap();

            assert_eq!(restored.member_layer_counts(), first.member_layer_counts());
            assert_eq!(restored.validation_losses(), first.validation_losses());
            assert_eq!(
                restored.predict_cdf(&query, &outcomes).unwrap(),
                first.predict_cdf(&query, &outcomes).unwrap()
            );
            assert_eq!(
                restored.predict_quantiles(&query, &probabilities).unwrap(),
                first.predict_quantiles(&query, &probabilities).unwrap()
            );
        }
    }
}

#[test]
fn categorical_x_seeded_fits_and_bincode_round_trips_are_byte_stable() {
    let (x, y) = categorical_flow_data(256);
    let fit = || {
        let mut estimator = FlowPartitionTree {
            n_rounds: 3,
            n_members: 5,
            max_depth: 4,
            max_leaves: 8,
            row_subsampling_per_tree: Some(0.8),
            seed: Some(57),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        assert!(
            estimator.members.iter().any(|member| {
                member.layers.iter().any(|layer| {
                    layer
                        .tree
                        .split_history
                        .iter()
                        .any(|split| split.col_name == "category")
                })
            }),
            "fixture must produce a categorical-X split"
        );
        estimator
    };

    let first = fit();
    let first_bytes = bincode::serialize(&first).unwrap();
    let second_bytes = bincode::serialize(&fit()).unwrap();
    assert_eq!(second_bytes, first_bytes);

    let restored: FlowPartitionTree = bincode::deserialize(&first_bytes).unwrap();
    let reserialized = bincode::serialize(&restored).unwrap();
    assert_eq!(reserialized, first_bytes);
}

#[test]
fn members_keep_local_early_stopping_histories() {
    let (x, y) = nonlinear_flow_data(240, 41);
    let mut estimator = FlowPartitionTree {
        n_rounds: 25,
        n_members: 9,
        learning_rate: partition_tree::learning_rate::LearningRateSchedule::Cosine {
            initial: 0.8,
            final_rate: 0.2,
        },
        max_depth: 2,
        max_leaves: 4,
        min_samples_xy: 4.0,
        min_samples_x: 4.0,
        validation_fraction: Some(0.2),
        early_stopping_rounds: Some(2),
        seed: Some(59),
        ..Default::default()
    };

    estimator.fit_frames(&x, &y).unwrap();

    let counts = estimator.member_layer_counts();
    assert!(
        counts.windows(2).any(|pair| pair[0] != pair[1]),
        "fixture did not expose memberwise early stopping: {counts:?}"
    );
    assert!(
        counts
            .iter()
            .zip(estimator.validation_losses())
            .all(|(&count, losses)| losses.len() == (count + 2).min(estimator.n_rounds))
    );

    let mut refitted = estimator.clone();
    refitted.refit = true;
    refitted.fit_frames(&x, &y).unwrap();
    assert_eq!(refitted.validation_losses(), estimator.validation_losses());
    assert_eq!(refitted.member_layer_counts(), counts);

    let mut full = estimator.clone();
    full.validation_fraction = Some(0.0);
    full.early_stopping_rounds = None;
    full.fit_frames(&x, &y).unwrap();
    for (member, path) in refitted.members.iter().zip(&full.members) {
        assert_eq!(
            canonical_bytes(&member.layers),
            canonical_bytes(&path.layers[..member.n_layers()])
        );
    }

    let paths = member_layer_bytes(&estimator);
    assert!(
        paths[1..].windows(2).any(|pair| pair[0] != pair[1]),
        "multi-member fixture did not preserve distinct fitted member paths"
    );
}

#[test]
fn quantile_stopping_is_member_local_seed_deterministic_and_serialized() {
    let (x, y) = nonlinear_flow_data(240, 43);
    let fit = |validation_criterion| {
        let mut estimator = FlowPartitionTree {
            n_rounds: 18,
            n_members: 5,
            learning_rate: 0.8.into(),
            max_depth: 2,
            max_leaves: 4,
            min_samples_xy: 4.0,
            min_samples_x: 4.0,
            validation_fraction: Some(0.2),
            validation_criterion,
            early_stopping_rounds: Some(2),
            seed: Some(61),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        estimator
    };

    let query = PTFrame::from_columns([
        ("x0", floats([-0.75, 0.0, 0.75])),
        ("x1", floats([0.5, -0.25, 0.25])),
    ])
    .unwrap();
    let outcomes = [-2.0, 0.0, 2.0];
    for criterion in [ValidationCriterion::Mae, ValidationCriterion::Crps] {
        let first = fit(criterion);
        let second = fit(criterion);
        let counts = first.member_layer_counts();
        assert_eq!(first.validation_losses().len(), first.n_members());
        assert!(
            counts.windows(2).any(|pair| pair[0] != pair[1]),
            "{criterion:?} fixture did not produce member-local retained depths: {counts:?}"
        );
        assert!(
            first
                .validation_losses()
                .iter()
                .zip(&counts)
                .all(|(losses, &count)| losses.len() == (count + 2).min(first.n_rounds))
        );
        assert!(
            first
                .validation_losses()
                .iter()
                .flatten()
                .all(|loss| loss.is_finite() && *loss >= 0.0)
        );
        assert_eq!(
            bincode::serialize(&first.members).unwrap(),
            bincode::serialize(&second.members).unwrap()
        );
        assert_eq!(
            first.fitted_learning_rates(),
            second.fitted_learning_rates()
        );
        assert_eq!(
            first.predict_cdf(&query, &outcomes).unwrap(),
            second.predict_cdf(&query, &outcomes).unwrap()
        );

        let bytes = bincode::serialize(&first).unwrap();
        let restored: FlowPartitionTree = bincode::deserialize(&bytes).unwrap();
        assert_eq!(restored.validation_criterion, criterion);
        assert_eq!(restored.member_layer_counts(), counts);
        assert_eq!(restored.validation_losses(), first.validation_losses());
        assert_eq!(bincode::serialize(&restored).unwrap(), bytes);
    }
}

#[test]
fn validation_disabled_makes_quantile_criterion_fits_identical() {
    let (x, y) = nonlinear_flow_data(180, 47);
    let fit = |validation_criterion| {
        let mut estimator = FlowPartitionTree {
            n_rounds: 6,
            n_members: 5,
            validation_fraction: Some(0.0),
            validation_criterion,
            early_stopping_rounds: None,
            seed: Some(67),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        estimator
    };
    let nll = fit(ValidationCriterion::Nll);
    assert!(nll.validation_losses().iter().all(Vec::is_empty));
    let query = PTFrame::from_columns([
        ("x0", floats([-0.5, 0.0, 0.5])),
        ("x1", floats([0.25, -0.25, 0.75])),
    ])
    .unwrap();
    let outcomes = [-1.0, 0.0, 1.0];
    for criterion in [ValidationCriterion::Mae, ValidationCriterion::Crps] {
        let quantile = fit(criterion);
        assert!(quantile.validation_losses().iter().all(Vec::is_empty));
        assert_eq!(
            bincode::serialize(&nll.members).unwrap(),
            bincode::serialize(&quantile.members).unwrap()
        );
        assert_eq!(
            nll.predict_cdf(&query, &outcomes).unwrap(),
            quantile.predict_cdf(&query, &outcomes).unwrap()
        );

        let mut normalized_quantile = quantile.clone();
        normalized_quantile.validation_criterion = ValidationCriterion::Nll;
        assert_eq!(
            bincode::serialize(&normalized_quantile).unwrap(),
            bincode::serialize(&nll).unwrap()
        );
    }
}

#[test]
fn invalid_refit_never_panics_and_preserves_prior_fitted_state() {
    let (x, y) = nonlinear_flow_data(120, 61);
    let invalid_configs: [(usize, Option<usize>); 2] = [(0, Some(32)), (5, Some(0))];

    for (n_members, member_pair_budget) in invalid_configs {
        let mut estimator = FlowPartitionTree {
            n_rounds: 3,
            seed: Some(67),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        let before = canonical_bytes(&(
            &estimator.base_cdf,
            &estimator.members,
            &estimator.y_col,
            &estimator.feature_schema,
        ));

        estimator.n_members = n_members;
        estimator.member_pair_budget = member_pair_budget;
        let outcome = catch_unwind(AssertUnwindSafe(|| estimator.fit_frames(&x, &y)));

        assert!(
            matches!(outcome, Ok(Err(FitError::InvalidInput(_)))),
            "invalid config panicked or returned the wrong error: {outcome:?}"
        );
        assert_eq!(estimator.n_members, n_members);
        assert_eq!(estimator.member_pair_budget, member_pair_budget);
        assert_eq!(
            canonical_bytes(&(
                &estimator.base_cdf,
                &estimator.members,
                &estimator.y_col,
                &estimator.feature_schema,
            )),
            before
        );
    }
}

#[test]
fn multi_member_prediction_is_independent_of_rayon_thread_count() {
    let (x, y) = nonlinear_flow_data(240, 211);
    let mut estimator = FlowPartitionTree {
        n_rounds: 7,
        n_members: 9,
        max_depth: 3,
        max_leaves: 6,
        seed: Some(223),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    let query = x.slice(0, 32);
    let outcomes = vec![0.25; query.height()];
    let alphas = [0.1, 0.5, 0.9];

    let predict_with_threads = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                (
                    predicted_means(&estimator, &query),
                    estimator.predict_cdf(&query, &outcomes).unwrap(),
                    estimator.predict_quantiles(&query, &alphas).unwrap(),
                    estimator
                        .predict_density_grid(&query)
                        .unwrap()
                        .into_iter()
                        .map(|distribution| distribution.pdf_segments())
                        .collect::<Vec<_>>(),
                )
            })
    };

    assert_eq!(predict_with_threads(1), predict_with_threads(4));
}

#[test]
fn exact_map_predictions_are_independent_of_query_batch_size() {
    let (x, y) = nonlinear_flow_data(240, 229);
    let mut estimator = FlowPartitionTree {
        n_rounds: 7,
        n_members: 9,
        base_cdf_kind: BaseCdfKind::Marginal,
        max_depth: 3,
        max_leaves: 6,
        seed: Some(233),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    assert_eq!(estimator.member_layer_counts(), vec![7; 9]);

    let x0 = x
        .batch()
        .column_by_name("x0")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .value(0);
    let x1 = x
        .batch()
        .column_by_name("x1")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .value(0);
    let one = PTFrame::from_columns([("x0", floats([x0])), ("x1", floats([x1]))]).unwrap();
    let many = PTFrame::from_columns([("x0", floats(vec![x0; 10])), ("x1", floats(vec![x1; 10]))])
        .unwrap();
    let alphas = [0.1, 0.5, 0.9];

    let one_density = estimator.predict_density_grid(&one).unwrap()[0].pdf_segments();
    let many_density = estimator.predict_density_grid(&many).unwrap()[0].pdf_segments();
    assert_eq!(one_density, many_density);
    assert_eq!(
        estimator.predict_quantiles(&one, &alphas).unwrap()[0],
        estimator.predict_quantiles(&many, &alphas).unwrap()[0],
    );
}

#[test]
fn flow_feature_subsampling_accepts_target_only_data() {
    let y = PTFrame::from_columns([("y", floats([0., 1., 2., 0., 1., 3.]))]).unwrap();
    let x = y.select(&[]).unwrap();
    for quantized in [false, true] {
        let mut model = FlowPartitionTree {
            n_rounds: 2,
            n_members: 1,
            col_subsample_per_tree: Some(0.5),
            col_subsample_per_node: Some(0.5),
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            ..Default::default()
        };
        if quantized {
            model.dtype_overrides.insert(
                "y".into(),
                partition_tree::LogicalDType::quantized_continuous(1.0).unwrap(),
            );
        }
        model.fit_frames(&x, &y).unwrap();
        assert_eq!(model.member_layer_counts(), vec![2]);
    }
}
