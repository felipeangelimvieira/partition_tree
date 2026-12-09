use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, record_batch};
use estimators::PTFrame;
use estimators::api::Estimator;
use partition_tree::conf::target_name;
use partition_tree::dataset_view::NativeDataset;
use partition_tree::{
    BalancingPartitionTree, BalancingTreeBuilder, BalancingTreeBuilderConfig, ContinuousInterval,
    DTypeRegistry, SplitKind, SplitRestrictions,
};

fn build_xy(x: Vec<i64>, y: Vec<i64>, config: BalancingTreeBuilderConfig) -> partition_tree::Tree {
    let xy = PTFrame::from_columns(vec![
        ("x", Arc::new(Int64Array::from(x)) as ArrayRef),
        (
            target_name("y").as_str(),
            Arc::new(Int64Array::from(y)) as ArrayRef,
        ),
    ])
    .unwrap();
    BalancingTreeBuilder {
        config,
        loss: Box::new(partition_tree::BalancedLogLoss),
        registry: Arc::new(DTypeRegistry::default()),
    }
    .build(&NativeDataset::presorted(&xy, &Default::default()).unwrap())
    .unwrap()
    .tree
}

fn build_float_xy(
    x: Vec<f64>,
    y: Vec<f64>,
    config: BalancingTreeBuilderConfig,
) -> partition_tree::Tree {
    let xy = PTFrame::from_columns(vec![
        ("x", Arc::new(Float64Array::from(x)) as ArrayRef),
        (
            target_name("y").as_str(),
            Arc::new(Float64Array::from(y)) as ArrayRef,
        ),
    ])
    .unwrap();
    BalancingTreeBuilder {
        config,
        loss: Box::new(partition_tree::BalancedLogLoss),
        registry: Arc::new(DTypeRegistry::default()),
    }
    .build(&NativeDataset::presorted(&xy, &Default::default()).unwrap())
    .unwrap()
    .tree
}

fn build_categorical_xy(config: BalancingTreeBuilderConfig) -> partition_tree::Tree {
    let frame = PTFrame::from_batch(
        record_batch!(
            ("x", Utf8, ["a", "a", "b", "b", "c", "c", "d", "d"]),
            (
                target_name("y"),
                Utf8,
                ["u", "v", "v", "w", "w", "z", "z", "u"]
            )
        )
        .unwrap(),
    )
    .unwrap();

    BalancingTreeBuilder {
        config,
        loss: Box::new(partition_tree::BalancedLogLoss),
        registry: Arc::new(DTypeRegistry::default()),
    }
    .build(&NativeDataset::presorted(&frame, &Default::default()).unwrap())
    .unwrap()
    .tree
}

fn continuous_threshold(tree: &partition_tree::Tree, split_index: usize, column: &str) -> f64 {
    let split = &tree.split_history[split_index];
    tree.nodes[split.left_child_index]
        .cell
        .get_rule(column)
        .unwrap()
        .as_any()
        .downcast_ref::<ContinuousInterval>()
        .unwrap()
        .high
}

fn build_xyz(
    x: Vec<i64>,
    z: Vec<i64>,
    y: Vec<i64>,
    config: BalancingTreeBuilderConfig,
) -> partition_tree::Tree {
    let xyz = PTFrame::from_columns(vec![
        ("x", Arc::new(Int64Array::from(x)) as ArrayRef),
        ("z", Arc::new(Int64Array::from(z)) as ArrayRef),
        (
            target_name("y").as_str(),
            Arc::new(Int64Array::from(y)) as ArrayRef,
        ),
    ])
    .unwrap();
    BalancingTreeBuilder {
        config,
        loss: Box::new(partition_tree::BalancedLogLoss),
        registry: Arc::new(DTypeRegistry::default()),
    }
    .build(&NativeDataset::presorted(&xyz, &Default::default()).unwrap())
    .unwrap()
    .tree
}

#[test]
fn asymmetric_histogram_limits_control_x_and_y_thresholds_independently() {
    let tree = build_float_xy(
        (0..12).map(f64::from).collect(),
        (0..12).map(|index| ((index * 5) % 12) as f64).collect(),
        BalancingTreeBuilderConfig {
            max_leaves: Some(3),
            max_exploration_rounds: 2,
            x_max_bins: Some(3),
            y_max_bins: Some(5),
            seed: Some(7),
            ..BalancingTreeBuilderConfig::default()
        },
    );

    assert_eq!(tree.split_history.len(), 2);
    assert_eq!(
        (
            tree.split_history[0].split_kind,
            tree.split_history[0].col_name.as_str(),
        ),
        (SplitKind::XSplit, "x"),
    );
    assert_eq!(
        (
            tree.split_history[1].split_kind,
            tree.split_history[1].col_name.as_str(),
        ),
        (SplitKind::YSplit, target_name("y").as_str()),
    );
    assert_eq!(continuous_threshold(&tree, 0, "x"), 3.5);
    assert_eq!(continuous_threshold(&tree, 1, &target_name("y")), 9.5);
}

#[test]
fn histogram_matches_exact_when_every_distinct_value_has_a_bin() {
    let x = vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
    let y = vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 0.0];
    let exact = build_float_xy(
        x.clone(),
        y.clone(),
        BalancingTreeBuilderConfig {
            x_max_bins: None,
            y_max_bins: None,
            max_leaves: Some(6),
            max_exploration_rounds: 5,
            seed: Some(7),
            ..BalancingTreeBuilderConfig::default()
        },
    );
    let histogram = build_float_xy(
        x,
        y,
        BalancingTreeBuilderConfig {
            max_leaves: Some(6),
            max_exploration_rounds: 5,
            x_max_bins: Some(8),
            y_max_bins: Some(8),
            seed: Some(7),
            ..BalancingTreeBuilderConfig::default()
        },
    );

    assert_eq!(
        bincode::serialize(&histogram).unwrap(),
        bincode::serialize(&exact).unwrap()
    );
}

#[test]
fn continuous_histogram_matches_exact_for_a_sub_epsilon_gap() {
    let left = 0.0;
    let right = f64::EPSILON / 2.0;
    let exact = build_float_xy(
        vec![left, right],
        vec![0.0; 2],
        BalancingTreeBuilderConfig {
            x_max_bins: None,
            y_max_bins: None,
            max_leaves: Some(2),
            max_exploration_rounds: 1,
            ..BalancingTreeBuilderConfig::default()
        },
    );
    let histogram = build_float_xy(
        vec![left, right],
        vec![0.0; 2],
        BalancingTreeBuilderConfig {
            max_leaves: Some(2),
            max_exploration_rounds: 1,
            x_max_bins: Some(2),
            ..BalancingTreeBuilderConfig::default()
        },
    );

    assert_eq!(exact.split_history.len(), 1);
    assert_eq!(histogram.split_history.len(), 1);
    let exact_threshold = continuous_threshold(&exact, 0, "x");
    assert!(left < exact_threshold && exact_threshold < right);
    assert_eq!(continuous_threshold(&histogram, 0, "x"), exact_threshold);
}

#[test]
fn continuous_histogram_matches_exact_when_naive_midpoint_overflows() {
    let left = 0.75 * f64::MAX;
    let right = f64::MAX;
    let exact = build_float_xy(
        vec![left, right],
        vec![0.0; 2],
        BalancingTreeBuilderConfig {
            x_max_bins: None,
            y_max_bins: None,
            max_leaves: Some(2),
            max_exploration_rounds: 1,
            ..BalancingTreeBuilderConfig::default()
        },
    );
    let histogram = build_float_xy(
        vec![left, right],
        vec![0.0; 2],
        BalancingTreeBuilderConfig {
            max_leaves: Some(2),
            max_exploration_rounds: 1,
            x_max_bins: Some(2),
            ..BalancingTreeBuilderConfig::default()
        },
    );

    assert_eq!(exact.split_history.len(), 1);
    assert_eq!(histogram.split_history.len(), 1);
    let exact_threshold = continuous_threshold(&exact, 0, "x");
    assert!(exact_threshold.is_finite());
    assert!(left < exact_threshold && exact_threshold < right);
    assert_eq!(continuous_threshold(&histogram, 0, "x"), exact_threshold);
}

#[test]
fn continuous_histogram_rejects_the_same_nonrepresentable_gap_as_exact() {
    let left = 1.0_f64.next_up();
    let right = left.next_up();
    let exact = build_float_xy(
        vec![left, right],
        vec![0.0; 2],
        BalancingTreeBuilderConfig {
            x_max_bins: None,
            y_max_bins: None,
            max_leaves: Some(2),
            max_exploration_rounds: 1,
            ..BalancingTreeBuilderConfig::default()
        },
    );
    let histogram = build_float_xy(
        vec![left, right],
        vec![0.0; 2],
        BalancingTreeBuilderConfig {
            max_leaves: Some(2),
            max_exploration_rounds: 1,
            x_max_bins: Some(2),
            ..BalancingTreeBuilderConfig::default()
        },
    );

    assert!(exact.split_history.is_empty());
    assert!(histogram.split_history.is_empty());
    assert_eq!(
        bincode::serialize(&histogram).unwrap(),
        bincode::serialize(&exact).unwrap(),
    );
}

#[test]
fn default_histogram_matches_explicit_256_bins() {
    let x = (0..1024).map(f64::from).collect::<Vec<_>>();
    let y: Vec<f64> = x.iter().map(|&value| f64::from(value >= 501.0)).collect();
    let default = build_float_xy(
        x.clone(),
        y.clone(),
        BalancingTreeBuilderConfig {
            max_leaves: Some(7),
            max_exploration_rounds: 6,
            seed: Some(31),
            ..BalancingTreeBuilderConfig::default()
        },
    );
    let explicit_bins = build_float_xy(
        x,
        y,
        BalancingTreeBuilderConfig {
            max_leaves: Some(7),
            max_exploration_rounds: 6,
            x_max_bins: Some(256),
            y_max_bins: Some(256),
            seed: Some(31),
            ..BalancingTreeBuilderConfig::default()
        },
    );

    assert_eq!(
        bincode::serialize(&explicit_bins).unwrap(),
        bincode::serialize(&default).unwrap(),
    );
}

#[test]
fn all_four_numeric_modes_are_seed_deterministic() {
    for (x_max_bins, y_max_bins) in [
        (None, None),
        (Some(3), None),
        (None, Some(3)),
        (Some(3), Some(4)),
    ] {
        let build = || {
            build_float_xy(
                (0..18).map(f64::from).collect(),
                (0..18).map(|index| ((index * 7) % 18) as f64).collect(),
                BalancingTreeBuilderConfig {
                    max_leaves: Some(8),
                    max_exploration_rounds: 7,
                    x_max_bins,
                    y_max_bins,
                    seed: Some(37),
                    ..BalancingTreeBuilderConfig::default()
                },
            )
        };
        assert_eq!(
            bincode::serialize(&build()).unwrap(),
            bincode::serialize(&build()).unwrap(),
        );
    }
}

#[test]
fn numeric_bin_limits_do_not_change_categorical_candidate_search() {
    let exact = build_categorical_xy(BalancingTreeBuilderConfig {
        x_max_bins: None,
        y_max_bins: None,
        max_leaves: Some(6),
        max_exploration_rounds: 5,
        seed: Some(11),
        ..BalancingTreeBuilderConfig::default()
    });
    let configured = build_categorical_xy(BalancingTreeBuilderConfig {
        max_leaves: Some(6),
        max_exploration_rounds: 5,
        x_max_bins: Some(2),
        y_max_bins: Some(2),
        seed: Some(11),
        ..BalancingTreeBuilderConfig::default()
    });
    assert_eq!(
        bincode::serialize(&configured).unwrap(),
        bincode::serialize(&exact).unwrap()
    );
}

#[test]
fn default_growth_separates_every_distinct_pair() {
    let values = (0_i64..128).collect::<Vec<_>>();
    let tree = build_xy(
        values.clone(),
        values,
        BalancingTreeBuilderConfig::default(),
    );

    assert_eq!(tree.split_history.len(), 127);
    assert_eq!(tree.leaves.len(), 128);
}

#[test]
fn exploration_crosses_the_zero_gain_root_barrier() {
    let config = BalancingTreeBuilderConfig {
        max_leaves: Some(4),
        max_exploration_rounds: 3,
        restrictions: SplitRestrictions {
            min_gain: 0.1,
            ..BalancingTreeBuilderConfig::default().restrictions
        },
        ..BalancingTreeBuilderConfig::default()
    };
    let tree = build_xy(vec![0, 0, 1, 1], vec![0, 1, 1, 0], config);
    let history = &tree.split_history;

    assert_eq!(history.len(), 3);
    assert_eq!(history[0].gain, 0.0);
    assert_eq!(history[0].split_kind, SplitKind::XSplit);
    assert!(
        history[1..]
            .iter()
            .all(|split| split.split_kind == SplitKind::YSplit)
    );
}

#[test]
fn tiny_weights_can_grow_with_zero_marginal_floors() {
    let xy = PTFrame::from_batch(
        record_batch!(
            ("x", Int64, [0_i64, 1, 2, 3]),
            (target_name("y"), Int64, [0_i64, 0, 1, 1])
        )
        .unwrap(),
    )
    .unwrap();
    let dataset = NativeDataset::presorted(&xy, &Default::default())
        .unwrap()
        .with_measure_weights([Some(vec![0.1; 4]), Some(vec![0.1; 4]), Some(vec![0.1; 4])])
        .unwrap();
    let builder = BalancingTreeBuilder {
        config: BalancingTreeBuilderConfig {
            max_leaves: Some(2),
            restrictions: SplitRestrictions {
                min_samples_x: 0.0,
                min_samples_y: 0.0,
                ..BalancingTreeBuilderConfig::default().restrictions
            },
            ..BalancingTreeBuilderConfig::default()
        },
        loss: Box::new(partition_tree::BalancedLogLoss),
        registry: Arc::new(DTypeRegistry::default()),
    };
    assert_eq!(builder.build(&dataset).unwrap().tree.split_history.len(), 1);
}

#[test]
fn min_samples_xy_rejects_splits_by_weighted_mass() {
    // The joint mass of the whole root is 0.4, below the required 0.5 per child.
    let xy = PTFrame::from_batch(
        record_batch!(
            ("x", Int64, [0_i64, 1, 2, 3]),
            (target_name("y"), Int64, [0_i64, 0, 1, 1])
        )
        .unwrap(),
    )
    .unwrap();
    let dataset = NativeDataset::presorted(&xy, &Default::default())
        .unwrap()
        .with_measure_weights([Some(vec![0.1; 4]), Some(vec![0.1; 4]), Some(vec![0.1; 4])])
        .unwrap();
    let builder = BalancingTreeBuilder {
        config: BalancingTreeBuilderConfig {
            max_leaves: Some(2),
            restrictions: SplitRestrictions {
                min_samples_xy: 0.5,
                min_samples_x: 0.0,
                min_samples_y: 0.0,
                ..BalancingTreeBuilderConfig::default().restrictions
            },
            ..BalancingTreeBuilderConfig::default()
        },
        loss: Box::new(partition_tree::BalancedLogLoss),
        registry: Arc::new(DTypeRegistry::default()),
    };
    assert_eq!(builder.build(&dataset).unwrap().tree.split_history.len(), 0);
}

#[test]
fn min_samples_split_blocks_a_parent_below_the_floor() {
    let config = BalancingTreeBuilderConfig {
        max_leaves: Some(4),
        restrictions: SplitRestrictions {
            // Four unweighted rows give the root w_xy = 4.0.
            min_samples_split: 5.0,
            ..BalancingTreeBuilderConfig::default().restrictions
        },
        ..BalancingTreeBuilderConfig::default()
    };
    let tree = build_xy(vec![0, 0, 1, 1], vec![0, 1, 1, 0], config);
    assert_eq!(tree.split_history.len(), 0);
}

#[test]
fn max_leaves_one_yields_a_root_only_tree() {
    let tree = build_xy(
        vec![0, 0, 1, 1],
        vec![0, 1, 1, 0],
        BalancingTreeBuilderConfig {
            max_leaves: Some(1),
            ..BalancingTreeBuilderConfig::default()
        },
    );

    assert!(tree.split_history.is_empty());
    assert_eq!(tree.leaves.len(), 1);
}

#[test]
fn max_leaves_zero_is_rejected() {
    let config = BalancingTreeBuilderConfig {
        max_leaves: Some(0),
        ..BalancingTreeBuilderConfig::default()
    };

    assert_eq!(
        config.validate().unwrap_err(),
        "max_leaves must be at least 1"
    );
}

#[test]
fn optional_histogram_limits_default_to_256_and_validate_closed_bounds() {
    let default = BalancingTreeBuilderConfig::default();
    assert_eq!(default.x_max_bins, Some(256));
    assert_eq!(default.y_max_bins, Some(256));

    for (name, value) in [
        ("x_max_bins", 0_usize),
        ("x_max_bins", 1_usize),
        ("x_max_bins", u16::MAX as usize + 1),
        ("y_max_bins", 0_usize),
        ("y_max_bins", 1_usize),
        ("y_max_bins", u16::MAX as usize + 1),
    ] {
        let mut config = BalancingTreeBuilderConfig::default();
        match name {
            "x_max_bins" => config.x_max_bins = Some(value),
            "y_max_bins" => config.y_max_bins = Some(value),
            _ => unreachable!(),
        }
        assert_eq!(
            config.validate().unwrap_err(),
            format!("{name} must be in [2, {}], got {value}", u16::MAX),
        );
    }

    for value in [2, u16::MAX as usize] {
        let config = BalancingTreeBuilderConfig {
            x_max_bins: Some(value),
            y_max_bins: Some(value),
            ..BalancingTreeBuilderConfig::default()
        };
        assert!(config.validate().is_ok());
    }
}

#[test]
fn max_leaves_caps_growth() {
    let config = BalancingTreeBuilderConfig {
        max_leaves: Some(3),
        ..BalancingTreeBuilderConfig::default()
    };
    let tree = build_xy(vec![0, 0, 1, 1], vec![0, 1, 1, 0], config);
    // 3 leaves means 2 splits.
    assert_eq!(tree.split_history.len(), 2);
    assert_eq!(tree.leaves.len(), 3);
}

/// Balancing cells are unbounded, so there is no finite target domain volume for
/// `min_volume_fraction` to take a fraction of. Rather than let it sit inert
/// (`fraction * inf = inf`, and `inf < inf` never fires, so the constraint
/// would be silently ignored), validation rejects any non-zero value.
#[test]
fn min_volume_fraction_is_rejected_for_unbounded_cells() {
    let config = BalancingTreeBuilderConfig {
        restrictions: SplitRestrictions {
            min_volume_fraction: 0.25,
            ..BalancingTreeBuilderConfig::default().restrictions
        },
        ..BalancingTreeBuilderConfig::default()
    };
    let error = config.validate().unwrap_err();
    assert!(
        error.contains("min_volume_fraction") && error.contains("unbounded"),
        "unexpected error: {error}"
    );
}

#[test]
fn min_volume_fraction_defaults_to_zero_and_validates() {
    let config = BalancingTreeBuilderConfig::default();
    assert_eq!(config.restrictions.min_volume_fraction, 0.0);
    assert!(config.validate().is_ok());
}

#[test]
fn positive_gain_preempts_remaining_exploration_rounds() {
    let config = BalancingTreeBuilderConfig {
        max_leaves: Some(3),
        max_exploration_rounds: 2,
        restrictions: SplitRestrictions {
            min_gain: 0.0,
            ..BalancingTreeBuilderConfig::default().restrictions
        },
        ..BalancingTreeBuilderConfig::default()
    };
    let tree = build_xy(
        vec![0, 0, 0, 0, 0, 1, 1, 1],
        vec![0, 0, 0, 1, 1, 0, 1, 1],
        config,
    );

    assert_eq!(tree.split_history.len(), 2);
    assert_eq!(tree.split_history[0].split_kind, SplitKind::XSplit);
    assert_eq!(tree.split_history[0].gain, 0.0);
    // Breadth-first exploration would split the left child (node 1). The
    // right child has the larger positive gain, so it must preempt that
    // remaining exploration round.
    assert_eq!(tree.split_history[1].parent_index, 2);
    assert_eq!(tree.split_history[1].split_kind, SplitKind::YSplit);
    assert!(tree.split_history[1].gain > 0.0);
}

#[test]
fn subthreshold_gains_consume_the_global_exploration_budget() {
    let tree = build_xy(
        vec![0, 0, 0, 0, 0, 1, 1, 1],
        vec![0, 0, 0, 1, 1, 0, 1, 1],
        BalancingTreeBuilderConfig {
            max_leaves: Some(4),
            max_exploration_rounds: 2,
            x_max_bins: Some(2),
            y_max_bins: Some(2),
            restrictions: SplitRestrictions {
                min_gain: 1.0,
                ..BalancingTreeBuilderConfig::default().restrictions
            },
            ..BalancingTreeBuilderConfig::default()
        },
    );

    // The zero-gain root and one positive-but-subthreshold child split spend
    // the two rounds globally. The sibling cannot receive a third exploration
    // split merely because it is at the same depth.
    assert_eq!(tree.split_history.len(), 2);
    assert_eq!(tree.split_history[0].gain, 0.0);
    assert!(tree.split_history[1].gain > 0.0);
    assert!(tree.split_history[1].gain < 1.0);
}

#[test]
fn gain_equal_to_min_gain_is_exploitation() {
    let x = vec![0, 0, 0, 0, 0, 1, 1, 1];
    let y = vec![0, 0, 1, 2, 2, 1, 1, 1];
    let fitted = build_xy(
        x.clone(),
        y.clone(),
        BalancingTreeBuilderConfig {
            max_leaves: Some(4),
            max_exploration_rounds: 2,
            restrictions: SplitRestrictions {
                min_gain: 0.0,
                ..BalancingTreeBuilderConfig::default().restrictions
            },
            ..BalancingTreeBuilderConfig::default()
        },
    );
    let exact_gain = fitted.split_history[2].gain;

    let thresholded = build_xy(
        x,
        y,
        BalancingTreeBuilderConfig {
            max_leaves: Some(4),
            max_exploration_rounds: 2,
            restrictions: SplitRestrictions {
                min_gain: exact_gain,
                ..BalancingTreeBuilderConfig::default().restrictions
            },
            ..BalancingTreeBuilderConfig::default()
        },
    );

    assert!(exact_gain > 0.0);
    assert_eq!(thresholded.split_history.len(), 3);
}

#[test]
fn config_serializes_the_exploration_cap_as_rounds() {
    let value = serde_json::to_value(BalancingTreeBuilderConfig::default()).unwrap();

    assert_eq!(value["max_exploration_rounds"], 2);
    assert_eq!(value["x_max_bins"], 256);
    assert_eq!(value["y_max_bins"], 256);
}

#[test]
fn feature_subsampling_is_seed_deterministic_under_the_unified_scheduler() {
    let build = |seed| {
        build_xyz(
            vec![0, 0, 1, 1],
            vec![0, 1, 0, 1],
            vec![0, 1, 1, 0],
            BalancingTreeBuilderConfig {
                max_leaves: Some(2),
                max_exploration_rounds: 1,
                col_subsample_per_node: Some(0.5),
                seed: Some(seed),
                ..BalancingTreeBuilderConfig::default()
            },
        )
    };

    let first = build(0);
    let repeated = build(0);
    let different_seed = build(1);

    assert_eq!(first.split_history[0].col_name, target_name("y"));
    assert_eq!(repeated.split_history[0].col_name, target_name("y"));
    assert_eq!(different_seed.split_history[0].col_name, "x");
}

/// The balancing tree root is unbounded. The density ratio cancels the
/// reference measure, so the score remains finite.
#[test]
fn root_is_always_unbounded_and_leaves_volume_infinite() {
    let xy = PTFrame::from_batch(
        record_batch!(
            ("x", Int64, [0_i64, 1, 2, 3]),
            (target_name("y"), Float64, [0.0_f64, 1.0, 2.0, 3.0])
        )
        .unwrap(),
    )
    .unwrap();
    let dataset = NativeDataset::presorted(&xy, &Default::default()).unwrap();
    let builder = BalancingTreeBuilder {
        config: BalancingTreeBuilderConfig {
            max_leaves: Some(2),
            ..BalancingTreeBuilderConfig::default()
        },
        loss: Box::new(partition_tree::BalancedLogLoss),
        registry: Arc::new(DTypeRegistry::default()),
    };
    let tree = builder.build(&dataset).unwrap().tree;
    let volume = tree.root().cell.target_continuous_domain_volume().unwrap();
    assert!(
        volume.is_infinite(),
        "expected infinite volume, got {volume}"
    );
}

/// A loss scored against geometric target volume would take `ln(inf)` on an
/// unbounded balancing cell.
#[test]
fn volume_based_loss_is_rejected() {
    let config = BalancingTreeBuilderConfig::default();
    let error = config
        .validate_with_loss(&partition_tree::ConditionalLogLoss)
        .unwrap_err();
    assert!(
        error.contains("empirical Y measure"),
        "unexpected error: {error}"
    );
}

#[test]
fn empirical_y_measure_loss_is_accepted() {
    let config = BalancingTreeBuilderConfig::default();
    assert!(
        config
            .validate_with_loss(&partition_tree::BalancedLogLoss)
            .is_ok()
    );
}

#[test]
fn bootstrap_normalization_keeps_zero_gain_root_out_of_exploitation() {
    let x = vec![
        1.612792915840461,
        -0.17284519331979434,
        1.4924378670664269,
        0.3735135425442827,
        0.05117773944904927,
        0.8790190468030291,
        0.56324027067699,
        1.6218530542990397,
        -0.8326445133792704,
        -0.4363891763524883,
        0.6793682156323941,
        -0.5289407404701882,
        1.5376228400449057,
        -0.23722479836506313,
        0.547562174247805,
        -0.2825237353005962,
        -0.6588237809669781,
    ];
    let y = vec![
        0.8643755862651811,
        -0.5924647310903881,
        -1.981128681850722,
        -0.5020691894060362,
        0.2901819328138586,
        -1.9451928741889237,
        -0.23825224591117802,
        0.1604947907190491,
        -1.805408535696254,
        -1.3811542470789946,
        -1.2314370459204216,
        -1.3689838447774518,
        -0.09682899408828419,
        -0.7661291146963541,
        0.024536657786968948,
        -0.14946900226060583,
        -1.956903674830876,
    ];
    let frame = PTFrame::from_columns(vec![
        ("x", Arc::new(Float64Array::from(x)) as ArrayRef),
        (
            target_name("y").as_str(),
            Arc::new(Float64Array::from(y)) as ArrayRef,
        ),
    ])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();

    for row_subsampling_per_tree in [None, Some(1.0), Some(0.73)] {
        let builder = BalancingTreeBuilder {
            config: BalancingTreeBuilderConfig {
                max_leaves: Some(8),
                max_exploration_rounds: 0,
                row_subsampling_per_tree,
                seed: Some(0),
                ..BalancingTreeBuilderConfig::default()
            },
            loss: Box::new(partition_tree::BalancedLogLoss),
            registry: Arc::new(DTypeRegistry::default()),
        };
        let tree = builder.build(&dataset).unwrap().tree;

        assert!(
            tree.split_history.is_empty(),
            "row_subsampling_per_tree={row_subsampling_per_tree:?} produced {} splits; first gain={:?}",
            tree.split_history.len(),
            tree.split_history.first().map(|split| split.gain),
        );
    }
}

#[test]
fn deferred_exploration_still_bootstraps_a_zero_gain_root() {
    // The balancing tree root has no positive-gain split until one X and one Y split
    // exist, so growth past the root is entirely exploration-driven. This
    // pins that the deferred queue still supplies those first splits.
    // The y transition is deliberately off-median (3 zeros / 5 ones, not
    // 4/4): a 4/4 split coincides exactly with the root's balanced-imbalance
    // X candidate, which would make both children y-homogeneous and remove
    // the need for any Y split. Shifting the transition keeps the median
    // X-split's post-split leaf mixed, so a Y split is still reachable.
    let x = PTFrame::from_batch(
        record_batch!(("x", Float64, [0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])).unwrap(),
    )
    .unwrap();
    let y = PTFrame::from_batch(
        record_batch!(("t", Float64, [0.0_f64, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])).unwrap(),
    )
    .unwrap();

    let mut estimator = BalancingPartitionTree::with_defaults();
    estimator.seed = Some(0);
    estimator.max_leaves = Some(8);
    let fitted = estimator.fit(&x, &y, None).unwrap();

    let tree = fitted.tree.as_ref().unwrap();
    assert!(
        tree.leaves.len() > 1,
        "exploration must still bootstrap growth past the root"
    );
    let kinds: Vec<_> = tree
        .split_history
        .iter()
        .map(|record| record.split_kind)
        .collect();
    assert!(
        kinds.contains(&SplitKind::XSplit) && kinds.contains(&SplitKind::YSplit),
        "growth needs both split kinds, got {kinds:?}"
    );
}

#[test]
fn zero_gain_candidates_never_reach_the_gain_queue_decision() {
    // A constant target makes every reachable split have exactly zero MI
    // gain (the Y coordinate offers no boundary at all, and no X-only split
    // can create joint structure), so growth must be exploration-driven and
    // must stop once the exploration budget is spent -- regardless of how
    // many zero-gain candidates the coordinate search produces.
    //
    // This pins the precondition the prefix-sum gain search relies on when it
    // drops every candidate with `gain <= 0.0` at generation time: the builder
    // only pops the gain queue when the queue maximum is strictly positive, so
    // non-positive entries can never be observed. Candidates with
    // `0 < gain < min_gain` are a different case and must still be produced --
    // the `tree/continuous_min_gain` golden fixture covers those.
    let x = PTFrame::from_batch(
        record_batch!(("x", Float64, [0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])).unwrap(),
    )
    .unwrap();
    let y = PTFrame::from_columns([(
        "t",
        Arc::new(Float64Array::from(vec![0.0_f64; 8])) as ArrayRef,
    )])
    .unwrap();

    let mut estimator = BalancingPartitionTree::with_defaults();
    estimator.seed = Some(0);
    estimator.max_leaves = Some(64);
    estimator.max_exploration_rounds = 2;
    let fitted = estimator.fit(&x, &y, None).unwrap();

    let tree = fitted.tree.as_ref().unwrap();
    let splits = tree.split_history.len();
    assert!(
        splits > 0,
        "exploration must still bootstrap growth past the root",
    );
    assert!(
        splits <= estimator.max_exploration_rounds,
        "with no positive gain, growth is capped by the exploration budget, got {splits} splits",
    );
}
