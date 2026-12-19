#[path = "support/flow_frame.rs"]
mod flow_frame;
use arrow_array::cast::AsArray;
use flow_frame::floats;
use partition_tree::api::PredictError;
use partition_tree::conf::target_name;
use partition_tree::dataset_view::{LogicalDType, NativeDataset};
use partition_tree::flow::{
    BaseCdfKind, FlowPartitionTree, FlowSplitGainMode, FlowTargetKind, PiecewiseLinearMap,
    QuantizedMassRun, QuantizedRunBatch, QuantizedRunBatchView, QuantizedRunDistribution,
    ValidationCriterion,
};
use partition_tree::rules::ContinuousInterval;
use partition_tree::split_result::SplitKind;
use partition_tree::x_split::XSplitBackend;
use partition_tree::{PTFrame, PredictDistribution};

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

fn quantized_estimator(resolution: f64) -> FlowPartitionTree {
    let mut estimator = FlowPartitionTree {
        n_rounds: 2,
        n_members: 1,
        max_depth: 2,
        max_leaves: 4,
        boundaries_expansion_factor: 0.0,
        seed: Some(17),
        validation_fraction: Some(0.0),
        early_stopping_rounds: None,
        base_cdf_kind: BaseCdfKind::Marginal,
        learning_rate: 0.3.into(),
        min_samples_xy: 1.0,
        min_samples_y: 0.0,
        ..Default::default()
    };
    estimator.dtype_overrides.insert(
        "y".to_string(),
        LogicalDType::quantized_continuous(resolution).unwrap(),
    );
    estimator
}

fn assert_close(actual: f64, expected: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "{context}: expected {expected:.16e}, got {actual:.16e}"
    );
}

#[test]
fn one_round_affine_fibers_match_endpoint_uniform_oracle() {
    // Two uniform base fibers, (0, 1/2] and (1/2, 1], carry empirical
    // masses 3 and 1.  Before any transport the exact law is therefore the
    // endpoint-uniform law, independently giving correction densities 3/2
    // and 1/2 and atom probabilities 3/4 and 1/4.
    let x = PTFrame::from_columns([("x", floats(vec![0.0; 4]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats([0.0, 0.0, 0.0, 1.0]))]).unwrap();
    let mut fitted = quantized_estimator(1.0);
    fitted.n_rounds = 1;
    fitted.base_cdf_kind = BaseCdfKind::Affine;
    fitted.learning_rate = 1.0.into();
    fitted.max_depth = 1;
    fitted.max_leaves = 2;
    fitted.fit_frames(&x, &y).unwrap();

    let layer = &fitted.members[0].layers[0];
    assert_eq!(layer.tree.split_history.len(), 1);
    let split = &layer.tree.split_history[0];
    assert_eq!(split.col_name, target_name("u"));
    assert_eq!(split.split_kind, SplitKind::YSplit);
    assert_eq!(split.parent_index, 0);
    assert_eq!(split.left_child_index, 1);
    assert_eq!(split.right_child_index, 2);

    let expected_gain = 0.75 * 1.5_f64.ln() - 0.25 * 2.0_f64.ln();
    assert_close(split.gain, expected_gain, "endpoint-uniform split gain");

    let expected_nodes = [
        (4.0, 4.0, 4.0, 0.0, 1.0),
        (3.0, 4.0, 3.0, 0.0, 0.5),
        (1.0, 4.0, 1.0, 0.5, 1.0),
    ];
    assert_eq!(layer.tree.nodes.len(), expected_nodes.len());
    for (index, (node, &(w_xy, w_x, w_y, low, high))) in
        layer.tree.nodes.iter().zip(&expected_nodes).enumerate()
    {
        assert_close(node.w_xy, w_xy, &format!("node {index} w_xy"));
        assert_close(node.w_x, w_x, &format!("node {index} w_x"));
        assert_close(node.w_y, w_y, &format!("node {index} w_y"));
        let interval = node
            .cell
            .get_rule(&target_name("u"))
            .unwrap()
            .as_any()
            .downcast_ref::<ContinuousInterval>()
            .unwrap();
        assert_close(interval.low, low, &format!("node {index} target low"));
        assert_close(interval.high, high, &format!("node {index} target high"));
    }

    let query = PTFrame::from_columns([("x", floats([0.0, 0.0]))]).unwrap();
    let pmf = fitted.predict_pmf(&query, &[0.0, 1.0]).unwrap();
    assert_close(pmf[0], 0.75, "lower-bin predicted mass");
    assert_close(pmf[1], 0.25, "upper-bin predicted mass");
}

#[test]
fn conditional_quantized_batch_and_paired_queries_agree_at_atoms() {
    let x = PTFrame::from_columns([("x", floats(vec![0.0; 6]))]).unwrap();
    let train = PTFrame::from_columns([("y", floats([0.0, 0.0, 0.0, 0.5, 0.5, 1.0]))]).unwrap();
    let mut estimator = quantized_estimator(0.5);
    estimator.fit_frames(&x, &train).unwrap();
    let query = x.slice(0, 3);
    let y = PTFrame::from_columns([("y", floats([0.0, 0.5, 1.0]))]).unwrap();
    let laws = estimator.predict_distribution(&query).unwrap();
    let masses = laws.probability_mass(&y).unwrap();
    let mean = masses[1] * 0.5 + masses[2];
    for actual in laws.take(&[2, 0, 2]).unwrap().mean().unwrap() {
        assert_close(actual, mean, "lattice mean");
    }
    let cdf = laws.cdf(&y).unwrap();
    let density = laws.density(&y).unwrap();
    let paired = estimator.predict_density(&query, &y).unwrap();
    let mut previous = 0.0;
    let mut interior = Vec::new();
    for i in 0..3 {
        assert_close(masses[i], cdf[i] - previous, "CDF jump");
        assert_close(density[i], masses[i] / 0.5, "original-scale lattice PDF");
        assert_close(paired[i], density[i], "paired density");
        assert_close(
            estimator
                .predict_density(&query.slice(i, 1), &y.slice(i, 1))
                .unwrap()[0],
            density[i],
            "one-row density",
        );
        interior.push((previous + cdf[i]) * 0.5);
        previous = cdf[i];
    }
    assert_eq!(laws.quantile(&interior).unwrap().batch(), y.batch());
    assert!(laws.cdf(&y.slice(0, 2)).is_err());
    assert!(
        estimator
            .predict_distribution(&x.slice(0, 0))
            .unwrap()
            .is_empty()
    );
}

fn endpoint_reuniformized_mass_after_maps(
    fiber: (f64, f64),
    maps: &[&PiecewiseLinearMap],
    bounds: (f64, f64),
) -> f64 {
    let transport = |mut value: f64| {
        for map in maps {
            value = map.eval(value);
        }
        value
    };
    let low = transport(fiber.0);
    let high = transport(fiber.1);
    let clipped_low = bounds.0.max(low).min(high);
    let clipped_high = bounds.1.max(low).min(high);
    (clipped_high - clipped_low).max(0.0) / (high - low)
}

#[test]
fn third_round_statistics_use_endpoint_reuniformized_mass() {
    let x =
        PTFrame::from_columns([("x", floats([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]))]).unwrap();
    let y =
        PTFrame::from_columns([("y", floats([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]))]).unwrap();
    let fit = || {
        let mut estimator = quantized_estimator(1.0);
        estimator.n_rounds = 3;
        estimator.base_cdf_kind = BaseCdfKind::Affine;
        estimator.learning_rate = 0.5.into();
        estimator.max_depth = 2;
        estimator.max_leaves = 4;
        estimator.fit_frames(&x, &y).unwrap();
        estimator
    };
    let fitted = fit();
    let repeated = fit();
    assert_eq!(
        bincode::serialize(&fitted.members).unwrap(),
        bincode::serialize(&repeated.members).unwrap(),
    );

    let view = NativeDataset::presorted(&x, &Default::default()).unwrap();
    let first_maps = fitted.members[0].layers[0].damped_maps(&view).unwrap();
    let second_maps = fitted.members[0].layers[1].damped_maps(&view).unwrap();
    let initial_fibers = y
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .iter()
        .map(Option::unwrap)
        .map(|outcome| {
            if outcome == 0.0 {
                (0.0, 0.5)
            } else {
                (0.5, 1.0)
            }
        })
        .collect::<Vec<_>>();

    // Round 1 can only split at shared initial-bin edges.  Its maps therefore
    // have no knot strictly inside any initial fiber, and endpoint transport is
    // exact for that round.
    assert_eq!(first_maps[0].knots_x, vec![0.0, 0.5, 1.0]);
    assert_eq!(first_maps[0].knots_y, vec![0.0, 0.625, 1.0]);
    assert_eq!(first_maps[4].knots_x, vec![0.0, 0.5, 1.0]);
    assert_eq!(first_maps[4].knots_y, vec![0.0, 0.375, 1.0]);
    for (fiber, map) in initial_fibers.iter().zip(&first_maps) {
        assert!(
            map.knots_x[1..map.knots_x.len() - 1]
                .iter()
                .all(|&knot| knot <= fiber.0 || knot >= fiber.1)
        );
    }

    // For an x=0 lower-bin row, round 1 sends (0, 1/2] to (0, 5/8].  The
    // round-2 input knot 3/8 falls strictly inside that pushed fiber, so from
    // round 3 on the fiber carries the density kink only as re-uniformized
    // endpoints: 5/16 receives 125/259 of the row instead of the exact 5/11.
    assert_eq!(second_maps[0].knots_x, vec![0.0, 0.375, 1.0]);
    assert_eq!(second_maps[0].knots_y, vec![0.0, 0.4125, 1.0]);
    let once_pushed = (
        first_maps[0].eval(initial_fibers[0].0),
        first_maps[0].eval(initial_fibers[0].1),
    );
    assert_close(once_pushed.0, 0.0, "once-pushed lower support");
    assert_close(once_pushed.1, 5.0 / 8.0, "once-pushed upper support");
    assert!(3.0 / 8.0 > once_pushed.0 && 3.0 / 8.0 < once_pushed.1);
    assert_close(
        endpoint_reuniformized_mass_after_maps(
            initial_fibers[0],
            &[&first_maps[0], &second_maps[0]],
            (0.0, 5.0 / 16.0),
        ),
        125.0 / 259.0,
        "endpoint-reuniformized mass",
    );

    let (child, interval) = fitted.members[0].layers[2]
        .tree
        .nodes
        .iter()
        .find_map(|node| {
            let interval = node
                .cell
                .get_rule(&target_name("u"))?
                .as_any()
                .downcast_ref::<ContinuousInterval>()?;
            ((interval.low != 0.0 || interval.high != 1.0) && node.w_x == 8.0)
                .then_some((node, interval))
        })
        .expect("round 3 must contain a root-level target child");
    let endpoint_total = initial_fibers
        .iter()
        .enumerate()
        .map(|(row, &fiber)| {
            endpoint_reuniformized_mass_after_maps(
                fiber,
                &[&first_maps[row], &second_maps[row]],
                (interval.low, interval.high),
            )
        })
        .sum::<f64>();
    assert_close(child.w_xy, endpoint_total, "fitted w_xy");
    assert_close(child.w_y, endpoint_total, "fitted w_y");
    assert_close(child.w_x, 8.0, "target split retains full X mass");
    assert!(
        fitted.members[0].layers[2].tree.nodes.iter().all(|node| {
            let interval = node
                .cell
                .get_rule(&target_name("u"))
                .unwrap()
                .as_any()
                .downcast_ref::<ContinuousInterval>()
                .unwrap();
            interval.low != 5.0 / 16.0 && interval.high != 5.0 / 16.0
        }),
        "re-uniformized fibers carry no interior density break to split on"
    );
}

#[derive(Clone, Copy)]
struct EarlyStoppingMatrixCase {
    name: &'static str,
    x_backend: XSplitBackend,
    n_members: usize,
    criterion: ValidationCriterion,
}

#[test]
fn pairwise_quantized_early_stopping_matrix_is_normalized_and_deterministic() {
    // Each validation criterion is exercised with both backends and member counts.
    let cases = [
        EarlyStoppingMatrixCase {
            name: "exact-m1-nll",
            x_backend: XSplitBackend::Exact,
            n_members: 1,
            criterion: ValidationCriterion::Nll,
        },
        EarlyStoppingMatrixCase {
            name: "hist-m3-nll",
            x_backend: XSplitBackend::Histogram,
            n_members: 3,
            criterion: ValidationCriterion::Nll,
        },
        EarlyStoppingMatrixCase {
            name: "exact-m3-mae",
            x_backend: XSplitBackend::Exact,
            n_members: 3,
            criterion: ValidationCriterion::Mae,
        },
        EarlyStoppingMatrixCase {
            name: "hist-m1-mae",
            x_backend: XSplitBackend::Histogram,
            n_members: 1,
            criterion: ValidationCriterion::Mae,
        },
        EarlyStoppingMatrixCase {
            name: "exact-m1-crps",
            x_backend: XSplitBackend::Exact,
            n_members: 1,
            criterion: ValidationCriterion::Crps,
        },
        EarlyStoppingMatrixCase {
            name: "hist-m3-crps",
            x_backend: XSplitBackend::Histogram,
            n_members: 3,
            criterion: ValidationCriterion::Crps,
        },
    ];

    let x_values = (0..240)
        .map(|row| ((row * 37) % 241) as f64 / 240.0)
        .collect::<Vec<_>>();
    let y_values = x_values
        .iter()
        .enumerate()
        .map(|(row, &x)| {
            let center: i64 = if x < 1.0 / 3.0 {
                -1
            } else if x < 2.0 / 3.0 {
                0
            } else {
                1
            };
            let jitter = ((row * 13) % 3) as i64 - 1;
            (center + jitter).clamp(-2, 2) as f64 * 0.5
        })
        .collect::<Vec<_>>();
    let x = PTFrame::from_columns([("x", floats(x_values))]).unwrap();
    let y = PTFrame::from_columns([("y", floats(y_values))]).unwrap();

    for case in cases {
        let fit = || {
            let mut estimator = quantized_estimator(0.5);
            estimator.n_rounds = 24;
            estimator.n_members = case.n_members;
            estimator.learning_rate = 0.8.into();
            estimator.leaf_smoothing_lambda = 0.25;
            estimator.max_depth = 2;
            estimator.max_leaves = 4;
            estimator.validation_fraction = Some(0.2);
            estimator.validation_criterion = case.criterion;
            estimator.early_stopping_rounds = Some(2);
            estimator.x_split_backend = case.x_backend;
            estimator.x_max_bins = 8;
            estimator.seed = Some(6);
            estimator.fit_frames(&x, &y).unwrap();
            estimator
        };

        let first = fit();
        let repeated = fit();
        assert_eq!(first.n_members(), case.n_members, "{}", case.name);
        assert_eq!(
            bincode::serialize(&first.members).unwrap(),
            bincode::serialize(&repeated.members).unwrap(),
            "{}: repeated fixed-seed fitted members differed",
            case.name,
        );

        let counts = first.member_layer_counts();
        let histories = first.validation_losses();
        assert!(
            counts
                .iter()
                .all(|&count| count > 0 && count < first.n_rounds),
            "{}: patience-based early stopping was not exercised: {counts:?}",
            case.name,
        );
        assert!(
            histories.iter().zip(&counts).all(|(history, &count)| {
                history.len() == (count + 2).min(first.n_rounds)
                    && !history.is_empty()
                    && history.iter().all(|loss| loss.is_finite())
            }),
            "{}: invalid validation histories: {histories:?}",
            case.name,
        );

        let (domain_low, domain_high) = first.quantized_domain_indices().unwrap();
        let resolution = first.quantized_resolution().unwrap();
        let representatives = (domain_low..=domain_high)
            .map(|index| index as f64 * resolution)
            .collect::<Vec<_>>();
        for &query_x in &[0.1, 0.5, 0.9] {
            let query =
                PTFrame::from_columns([("x", floats(vec![query_x; representatives.len()]))])
                    .unwrap();
            let pmf = first.predict_pmf(&query, &representatives).unwrap();
            assert!(
                pmf.iter().all(|mass| mass.is_finite() && *mass >= 0.0),
                "{}: query {query_x} returned invalid PMF {pmf:?}",
                case.name,
            );
            assert_close(
                pmf.iter().sum::<f64>(),
                1.0,
                &format!("{} query {query_x} PMF normalization", case.name),
            );
        }
    }
}

#[test]
fn smoothing_aware_mode_changes_quantized_projected_growth_and_preserves_pmf() {
    let x = PTFrame::from_columns([("x", floats(vec![0.0; 15]))]).unwrap();
    let mut outcomes = vec![0.0];
    outcomes.extend(vec![0.5; 7]);
    outcomes.extend(vec![1.0; 7]);
    let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();

    let fit = |split_gain_mode| {
        let mut estimator = FlowPartitionTree {
            n_rounds: 1,
            n_members: 1,
            base_cdf_kind: BaseCdfKind::Affine,
            boundaries_expansion_factor: 0.0,
            max_depth: 1,
            max_leaves: 2,
            learning_rate: 0.3.into(),
            leaf_smoothing_lambda: 10.0,
            split_gain_mode,
            validation_fraction: Some(0.0),
            early_stopping_rounds: None,
            min_samples_xy: 1.0,
            min_samples_y: 0.0,
            ..Default::default()
        };
        estimator.dtype_overrides.insert(
            "y".to_string(),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        );
        estimator.fit_frames(&x, &y).unwrap();
        estimator
    };
    let ordinary = fit(FlowSplitGainMode::Unconstrained);
    let smoothed = fit(FlowSplitGainMode::SmoothingAware);
    let realized = fit(FlowSplitGainMode::Realized);

    assert_ne!(
        bincode::serialize(&ordinary.members[0].layers[0].tree.split_history).unwrap(),
        bincode::serialize(&smoothed.members[0].layers[0].tree.split_history).unwrap(),
    );

    let query = PTFrame::from_columns([("x", floats(vec![0.0; 3]))]).unwrap();
    let query_outcomes = [0.0, 0.5, 1.0];
    for estimator in [&ordinary, &smoothed, &realized] {
        let pmf = estimator.predict_pmf(&query, &query_outcomes).unwrap();
        assert!(pmf.iter().all(|mass| mass.is_finite()));
        assert!(pmf.iter().all(|&mass| mass >= 0.0));
        assert!((pmf.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    let layer = &realized.members[0].layers[0];
    let split = layer
        .tree
        .split_history
        .first()
        .expect("fixture must produce a projected split");
    let score = |index: usize| {
        let node = &layer.tree.nodes[index];
        let m = node.w_xy;
        let q = node.w_x * node.cell.target_volume();
        let lambda = realized.leaf_smoothing_lambda;
        let smoothed_ratio = (m.max(0.0) + lambda) / (q.max(0.0) + lambda);
        let c = layer.eta.mul_add(smoothed_ratio, 1.0 - layer.eta);
        realized.objective.cell_score(m, m / c) - (c * q - q)
    };
    let expected_gain = (score(split.left_child_index) + score(split.right_child_index)
        - score(split.parent_index))
        / x.height() as f64;
    assert!((split.gain - expected_gain).abs() <= 1e-12);
}

fn only_member(estimator: &FlowPartitionTree, member_index: usize) -> FlowPartitionTree {
    let mut one = estimator.clone();
    one.members = vec![estimator.members[member_index].clone()];
    one
}

fn average(values: impl Iterator<Item = f64>, count: usize) -> f64 {
    values.sum::<f64>() / count as f64
}

const CRPS10_LEVELS: [f64; 10] = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95];

fn pinball(tau: f64, residual: f64) -> f64 {
    if residual >= 0.0 {
        tau * residual
    } else {
        (tau - 1.0) * residual
    }
}

fn retained_quantized_prefix_losses(
    fitted: &FlowPartitionTree,
    validation_x: &PTFrame,
    observations: &[f64],
    criterion: ValidationCriterion,
) -> Vec<f64> {
    let levels: &[f64] = match criterion {
        ValidationCriterion::Mae => &[0.5],
        ValidationCriterion::Crps => &CRPS10_LEVELS,
        ValidationCriterion::Nll => panic!("quantized quantile oracle does not score NLL"),
    };
    (1..=fitted.member_layer_counts()[0])
        .map(|prefix| {
            let mut prefix_model = fitted.clone();
            prefix_model.members[0].layers.truncate(prefix);
            let quantiles = prefix_model
                .predict_quantiles(validation_x, levels)
                .unwrap();
            quantiles
                .iter()
                .zip(observations)
                .map(|(row, &observation)| match criterion {
                    ValidationCriterion::Mae => (observation - row[0]).abs(),
                    ValidationCriterion::Crps => {
                        0.2 * CRPS10_LEVELS
                            .iter()
                            .zip(row)
                            .map(|(&tau, &quantile)| pinball(tau, observation - quantile))
                            .sum::<f64>()
                    }
                    ValidationCriterion::Nll => unreachable!(),
                })
                .sum::<f64>()
                / observations.len() as f64
        })
        .collect()
}

#[test]
fn quantized_quantile_histories_match_prefix_scores_at_representatives() {
    let n_rows = 160;
    let seed = 7;
    let resolution = 0.5;
    let mut state = 701_u64
        .wrapping_mul(2862933555777941757)
        .wrapping_add(3037000493);
    let mut nextf = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    let mut x_values = Vec::with_capacity(n_rows);
    let mut raw_outcomes = Vec::with_capacity(n_rows);
    for _ in 0..n_rows {
        let feature = 10.0 * nextf();
        let representative =
            ((2.0 * feature + (nextf() - 0.5) * (0.5 + 0.3 * feature)) / resolution).round()
                * resolution;
        x_values.push(feature);
        raw_outcomes.push(representative + 0.2);
    }
    let x = PTFrame::from_columns([("x", floats(x_values))]).unwrap();
    let y = PTFrame::from_columns([("y", floats(raw_outcomes.clone()))]).unwrap();

    for validation_criterion in [ValidationCriterion::Mae, ValidationCriterion::Crps] {
        let mut estimator = quantized_estimator(resolution);
        estimator.n_rounds = 5;
        estimator.max_depth = 2;
        estimator.max_leaves = 4;
        estimator.validation_fraction = Some(0.2);
        estimator.validation_criterion = validation_criterion;
        estimator.early_stopping_rounds = None;
        estimator.learning_rate = 0.1.into();
        estimator.seed = Some(seed);
        estimator.fit_frames(&x, &y).unwrap();

        let retained = estimator.member_layer_counts()[0];
        assert!(
            retained >= 2,
            "criterion={validation_criterion:?}: fixture must retain multiple prefixes"
        );
        assert!(
            estimator.members[0]
                .layers
                .iter()
                .all(|layer| !layer.tree.split_history.is_empty()),
            "criterion={validation_criterion:?}: every retained layer must split"
        );
        assert!(
            estimator.members[0]
                .layers
                .iter()
                .all(|layer| layer.tree.depth() == 2),
            "criterion={validation_criterion:?}: every retained layer must reach depth two"
        );
        assert!(
            estimator.members[0].layers.iter().any(|layer| {
                layer
                    .tree
                    .split_history
                    .iter()
                    .any(|record| record.split_kind == SplitKind::YSplit)
            }),
            "criterion={validation_criterion:?}: fixture must include a target split"
        );

        let indices = validation_indices(n_rows, 0.2, seed);
        let validation_x = take_rows_for_test(&x, &indices);
        let mut first_prefix_model = estimator.clone();
        first_prefix_model.members[0].layers.truncate(1);
        let first_medians = first_prefix_model
            .predict_quantiles(&validation_x, &[0.5])
            .unwrap();
        let fitted_medians = estimator.predict_quantiles(&validation_x, &[0.5]).unwrap();
        assert!(
            first_medians
                .iter()
                .zip(&fitted_medians)
                .any(|(first, fitted)| (first[0] - fitted[0]).abs() > 1e-12),
            "criterion={validation_criterion:?}: later retained maps must not all be identity"
        );
        let raw_validation = indices
            .iter()
            .map(|&row| raw_outcomes[row])
            .collect::<Vec<_>>();
        let representative_validation = raw_validation
            .iter()
            .map(|&value| (value / resolution).round() * resolution)
            .collect::<Vec<_>>();
        let oracle = retained_quantized_prefix_losses(
            &estimator,
            &validation_x,
            &representative_validation,
            validation_criterion,
        );
        let raw_oracle = retained_quantized_prefix_losses(
            &estimator,
            &validation_x,
            &raw_validation,
            validation_criterion,
        );
        let history = &estimator.validation_losses()[0];

        assert!(
            history.len() == oracle.len(),
            "criterion={validation_criterion:?}"
        );
        for (&actual, &expected) in history.iter().zip(&oracle) {
            assert!(
                (actual - expected).abs() <= 3e-10,
                "criterion={validation_criterion:?}: {actual} != {expected}"
            );
        }
        assert!(
            history
                .iter()
                .zip(raw_oracle)
                .any(|(&actual, raw)| (actual - raw).abs() > 1e-6),
            "criterion={validation_criterion:?}: raw offsets unexpectedly matched representative quantile score"
        );
    }
}

fn quantized_lattice_representatives(fitted: &FlowPartitionTree) -> Vec<f64> {
    let (low, high) = fitted.quantized_domain_indices().unwrap();
    let resolution = fitted.quantized_resolution().unwrap();
    (low..=high)
        .map(|index| index as f64 * resolution)
        .collect()
}

#[test]
fn quantized_quantiles_choose_the_first_representative_at_cdf_edges() {
    let x = PTFrame::from_columns([(
        "x",
        floats((0..80).map(|row| row as f64).collect::<Vec<_>>()),
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        floats(
            (0..80)
                .map(|row| if row < 40 { -1.0 } else { 1.0 })
                .collect::<Vec<_>>(),
        ),
    )])
    .unwrap();
    let query = PTFrame::from_columns([("x", floats([0.0]))]).unwrap();

    let mut fitted = quantized_estimator(0.5);
    fitted.n_rounds = 5;
    fitted.max_depth = 2;
    fitted.max_leaves = 4;
    fitted.learning_rate = 1.0.into();
    fitted.boundaries_expansion_factor = 0.0;
    fitted.fit_frames(&x, &y).unwrap();

    let representatives = quantized_lattice_representatives(&fitted);
    assert!(
        representatives.len() >= 3,
        "fixture must have interior lattice representatives"
    );
    let retained = fitted.member_layer_counts()[0];
    assert!(retained >= 2, "fixture must retain multiple prefixes");
    assert!(
        fitted.members[0]
            .layers
            .iter()
            .all(|layer| !layer.tree.split_history.is_empty()),
        "every retained layer must split"
    );
    assert!(
        fitted.members[0]
            .layers
            .iter()
            .all(|layer| layer.tree.depth() == 2),
        "every retained layer must reach depth two"
    );
    assert!(
        fitted.members[0].layers.iter().any(|layer| {
            layer
                .tree
                .split_history
                .iter()
                .any(|record| record.split_kind == SplitKind::YSplit)
        }),
        "fixture must include a target split"
    );

    let mut first_cdf_edges = None;
    let mut full_cdf_edges = None;
    for prefix in 1..=retained {
        let mut prefix_model = fitted.clone();
        prefix_model.members[0].layers.truncate(prefix);
        let distribution = prefix_model
            .predict_quantized_proba(&query)
            .unwrap()
            .pop()
            .unwrap();
        let cdf_edges = representatives
            .iter()
            .map(|&representative| distribution.quantized_cdf(representative).unwrap())
            .collect::<Vec<_>>();
        let quantiles = prefix_model.predict_quantiles(&query, &cdf_edges).unwrap();

        if prefix == 1 {
            first_cdf_edges = Some(cdf_edges.clone());
        }
        if prefix == retained {
            full_cdf_edges = Some(cdf_edges.clone());
        }

        assert_eq!(quantiles[0].len(), representatives.len());
        assert_eq!(quantiles[0][0], representatives[0]);
        assert_eq!(
            *quantiles[0].last().unwrap(),
            *representatives.last().unwrap()
        );
        for (index, (&edge, &actual)) in cdf_edges.iter().zip(&quantiles[0]).enumerate() {
            let expected = representatives
                .iter()
                .zip(&cdf_edges)
                .find(|&(_, &cdf)| cdf >= edge)
                .map(|(&representative, _)| representative)
                .unwrap();
            assert_eq!(
                actual, expected,
                "prefix={prefix}, representative_index={index}, edge={edge}"
            );
        }
    }
    assert!(
        first_cdf_edges
            .unwrap()
            .iter()
            .zip(full_cdf_edges.unwrap().iter())
            .any(|(first, fitted)| (first - fitted).abs() > 1e-12),
        "later retained maps must not all be identity"
    );
}

fn validation_indices(n_rows: usize, fraction: f64, seed: u64) -> Vec<usize> {
    let mut indices = (0..n_rows).collect::<Vec<_>>();
    indices.shuffle(&mut StdRng::seed_from_u64(seed));
    indices.truncate((fraction * n_rows as f64).floor() as usize);
    indices
}

fn take_rows_for_test(frame: &PTFrame, indices: &[usize]) -> PTFrame {
    frame.take(indices).unwrap()
}

#[test]
fn repeated_continuous_values_stay_continuous() {
    let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats([0.0, 0.0, 1.0, 1.0]))]).unwrap();
    let mut estimator = FlowPartitionTree {
        n_rounds: 1,
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    assert_eq!(estimator.target_kind(), Some(FlowTargetKind::Continuous));
}

#[test]
fn explicit_quantized_singletons_use_projected_fit() {
    let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats([-0.5, 0.0, 0.5, 1.0]))]).unwrap();
    let mut estimator = quantized_estimator(0.5);
    estimator.fit_frames(&x, &y).unwrap();
    assert!(matches!(
        estimator.target_kind(),
        Some(FlowTargetKind::QuantizedContinuous { resolution, .. })
            if resolution == 0.5
    ));

    let bytes = bincode::serialize(&estimator).unwrap();
    let restored: FlowPartitionTree = bincode::deserialize(&bytes).unwrap();
    assert_eq!(restored.target_kind(), estimator.target_kind());
    assert_eq!(
        restored.quantized_resolution(),
        estimator.quantized_resolution()
    );
    assert_eq!(
        restored.quantized_domain_indices(),
        estimator.quantized_domain_indices(),
    );
    assert_eq!(bincode::serialize(&restored).unwrap(), bytes);

    let query = PTFrame::from_columns([("x", floats([0.5, 2.5]))]).unwrap();
    let expected_segments = estimator
        .predict_quantized_proba(&query)
        .unwrap()
        .into_iter()
        .map(|distribution| distribution.quantized_mass_segments().unwrap())
        .collect::<Vec<_>>();
    let restored_segments = restored
        .predict_quantized_proba(&query)
        .unwrap()
        .into_iter()
        .map(|distribution| distribution.quantized_mass_segments().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(restored_segments, expected_segments);
}

#[test]
fn integer_target_dtype_is_rejected() {
    let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0]))]).unwrap();
    let y = PTFrame::from_columns([(
        "y",
        std::sync::Arc::new(arrow_array::Int64Array::from_iter([0_i64, 1, 2, 3]))
            as arrow_array::ArrayRef,
    )])
    .unwrap();
    let mut estimator = FlowPartitionTree {
        n_rounds: 1,
        ..Default::default()
    };
    estimator
        .dtype_overrides
        .insert("y".to_string(), LogicalDType::Integer);
    let error = estimator.fit_frames(&x, &y).unwrap_err().to_string();
    assert!(
        error.contains("Continuous or QuantizedContinuous"),
        "{error}"
    );
}

#[test]
fn quantized_target_rejects_continuous_density_grid() {
    let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats([-0.5, 0.0, 0.5, 1.0]))]).unwrap();
    let query = PTFrame::from_columns([("x", floats([0.5]))]).unwrap();
    let mut estimator = quantized_estimator(0.5);
    estimator.fit_frames(&x, &y).unwrap();

    assert!(matches!(
        estimator.predict_density_grid(&query),
        Err(PredictError::InvalidInput(message))
            if message.contains("unavailable for quantized targets")
    ));
}

fn fit_five_bin_estimator() -> FlowPartitionTree {
    let x = PTFrame::from_columns([(
        "x",
        floats([
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
        ]),
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        floats([
            -1.0, -0.5, 0.0, 0.5, 1.0, -1.0, -0.5, 0.0, 0.5, 1.0, -1.0, -0.5, 0.0, 0.5, 1.0,
        ]),
    )])
    .unwrap();
    let mut estimator = quantized_estimator(0.5);
    estimator.fit_frames(&x, &y).unwrap();
    assert_eq!(estimator.quantized_domain_indices(), Some((-2, 2)));
    estimator
}

#[test]
fn quantized_flow_exports_one_flat_run_batch() {
    let estimator = fit_five_bin_estimator();
    let query = PTFrame::from_columns([("x", floats([2.5, 12.5]))]).unwrap();

    let batch = estimator.predict_quantized_proba_batch(&query).unwrap();

    assert_eq!(batch.n_rows(), 2);
    assert_eq!(batch.resolution(), 0.5);
    assert_eq!(batch.domain(), (-2, 2));
    assert_eq!(batch.row_offsets().len(), 3);
    assert_eq!(batch.row_offsets()[0], 0);
    assert_eq!(
        *batch.row_offsets().last().unwrap(),
        batch.low_indices().len()
    );
    assert_eq!(batch.low_indices().len(), batch.high_indices().len());
    assert_eq!(batch.low_indices().len(), batch.atom_masses().len());
}

#[test]
fn empty_quantized_query_exports_an_empty_batch() {
    let estimator = fit_five_bin_estimator();
    let query = PTFrame::from_columns([("x", floats(Vec::<f64>::new()))]).unwrap();
    let batch = estimator.predict_quantized_proba_batch(&query).unwrap();

    assert_eq!(batch.row_offsets(), &[0]);
    assert!(batch.low_indices().is_empty());
}

#[test]
fn quantized_predict_proba_returns_packed_rows() {
    let estimator = fit_five_bin_estimator();
    let query = PTFrame::from_columns([("x", floats([2.5]))]).unwrap();
    let rows = estimator.predict_quantized_proba(&query).unwrap();
    let _: &[QuantizedRunDistribution] = &rows;
    assert!(!rows[0].runs().is_empty());
}

#[test]
fn quantized_batch_evaluators_match_the_existing_rows() {
    let estimator = fit_five_bin_estimator();
    let query = PTFrame::from_columns([("x", floats([2.5, 12.5]))]).unwrap();
    let rows = estimator.predict_quantized_proba(&query).unwrap();
    let batch = estimator.predict_quantized_proba_batch(&query).unwrap();
    let outcomes = [0.24, 0.74];
    let probabilities = [0.35, 0.8];

    assert_eq!(
        batch.quantized_mass(&outcomes).unwrap(),
        rows.iter()
            .zip(outcomes)
            .map(|(row, value)| row.quantized_mass(value).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        batch.quantized_cdf(&outcomes).unwrap(),
        rows.iter()
            .zip(outcomes)
            .map(|(row, value)| row.quantized_cdf(value).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        batch.quantized_pdf(&outcomes).unwrap(),
        rows.iter()
            .zip(outcomes)
            .map(|(row, value)| row.quantized_pdf(value).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        batch.quantized_quantile(&probabilities).unwrap(),
        rows.iter()
            .zip(probabilities)
            .map(|(row, value)| row.quantized_quantile(value).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(batch.take(&[1, 0]).unwrap().n_rows(), 2);
    assert!(
        batch
            .take(&[2])
            .unwrap_err()
            .to_string()
            .contains("row position 2")
    );
    assert!(batch.quantized_mass(&[0.0]).is_err());
}

#[test]
fn packed_batch_rejects_malformed_parts() {
    assert!(
        QuantizedRunBatch::from_parts(
            0.5,
            (-1, 1),
            vec![0, 2],
            vec![-1, 1],
            vec![-1, 1],
            vec![0.5, 0.5],
        )
        .unwrap_err()
        .to_string()
        .contains("expected the next run to start at 0")
    );

    assert!(
        QuantizedRunBatch::from_parts(0.5, (-1, 1), vec![0, 1], vec![-1], vec![1, 1], vec![1.0],)
            .unwrap_err()
            .to_string()
            .contains("run-array lengths")
    );
}

#[test]
fn packed_batch_rejects_empty_logical_rows_in_every_constructor() {
    let raw = QuantizedRunBatch::from_parts(1.0, (0, 0), vec![0, 0], vec![], vec![], vec![])
        .unwrap_err()
        .to_string();
    assert!(raw.contains("row 0 has no runs"));

    let canonical =
        QuantizedRunBatch::from_canonical_parts(1.0, (0, 0), vec![0, 0], vec![], vec![], vec![])
            .unwrap_err()
            .to_string();
    assert!(canonical.contains("row 0 has no runs"));

    let offsets = [0, 0];
    let borrowed = QuantizedRunBatchView::from_parts(1.0, (0, 0), &offsets, &[], &[], &[])
        .unwrap_err()
        .to_string();
    assert!(borrowed.contains("row 0 has no runs"));

    let trailing_empty_row = QuantizedRunBatch::from_parts(
        1.0,
        (0, 1),
        vec![0, 2, 2],
        vec![0, 1],
        vec![0, 1],
        vec![0.5, 0.5],
    )
    .unwrap_err()
    .to_string();
    assert!(trailing_empty_row.contains("row 1 has no runs"));

    assert_eq!(
        QuantizedRunBatch::from_rows(1.0, (0, 0), vec![])
            .unwrap()
            .n_rows(),
        0
    );
    let valid = QuantizedRunBatch::from_parts(1.0, (0, 0), vec![0, 1], vec![0], vec![0], vec![1.0])
        .unwrap();
    assert_eq!(valid.take(&[]).unwrap().n_rows(), 0);
}

#[test]
fn packed_batch_malformed_run_errors_identify_row_and_run() {
    let error =
        QuantizedRunBatch::from_parts(1.0, (0, 0), vec![0, 1], vec![0], vec![-1], vec![1.0])
            .unwrap_err()
            .to_string();
    assert!(error.contains("row 0 run 0"));
}

#[test]
fn borrowed_quantized_run_batch_rejects_noncanonical_storage() {
    let offsets = [0, 1];
    let low = [0];
    let high = [0];
    let raw_mass = [2.0];
    assert!(
        QuantizedRunBatchView::from_parts(1.0, (0, 0), &offsets, &low, &high, &raw_mass)
            .unwrap_err()
            .to_string()
            .contains("canonical normalized atom mass")
    );
}

#[test]
fn packed_batch_normalizes_owned_parts_but_not_borrowed_parts() {
    let batch = QuantizedRunBatch::from_parts(
        1.0,
        (0, 1),
        vec![0, 2],
        vec![0, 1],
        vec![0, 1],
        vec![1.0, 3.0],
    )
    .unwrap();
    assert_eq!(batch.atom_masses(), &[0.25, 0.75]);

    let offsets = [0, 2];
    let low = [0, 1];
    let high = [0, 1];
    let raw_masses = [1.0, 3.0];
    assert!(
        QuantizedRunBatchView::from_parts(1.0, (0, 1), &offsets, &low, &high, &raw_masses,)
            .is_err()
    );
}

#[test]
fn packed_batch_rejects_rows_with_mismatched_metadata() {
    let matching = QuantizedRunDistribution::new(
        target_name("y"),
        1.0,
        (0, 0),
        vec![QuantizedMassRun::new(0, 0, 1.0)],
    )
    .unwrap();
    let mismatched = QuantizedRunDistribution::new(
        target_name("y"),
        0.5,
        (0, 0),
        vec![QuantizedMassRun::new(0, 0, 1.0)],
    )
    .unwrap();
    assert!(
        QuantizedRunBatch::from_rows(1.0, (0, 0), vec![matching, mismatched])
            .unwrap_err()
            .to_string()
            .contains("metadata")
    );
}

fn enumerated_masses(distribution: &QuantizedRunDistribution) -> [(f64, f64); 5] {
    [-1.0, -0.5, 0.0, 0.5, 1.0].map(|representative| {
        (
            representative,
            distribution.quantized_mass(representative).unwrap(),
        )
    })
}

fn enumerated_cdf(atoms: &[(f64, f64)], y: f64) -> f64 {
    atoms
        .iter()
        .filter(|(representative, _)| *representative <= y)
        .map(|(_, mass)| mass)
        .sum()
}

fn enumerated_quantile(atoms: &[(f64, f64)], alpha: f64) -> f64 {
    if alpha <= 0.0 {
        return atoms[0].0;
    }
    let alpha = alpha.min(1.0);
    let mut cumulative = 0.0;
    for &(representative, mass) in atoms {
        cumulative += mass;
        if cumulative >= alpha {
            return representative;
        }
    }
    atoms.last().unwrap().0
}

#[test]
fn sparse_public_predictions_match_five_bin_enumeration() {
    let estimator = fit_five_bin_estimator();
    let query = PTFrame::from_columns([("x", floats([2.5, 12.5, 2.5, 12.5]))]).unwrap();
    let outcomes = [0.24, 0.74, 0.24, 0.74];
    let paired_alphas = [0.35, 0.8, -0.25, 1.25];
    let all_alphas = [-0.25, 0.0, 0.35, 0.8, 1.0, 1.25];
    let distributions = estimator.predict_quantized_proba(&query).unwrap();
    let means = estimator
        .predict(&query)
        .unwrap()
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .iter()
        .map(Option::unwrap)
        .collect::<Vec<_>>();
    let cdfs = estimator.predict_cdf(&query, &outcomes).unwrap();
    let paired_quantiles = estimator
        .predict_quantile_pairs(&query, &paired_alphas)
        .unwrap();
    let quantiles = estimator.predict_quantiles(&query, &all_alphas).unwrap();
    let pmfs = estimator.predict_pmf(&query, &outcomes).unwrap();
    let pdfs = estimator.predict_pdf(&query, &outcomes).unwrap();
    let log_probs = estimator.predict_log_prob(&query, &outcomes).unwrap();

    assert_eq!(distributions.len(), query.height());
    for (row, distribution) in distributions.iter().enumerate() {
        let segments = distribution.quantized_mass_segments().unwrap();
        let total = segments
            .iter()
            .map(|(low, high, atom_mass)| {
                (i128::from(*high) - i128::from(*low) + 1) as f64 * atom_mass
            })
            .sum::<f64>();
        assert!((total - 1.0).abs() < 1e-10);
        assert!(
            (distribution.quantized_pdf(0.0).unwrap() * 0.5
                - distribution.quantized_mass(0.0).unwrap())
            .abs()
                < 1e-12
        );

        let atoms = enumerated_masses(distribution);
        let expected_mean = atoms
            .iter()
            .map(|(representative, mass)| representative * mass)
            .sum::<f64>();
        assert!((means[row] - expected_mean).abs() < 1e-12);
        assert!((cdfs[row] - enumerated_cdf(&atoms, outcomes[row])).abs() < 1e-12);
        assert_eq!(
            paired_quantiles[row],
            enumerated_quantile(&atoms, paired_alphas[row])
        );
        for (index, &alpha) in all_alphas.iter().enumerate() {
            assert_eq!(quantiles[row][index], enumerated_quantile(&atoms, alpha));
        }
        let expected_mass = distribution.quantized_mass(outcomes[row]).unwrap();
        assert!((pmfs[row] - expected_mass).abs() < 1e-12);
        assert!((pdfs[row] * 0.5 - expected_mass).abs() < 1e-12);
        assert!((log_probs[row] - expected_mass.ln()).abs() < 1e-12);
    }
}

#[test]
fn mass_quantizes_raw_values_but_cdf_orders_lattice_representatives() {
    let estimator = fit_five_bin_estimator();
    let same_query = PTFrame::from_columns([("x", floats([7.0, 7.0, 7.0]))]).unwrap();
    let outcomes = [0.02, 0.24, 0.26];
    let masses = estimator.predict_pmf(&same_query, &outcomes).unwrap();
    let cdfs = estimator.predict_cdf(&same_query, &outcomes).unwrap();

    assert!((masses[0] - masses[1]).abs() < 1e-12);
    assert!((masses[1] - masses[2]).abs() > 1e-12);
    assert!((cdfs[0] - cdfs[1]).abs() < 1e-12);
    assert!((cdfs[1] - cdfs[2]).abs() < 1e-12);
}

#[test]
fn continuous_paired_probability_methods_keep_density_semantics() {
    let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats([-1.0, 0.0, 1.0, 2.0]))]).unwrap();
    let query = PTFrame::from_columns([("x", floats([0.5, 2.5]))]).unwrap();
    let outcomes = [0.0, 1.0];
    let mut estimator = FlowPartitionTree {
        n_rounds: 1,
        n_members: 1,
        base_cdf_kind: partition_tree::flow::BaseCdfKind::Affine,
        boundaries_expansion_factor: 0.0,
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();

    let pmfs = estimator.predict_pmf(&query, &outcomes).unwrap();
    let pdfs = estimator.predict_pdf(&query, &outcomes).unwrap();
    let log_probs = estimator.predict_log_prob(&query, &outcomes).unwrap();

    assert!(matches!(
        estimator.predict_quantized_proba(&query),
        Err(PredictError::InvalidInput(message))
            if message.contains("unavailable for continuous targets")
    ));
    assert_eq!(pmfs, vec![0.0, 0.0]);
    for row in 0..query.height() {
        assert!(pdfs[row].is_finite() && pdfs[row] > 0.0);
        assert!((log_probs[row] - pdfs[row].ln()).abs() < 1e-12);
    }
}

fn fit_unconditional_ensemble(values: Vec<f64>, expansion: f64) -> FlowPartitionTree {
    let x = PTFrame::from_columns([("x", floats(vec![0.0; values.len()]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats(values))]).unwrap();
    let mut fitted = quantized_estimator(1.0);
    fitted.n_members = 9;
    fitted.n_exhaustive_members = 1;
    fitted.member_pair_budget = Some(4);
    fitted.n_rounds = 30;
    fitted.max_depth = usize::MAX;
    fitted.max_leaves = 32;
    fitted.min_samples_xy = 0.0;
    fitted.min_samples_split = 50.0;
    fitted.min_gain = 1e-9;
    fitted.min_volume_fraction = 0.01;
    fitted.leaf_smoothing_lambda = 1.0;
    fitted.base_cdf_kind = BaseCdfKind::Affine;
    fitted.boundaries_expansion_factor = expansion;
    fitted.fit_frames(&x, &y).unwrap();
    fitted
}

#[test]
fn quantized_tail_gain_respects_mass_and_volume_limits() {
    let x = PTFrame::from_columns([("x", floats([0.0; 4]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats([0.0, 0.0, 1.0, 1.0]))]).unwrap();
    for (xy, y_min, volume) in [(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 0.3)] {
        let mut fitted = quantized_estimator(1.0);
        fitted.n_members = 2;
        fitted.n_rounds = 1;
        fitted.max_leaves = 2;
        fitted.min_samples_xy = xy;
        fitted.min_samples_y = y_min;
        fitted.min_volume_fraction = volume;
        fitted.min_gain = 1e-9;
        fitted.boundaries_expansion_factor = 2.0;
        fitted.fit_frames(&x, &y).unwrap();
        // Four equal bins, with data in the middle two. Trimming one empty bin
        // raises the remaining density by 4/3. The central cut has zero gain.
        let splits = &fitted.members[0].layers[0].tree.split_history;
        if xy == 0.0 && y_min == 0.0 && volume == 0.0 {
            assert_close(splits[0].gain, (4.0_f64 / 3.0).ln(), "tail gain");
        } else {
            assert!(splits.is_empty());
        }

        let sampled = &fitted.members[1].layers[0].tree;
        if xy == 0.0 && y_min == 0.0 && volume == 0.0 {
            assert_eq!(sampled.split_history.len(), 1);
        }
        for split in &sampled.split_history {
            let left = &sampled.nodes[split.left_child_index];
            let cut = left.cell.target_volume();
            assert!(0.25 < cut && cut < 0.75 && cut != 0.5);
            assert_close(left.w_xy, 8.0 * (cut - 0.25), "mass below sampled cut");
            for child in [left, &sampled.nodes[split.right_child_index]] {
                assert!(child.w_xy >= xy && child.w_y >= y_min);
                assert!(child.cell.target_volume() >= volume);
            }
        }
    }
}

#[test]
fn quantized_ensemble_learns_binary_imbalance() {
    let mut values = vec![0.0; 1000];
    values[900..].fill(1.0);
    let fitted = fit_unconditional_ensemble(values, 0.0);
    let x = PTFrame::from_columns([("x", floats([0.0]))]).unwrap();
    let mean = fitted.predict_pmf(&x, &[1.0]).unwrap()[0];
    assert!((mean - 0.1).abs() < 0.001, "mean = {mean}");
}

#[test]
fn quantized_ensemble_concentrates_on_skewed_observed_support() {
    let values = (0..=1000)
        .map(|i| (100.0 * (i as f64 / 1000.0).powi(4)).round())
        .collect();
    let fitted = fit_unconditional_ensemble(values, 0.2);
    let x = PTFrame::from_columns([("x", floats(vec![0.0; 101]))]).unwrap();
    let support: Vec<_> = (0..=100).map(f64::from).collect();
    let mass: f64 = fitted.predict_pmf(&x, &support).unwrap().iter().sum();
    assert!(mass > 0.95, "mass on observed support = {mass}");
}

#[test]
fn quantized_target_fits_random_pair_members_and_preserves_anchor() {
    let x = PTFrame::from_columns([(
        "x",
        floats((0..60).map(|value| value as f64).collect::<Vec<_>>()),
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        floats(
            (0..60)
                .map(|row| [-1.0, -0.5, 0.0, 0.5, 1.0][row % 5])
                .collect::<Vec<_>>(),
        ),
    )])
    .unwrap();

    let mut ensemble = quantized_estimator(0.5);
    ensemble.n_members = 5;
    ensemble.fit_frames(&x, &y).unwrap();

    let mut anchor = quantized_estimator(0.5);
    anchor.n_members = 1;
    anchor.fit_frames(&x, &y).unwrap();

    assert_eq!(ensemble.n_members(), 5);

    assert_eq!(
        bincode::serialize(&ensemble.members[0].layers).unwrap(),
        bincode::serialize(&anchor.members[0].layers).unwrap(),
    );
}

#[test]
fn quantized_ensemble_predictions_are_exact_member_law_mixtures() {
    let x = PTFrame::from_columns([(
        "x",
        floats((0..75).map(|value| value as f64).collect::<Vec<_>>()),
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        floats(
            (0..75)
                .map(|row| [-1.0, -0.5, 0.0, 0.0, 0.5][row % 5])
                .collect::<Vec<_>>(),
        ),
    )])
    .unwrap();
    let query = PTFrame::from_columns([("x", floats([5.0, 35.0, 70.0]))]).unwrap();
    let outcomes = [-0.5, 0.0, 0.5];
    let mut estimator = quantized_estimator(0.5);
    estimator.n_members = 5;
    estimator.fit_frames(&x, &y).unwrap();

    let pmf = estimator.predict_pmf(&query, &outcomes).unwrap();
    let cdf = estimator.predict_cdf(&query, &outcomes).unwrap();
    let mean = estimator
        .predict(&query)
        .unwrap()
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .iter()
        .map(Option::unwrap)
        .collect::<Vec<_>>();
    let singleton_predictions = (0..estimator.members.len())
        .map(|member| {
            let singleton = only_member(&estimator, member);
            let member_mean = singleton
                .predict(&query)
                .unwrap()
                .batch()
                .column_by_name("y")
                .unwrap()
                .as_primitive::<arrow_array::types::Float64Type>()
                .iter()
                .map(Option::unwrap)
                .collect::<Vec<_>>();
            (
                singleton.predict_pmf(&query, &outcomes).unwrap(),
                singleton.predict_cdf(&query, &outcomes).unwrap(),
                member_mean,
            )
        })
        .collect::<Vec<_>>();

    for row in 0..query.height() {
        assert!(
            (pmf[row]
                - average(
                    singleton_predictions.iter().map(|values| values.0[row]),
                    estimator.members.len(),
                ))
            .abs()
                < 1e-12
        );
        assert!(
            (cdf[row]
                - average(
                    singleton_predictions.iter().map(|values| values.1[row]),
                    estimator.members.len(),
                ))
            .abs()
                < 1e-12
        );
        assert!(
            (mean[row]
                - average(
                    singleton_predictions.iter().map(|values| values.2[row]),
                    estimator.members.len(),
                ))
            .abs()
                < 1e-12
        );
    }
}

#[test]
fn quantized_random_pair_members_are_seeded_deterministically_and_diversify_target_grids() {
    let y_values = (0..30)
        .map(|row| 0.05 * (row % 6) as f64)
        .chain((0..30).map(|row| 0.75 + 0.05 * (row % 6) as f64))
        .collect::<Vec<_>>();
    let x = PTFrame::from_columns([("x", floats(vec![0.0; y_values.len()]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats(y_values))]).unwrap();
    let mut first = quantized_estimator(0.05);
    first.n_members = 5;
    first.n_rounds = 2;
    first.max_depth = 1;
    first.max_leaves = 2;
    first.learning_rate = 0.5.into();
    first.row_subsampling_per_tree = None;
    first.col_subsample_per_node = None;
    first.row_subsampling_per_tree_with_replacement = false;
    first.fit_frames(&x, &y).unwrap();

    let mut second = quantized_estimator(0.05);
    second.n_members = 5;
    second.n_rounds = 2;
    second.max_depth = 1;
    second.max_leaves = 2;
    second.learning_rate = 0.5.into();
    second.row_subsampling_per_tree = None;
    second.col_subsample_per_node = None;
    second.row_subsampling_per_tree_with_replacement = false;
    second.fit_frames(&x, &y).unwrap();

    assert_eq!(
        bincode::serialize(&first.members).unwrap(),
        bincode::serialize(&second.members).unwrap(),
    );
    assert!(first.members[1..].iter().any(|member| {
        bincode::serialize(&member.layers).unwrap()
            != bincode::serialize(&first.members[0].layers).unwrap()
    }));
}

#[test]
fn quantized_members_record_independent_early_stopping_histories() {
    let x_values = (0..240)
        .map(|row| ((row * 37) % 241) as f64 / 240.0)
        .collect::<Vec<_>>();
    let y_values = x_values
        .iter()
        .enumerate()
        .map(|(row, &x)| {
            let center: i64 = if x < 1.0 / 3.0 {
                -1
            } else if x < 2.0 / 3.0 {
                0
            } else {
                1
            };
            let jitter = ((row * 13) % 3) as i64 - 1;
            (center + jitter).clamp(-2, 2) as f64 * 0.5
        })
        .collect::<Vec<_>>();
    let x = PTFrame::from_columns([("x", floats(x_values))]).unwrap();
    let y = PTFrame::from_columns([("y", floats(y_values))]).unwrap();
    for criterion in [ValidationCriterion::Mae, ValidationCriterion::Crps] {
        let fit = || {
            let mut estimator = quantized_estimator(0.5);
            estimator.n_members = 5;
            estimator.n_rounds = 24;
            estimator.learning_rate = 0.8.into();
            estimator.max_depth = 2;
            estimator.max_leaves = 4;
            // This split and seed expose member-local validation histories.
            estimator.validation_fraction = Some(0.2);
            estimator.validation_criterion = criterion;
            estimator.early_stopping_rounds = Some(2);
            estimator.seed = Some(6);
            estimator.fit_frames(&x, &y).unwrap();
            estimator
        };

        let first = fit();
        let second = fit();
        let counts = first.member_layer_counts();
        let histories = first.validation_losses();
        assert!(
            histories.windows(2).any(|pair| pair[0] != pair[1]),
            "criterion={criterion:?}: validation histories were not member-local"
        );
        assert!(histories.iter().zip(&counts).all(|(losses, &count)| {
            losses.len() == (count + 2).min(first.n_rounds)
                && !losses.is_empty()
                && losses.iter().all(|loss| loss.is_finite() && *loss >= 0.0)
        }));
        assert_eq!(
            bincode::serialize(&first.members).unwrap(),
            bincode::serialize(&second.members).unwrap()
        );
        let bytes = bincode::serialize(&first).unwrap();
        let restored: FlowPartitionTree = bincode::deserialize(&bytes).unwrap();
        assert_eq!(restored.validation_criterion, criterion);
        assert_eq!(restored.member_layer_counts(), counts);
        assert_eq!(restored.validation_losses(), first.validation_losses());
    }
}

#[test]
fn quantized_even_member_count_is_supported() {
    let x = PTFrame::from_columns([(
        "x",
        floats((0..24).map(|value| value as f64).collect::<Vec<_>>()),
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        floats(
            (0..24)
                .map(|row| [-0.5, 0.0, 0.5][row % 3])
                .collect::<Vec<_>>(),
        ),
    )])
    .unwrap();
    let mut estimator = quantized_estimator(0.5);
    estimator.n_members = 4;
    estimator.fit_frames(&x, &y).unwrap();
}

#[test]
fn quantized_failed_refit_preserves_fitted_predictions_and_metadata() {
    let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats([-0.5, 0.0, 0.5, 1.0]))]).unwrap();
    let query = PTFrame::from_columns([("x", floats([0.25, 2.75]))]).unwrap();
    let mut estimator = quantized_estimator(0.5);
    estimator.fit_frames(&x, &y).unwrap();

    let before_predictions = estimator
        .predict(&query)
        .unwrap()
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .iter()
        .map(Option::unwrap)
        .collect::<Vec<_>>();
    let before_segments = estimator
        .predict_quantized_proba(&query)
        .unwrap()
        .into_iter()
        .map(|distribution| distribution.quantized_mass_segments().unwrap())
        .collect::<Vec<_>>();
    let before_fitted_state = bincode::serialize(&(
        &estimator.base_cdf,
        &estimator.target_kind,
        &estimator.feature_category_labels,
        &estimator.members,
        &estimator.y_col,
        &estimator.feature_schema,
    ))
    .unwrap();

    estimator.dtype_overrides.insert(
        "y".to_string(),
        LogicalDType::quantized_continuous(1.0).unwrap(),
    );
    let refit_x = PTFrame::from_columns([("x", floats([0.0, 1.0]))]).unwrap();
    let refit_y = PTFrame::from_columns([("y", floats([0.0, 1.0]))]).unwrap();
    let validation_x = PTFrame::from_columns([("x", floats([0.5]))]).unwrap();
    let validation_y = PTFrame::from_columns([("y", floats([2.0]))]).unwrap();
    let error = estimator
        .fit_with_validation(&refit_x, &refit_y, &validation_x, &validation_y)
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("outside the shared fitted domain"),
        "{error}"
    );
    assert_eq!(
        bincode::serialize(&(
            &estimator.base_cdf,
            &estimator.target_kind,
            &estimator.feature_category_labels,
            &estimator.members,
            &estimator.y_col,
            &estimator.feature_schema,
        ))
        .unwrap(),
        before_fitted_state
    );
    let after_predictions = estimator
        .predict(&query)
        .unwrap()
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .iter()
        .map(Option::unwrap)
        .collect::<Vec<_>>();
    let after_segments = estimator
        .predict_quantized_proba(&query)
        .unwrap()
        .into_iter()
        .map(|distribution| distribution.quantized_mass_segments().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(after_predictions, before_predictions);
    assert_eq!(after_segments, before_segments);
}

#[test]
fn quantized_paired_predictions_validate_lengths_and_finite_inputs() {
    let estimator = fit_five_bin_estimator();
    let query = PTFrame::from_columns([("x", floats([0.5, 4.5]))]).unwrap();

    let length_errors = [
        (
            "predict_cdf",
            estimator.predict_cdf(&query, &[0.0]).unwrap_err(),
        ),
        (
            "predict_pmf",
            estimator.predict_pmf(&query, &[0.0]).unwrap_err(),
        ),
        (
            "predict_pdf",
            estimator.predict_pdf(&query, &[0.0]).unwrap_err(),
        ),
        (
            "predict_log_prob",
            estimator.predict_log_prob(&query, &[0.0]).unwrap_err(),
        ),
    ];
    for (operation, error) in length_errors {
        assert!(matches!(
            error,
            PredictError::InvalidInput(message)
                if message.contains(operation)
                    && message.contains("2 rows")
                    && message.contains("1 outcomes")
        ));
    }

    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let outcomes = [invalid, 0.0];
        let finite_errors = [
            (
                "predict_cdf",
                estimator.predict_cdf(&query, &outcomes).unwrap_err(),
            ),
            (
                "predict_pmf",
                estimator.predict_pmf(&query, &outcomes).unwrap_err(),
            ),
            (
                "predict_pdf",
                estimator.predict_pdf(&query, &outcomes).unwrap_err(),
            ),
            (
                "predict_log_prob",
                estimator.predict_log_prob(&query, &outcomes).unwrap_err(),
            ),
        ];
        for (operation, error) in finite_errors {
            assert!(matches!(
                error,
                PredictError::InvalidInput(message)
                    if message.contains(operation)
                        && message.contains("finite")
                        && message.contains("row 0")
            ));
        }
    }
}

#[test]
fn quantized_quantiles_validate_paired_lengths_and_nonfinite_inputs() {
    let estimator = fit_five_bin_estimator();
    let query = PTFrame::from_columns([("x", floats([0.5, 4.5]))]).unwrap();

    let length_error = estimator
        .predict_quantile_pairs(&query, &[0.5])
        .unwrap_err();
    assert!(matches!(
        length_error,
        PredictError::InvalidInput(message)
            if message.contains("predict_quantile_pairs")
                && message.contains("2 rows")
                && message.contains("1 probabilities")
    ));

    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let paired_error = estimator
            .predict_quantile_pairs(&query, &[invalid, 0.5])
            .unwrap_err();
        assert!(matches!(
            paired_error,
            PredictError::InvalidInput(message)
                if message.contains("quantile probabilities must be finite")
                    && message.contains("row 0")
        ));

        let grid_error = estimator
            .predict_quantiles(&query, &[0.5, invalid])
            .unwrap_err();
        assert!(matches!(
            grid_error,
            PredictError::InvalidInput(message)
                if message.contains("quantile probabilities must be finite")
                    && message.contains("index 1")
        ));
    }
}
