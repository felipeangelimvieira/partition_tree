#[path = "support/flow_frame.rs"]
mod flow_frame;
use arrow_array::cast::AsArray;
use flow_frame::floats;
use partition_tree::PTFrame;
use partition_tree::api::{FitError, PredictError};
use partition_tree::flow::{BaseCdfKind, FlowPartitionTree, ValidationCriterion};
use partition_tree::learning_rate::LearningRateSchedule;
use partition_tree::split_result::SplitKind;
use partition_tree::x_split::XSplitBackend;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

fn hetero_data(n: usize, seed: u64) -> (PTFrame, PTFrame) {
    // Deterministic pseudo-random: x uniform in [0,10), y = x + noise scaled by x.
    let mut s = seed
        .wrapping_mul(2862933555777941757)
        .wrapping_add(3037000493);
    let mut nextf = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let x = 10.0 * nextf();
        let noise = (nextf() - 0.5) * (0.5 + 0.3 * x);
        xs.push(x);
        ys.push(2.0 * x + noise);
    }
    (
        PTFrame::from_columns([("x0", floats(xs))]).unwrap(),
        PTFrame::from_columns([("y", floats(ys))]).unwrap(),
    )
}

fn scaled_target(y: &PTFrame, factor: f64) -> PTFrame {
    let vals: Vec<f64> = y
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .iter()
        .map(Option::unwrap)
        .map(|v| v * factor)
        .collect();
    PTFrame::from_columns([("y", floats(vals))]).unwrap()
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

const CRPS10_LEVELS: [f64; 10] = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95];

fn pinball(tau: f64, residual: f64) -> f64 {
    if residual >= 0.0 {
        tau * residual
    } else {
        (tau - 1.0) * residual
    }
}

fn retained_prefix_quantile_losses(
    fitted: &FlowPartitionTree,
    validation_x: &PTFrame,
    observations: &[f64],
    criterion: ValidationCriterion,
) -> Vec<f64> {
    let levels: &[f64] = match criterion {
        ValidationCriterion::Mae => &[0.5],
        ValidationCriterion::Crps => &CRPS10_LEVELS,
        ValidationCriterion::Nll => panic!("quantile oracle does not score NLL"),
    };
    let retained = fitted.member_layer_counts()[0];
    (1..=retained)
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

fn split_signature(est: &FlowPartitionTree) -> Vec<Vec<(String, SplitKind)>> {
    est.members[0]
        .layers
        .iter()
        .map(|layer| {
            layer
                .tree
                .split_history
                .iter()
                .map(|rec| (rec.col_name.clone(), rec.split_kind))
                .collect()
        })
        .collect()
}

#[test]
fn continuous_flow_uses_unit_reference_in_every_layer() {
    let (x, y) = hetero_data(256, 17);
    let mut violations = Vec::new();
    for (x_split_backend, row_subsampling_per_tree) in [
        (XSplitBackend::Exact, None),
        (XSplitBackend::Histogram, Some(0.8)),
    ] {
        for base_cdf_kind in [BaseCdfKind::Affine, BaseCdfKind::MarginalExpanded] {
            let mut model = FlowPartitionTree {
                x_split_backend,
                row_subsampling_per_tree,
                base_cdf_kind,
                boundaries_expansion_factor: 0.2,
                seed: Some(17),
                n_rounds: 4,
                n_members: 2,
                n_exhaustive_members: 1,
                member_pair_budget: Some(4),
                max_leaves: 8,
                validation_fraction: Some(0.0),
                early_stopping_rounds: None,
                ..Default::default()
            };
            model.fit_frames(&x, &y).unwrap();
            let case = format!("{x_split_backend:?} {base_cdf_kind:?}");
            assert_eq!(model.member_layer_counts(), [4, 4], "{case}");
            for (member, fitted) in model.members.iter().enumerate() {
                for (round, layer) in fitted.layers.iter().enumerate() {
                    let context = format!("{case} member={member} round={round}");
                    let mut rules = layer.tree.nodes[0].cell.target_rules();
                    let (_, rule) = rules.next().expect(&context);
                    assert!(rules.next().is_none(), "{context}");
                    let interval = rule
                        .as_any()
                        .downcast_ref::<partition_tree::rules::ContinuousInterval>()
                        .expect(&context);
                    let bounds = (interval.low, interval.high);
                    if bounds != (0.0, 1.0) || interval.domain != (0.0, 1.0) {
                        violations.push(format!(
                            "{context} bounds={bounds:?} domain={:?}",
                            interval.domain
                        ));
                    }
                }
            }
        }
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn quantile_validation_histories_match_independent_prefix_predictions() {
    let (x, y) = hetero_data(160, 701);
    for validation_criterion in [ValidationCriterion::Mae, ValidationCriterion::Crps] {
        for base_cdf_kind in [
            BaseCdfKind::Marginal,
            BaseCdfKind::MarginalExpanded,
            BaseCdfKind::Affine,
        ] {
            let mut estimator = FlowPartitionTree {
                n_rounds: 5,
                n_members: 1,
                max_depth: 2,
                max_leaves: 4,
                validation_fraction: Some(0.2),
                validation_criterion,
                early_stopping_rounds: None,
                base_cdf_kind,
                learning_rate: LearningRateSchedule::Fixed { rate: 0.1 },
                seed: Some(7),
                ..Default::default()
            };
            estimator.fit_frames(&x, &y).unwrap();

            let retained = estimator.member_layer_counts()[0];
            assert!(
                retained >= 2,
                "criterion={validation_criterion:?}, base={base_cdf_kind:?}: fixture must retain multiple prefixes"
            );
            assert!(
                estimator.members[0]
                    .layers
                    .iter()
                    .all(|layer| !layer.tree.split_history.is_empty()),
                "criterion={validation_criterion:?}, base={base_cdf_kind:?}: every retained layer must split"
            );
            assert!(
                estimator.members[0]
                    .layers
                    .iter()
                    .all(|layer| layer.tree.depth() == 2),
                "criterion={validation_criterion:?}, base={base_cdf_kind:?}: every retained layer must reach depth two"
            );
            assert!(
                estimator.members[0].layers.iter().any(|layer| {
                    layer
                        .tree
                        .split_history
                        .iter()
                        .any(|record| record.split_kind == SplitKind::YSplit)
                }),
                "criterion={validation_criterion:?}, base={base_cdf_kind:?}: fixture must include a target split"
            );

            let indices = validation_indices(x.height(), 0.2, 7);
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
                "criterion={validation_criterion:?}, base={base_cdf_kind:?}: later retained maps must not all be identity"
            );
            let validation_y = indices
                .iter()
                .map(|&row| {
                    y.batch()
                        .column_by_name("y")
                        .unwrap()
                        .as_primitive::<arrow_array::types::Float64Type>()
                        .value(row)
                })
                .collect::<Vec<_>>();
            let oracle = retained_prefix_quantile_losses(
                &estimator,
                &validation_x,
                &validation_y,
                validation_criterion,
            );
            let history = &estimator.validation_losses()[0];
            assert_eq!(
                history.len(),
                oracle.len(),
                "criterion={validation_criterion:?}, base={base_cdf_kind:?}"
            );
            for (&actual, &expected) in history.iter().zip(&oracle) {
                assert!(
                    (actual - expected).abs() <= 3e-10,
                    "criterion={validation_criterion:?}, base={base_cdf_kind:?}: {actual} != {expected}"
                );
            }
        }
    }
}

#[test]
fn bounded_quantile_losses_are_finite_for_a_validation_outcome_outside_training_support() {
    let n_rows = 40;
    let seed = 733;
    let held_out = validation_indices(n_rows, 0.2, seed);
    let outside_row = held_out[0];
    let x = PTFrame::from_columns([(
        "x0",
        floats((0..n_rows).map(|row| row as f64).collect::<Vec<_>>()),
    )])
    .unwrap();
    let outcomes = (0..n_rows)
        .map(|row| {
            if row == outside_row {
                100.0
            } else {
                (row % 7) as f64
            }
        })
        .collect::<Vec<_>>();
    let y = PTFrame::from_columns([("y", floats(outcomes))]).unwrap();
    for validation_criterion in [ValidationCriterion::Mae, ValidationCriterion::Crps] {
        let mut estimator = FlowPartitionTree {
            n_rounds: 3,
            n_members: 1,
            max_depth: 2,
            max_leaves: 4,
            validation_fraction: Some(0.2),
            validation_criterion,
            base_cdf_kind: BaseCdfKind::Affine,
            boundaries_expansion_factor: 0.0,
            seed: Some(seed),
            ..Default::default()
        };

        estimator.fit_frames(&x, &y).unwrap();

        assert!(
            estimator.validation_losses()[0]
                .iter()
                .all(|loss| loss.is_finite() && *loss >= 0.0),
            "criterion={validation_criterion:?}: {:?}",
            estimator.validation_losses()[0]
        );
    }
}

#[test]
fn determinism_same_seed_same_prediction() {
    let (x, y) = hetero_data(400, 7);
    let mk = || {
        let mut e = FlowPartitionTree {
            n_rounds: 12,
            seed: Some(42),
            ..Default::default()
        };
        e.fit(&x, &y, None).unwrap()
    };
    let a = mk().predict(&x).unwrap();
    let b = mk().predict(&x).unwrap();
    assert!(
        a.batch() == b.batch(),
        "same seed must give identical predictions"
    );
}

#[test]
fn empty_fitted_member_vector_returns_not_fitted_from_public_prediction_methods() {
    let (x, y) = hetero_data(120, 83);
    let mut estimator = FlowPartitionTree {
        n_rounds: 2,
        seed: Some(89),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    estimator.members.clear();
    let query = PTFrame::from_columns([("x0", floats([0.0]))]).unwrap();

    assert!(matches!(
        estimator.predict_cdf(&query, &[0.0]),
        Err(PredictError::NotFitted)
    ));
    assert!(matches!(
        estimator.predict(&query),
        Err(PredictError::NotFitted)
    ));
    assert!(matches!(
        estimator.predict_quantiles(&query, &[0.5]),
        Err(PredictError::NotFitted)
    ));
    assert!(matches!(
        estimator.predict_density_grid(&query),
        Err(PredictError::NotFitted)
    ));
}

#[test]
fn predict_cdf_rejects_outcome_length_mismatches_without_panicking() {
    let (x, y) = hetero_data(120, 103);
    let mut estimator = FlowPartitionTree {
        n_rounds: 2,
        seed: Some(107),
        ..Default::default()
    };
    estimator.fit_frames(&x, &y).unwrap();
    let query = PTFrame::from_columns([("x0", floats([0.0, 1.0]))]).unwrap();

    for outcomes in [vec![0.0], vec![0.0, 1.0, 2.0]] {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            estimator.predict_cdf(&query, &outcomes)
        }));
        assert!(matches!(outcome, Ok(Err(PredictError::InvalidInput(_)))));
    }
}

#[test]
fn not_fitted_takes_precedence_over_prediction_specific_validation() {
    let query = PTFrame::from_columns([("x0", floats([0.0, 1.0]))]).unwrap();
    let unfitted = FlowPartitionTree::default();
    assert!(matches!(
        unfitted.predict_cdf(&query, &[0.0]),
        Err(PredictError::NotFitted)
    ));
}

#[test]
fn histogram_flow_predicts_valid_public_outputs() {
    let (x, y) = hetero_data(400, 17);
    let mut est = FlowPartitionTree {
        n_rounds: 8,
        max_depth: 3,
        max_leaves: 8,
        x_split_backend: XSplitBackend::Histogram,
        x_max_bins: 32,
        seed: Some(29),
        ..Default::default()
    };
    let fitted = est.fit(&x, &y, None).unwrap();
    let prediction_rows = x.slice(0, 16);

    let means = fitted.predict(&prediction_rows).unwrap();
    assert!(
        means
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_primitive::<arrow_array::types::Float64Type>()
            .iter()
            .map(Option::unwrap)
            .all(f64::is_finite)
    );

    for distribution in fitted.predict_density_grid(&prediction_rows).unwrap() {
        assert!((distribution.total_mass() - 1.0).abs() < 1e-9);
    }

    let ordered_y: Vec<f64> = (-4..=24).map(f64::from).collect();
    let query = PTFrame::from_columns([("x0", floats(vec![5.0; ordered_y.len()]))]).unwrap();
    let cdf = fitted.predict_cdf(&query, &ordered_y).unwrap();
    assert!(cdf.windows(2).all(|pair| pair[0] <= pair[1] + 1e-10));

    let alphas = [0.1, 0.5, 0.9];
    let quantile_query = PTFrame::from_columns([("x0", floats([5.0]))]).unwrap();
    let quantiles = fitted
        .predict_quantiles(&quantile_query, &alphas)
        .unwrap()
        .remove(0);
    let inverse_query = PTFrame::from_columns([("x0", floats(vec![5.0; alphas.len()]))]).unwrap();
    let inverse_cdf = fitted.predict_cdf(&inverse_query, &quantiles).unwrap();
    for (&actual, &expected) in inverse_cdf.iter().zip(&alphas) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "histogram quantile/CDF inversion mismatch: {actual} != {expected}"
        );
    }
}

#[test]
fn layer_splits_are_invariant_to_affine_y_scale() {
    let (x, y) = hetero_data(500, 13);
    let fit = |target: &PTFrame| {
        let mut e = FlowPartitionTree {
            n_rounds: 8,
            max_leaves: 10,
            max_depth: 5,
            seed: Some(99),
            base_cdf_kind: BaseCdfKind::Marginal,
            ..Default::default()
        };
        e.fit(&x, target, None).unwrap()
    };

    let reference = fit(&y);
    let reference_sig = split_signature(&reference);
    assert!(
        reference_sig
            .iter()
            .flatten()
            .any(|(_, kind)| *kind == SplitKind::XSplit),
        "test data should exercise X-splits"
    );

    for factor in [0.01, 100.0, 1000.0] {
        let scaled = scaled_target(&y, factor);
        let fitted = fit(&scaled);
        assert_eq!(
            split_signature(&fitted),
            reference_sig,
            "flow layer split signature changed under y scale factor {factor}"
        );
    }
}

#[test]
fn cdf_is_monotone_in_y() {
    let (x, y) = hetero_data(400, 3);
    let mut e = FlowPartitionTree {
        n_rounds: 20,
        seed: Some(1),
        ..Default::default()
    };
    let fitted = e.fit(&x, &y, None).unwrap();
    let xq = PTFrame::from_columns([("x0", floats(vec![5.0_f64; 5]))]).unwrap();
    let yq = vec![2.0, 5.0, 8.0, 11.0, 14.0];
    let cdfs = fitted.predict_cdf(&xq, &yq).unwrap();
    for w in cdfs.windows(2) {
        assert!(w[1] + 1e-9 >= w[0], "cdf not monotone: {:?}", cdfs);
    }
}

#[test]
fn more_rounds_reduce_train_nll() {
    // Multi-round flow should fit the heteroscedastic target better than T=1.
    let (x, y) = hetero_data(600, 11);
    let train_nll = |rounds: usize| {
        let mut e = FlowPartitionTree {
            n_rounds: rounds,
            learning_rate: 0.3.into(),
            seed: Some(5),
            base_cdf_kind: BaseCdfKind::Marginal,
            ..Default::default()
        };
        let fitted = e.fit(&x, &y, None).unwrap();
        let yv: Vec<f64> = y
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_primitive::<arrow_array::types::Float64Type>()
            .iter()
            .map(Option::unwrap)
            .collect();
        let grids = fitted.predict_density_grid(&x).unwrap();
        // NLL via density at the true y: locate the containing segment.
        let mut nll = 0.0;
        for (i, dist) in grids.iter().enumerate() {
            let dens = dist
                .pdf_segments()
                .iter()
                .find(|(_, lo, hi)| yv[i] >= *lo && yv[i] <= *hi)
                .map(|(d, _, _)| *d)
                .unwrap_or(1e-9);
            nll -= dens.max(1e-9).ln();
        }
        nll / yv.len() as f64
    };
    let nll1 = train_nll(1);
    let nll20 = train_nll(20);
    assert!(nll20 < nll1, "T=20 NLL {nll20} should beat T=1 NLL {nll1}");
}

#[test]
fn samples_track_the_conditional_cdf() {
    // Quantiles at α = 0.5 should sit near the conditional median; the empirical
    // spread should widen with x for this heteroscedastic target. Pinned to the
    // deterministic single-member greedy configuration: at 600 univariate rows
    // the stochastic ensemble default over-widens the low-noise region on some
    // seeds (see flow-member-diversity notes), which is a default-tuning
    // concern rather than a defect in the transport mechanism under test.
    let (x, y) = hetero_data(600, 9);
    let mut e = FlowPartitionTree {
        n_rounds: 20,
        n_members: 1,
        seed: Some(2),
        validation_fraction: Some(0.0),
        early_stopping_rounds: None,
        base_cdf_kind: BaseCdfKind::Marginal,
        learning_rate: 0.3.into(),
        min_samples_xy: 1.0,
        min_samples_y: 0.0,
        ..Default::default()
    };
    let fitted = e.fit(&x, &y, None).unwrap();
    let xq = PTFrame::from_columns([("x0", floats(vec![1.0, 9.0]))]).unwrap();
    let lo = fitted.predict_quantiles(&xq, &[0.1]).unwrap();
    let hi = fitted.predict_quantiles(&xq, &[0.9]).unwrap();
    let width_lowx = hi[0][0] - lo[0][0];
    let width_highx = hi[1][0] - lo[1][0];
    assert!(width_highx > width_lowx, "interval should widen with x");
}

#[test]
fn marginal_flow_does_not_collapse_into_padded_upper_tail() {
    let n = 512;
    let xs: Vec<f64> = (0..n).map(|i| (i % 64) as f64 / 64.0).collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| {
            let base = ((i * 37) % 100) as f64 / 100.0;
            if i % 17 == 0 { 1.0 } else { base.min(0.98) }
        })
        .collect();
    let x = PTFrame::from_columns([("x0", floats(xs))]).unwrap();
    let y = PTFrame::from_columns([("y", floats(ys.clone()))]).unwrap();

    let mut est = FlowPartitionTree {
        n_rounds: 12,
        learning_rate: 0.3.into(),
        base_cdf_kind: BaseCdfKind::Marginal,
        boundaries_expansion_factor: 5.0,
        max_depth: 3,
        max_leaves: 8,
        min_samples_xy: 8.0,
        min_samples_x: 8.0,
        seed: Some(123),
        ..Default::default()
    };
    let fitted = est.fit(&x, &y, None).unwrap();
    let cdfs = fitted.predict_cdf(&x, &ys).unwrap();
    let mean = cdfs.iter().sum::<f64>() / cdfs.len() as f64;
    let var = cdfs
        .iter()
        .map(|v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / cdfs.len() as f64;

    assert!(
        (0.35..=0.65).contains(&mean),
        "observed fitted-target CDF mean collapsed: {mean}"
    );
    assert!(
        var.sqrt() > 0.23,
        "observed fitted-target CDF spread collapsed: std={}",
        var.sqrt()
    );

    let xq = x.slice(0, 64);
    let pred = fitted.predict(&xq).unwrap();
    let col = pred
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>();
    let vals: Vec<f64> = col.iter().map(Option::unwrap).collect();
    let pred_mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let pred_var = vals
        .iter()
        .map(|v| {
            let d = v - pred_mean;
            d * d
        })
        .sum::<f64>()
        / vals.len() as f64;
    assert!(
        pred_var.sqrt() > 1e-3,
        "predictions are effectively constant: std={}",
        pred_var.sqrt()
    );
    assert!(
        pred_mean <= 1.0 + 1e-9,
        "predictions moved into padded upper tail: mean={pred_mean}"
    );
}

#[test]
fn marginal_expanded_flow_materializes_expanded_positive_density_support() {
    let x = PTFrame::from_columns([("x0", floats(vec![0.0, 0.25, 0.5, 0.75, 1.0]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats(vec![0.0, 0.25, 0.5, 0.75, 1.0]))]).unwrap();
    let mut est = FlowPartitionTree {
        n_rounds: 1,
        learning_rate: 0.3.into(),
        base_cdf_kind: BaseCdfKind::MarginalExpanded,
        base_cdf_knots: 4,
        boundaries_expansion_factor: 0.2,
        max_leaves: 1,
        seed: Some(7),
        ..Default::default()
    };
    let fitted = est.fit(&x, &y, None).unwrap();
    let query = PTFrame::from_columns([("x0", floats(vec![0.5]))]).unwrap();
    let grids = fitted.predict_density_grid(&query).unwrap();
    let segments = grids[0].pdf_segments();

    assert!((segments.first().unwrap().1 + 0.2).abs() < 1e-12);
    assert!((segments.last().unwrap().2 - 1.2).abs() < 1e-12);
    assert!(segments.first().unwrap().0 > 0.0);
    assert!(segments.last().unwrap().0 > 0.0);
}

#[test]
fn flow_learning_rate_schedule_persists_resolved_layer_rates() {
    let (x, y) = hetero_data(120, 71);
    let mut est = FlowPartitionTree {
        n_rounds: 4,
        learning_rate: LearningRateSchedule::Exponential {
            initial: 0.8,
            decay: 0.5,
        },
        max_depth: 0,
        max_leaves: 1,
        ..Default::default()
    };
    let fitted = est.fit(&x, &y, None).unwrap();
    let expected = [0.8, 0.4, 0.2, 0.1];
    assert!(
        fitted.fitted_learning_rates()[0]
            .iter()
            .zip(expected)
            .all(|(actual, expected)| (actual - expected).abs() < 1e-15)
    );
}

#[test]
fn flow_learning_rate_schedule_rejects_initial_rate_above_one() {
    let (x, y) = hetero_data(120, 72);
    let mut est = FlowPartitionTree {
        n_rounds: 2,
        learning_rate: LearningRateSchedule::Exponential {
            initial: 1.1,
            decay: 0.5,
        },
        ..Default::default()
    };

    let error = est.fit(&x, &y, None).unwrap_err();
    assert!(
        matches!(error, FitError::InvalidInput(ref message) if message.contains("at most 1")),
        "{error:?}"
    );
}

#[test]
fn flow_learning_rate_schedule_rejects_rate_one_without_a_positivity_source() {
    let (x, y) = hetero_data(120, 73);
    let mut est = FlowPartitionTree {
        n_rounds: 2,
        learning_rate: 1.0.into(),
        leaf_smoothing_lambda: 0.0,
        min_samples_xy: 0.999,
        ..Default::default()
    };

    let error = est.fit(&x, &y, None).unwrap_err();
    assert!(
        matches!(error, FitError::InvalidInput(ref message) if message.contains("requires positive")),
        "{error:?}"
    );
}

#[test]
fn flow_learning_rate_schedule_matches_retained_validation_prefix() {
    let (x, y) = hetero_data(120, 74);
    let mut est = FlowPartitionTree {
        n_rounds: 8,
        learning_rate: LearningRateSchedule::Exponential {
            initial: 0.8,
            decay: 0.9,
        },
        leaf_smoothing_lambda: 1.0,
        validation_fraction: Some(0.2),
        early_stopping_rounds: Some(2),
        seed: Some(17),
        ..Default::default()
    };

    let fitted = est.fit(&x, &y, None).unwrap();
    assert_eq!(
        fitted.fitted_learning_rates()[0].len(),
        fitted.member_layer_counts()[0]
    );
    let losses = &fitted.validation_losses()[0];
    let best = losses
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0
        + 1;
    assert_eq!(fitted.member_layer_counts()[0], best);
}
