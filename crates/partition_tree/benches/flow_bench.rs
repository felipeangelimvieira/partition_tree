#[path = "../tests/support/flow_frame.rs"]
mod flow_frame;
use arrow_array::cast::AsArray;
use flow_frame::floats;
use partition_tree::PTFrame;
use std::hint::black_box;
use std::time::Duration;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use partition_tree::dataset_view::LogicalDType;
use partition_tree::flow::{BaseCdfKind, FlowPartitionTree, ValidationCriterion};
use partition_tree::x_split::XSplitBackend;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

fn benchmark_x_backend() -> XSplitBackend {
    match std::env::var("FLOW_X_SPLIT_BACKEND").as_deref() {
        Ok("histogram") => XSplitBackend::Histogram,
        Ok("exact") => XSplitBackend::Exact,
        Err(_) => XSplitBackend::default(),
        Ok(other) => panic!("FLOW_X_SPLIT_BACKEND must be 'exact' or 'histogram', got '{other}'"),
    }
}

fn flow_data(n_rows: usize, n_features: usize) -> (PTFrame, PTFrame) {
    let columns: Vec<_> = (0..n_features)
        .map(|feature| {
            let values: Vec<f64> = (0..n_rows)
                .map(|row| {
                    let mixed = (row as u64)
                        .wrapping_mul(6364136223846793005_u64)
                        .wrapping_add((feature as u64).wrapping_mul(1442695040888963407_u64));
                    ((mixed >> 11) as f64 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
                })
                .collect();
            (format!("x{feature}"), floats(values))
        })
        .collect();
    let x = PTFrame::from_columns(columns).unwrap();
    let x0 = x
        .batch()
        .column_by_name("x0")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>();
    let x1 = x
        .batch()
        .column_by_name(if n_features > 1 { "x1" } else { "x0" })
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>();
    let y_values: Vec<f64> = x0
        .iter()
        .map(Option::unwrap)
        .zip(x1.iter().map(Option::unwrap))
        .enumerate()
        .map(|(row, (a, b))| {
            let noise = ((row.wrapping_mul(48271) % 1024) as f64 / 1024.0) - 0.5;
            2.0 * a + b.sin() + noise * (0.2 + a.abs())
        })
        .collect();
    (x, PTFrame::from_columns([("y", floats(y_values))]).unwrap())
}

fn flow_model(n_rounds: usize, x_split_backend: XSplitBackend) -> FlowPartitionTree {
    FlowPartitionTree {
        n_rounds,
        max_depth: 4,
        max_leaves: 12,
        min_samples_xy: 4.0,
        min_samples_x: 4.0,
        base_cdf_kind: BaseCdfKind::Marginal,
        x_split_backend,
        x_max_bins: 256,
        seed: Some(17),
        ..Default::default()
    }
}

fn flow_member_model(
    n_rounds: usize,
    x_split_backend: XSplitBackend,
    base_cdf_kind: BaseCdfKind,
    n_members: usize,
) -> FlowPartitionTree {
    let mut model = flow_model(n_rounds, x_split_backend);
    model.base_cdf_kind = base_cdf_kind;
    model.n_members = n_members;
    model
}

fn quantized_benchmark_data(n_rows: usize, quantized: bool) -> (PTFrame, PTFrame) {
    let (x, continuous) = flow_data(n_rows, 4);
    if !quantized {
        return (x, continuous);
    }
    let values = continuous
        .batch()
        .column_by_name("y")
        .unwrap()
        .as_primitive::<arrow_array::types::Float64Type>()
        .iter()
        .map(Option::unwrap)
        .map(|value| value.round().clamp(-3.0, 3.0))
        .collect::<Vec<_>>();
    (x, PTFrame::from_columns([("y", floats(values))]).unwrap())
}

fn continuous_benchmark_model() -> FlowPartitionTree {
    let mut model = flow_model(8, benchmark_x_backend());
    model.n_members = 1;
    model.max_leaves = 10;
    model
}

fn quantized_benchmark_model(resolution: f64, n_rounds: usize) -> FlowPartitionTree {
    let mut model = flow_model(n_rounds, benchmark_x_backend());
    model.n_members = 1;
    model.max_leaves = 10;
    model.dtype_overrides.insert(
        "y".to_string(),
        LogicalDType::quantized_continuous(resolution).unwrap(),
    );
    model
}

fn validation_benchmark_model(
    n_rounds: usize,
    base_cdf_kind: BaseCdfKind,
    quantized: bool,
    criterion: ValidationCriterion,
) -> FlowPartitionTree {
    let mut model = flow_model(n_rounds, benchmark_x_backend());
    model.n_members = 1;
    model.max_depth = 4;
    model.max_leaves = 12;
    model.validation_fraction = Some(0.2);
    model.early_stopping_rounds = None;
    model.base_cdf_kind = base_cdf_kind;
    model.validation_criterion = criterion;
    if quantized {
        model.dtype_overrides.insert(
            "y".to_string(),
            LogicalDType::quantized_continuous(1.0).unwrap(),
        );
    }
    model
}

fn benchmark_training_fold(
    x: &PTFrame,
    y: &PTFrame,
    validation_fraction: f64,
    seed: u64,
) -> (PTFrame, PTFrame) {
    let n_validation = (validation_fraction * x.height() as f64).floor() as usize;
    let mut rows = (0..x.height()).collect::<Vec<_>>();
    rows.shuffle(&mut StdRng::seed_from_u64(seed));
    (
        x.take(&rows[n_validation..]).unwrap(),
        y.take(&rows[n_validation..]).unwrap(),
    )
}

fn validation_regimes() -> [(&'static str, BaseCdfKind, bool); 2] {
    [
        ("continuous_marginal", BaseCdfKind::Marginal, false),
        ("quantized_uniform", BaseCdfKind::Marginal, true),
    ]
}

fn configure(group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>) {
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(8));
}

fn bench_fit_rows(c: &mut Criterion) {
    let x_split_backend = benchmark_x_backend();
    let mut group = c.benchmark_group("flow_fit_rows");
    configure(&mut group);
    for n_rows in [1_000_usize, 5_000, 20_000] {
        let (x, y) = flow_data(n_rows, 8);
        group.bench_with_input(BenchmarkId::from_parameter(n_rows), &n_rows, |b, _| {
            b.iter_batched(
                || flow_model(12, x_split_backend),
                |mut model| black_box(model.fit_frames(black_box(&x), black_box(&y)).unwrap()),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn bench_fit_width(c: &mut Criterion) {
    let x_split_backend = benchmark_x_backend();
    let mut group = c.benchmark_group("flow_fit_width");
    configure(&mut group);
    for n_features in [4_usize, 16, 32, 64] {
        let (x, y) = flow_data(3_000, n_features);
        group.bench_with_input(
            BenchmarkId::from_parameter(n_features),
            &n_features,
            |b, _| {
                b.iter_batched(
                    || flow_model(12, x_split_backend),
                    |mut model| black_box(model.fit_frames(black_box(&x), black_box(&y)).unwrap()),
                    BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_fit_rounds(c: &mut Criterion) {
    let x_split_backend = benchmark_x_backend();
    let mut group = c.benchmark_group("flow_fit_rounds");
    configure(&mut group);
    let (x, y) = flow_data(3_000, 12);
    for rounds in [4_usize, 12, 24] {
        group.bench_with_input(
            BenchmarkId::from_parameter(rounds),
            &rounds,
            |b, &rounds| {
                b.iter_batched(
                    || flow_model(rounds, x_split_backend),
                    |mut model| black_box(model.fit_frames(black_box(&x), black_box(&y)).unwrap()),
                    BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_affine(c: &mut Criterion) {
    let mut group = c.benchmark_group("flow_affine");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
    let backend = benchmark_x_backend();
    let rounds = 8;
    for (rows, features) in [(1_200, 3), (6_000, 24)] {
        let (x, y) = flow_data(rows, features);
        let query = x.slice(0, 250);
        for members in [1, 9] {
            let case = format!("{rows}x{features}_{members}_members");
            let make_model = || {
                let mut model = flow_member_model(rounds, backend, BaseCdfKind::Affine, members);
                model.n_exhaustive_members = 1;
                model.member_pair_budget = Some(4);
                model.boundaries_expansion_factor = 0.2;
                model.validation_fraction = Some(0.0);
                model.early_stopping_rounds = None;
                model
            };
            let mut fitted = make_model();
            fitted.fit_frames(&x, &y).unwrap();
            assert_eq!(fitted.member_layer_counts(), vec![rounds; members]);

            group.bench_function(BenchmarkId::new("fit", &case), |b| {
                b.iter_batched(
                    make_model,
                    |mut model| black_box(model.fit_frames(black_box(&x), black_box(&y)).unwrap()),
                    BatchSize::SmallInput,
                )
            });
            group.bench_function(BenchmarkId::new("mean", &case), |b| {
                b.iter(|| black_box(fitted.predict(black_box(&query)).unwrap()))
            });
        }
    }
    group.finish();
}

fn bench_prediction(c: &mut Criterion) {
    // Each backend is fitted before the timed loop. These cases compare
    // end-to-end prediction for the resulting exact/histogram model shapes;
    // X-split search itself is not active during prediction.
    let x_split_backend = benchmark_x_backend();
    let (x_train, y_train) = flow_data(4_000, 12);
    let (x_query, _) = flow_data(2_000, 12);
    let mut model = flow_model(24, x_split_backend);
    model.fit_frames(&x_train, &y_train).unwrap();
    let split_count: usize = model.members[0]
        .layers
        .iter()
        .map(|layer| layer.tree.split_history.len())
        .sum();
    let leaf_count: usize = model.members[0]
        .layers
        .iter()
        .map(|layer| layer.tree.leaves.len())
        .sum();
    eprintln!(
        "flow_predict end-to-end model: backend={x_split_backend:?}, layers={}, splits={split_count}, leaves={leaf_count}; split search is not timed",
        model.member_layer_counts()[0]
    );
    let ys = vec![0.25; x_query.height()];
    let alphas = [0.1, 0.5, 0.9];

    let mut group = c.benchmark_group("flow_predict");
    configure(&mut group);
    group.bench_function("mean", |b| {
        b.iter(|| black_box(model.predict(black_box(&x_query)).unwrap()))
    });
    group.bench_function("density", |b| {
        b.iter(|| black_box(model.predict_density_grid(black_box(&x_query)).unwrap()))
    });
    group.bench_function("cdf", |b| {
        b.iter(|| {
            black_box(
                model
                    .predict_cdf(black_box(&x_query), black_box(&ys))
                    .unwrap(),
            )
        })
    });
    group.bench_function("quantiles", |b| {
        b.iter(|| {
            black_box(
                model
                    .predict_quantiles(black_box(&x_query), black_box(&alphas))
                    .unwrap(),
            )
        })
    });
    group.finish();
}

fn bench_prediction_member(c: &mut Criterion) {
    let x_split_backend = benchmark_x_backend();
    let (x_train, y_train) = flow_data(4_000, 12);
    let (x_query, _) = flow_data(2_000, 12);
    let x_one = x_query.slice(0, 1);
    let alphas = [0.1, 0.5, 0.9];

    let mut group = c.benchmark_group("flow_predict_member");
    configure(&mut group);

    for n_members in [1_usize, 3, 9, 17] {
        let mut marginal = flow_member_model(24, x_split_backend, BaseCdfKind::Marginal, n_members);
        marginal.fit_frames(&x_train, &y_train).unwrap();

        let members = marginal.n_members();
        assert_eq!(members, n_members);

        for (batch, query) in [("one", &x_one), ("large", &x_query)] {
            let outcomes = vec![0.25; query.height()];

            group.bench_with_input(
                BenchmarkId::new("mean_marginal", format!("members_{members}_{batch}")),
                query,
                |b, query| b.iter(|| black_box(marginal.predict(black_box(query)).unwrap())),
            );
            group.bench_with_input(
                BenchmarkId::new("cdf", format!("members_{members}_{batch}")),
                query,
                |b, query| {
                    b.iter(|| {
                        black_box(
                            marginal
                                .predict_cdf(black_box(query), black_box(&outcomes))
                                .unwrap(),
                        )
                    })
                },
            );
            group.bench_with_input(
                BenchmarkId::new("density", format!("members_{members}_{batch}")),
                query,
                |b, query| {
                    b.iter(|| black_box(marginal.predict_density_grid(black_box(query)).unwrap()))
                },
            );
            group.bench_with_input(
                BenchmarkId::new("quantiles", format!("members_{members}_{batch}")),
                query,
                |b, query| {
                    b.iter(|| {
                        black_box(
                            marginal
                                .predict_quantiles(black_box(query), black_box(&alphas))
                                .unwrap(),
                        )
                    })
                },
            );
        }

        eprintln!(
            "flow_predict_member: backend={x_split_backend:?}, members={members}, retained_layers={:?}",
            marginal.member_layer_counts(),
        );
    }

    group.finish();
}

fn bench_quantized_targets(c: &mut Criterion) {
    let mut group = c.benchmark_group("flow_quantized_targets");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
    for n_rows in [1_000_usize, 5_000, 20_000] {
        for (regime, quantized) in [("continuous", false), ("explicit_quantized", true)] {
            let (x, y) = quantized_benchmark_data(n_rows, quantized);
            group.bench_with_input(BenchmarkId::new(regime, n_rows), &n_rows, |b, _| {
                b.iter_batched(
                    || {
                        if quantized {
                            quantized_benchmark_model(1.0, 8)
                        } else {
                            continuous_benchmark_model()
                        }
                    },
                    |mut model| black_box(model.fit_frames(black_box(&x), black_box(&y)).unwrap()),
                    BatchSize::SmallInput,
                )
            });
        }
    }
    for n_rows in [1_000_usize, 5_000, 20_000] {
        let (x, y) = quantized_benchmark_data(n_rows, true);
        for rounds in [8_usize, 24] {
            group.bench_with_input(
                BenchmarkId::new(format!("explicit_quantized_rounds_{rounds}"), n_rows),
                &n_rows,
                |b, _| {
                    b.iter_batched(
                        || quantized_benchmark_model(1.0, rounds),
                        |mut model| {
                            black_box(model.fit_frames(black_box(&x), black_box(&y)).unwrap())
                        },
                        BatchSize::SmallInput,
                    )
                },
            );
        }
    }
    group.finish();
}

fn bench_validation_criterion(c: &mut Criterion) {
    let mut group = c.benchmark_group("flow_validation_scoring");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    for (regime, base, quantized) in validation_regimes() {
        let (x, y) = quantized_benchmark_data(3_000, quantized);
        let (training_x, training_y) = benchmark_training_fold(&x, &y, 0.2, 17);
        for rounds in [8_usize, 24, 50, 100] {
            group.bench_with_input(
                BenchmarkId::new(format!("{regime}/disabled"), rounds),
                &rounds,
                |b, &rounds| {
                    b.iter_batched(
                        || {
                            let mut model = validation_benchmark_model(
                                rounds,
                                base,
                                quantized,
                                ValidationCriterion::Nll,
                            );
                            model.validation_fraction = Some(0.0);
                            model
                        },
                        |mut model| {
                            black_box(
                                model
                                    .fit_frames(black_box(&training_x), black_box(&training_y))
                                    .unwrap(),
                            )
                        },
                        BatchSize::SmallInput,
                    )
                },
            );

            for criterion in [
                ValidationCriterion::Nll,
                ValidationCriterion::Mae,
                ValidationCriterion::Crps,
            ] {
                group.bench_with_input(
                    BenchmarkId::new(format!("{regime}/{}", criterion.as_str()), rounds),
                    &rounds,
                    |b, &rounds| {
                        b.iter_batched(
                            || validation_benchmark_model(rounds, base, quantized, criterion),
                            |mut model| {
                                black_box(model.fit_frames(black_box(&x), black_box(&y)).unwrap())
                            },
                            BatchSize::SmallInput,
                        )
                    },
                );
            }
        }
    }
    group.finish();
}

fn bench_validation_early_stopping(c: &mut Criterion) {
    let (x, y) = flow_data(10_000, 4);
    let mut group = c.benchmark_group("flow_validation_early_stopping");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    for criterion in [
        ValidationCriterion::Nll,
        ValidationCriterion::Mae,
        ValidationCriterion::Crps,
    ] {
        for members in [1_usize, 5] {
            let make_model = || {
                let mut model =
                    validation_benchmark_model(50, BaseCdfKind::Marginal, false, criterion);
                model.n_members = members;
                model.early_stopping_rounds = Some(5);
                model
            };
            let mut inspected = make_model();
            inspected.fit_frames(&x, &y).unwrap();
            eprintln!(
                "criterion={}, members={}, retained_layers={:?}, final_losses={:?}",
                criterion.as_str(),
                members,
                inspected.member_layer_counts(),
                inspected
                    .validation_losses()
                    .iter()
                    .map(|losses| losses.last().copied())
                    .collect::<Vec<_>>(),
            );

            group.bench_function(
                BenchmarkId::new(criterion.as_str(), format!("members_{members}")),
                |b| {
                    b.iter_batched(
                        make_model,
                        |mut model| {
                            black_box(model.fit_frames(black_box(&x), black_box(&y)).unwrap())
                        },
                        BatchSize::SmallInput,
                    )
                },
            );
        }
    }

    let (quantized_x, quantized_y) = quantized_benchmark_data(10_000, true);
    let regime = "quantized_uniform_nll";
    let make_model = || {
        let mut model =
            validation_benchmark_model(100, BaseCdfKind::Marginal, true, ValidationCriterion::Nll);
        model.early_stopping_rounds = Some(5);
        model
    };
    let mut inspected = make_model();
    inspected.fit_frames(&quantized_x, &quantized_y).unwrap();
    eprintln!(
        "regime={regime}, retained_layers={:?}, final_losses={:?}",
        inspected.member_layer_counts(),
        inspected
            .validation_losses()
            .iter()
            .map(|losses| losses.last().copied())
            .collect::<Vec<_>>(),
    );

    group.bench_function(BenchmarkId::new(regime, "max_rounds_100_patience_5"), |b| {
        b.iter_batched(
            make_model,
            |mut model| {
                black_box(
                    model
                        .fit_frames(black_box(&quantized_x), black_box(&quantized_y))
                        .unwrap(),
                )
            },
            BatchSize::SmallInput,
        )
    });
    group.finish();
}

fn bench_validation_memory(c: &mut Criterion) {
    let (x, y) = flow_data(10_000, 4);
    let mut group = c.benchmark_group("flow_validation_memory");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));

    for criterion in [
        ValidationCriterion::Nll,
        ValidationCriterion::Mae,
        ValidationCriterion::Crps,
    ] {
        group.bench_function(criterion.as_str(), |b| {
            b.iter_batched(
                || {
                    let mut model =
                        validation_benchmark_model(50, BaseCdfKind::Marginal, false, criterion);
                    model.n_members = 5;
                    model
                },
                |mut model| black_box(model.fit_frames(black_box(&x), black_box(&y)).unwrap()),
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_fit_rows,
    bench_fit_width,
    bench_fit_rounds,
    bench_affine,
    bench_prediction,
    bench_prediction_member,
    bench_quantized_targets,
    bench_validation_criterion,
    bench_validation_early_stopping,
    bench_validation_memory
);
criterion_main!(benches);
