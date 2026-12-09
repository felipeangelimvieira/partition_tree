//! Criterion benchmarks for PartitionForest training and prediction.
//!
//! Run with:
//!   cargo bench --bench forest_bench
//!
//! Results are stored in `target/criterion/` with HTML reports.
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, StringArray};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use estimators::PTFrame;

use partition_tree::{
    ConditionalLogLoss, DTypeRegistry, NativeDataset, PartitionForest, TreeBuilder,
    TreeBuilderConfig,
    artifact::{ArtifactOptions, LoadOptions},
};

// ---------------------------------------------------------------------------
// Data generators
// ---------------------------------------------------------------------------

/// Deterministic regression dataset: y ≈ x1 + 0.5*x2 + noise.
fn make_regression_data(n_rows: usize, n_features: usize) -> (PTFrame, PTFrame) {
    let mut cols: Vec<(String, ArrayRef)> = Vec::with_capacity(n_features);
    for j in 0..n_features {
        let vals: Vec<f64> = (0..n_rows)
            .map(|i| {
                let base = (i as f64) / (n_rows as f64) * 10.0;
                // Deterministic pseudo-noise via modular arithmetic
                let noise = ((i * 7 + j * 13) % 97) as f64 / 97.0 - 0.5;
                base + noise
            })
            .collect();
        cols.push((format!("x{}", j + 1), Arc::new(Float64Array::from(vals))));
    }
    let x = PTFrame::from_columns(cols).unwrap();

    let y_vals: Vec<f64> = (0..n_rows)
        .map(|i| {
            let x1 = (i as f64) / (n_rows as f64) * 10.0;
            let x2 = (i as f64) / (n_rows as f64) * 5.0;
            let noise = ((i * 11 + 3) % 53) as f64 / 53.0 - 0.5;
            x1 + 0.5 * x2 + noise
        })
        .collect();
    let y =
        PTFrame::from_columns([("y", Arc::new(Float64Array::from(y_vals)) as ArrayRef)]).unwrap();

    (x, y)
}

/// Deterministic classification dataset: 3 classes based on x1/x2 regions.
fn make_classification_data(n_rows: usize, n_features: usize) -> (PTFrame, PTFrame) {
    let mut cols: Vec<(String, ArrayRef)> = Vec::with_capacity(n_features);
    for j in 0..n_features {
        let vals: Vec<f64> = (0..n_rows)
            .map(|i| {
                let base = (i as f64) / (n_rows as f64) * 10.0;
                let noise = ((i * 7 + j * 13) % 97) as f64 / 97.0 - 0.5;
                base + noise
            })
            .collect();
        cols.push((format!("x{}", j + 1), Arc::new(Float64Array::from(vals))));
    }
    let x = PTFrame::from_columns(cols).unwrap();

    let target_vals: Vec<&str> = (0..n_rows)
        .map(|i| {
            let x1 = (i as f64) / (n_rows as f64) * 10.0;
            if x1 < 3.3 {
                "A"
            } else if x1 < 6.6 {
                "B"
            } else {
                "C"
            }
        })
        .collect();

    let y = PTFrame::from_columns([(
        "label",
        Arc::new(StringArray::from(target_vals)) as ArrayRef,
    )])
    .unwrap();

    (x, y)
}

fn configured_forest(n_estimators: usize) -> PartitionForest {
    let mut forest = PartitionForest::with_defaults();
    let params = forest.params_mut();
    params.n_estimators = n_estimators;
    params.max_leaves = 31;
    params.seed = Some(42);
    forest
}

// ---------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------

fn bench_single_tree_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("single_tree_build");
    group.sample_size(10);

    for &n_rows in &[500, 2_000, 10_000] {
        let (x, y) = make_regression_data(n_rows, 5);

        let dataset = NativeDataset::training(&x, &y, None, &Default::default()).unwrap();

        group.bench_with_input(BenchmarkId::new("regression", n_rows), &n_rows, |b, _| {
            b.iter(|| {
                let config = TreeBuilderConfig {
                    max_leaves: 31,
                    seed: Some(42),
                    ..Default::default()
                };
                let loss: Box<dyn partition_tree::LossFunc> = Box::new(ConditionalLogLoss);
                let registry = Arc::new(DTypeRegistry::default());
                let builder = TreeBuilder::new(config, loss, registry);
                builder.build(&dataset)
            });
        });
    }

    group.finish();
}

fn bench_forest_fit(c: &mut Criterion) {
    let mut group = c.benchmark_group("forest_fit");
    group.sample_size(10);

    for &(n_rows, n_trees) in &[(1_000, 10), (1_000, 50), (5_000, 10)] {
        let (x, y) = make_regression_data(n_rows, 5);

        group.bench_with_input(
            BenchmarkId::new(format!("rows={n_rows}"), n_trees),
            &n_trees,
            |b, &n_trees| {
                b.iter(|| {
                    let mut forest = configured_forest(n_trees);
                    use estimators::api::Estimator;
                    forest.fit(&x, &y, None).unwrap()
                });
            },
        );
    }

    group.finish();
}

fn bench_forest_predict(c: &mut Criterion) {
    let mut group = c.benchmark_group("forest_predict");
    group.sample_size(10);

    for &(n_rows, n_trees) in &[(1_000, 10), (1_000, 50), (1_000, 100)] {
        let (x_train, y_train) = make_regression_data(n_rows, 5);
        let (x_test, _) = make_regression_data(500, 5);

        let mut forest = configured_forest(n_trees);
        use estimators::api::Estimator;
        let fitted = forest.fit(&x_train, &y_train, None).unwrap();
        let artifact = fitted.to_bytes(ArtifactOptions::production()).unwrap();
        let restored = PartitionForest::from_bytes(&artifact, LoadOptions::default()).unwrap();
        assert_eq!(
            restored.predict(&x_test).unwrap(),
            fitted.predict(&x_test).unwrap()
        );
        assert_eq!(
            restored.apply_x(&x_test).unwrap(),
            fitted.apply_x(&x_test).unwrap()
        );

        group.bench_with_input(BenchmarkId::new("predict", n_trees), &n_trees, |b, _| {
            b.iter(|| fitted.predict(&x_test).unwrap());
        });

        group.bench_with_input(
            BenchmarkId::new("predict_proba", n_trees),
            &n_trees,
            |b, _| {
                b.iter(|| fitted.predict_proba(&x_test).unwrap());
            },
        );

        group.bench_with_input(
            BenchmarkId::new("predict_restored_compact", n_trees),
            &n_trees,
            |b, _| {
                b.iter(|| {
                    black_box(
                        restored
                            .predict(black_box(&x_test))
                            .expect("restored compact prediction must succeed"),
                    )
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("predict_proba_restored_compact", n_trees),
            &n_trees,
            |b, _| {
                b.iter(|| {
                    black_box(
                        restored
                            .predict_proba(black_box(&x_test))
                            .expect("restored compact probability prediction must succeed"),
                    )
                });
            },
        );
    }

    group.finish();
}

fn bench_artifact_save(c: &mut Criterion) {
    use estimators::api::Estimator;

    let mut group = c.benchmark_group("artifact_save");
    group.sample_size(10);

    for &n_trees in &[10, 50] {
        let (x_train, y_train) = make_regression_data(1_000, 5);
        let mut forest = configured_forest(n_trees);
        let fitted = forest.fit(&x_train, &y_train, None).unwrap();
        let artifact = fitted.to_bytes(ArtifactOptions::production()).unwrap();
        group.throughput(Throughput::Bytes(
            u64::try_from(artifact.len()).expect("artifact length must fit u64"),
        ));

        group.bench_with_input(BenchmarkId::new("forest", n_trees), &n_trees, |b, _| {
            b.iter(|| {
                black_box(
                    black_box(&fitted)
                        .to_bytes(ArtifactOptions::production())
                        .expect("artifact save must succeed"),
                )
            });
        });
    }

    group.finish();
}

fn bench_artifact_load(c: &mut Criterion) {
    use estimators::api::Estimator;

    let mut group = c.benchmark_group("artifact_load");
    group.sample_size(10);

    for &n_trees in &[10, 50] {
        let (x_train, y_train) = make_regression_data(1_000, 5);
        let mut forest = configured_forest(n_trees);
        let fitted = forest.fit(&x_train, &y_train, None).unwrap();
        let artifact = fitted.to_bytes(ArtifactOptions::production()).unwrap();
        group.throughput(Throughput::Bytes(
            u64::try_from(artifact.len()).expect("artifact length must fit u64"),
        ));

        group.bench_with_input(BenchmarkId::new("forest", n_trees), &n_trees, |b, _| {
            b.iter(|| {
                black_box(
                    PartitionForest::from_bytes(
                        black_box(artifact.as_slice()),
                        LoadOptions::default(),
                    )
                    .expect("artifact load must succeed"),
                )
            });
        });
    }

    group.finish();
}

fn bench_forest_predict_classification(c: &mut Criterion) {
    let mut group = c.benchmark_group("forest_predict_classification");
    group.sample_size(10);

    for &n_trees in &[10, 50, 100] {
        let (x_train, y_train) = make_classification_data(1_000, 5);
        let (x_test, _) = make_classification_data(500, 5);

        let mut forest = configured_forest(n_trees);
        use estimators::api::Estimator;
        let fitted = forest.fit(&x_train, &y_train, None).unwrap();

        group.bench_with_input(BenchmarkId::new("predict", n_trees), &n_trees, |b, _| {
            b.iter(|| fitted.predict(&x_test).unwrap());
        });

        group.bench_with_input(
            BenchmarkId::new("predict_proba", n_trees),
            &n_trees,
            |b, _| {
                b.iter(|| fitted.predict_proba(&x_test).unwrap());
            },
        );
    }

    group.finish();
}

/// Measures forest probability prediction and PDF segment extraction per sample.
fn bench_forest_proba_ceiling(c: &mut Criterion) {
    use estimators::api::Estimator;

    let mut group = c.benchmark_group("forest_proba_ceiling");
    group.sample_size(10);

    for &(n_test, n_trees) in &[(1_000, 10), (1_000, 100), (10_000, 10), (10_000, 100)] {
        let (x_train, y_train) = make_regression_data(2_000, 5);
        let (x_test, _) = make_regression_data(n_test, 5);

        let mut forest = configured_forest(n_trees);
        let fitted = forest.fit(&x_train, &y_train, None).unwrap();

        // Ensembled proba: n_test distributions (one per sample).
        group.bench_with_input(
            BenchmarkId::new(format!("predict_proba_n={n_test}"), n_trees),
            &n_trees,
            |b, _| {
                b.iter(|| fitted.predict_proba(&x_test).unwrap());
            },
        );

        // Ensembled proba + pdf_segments extraction for every sample — the full
        // Rust work needed to hand merged segments to Python.
        group.bench_with_input(
            BenchmarkId::new(format!("proba_plus_segments_n={n_test}"), n_trees),
            &n_trees,
            |b, _| {
                b.iter(|| {
                    let dists = fitted.predict_proba(&x_test).unwrap();
                    let mut total = 0usize;
                    for d in &dists {
                        total += d.pdf_segments().len();
                    }
                    total
                });
            },
        );
    }

    group.finish();
}

fn bench_growth_optimization(c: &mut Criterion) {
    use estimators::api::Estimator;
    use partition_tree::x_split::XSplitBackend;
    let mut group = c.benchmark_group("growth_optimization");
    group.sample_size(10);
    group.sampling_mode(criterion::SamplingMode::Flat);
    group.warm_up_time(std::time::Duration::from_millis(200));
    group.measurement_time(std::time::Duration::from_secs(1));
    for (name, columns, backend, categorical) in [
        ("exact", 5, XSplitBackend::Exact, false),
        ("histogram", 5, XSplitBackend::Histogram, false),
        ("wide", 40, XSplitBackend::Histogram, false),
        ("target_refinement", 5, XSplitBackend::Histogram, false),
        ("categorical", 5, XSplitBackend::Histogram, true),
    ] {
        let (mut x, mut y) = make_regression_data(2000, columns);
        if name == "target_refinement" {
            x = PTFrame::from_columns((0..columns).map(|j| {
                (
                    format!("x{j}"),
                    Arc::new(Float64Array::from_iter_values(
                        (0..2048).map(|i| ((i >> j) & 1) as f64),
                    )) as ArrayRef,
                )
            }))
            .unwrap();
            y = PTFrame::from_columns([(
                "y",
                Arc::new(Float64Array::from_iter_values(
                    (0..2048).map(|i| ((i / 32) as f64 / 64.0).powi(3)),
                )) as ArrayRef,
            )])
            .unwrap();
        }
        if categorical {
            let labels: Vec<String> = (0..128).map(|i| format!("c{i}")).collect();
            x = PTFrame::from_columns((0..columns).map(|j| {
                let values = (0..2000).map(|i| labels[(i * (2 * j + 1)) % 128].as_str());
                (
                    format!("x{j}"),
                    Arc::new(StringArray::from_iter_values(values)) as ArrayRef,
                )
            }))
            .unwrap();
        }
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut model = PartitionForest::with_defaults();
                model.params_mut().n_estimators = 5;
                model.params_mut().max_leaves = 31;
                model.params_mut().seed = Some(42);
                model.params_mut().x_split_backend = backend;
                model.params_mut().x_max_bins = 64;
                criterion::black_box(model.fit(&x, &y, None).unwrap());
            })
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_growth_optimization,
    bench_single_tree_build,
    bench_forest_fit,
    bench_forest_predict,
    bench_forest_predict_classification,
    bench_forest_proba_ceiling,
    bench_artifact_save,
    bench_artifact_load,
);
criterion_main!(benches);
