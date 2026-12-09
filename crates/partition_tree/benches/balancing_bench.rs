//! Criterion benchmarks for Balancing Tree and Forest training.
//!
//! Run with:
//!   cargo bench --bench balancing_bench
//!
//! Criterion writes HTML reports to `target/criterion/`.
use arrow_array::{ArrayRef, Float64Array};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use estimators::PTFrame;
use estimators::api::Estimator;
use std::sync::Arc;

use partition_tree::{BalancingPartitionForest, BalancingPartitionTree};

fn synth(n: usize, d: usize, seed: u64) -> (PTFrame, PTFrame) {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut cols: Vec<(String, ArrayRef)> = Vec::new();
    let mut feats: Vec<Vec<f64>> = Vec::new();
    for _ in 0..d {
        feats.push((0..n).map(|_| next()).collect());
    }
    let target: Vec<f64> = (0..n)
        .map(|i| feats[0][i] * 2.0 + feats[1 % d][i] + 0.3 * next())
        .collect();
    for (j, values) in feats.into_iter().enumerate() {
        cols.push((
            format!("x{j}"),
            Arc::new(Float64Array::from(values)) as ArrayRef,
        ));
    }
    let x = PTFrame::from_columns(cols).unwrap();
    let y = PTFrame::from_columns(vec![(
        "t",
        Arc::new(Float64Array::from(target)) as ArrayRef,
    )])
    .unwrap();
    (x, y)
}

fn bench_balancing_tree(c: &mut Criterion) {
    let (x, y) = synth(2_000, 4, 7);
    for (name, max_bins) in [
        ("balancing_tree/exact", None),
        ("balancing_tree/histogram_32", Some(32)),
    ] {
        let mut group = c.benchmark_group(name);
        group.sample_size(10);
        group.bench_function("n2000_d4", |b| {
            b.iter(|| {
                let mut est = BalancingPartitionTree::with_defaults();
                est.max_leaves = Some(64);
                est.seed = Some(0);
                est.x_max_bins = max_bins;
                est.y_max_bins = max_bins;
                est.fit(&x, &y, None).unwrap()
            });
        });
        group.finish();
    }
}

fn bench_balancing_forest(c: &mut Criterion) {
    let mut group = c.benchmark_group("balancing_forest");
    group.sample_size(10);

    let (x, y) = synth(1_000, 4, 7);

    group.bench_with_input(
        BenchmarkId::new("n1000_d4_m8", 8),
        &8,
        |b, &n_estimators| {
            b.iter(|| {
                let mut est = BalancingPartitionForest::with_defaults();
                est.max_leaves = Some(64);
                est.n_estimators = n_estimators;
                est.seed = Some(0);
                est.fit(&x, &y, None).unwrap()
            });
        },
    );

    group.finish();
}

criterion_group!(benches, bench_balancing_tree, bench_balancing_forest);
criterion_main!(benches);
