//! Criterion benchmarks for mutual-information tree/forest training.
//!
//! Run with:
//!   cargo bench --bench mi_bench
//!
//! Results are stored in `target/criterion/` with HTML reports. This
//! benchmark exists to catch a silent regression in the parallel
//! coordinate search in `best_gain_split`, and to
//! give the exact/histogram split and the forest a repeatable timing
//! reference alongside the ad-hoc `mi_profile` example.
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use estimators::api::Estimator;
use polars::prelude::*;

use partition_tree::{BalancingPartitionForest, BalancingPartitionTree};

// ---------------------------------------------------------------------------
// Data generator -- same deterministic LCG synth as `examples/mi_profile.rs`,
// so bench numbers stay comparable to the profiling harness used elsewhere
// in the spec.
// ---------------------------------------------------------------------------

fn synth(n: usize, d: usize, seed: u64) -> (DataFrame, DataFrame) {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut cols: Vec<Column> = Vec::new();
    let mut feats: Vec<Vec<f64>> = Vec::new();
    for _ in 0..d {
        feats.push((0..n).map(|_| next()).collect());
    }
    let target: Vec<f64> = (0..n)
        .map(|i| feats[0][i] * 2.0 + feats[1 % d][i] + 0.3 * next())
        .collect();
    for (j, values) in feats.into_iter().enumerate() {
        cols.push(Column::new(format!("x{j}").into(), values));
    }
    let x = DataFrame::new(cols).unwrap();
    let y = DataFrame::new(vec![Column::new("t".into(), target)]).unwrap();
    (x, y)
}

// ---------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------

fn bench_mi_tree_exact(c: &mut Criterion) {
    let mut group = c.benchmark_group("mi_tree/exact");
    group.sample_size(10);

    let (x, y) = synth(2_000, 4, 7);

    group.bench_with_input(BenchmarkId::new("n2000_d4", 2_000), &2_000, |b, _| {
        b.iter(|| {
            let mut est = BalancingPartitionTree::with_defaults();
            est.max_leaves = Some(64);
            est.seed = Some(0);
            est.fit(&x, &y, None).unwrap()
        });
    });

    group.finish();
}

fn bench_mi_tree_histogram(c: &mut Criterion) {
    let mut group = c.benchmark_group("mi_tree/histogram");
    group.sample_size(10);

    let (x, y) = synth(2_000, 4, 7);

    group.bench_with_input(BenchmarkId::new("n2000_d4", 2_000), &2_000, |b, _| {
        b.iter(|| {
            let mut est = BalancingPartitionTree::with_defaults();
            est.max_leaves = Some(64);
            est.seed = Some(0);
            est.x_max_bins = Some(32);
            est.y_max_bins = Some(32);
            est.fit(&x, &y, None).unwrap()
        });
    });

    group.finish();
}

fn bench_mi_forest(c: &mut Criterion) {
    let mut group = c.benchmark_group("mi_forest");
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

criterion_group!(
    benches,
    bench_mi_tree_exact,
    bench_mi_tree_histogram,
    bench_mi_forest,
);
criterion_main!(benches);
