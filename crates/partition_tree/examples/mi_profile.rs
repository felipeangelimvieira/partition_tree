//! Ad-hoc profiling harness for MI tree / forest fitting.
//! Usage: cargo run --release --example mi_profile -- <mode> <n_rows> <n_feats> <max_leaves|0> <n_estimators> <x_bins|0> <y_bins|0>

use std::env;
use std::time::Instant;

use estimators::api::Estimator;
use partition_tree::{BalancingPartitionForest, BalancingPartitionTree};
use polars::prelude::*;

fn synth(n: usize, d: usize, seed: u64) -> (DataFrame, DataFrame) {
    // Cheap deterministic LCG so the harness has no rand dependency surprises.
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

fn main() {
    let args: Vec<String> = env::args().collect();
    let arg = |i: usize, default: &str| -> String {
        args.get(i).cloned().unwrap_or_else(|| default.to_string())
    };
    let mode = arg(1, "tree");
    let n: usize = arg(2, "2000").parse().unwrap();
    let d: usize = arg(3, "4").parse().unwrap();
    let max_leaves: usize = arg(4, "64").parse().unwrap();
    let n_estimators: usize = arg(5, "10").parse().unwrap();
    let x_bins: usize = arg(6, "0").parse().unwrap();
    let y_bins: usize = arg(7, "0").parse().unwrap();

    let (x, y) = synth(n, d, 7);
    let leaves = (max_leaves > 0).then_some(max_leaves);
    let xb = (x_bins > 0).then_some(x_bins);
    let yb = (y_bins > 0).then_some(y_bins);

    let start = Instant::now();
    let leaf_count = match mode.as_str() {
        "tree" => {
            let mut est = BalancingPartitionTree::with_defaults();
            est.max_leaves = leaves;
            est.seed = Some(0);
            est.x_max_bins = xb;
            est.y_max_bins = yb;
            let fitted = est.fit(&x, &y, None).unwrap();
            fitted.tree.as_ref().unwrap().leaves.len()
        }
        "forest" => {
            let mut est = BalancingPartitionForest::with_defaults();
            est.max_leaves = leaves;
            est.n_estimators = n_estimators;
            est.seed = Some(0);
            est.x_max_bins = xb;
            est.y_max_bins = yb;
            let fitted = est.fit(&x, &y, None).unwrap();
            fitted
                .trees
                .as_ref()
                .unwrap()
                .iter()
                .map(|t| t.leaves.len())
                .sum()
        }
        other => panic!("unknown mode {other}"),
    };
    let elapsed = start.elapsed();
    println!(
        "mode={mode} n={n} d={d} max_leaves={max_leaves} n_estimators={n_estimators} x_bins={x_bins} y_bins={y_bins} leaves={leaf_count} elapsed={:.3}s",
        elapsed.as_secs_f64()
    );
}
