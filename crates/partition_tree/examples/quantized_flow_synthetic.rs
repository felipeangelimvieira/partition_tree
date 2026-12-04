use std::time::Instant;

use partition_tree::dataset_view::LogicalDType;
use partition_tree::flow::FlowPartitionTree;
use polars::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn lattice_data(n: usize, seed: u64) -> (DataFrame, DataFrame, Vec<f64>) {
    const SUPPORT: [f64; 7] = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
    let mut rng = StdRng::seed_from_u64(seed);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let x = 2.0 * rng.random::<f64>() - 1.0;
        let center = 2.4 * x;
        let logits = SUPPORT.map(|value| (-1.5 * (value - center).powi(2)).exp());
        let total = logits.iter().sum::<f64>();
        let mut draw = rng.random::<f64>() * total;
        let mut selected = SUPPORT[6];
        for (value, weight) in SUPPORT.into_iter().zip(logits) {
            draw -= weight;
            if draw <= 0.0 {
                selected = value;
                break;
            }
        }
        xs.push(x);
        ys.push(selected);
    }
    (
        DataFrame::new(vec![Column::new("x".into(), xs)]).unwrap(),
        DataFrame::new(vec![Column::new("y".into(), ys.clone())]).unwrap(),
        ys,
    )
}

fn model(rounds: usize) -> FlowPartitionTree {
    let mut model = FlowPartitionTree {
        n_rounds: rounds,
        n_members: 1,
        max_depth: 4,
        max_leaves: 12,
        min_samples_xy: 2.0,
        min_samples_x: 4.0,
        min_samples_split: 8.0,
        leaf_smoothing_lambda: 0.01,
        seed: Some(71),
        ..Default::default()
    };
    model.dtype_overrides.insert(
        "y".to_string(),
        LogicalDType::quantized_continuous(1.0).unwrap(),
    );
    model
}

fn mean_nll(log_prob: &[f64]) -> f64 {
    -log_prob.iter().sum::<f64>() / log_prob.len() as f64
}

fn lattice_unconditional_nll(train: &[f64], test: &[f64]) -> f64 {
    let mut counts = [0_usize; 7];
    for &value in train {
        counts[(value as i32 + 3) as usize] += 1;
    }
    let log_prob = test
        .iter()
        .map(|&value| (counts[(value as i32 + 3) as usize] as f64 / train.len() as f64).ln())
        .collect::<Vec<_>>();
    mean_nll(&log_prob)
}

fn main() {
    let (lx_train, ly_train, lattice_train) = lattice_data(1_500, 201);
    let (lx_test, _, lattice_test) = lattice_data(1_000, 202);
    let mut lattice_model = model(16);
    let started = Instant::now();
    lattice_model.fit_frames(&lx_train, &ly_train).unwrap();
    let lattice_fit_time = started.elapsed();
    let predicted_masses = lattice_model.predict_pmf(&lx_test, &lattice_test).unwrap();
    let lattice_nll = mean_nll(
        &predicted_masses
            .iter()
            .map(|mass| mass.ln())
            .collect::<Vec<_>>(),
    );
    let lattice_baseline = lattice_unconditional_nll(&lattice_train, &lattice_test);
    let lattice_masses = lattice_model
        .predict_quantized_proba(&lx_test.head(Some(64)))
        .unwrap();
    let normalization_error = lattice_masses
        .iter()
        .map(|distribution| {
            let total = distribution
                .quantized_mass_segments()
                .unwrap()
                .iter()
                .map(|(low, high, mass)| (i128::from(*high) - i128::from(*low) + 1) as f64 * mass)
                .sum::<f64>();
            (total - 1.0).abs()
        })
        .fold(0.0, f64::max);

    println!(
        "seven-level lattice: NLL={:.4}, baseline NLL={:.4}, layers={}, fit ms={:.1}",
        lattice_nll,
        lattice_baseline,
        lattice_model.member_layer_counts()[0],
        lattice_fit_time.as_secs_f64() * 1_000.0
    );
    println!("sparse lattice mass normalization error={normalization_error:.3e}");

    assert!(
        predicted_masses
            .iter()
            .all(|mass| mass.is_finite() && *mass > 0.0)
    );
    assert!(lattice_nll.is_finite() && lattice_nll < lattice_baseline);
    assert!(normalization_error < 1e-9);
}
