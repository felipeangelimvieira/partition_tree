//! Anchor ablation: the unperturbed anchor member is individually weaker
//! than the random-pair members (seen in per-member NLLs under both greedy
//! and epsilon-greedy fits). Does an all-random-pair ensemble — same member
//! count, no anchor — beat the anchor+pairs layout? All-random-pair ensembles
//! are built by fitting `n_members + 1` and dropping member 0 (members are
//! fitted independently, so this is exact).
//!
//! Run:  cargo run -p partition_tree --release --example anchor_ablation_experiment -- <california.csv | synthetic>

use std::error::Error;

use polars::prelude::*;
use rand::Rng;
use rand::SeedableRng;
use rand::prelude::SliceRandom;
use rand::rngs::StdRng;

use partition_tree::flow::FlowPartitionTree;
use partition_tree::x_split::XSplitBackend;

const TRAIN_ROWS: usize = 10_000;
const TEST_ROWS: usize = 4_000;
const N_REPLICATES: u64 = 3;
const CAP_THRESHOLD: f64 = 4.9999;
const DENSITY_FLOOR: f64 = 1e-300;

fn load_frame(path: &str) -> Result<DataFrame, Box<dyn Error>> {
    let mut reader = csv::Reader::from_path(path)?;
    let headers: Vec<String> = reader.headers()?.iter().map(str::to_string).collect();
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); headers.len()];
    for record in reader.records() {
        let record = record?;
        for (slot, field) in columns.iter_mut().zip(record.iter()) {
            slot.push(field.parse::<f64>()?);
        }
    }
    let series: Vec<Column> = headers
        .iter()
        .zip(columns)
        .map(|(name, values)| Column::new(name.as_str().into(), values))
        .collect();
    Ok(DataFrame::new(series)?)
}

fn synthetic_frame(n_rows: usize, seed: u64) -> DataFrame {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut columns: Vec<Vec<f64>> = vec![Vec::with_capacity(n_rows); 6];
    for _ in 0..n_rows {
        let x: Vec<f64> = (0..5).map(|_| rng.random::<f64>()).collect();
        let (u1, u2): (f64, f64) = (rng.random::<f64>().max(1e-12), rng.random::<f64>());
        let normal = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        let mode_probability = 1.0 / (1.0 + (-6.0 * (x[3] - 0.5)).exp());
        let mode_shift = if rng.random::<f64>() < mode_probability {
            1.5 + 0.5 * x[0]
        } else {
            0.0
        };
        let mean = (4.0 * std::f64::consts::PI * x[0]).sin() + 2.0 * x[1] * x[1];
        let y = mean + mode_shift + (0.1 + 0.4 * x[2]) * normal;
        for (slot, &value) in columns.iter_mut().zip(x.iter()) {
            slot.push(value);
        }
        columns[5].push(y);
    }
    let names = ["x1", "x2", "x3", "x4", "x5", "target"];
    DataFrame::new(
        names
            .iter()
            .zip(columns)
            .map(|(name, values)| Column::new((*name).into(), values))
            .collect(),
    )
    .expect("synthetic frame")
}

fn take(df: &DataFrame, idx: &[usize]) -> DataFrame {
    let ca = IdxCa::from_vec(
        "idx".into(),
        idx.iter().map(|&i| i as IdxSize).collect::<Vec<_>>(),
    );
    df.take(&ca).expect("row take")
}

fn nll_at(model: &FlowPartitionTree, x: &DataFrame, y: &[f64]) -> (f64, f64) {
    let grids = model.predict_density_grid(x).expect("density grid");
    let densities: Vec<f64> = grids
        .iter()
        .zip(y)
        .map(|(grid, &value)| {
            grid.pdf_segments()
                .iter()
                .find(|&&(_, low, high)| value >= low && value <= high)
                .map_or(0.0, |&(density, _, _)| density)
        })
        .collect();
    let nll = |rows: &[usize]| {
        rows.iter()
            .map(|&row| -densities[row].max(DENSITY_FLOOR).ln())
            .sum::<f64>()
            / rows.len().max(1) as f64
    };
    let all: Vec<usize> = (0..y.len()).collect();
    let off: Vec<usize> = (0..y.len()).filter(|&r| y[r] < CAP_THRESHOLD).collect();
    (nll(&all), nll(&off))
}

#[derive(Clone)]
struct Arm {
    name: String,
    max_depth: usize,
    n_members: usize,
    drop_anchor: bool,
}

fn fit_arm(arm: &Arm, x_train: &DataFrame, y_train: &DataFrame, seed: u64) -> FlowPartitionTree {
    let fitted_members = if arm.drop_anchor {
        arm.n_members + 1
    } else {
        arm.n_members
    };
    let mut estimator = FlowPartitionTree {
        n_rounds: 40,
        max_depth: arm.max_depth,
        x_split_backend: XSplitBackend::Histogram,
        seed: Some(seed),
        n_members: fitted_members,
        ..Default::default()
    };
    estimator.fit_frames(x_train, y_train).expect("fit");
    if arm.drop_anchor {
        estimator.members.remove(0);
    }
    estimator
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: anchor_ablation_experiment <california.csv | synthetic>")?;
    let (frame, target) = if path == "synthetic" {
        (synthetic_frame(TRAIN_ROWS + TEST_ROWS, 123), "target")
    } else {
        (load_frame(&path)?, "MedHouseVal")
    };
    let x = frame.select(
        frame
            .get_column_names_str()
            .into_iter()
            .filter(|&name| name != target)
            .collect::<Vec<_>>(),
    )?;
    let y = frame.select([target])?;

    let mut arms = Vec::new();
    for depth in [4, 5] {
        for n_members in [5, 9] {
            arms.push(Arm {
                name: format!("d{depth} K={n_members} anchor+pairs"),
                max_depth: depth,
                n_members,
                drop_anchor: false,
            });
            arms.push(Arm {
                name: format!("d{depth} K={n_members} all-random-pair"),
                max_depth: depth,
                n_members,
                drop_anchor: true,
            });
        }
    }

    println!(
        "train={TRAIN_ROWS} test={TEST_ROWS} replicates={N_REPLICATES} (T=40, lr=0.3, eps default)"
    );
    let mut sums: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); arms.len()];
    for replicate in 0..N_REPLICATES {
        let mut indices: Vec<usize> = (0..frame.height()).collect();
        indices.shuffle(&mut StdRng::seed_from_u64(42 + replicate));
        let x_train = take(&x, &indices[..TRAIN_ROWS]);
        let y_train = take(&y, &indices[..TRAIN_ROWS]);
        let x_test = take(&x, &indices[TRAIN_ROWS..TRAIN_ROWS + TEST_ROWS]);
        let y_test: Vec<f64> = take(&y, &indices[TRAIN_ROWS..TRAIN_ROWS + TEST_ROWS])
            .column(target)?
            .f64()?
            .into_no_null_iter()
            .collect();

        for (arm_index, arm) in arms.iter().enumerate() {
            let model = fit_arm(arm, &x_train, &y_train, 7 + 1000 * replicate);
            let (full, off) = nll_at(&model, &x_test, &y_test);
            println!(
                "  r{replicate} {:<32} full {full:>8.4}  off-cap {off:>8.4}",
                arm.name
            );
            sums[arm_index].0.push(full);
            sums[arm_index].1.push(off);
        }
    }

    println!(
        "\n{:<32} {:>18} {:>18}",
        "arm (mean +/- std)", "full NLL", "off-cap NLL"
    );
    for (arm, (fulls, offs)) in arms.iter().zip(&sums) {
        let stats = |values: &[f64]| {
            let n = values.len() as f64;
            let mean = values.iter().sum::<f64>() / n;
            let std = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0))
                .sqrt();
            (mean, std)
        };
        let (full_mean, full_std) = stats(fulls);
        let (off_mean, off_std) = stats(offs);
        println!(
            "{:<32} {:>10.4}±{:.4} {:>10.4}±{:.4}",
            arm.name, full_mean, full_std, off_mean, off_std
        );
    }
    Ok(())
}
