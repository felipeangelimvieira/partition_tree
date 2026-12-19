//! Run with `PT_CHECK_TIMING=1 cargo test --release -p partition_tree --test estimator_performance -- --nocapture --test-threads=1`.
//! Each case owns the process-wide heap meter for its entire run. Input generation
//! is outside both timers. Prediction measures 512 held-out rows in one batch.
//! Balancing prediction includes constructing the law and querying its atom masses.
//! Memory measures additional live Rust heap bytes above the start of each phase.
use arrow_array::{ArrayRef, Float64Array, Int32Array, StringArray};
use partition_tree::{PTFrame, PredictDistribution};
use std::sync::Arc;
#[path = "performance/heap.rs"]
mod heap;

use partition_tree::api::PredictError;
use partition_tree::x_split::XSplitBackend;
use partition_tree::{
    BalancingPartitionForest, BalancingPartitionTree, BaseCdfKind, FlowPartitionTree,
    PartitionForest, PartitionTree,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
enum Outcome {
    Binary,
    Continuous,
}

struct Sample {
    x: PTFrame,
    y: PTFrame,
}

fn sample(n: usize, seed: u64, features: usize, outcome: Outcome) -> Sample {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut group = Vec::with_capacity(n);
    let mut noise = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    for _ in 0..n {
        let high = rng.random_bool(0.5);
        let positive = rng.random_bool(if high { 0.65 } else { 0.05 });
        group.push(i32::from(high));
        noise.push(rng.random::<f64>());
        labels.push(if positive { "yes" } else { "no" });
        values.push((f64::from(positive) + rng.random::<f64>()) / 2.);
    }
    let mut columns = vec![
        (
            "group".to_owned(),
            Arc::new(Int32Array::from(group)) as ArrayRef,
        ),
        (
            "noise".to_owned(),
            Arc::new(Float64Array::from(noise)) as ArrayRef,
        ),
    ];
    for feature in 2..features {
        let values = (0..n).map(|_| rng.random::<f64>()).collect::<Vec<_>>();
        columns.push((
            format!("noise_{feature}"),
            Arc::new(Float64Array::from(values)),
        ));
    }
    let x = PTFrame::from_columns(columns).unwrap();
    let y = match outcome {
        Outcome::Binary => {
            PTFrame::from_columns([("y", Arc::new(StringArray::from(labels)) as ArrayRef)]).unwrap()
        }
        Outcome::Continuous => {
            PTFrame::from_columns([("y", Arc::new(Float64Array::from(values)) as ArrayRef)])
                .unwrap()
        }
    };
    Sample { x, y }
}

fn nll(values: &[f64], rows: usize, outcome: Outcome) -> f64 {
    assert_eq!(values.len(), rows);
    let mut sum = 0.;
    for (i, &v) in values.iter().enumerate() {
        assert!(v.is_finite() && v > 0., "invalid likelihood {v} at row {i}");
        if let Outcome::Binary = outcome {
            assert!(v <= 1. + 1e-12, "invalid probability {v} at row {i}");
        }
        sum -= v.ln();
    }
    sum / rows as f64
}

// Wall-clock ceilings leave room for shared runners. Heap ceilings include cold
// allocations on any of the three passes, including lazy categorical state.
struct Budget {
    fit_ms: u64,
    predict_ms: u64,
    fit_kib: usize,
    predict_kib: usize,
}

// Every libtest case in this binary takes this lock before allocating its fixture.
static MEASURING: Mutex<()> = Mutex::new(());

fn check<M>(
    features: usize,
    outcome: Outcome,
    budget: Budget,
    fit: impl Fn(&Sample) -> M + Sync,
    predict: impl Fn(&M, &PTFrame, &PTFrame) -> Result<Vec<f64>, PredictError> + Sync,
) {
    let _guard = MEASURING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let train = sample(1024, 42, features, outcome);
    let test = sample(512, 20261119, features, outcome);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let mut fit_times = [Duration::ZERO; 3];
        let mut prediction_times = [Duration::ZERO; 3];
        // Bayes binary NLL is 0.423 and the best X-blind predictor scores 0.647.
        // The continuous outcome is uniform within each half-interval, adding ln(2)
        // to its log density. Its NLL ceilings shift by the same amount.
        let (train_limit, test_limit) = match outcome {
            Outcome::Binary => (0.47, 0.51),
            Outcome::Continuous => (0.51 - 2_f64.ln(), 0.56 - 2_f64.ln()),
        };
        for (fit_time, predict_time) in fit_times.iter_mut().zip(&mut prediction_times) {
            let start = Instant::now();
            let (model, fit_bytes) = heap::measure(|| fit(&train));
            *fit_time = start.elapsed();
            let start = Instant::now();
            let (out, predict_bytes) = heap::measure(|| predict(&model, &test.x, &test.y).unwrap());
            *predict_time = start.elapsed();
            let train_nll = nll(&predict(&model, &train.x, &train.y).unwrap(), train.x.height(), outcome);
            let test_nll = nll(&out, test.x.height(), outcome);
            eprintln!("train/test NLL {train_nll:.4}/{test_nll:.4}, fit/predict {fit_time:?}/{predict_time:?}, peak heap {fit_bytes}/{predict_bytes} bytes");
            assert!(train_nll <= train_limit, "training NLL {train_nll} exceeds {train_limit}");
            assert!(test_nll <= test_limit, "test NLL {test_nll} exceeds {test_limit}");
            assert!(fit_bytes <= budget.fit_kib * 1024, "fit peak {fit_bytes} bytes exceeds {} KiB", budget.fit_kib);
            assert!(predict_bytes <= budget.predict_kib * 1024, "predict peak {predict_bytes} bytes exceeds {} KiB", budget.predict_kib);
        }
        if std::env::var("PT_CHECK_TIMING").as_deref() != Ok("1") {
            return;
        }
        fit_times.sort();
        prediction_times.sort();
        // Debug builds run the same workload without optimized tree traversal.
        let slack = if cfg!(debug_assertions) { 15 } else { 1 };
        assert!(fit_times[1] <= Duration::from_millis(budget.fit_ms * slack), "median fit {:?} exceeds {} ms", fit_times[1], budget.fit_ms * slack);
        assert!(prediction_times[1] <= Duration::from_millis(budget.predict_ms * slack), "median predict {:?} exceeds {} ms", prediction_times[1], budget.predict_ms * slack);
    });
}

#[test]
fn partition_tree() {
    check(
        2,
        Outcome::Binary,
        Budget {
            fit_ms: 8,
            predict_ms: 2,
            fit_kib: 640,
            predict_kib: 2048,
        },
        |train| {
            let mut tree = PartitionTree::with_defaults();
            tree.max_leaves = 6;
            tree.x_split_backend = XSplitBackend::Exact;
            tree.seed = Some(42);
            tree.fit(&train.x, &train.y, None).unwrap()
        },
        PartitionTree::predict_density,
    );
}

#[test]
fn partition_forest() {
    check(
        2,
        Outcome::Binary,
        Budget {
            fit_ms: 15,
            predict_ms: 4,
            fit_kib: 768,
            predict_kib: 2048,
        },
        |train| {
            let mut forest = PartitionForest::with_defaults();
            forest.max_leaves = 8;
            forest.x_split_backend = XSplitBackend::Histogram;
            forest.x_max_bins = 32;
            forest.n_estimators = 4;
            forest.loss = Some(Box::new(partition_tree::SplitObjective::Mise));
            forest.col_subsample_per_node = None;
            forest.seed = Some(42);
            forest.fit(&train.x, &train.y, None).unwrap()
        },
        PartitionForest::predict_density,
    );
}

#[test]
fn balancing_partition_tree() {
    check(
        2,
        Outcome::Binary,
        Budget {
            fit_ms: 8,
            predict_ms: 4,
            fit_kib: 640,
            predict_kib: 2048,
        },
        |train| {
            let mut balancing = BalancingPartitionTree::default();
            balancing.max_leaves = Some(8);
            balancing.x_max_bins = Some(16);
            balancing.seed = Some(42);
            balancing.loss = Some(Box::new(partition_tree::SplitObjective::Mise));
            balancing.fit(&train.x, &train.y, None).unwrap()
        },
        |model, x, y| model.predict_distribution(x)?.probability_mass(y),
    );
}

#[test]
fn balancing_partition_forest() {
    check(
        2,
        Outcome::Binary,
        Budget {
            fit_ms: 25,
            predict_ms: 15,
            fit_kib: 768,
            predict_kib: 12288,
        },
        |train| {
            let mut ensemble = BalancingPartitionForest::default();
            ensemble.max_leaves = Some(8);
            ensemble.n_estimators = 4;
            ensemble.x_max_bins = Some(16);
            ensemble.col_subsample_per_node = None;
            ensemble.seed = Some(42);
            ensemble.loss = Some(Box::new(partition_tree::InverseWeightSquaredError));
            ensemble.fit(&train.x, &train.y, None).unwrap()
        },
        |model, x, y| model.predict_distribution(x)?.probability_mass(y),
    );
}

#[test]
fn flow_partition_tree() {
    check(
        2,
        Outcome::Continuous,
        Budget {
            fit_ms: 70,
            predict_ms: 8,
            fit_kib: 1024,
            predict_kib: 512,
        },
        |train| {
            let mut flow = FlowPartitionTree::default();
            flow.n_members = 1;
            flow.n_rounds = 6;
            flow.learning_rate = 0.3.into();
            flow.validation_fraction = Some(0.0);
            flow.early_stopping_rounds = None;
            flow.max_leaves = 8;
            flow.x_split_backend = XSplitBackend::Histogram;
            flow.x_max_bins = 32;
            flow.min_samples_xy = 10.;
            flow.base_cdf_kind = BaseCdfKind::Affine;
            flow.seed = Some(42);
            flow.fit(&train.x, &train.y, None).unwrap()
        },
        FlowPartitionTree::predict_density,
    );
}
