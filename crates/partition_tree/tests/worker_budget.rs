use arrow_array::{ArrayRef, Float64Array};
use estimators::PTFrame;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use estimators::api::Estimator;
use partition_tree::loss::{ConditionalLogLoss, LossFunc};
use partition_tree::parallelism::WorkerBudget;
use partition_tree::{CellStats, PartitionForest};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
struct ObserveSplitPool {
    expected: usize,
    #[serde(skip)]
    calls: Arc<AtomicUsize>,
}

#[typetag::serde]
impl LossFunc for ObserveSplitPool {
    fn cell_loss(&self, cell: &CellStats, total: f64) -> f64 {
        assert_eq!(rayon::current_num_threads(), self.expected);
        self.calls.fetch_add(1, Ordering::Relaxed);
        ConditionalLogLoss.cell_loss(cell, total)
    }

    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(self.clone())
    }
}

#[test]
fn concurrent_forests_use_their_own_workers_for_split_search() {
    let x = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(
            (0..128).map(f64::from).collect::<Vec<_>>(),
        )) as ArrayRef,
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(
            (0..128).map(|i| f64::from(i % 3)).collect::<Vec<_>>(),
        )) as ArrayRef,
    )])
    .unwrap();
    let barrier = Barrier::new(2);
    std::thread::scope(|s| {
        for n in [1usize, 2] {
            let (x, y, barrier) = (&x, &y, &barrier);
            s.spawn(move || {
                let calls = Arc::new(AtomicUsize::new(0));
                let mut forest = PartitionForest::default();
                forest.n_estimators = 3;
                forest.max_leaves = 5;
                forest.n_jobs = WorkerBudget::new(Some(n as i64)).unwrap();
                forest.loss = Some(Box::new(ObserveSplitPool {
                    expected: n,
                    calls: calls.clone(),
                }));
                barrier.wait();
                forest.fit(x, y, None).unwrap();
                assert!(calls.load(Ordering::Relaxed) > 0);
            });
        }
    });
}
