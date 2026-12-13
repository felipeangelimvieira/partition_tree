//! Peak heap during serial fits of a long chain with two profitable split kinds.
#[path = "performance/heap.rs"]
mod heap;

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array};
use partition_tree::balancing::{BalancingTreeBuilder, BalancingTreeBuilderConfig};
use partition_tree::{CellStats, DTypeRegistry, LossFunc, NativeDataset, PTFrame, ScoreContext};

#[derive(serde::Serialize, serde::Deserialize)]
struct LeftJointMass;

#[typetag::serde]
impl LossFunc for LeftJointMass {
    fn cell_loss(&self, _: &CellStats, _: ScoreContext) -> f64 {
        0.0
    }

    fn gain(&self, _: &CellStats, left: &CellStats, _: &CellStats, _: ScoreContext) -> f64 {
        left.w_xy
    }

    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(Self)
    }
}

#[test]
fn unused_split_budget_keeps_only_live_leaf_proposals() {
    const ROWS: usize = 512;
    const LEAVES: usize = 64;
    let values = Arc::new(Int64Array::from_iter_values(0..ROWS as i64)) as ArrayRef;
    let target = partition_tree::conf::target_name("y");
    let frame = PTFrame::from_columns([("x", values.clone()), (target.as_str(), values)]).unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for bins in [None, Some(ROWS)] {
        let fit = |cap| {
            let builder = BalancingTreeBuilder {
                config: BalancingTreeBuilderConfig {
                    max_leaves: Some(LEAVES),
                    max_x_splits: cap,
                    max_y_splits: cap,
                    max_exploration_rounds: 0,
                    x_max_bins: bins,
                    y_max_bins: bins,
                    seed: Some(1),
                    ..Default::default()
                },
                loss: Box::new(LeftJointMass),
                registry: Arc::new(DTypeRegistry::default()),
            };
            let (fitted, peak) =
                heap::measure(|| pool.install(|| builder.build(&dataset).unwrap()));
            assert_eq!(fitted.tree.leaves.len(), LEAVES);
            assert_eq!(
                fitted.tree.nodes.iter().map(|n| n.depth).max(),
                Some(LEAVES - 1)
            );
            peak
        };
        let unrestricted = fit(None);
        let capped = fit(Some(LEAVES + 1));
        // Only one leaf of this chain can split. Allow scratch space for eight
        // full canonical row pairs, independently of the number of splits.
        let scratch = 8 * 2 * ROWS * size_of::<u32>();
        assert!(
            capped <= unrestricted + scratch,
            "{bins:?}: capped {capped}, unrestricted {unrestricted}, allowance {scratch}"
        );
        eprintln!("{bins:?}: capped {capped}, unrestricted {unrestricted}");
    }
}
