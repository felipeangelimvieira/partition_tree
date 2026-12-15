use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, StringArray};
use partition_tree::PTFrame;
use partition_tree::conf::target_name;
use partition_tree::x_split::{XHistogramConfig, XSplitBackend};
use partition_tree::{
    CellStats, DTypeRegistry, LossFunc, NativeDataset, TreeBuilder, TreeBuilderConfig,
};

thread_local! {
    static SCORED: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

struct CountingAllocator;
fn count_allocation() {
    let _ = ALLOCATIONS.try_with(|count| {
        if let Some(value) = count.get() {
            count.set(Some(value + 1));
        }
    });
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count_allocation();
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct FlatGain;
#[typetag::serde(name = "SearchAllocationFlatGain")]
impl LossFunc for FlatGain {
    fn cell_loss(&self, _: &CellStats, _: partition_tree::ScoreContext) -> f64 {
        SCORED.set(true);
        0.0
    }
    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(self.clone())
    }
}

fn root_search_allocations(categories: Option<usize>, bins: usize) -> usize {
    let n = 512;
    let x = if let Some(k) = categories {
        let labels: Vec<String> = (0..k).map(|i| format!("c{i}")).collect();
        (
            "x".to_owned(),
            Arc::new(StringArray::from(
                (0..n).map(|i| labels[i % k].as_str()).collect::<Vec<_>>(),
            )) as ArrayRef,
        )
            .into()
    } else {
        (
            "x".to_owned(),
            Arc::new(Float64Array::from(
                (0..n).map(|i| i as f64).collect::<Vec<_>>(),
            )) as ArrayRef,
        )
    };
    let frame = PTFrame::from_columns([
        x,
        (
            target_name("y"),
            Arc::new(Float64Array::from(
                (0..n).map(|i| (i % 29) as f64).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
    ])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let builder = TreeBuilder::new(
        TreeBuilderConfig {
            // Score every root candidate, excluding child construction from the measurement.
            max_leaves: 2,
            restrictions: partition_tree::SplitRestrictions {
                min_gain: 1.0,
                ..Default::default()
            },
            seed: Some(7),
            x_split_backend: XSplitBackend::Histogram,
            x_histogram: XHistogramConfig { max_bins: bins },
            ..Default::default()
        },
        Box::new(FlatGain),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        SCORED.set(false);
        ALLOCATIONS.with(|count| count.set(Some(0)));
        let tree = builder.build(&dataset);
        let count = ALLOCATIONS.with(|count| count.replace(None).unwrap());
        assert!(SCORED.get());
        assert_eq!(tree.n_leaves(), 1);
        count
    })
}

#[test]
fn histogram_candidate_count_has_bounded_allocation_overhead() {
    let coarse = root_search_allocations(None, 2);
    let fine = root_search_allocations(None, 64);
    println!("Histogram allocations: 2 bins={coarse}, 64 bins={fine}");
    assert!(
        fine <= coarse + 16,
        "2 bins: {coarse} allocations; 64 bins: {fine}"
    );
}

#[test]
fn categorical_prefix_count_has_bounded_allocation_overhead() {
    let small = root_search_allocations(Some(8), 64);
    let large = root_search_allocations(Some(128), 64);
    println!("Categorical allocations: 8 categories={small}, 128 categories={large}");
    // Root rules own one string per category; prefix scanning needs no such copies.
    let extra_labels = 128 - 8;
    assert!(
        large <= small + extra_labels + 32,
        "8 categories: {small} allocations; 128 categories: {large}"
    );
}
