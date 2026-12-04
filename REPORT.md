# Boosted Partition Tree Performance Report

Date: 2026-06-19

Scope: `crates/partition_tree/src`, with focus on the Rust boosted partition tree
implementation and the path toward XGBoost-class runtime.

## Executive summary

The current boosted partition tree implementation is exact and row-scan based.
That is useful for correctness and for validating the algorithm, but it is not
the computational shape used by XGBoost-style systems. The largest bottleneck is
the X-side split engine, not target split scanning.

For both multiclass classification and regression, most useful CPU time is spent
inside correction-tree growth:

- scanning every feature for every candidate node;
- rebuilding per-feature sorted row partitions after each X split;
- allocating scan/prefix buffers;
- sorting selected child row ids;
- repeatedly evaluating logarithmic gain terms.

For regression, there is an additional significant cost in the continuous
backend update path: per-row dynamic map construction and full cache rebuilds
after correction-tree application.

The main recommendation is to add a histogram/quantized X-split grower, using
pre-binned features and per-node histograms with sibling subtraction. This is the
architectural improvement needed to approach XGBoost-like speed. The current
exact scanner can remain as a reference or high-accuracy mode.

Update after the current speed-oriented repo changes: the exact path is already
materially faster, especially on wide multiclass probes. The current tree adds
hash-free row membership for many X partitions, row-position lookup for X scans,
linear right-child construction, less allocation in continuous X scans,
pre-feasibility gain filtering, compiled categorical update traversal, and
fixed-grid continuous backend cache/application improvements. These changes move
the measured workloads by roughly 1.6x to 2.2x in the scratch wide-data probes,
but they do not remove the fundamental raw-row exact scanning cost.

## Measurements

Commands used:

```sh
cargo bench -p partition_tree --bench boosting_bench -- --quiet
```

Additional wall-clock probes were run from a scratch crate under
`/private/tmp/bpt_profile`, depending on the local crate by path. Profiling was
done with macOS `sample` because `samply` was not usable on this machine.

Representative Criterion comparison, using the earlier report numbers as the
baseline and the current dirty tree as the new measurement:

| Benchmark | Earlier report | Current tree | Runtime change |
|---|---:|---:|---:|
| `boost_categorical_fit/1000` | ~3.3 ms | ~3.0 ms | ~8% faster |
| `boost_categorical_fit/5000` | ~17.0 ms | ~14.2 ms | ~16% faster |
| `boost_continuous_fit/1000` | ~8.2 ms | ~7.6 ms | ~7% faster |
| `boost_continuous_fit/5000` | ~34.4 ms | ~32.4 ms | ~6% faster |
| `boost_wide_continuous_fit/rows_5000_features_16` | ~87.7 ms | ~76.4 ms | ~13% faster |
| `boost_wide_continuous_fit/rows_5000_features_32_depth_6_leaves_16` | ~163 ms | ~131 ms | ~20% faster |
| `boost_continuous_grid_round_scaling/8` | ~43.6 ms | ~39.2 ms | ~10% faster |
| `boost_continuous_grid_round_scaling/16` | ~85.8 ms | ~77.1 ms | ~10% faster |
| `boost_continuous_grid_round_scaling/32` | ~168 ms | ~150 ms | ~11% faster |
| `boost_continuous_grid_bin_scaling/16` | ~31.7 ms | ~28.9 ms | ~9% faster |
| `boost_continuous_grid_bin_scaling/32` | ~43.4 ms | ~39.0 ms | ~10% faster |
| `boost_continuous_grid_bin_scaling/64` | ~43.6 ms | ~39.2 ms | ~10% faster |
| `boost_continuous_grid_bin_scaling/128` | ~49.2 ms | ~43.4 ms | ~12% faster |
| `boost_continuous_grid_backend_ops/rebuild_root_cache` | ~522 us | ~521 us | flat |
| `boost_continuous_grid_backend_ops/propagate_x_split` | ~57.9 us | ~58.2 us | flat |
| `boost_continuous_grid_backend_ops/update_with_correction_tree` | ~674 us | ~655 us | ~3% faster |
| `boost_continuous_grid_scan/adaptive_piecewise_exact` | ~42.5 us | ~41.1 us | ~3% faster |
| `boost_continuous_grid_scan/grid_64` | ~2.9 us | ~1.6 us | ~46% faster |
| `boosted_prediction/continuous_predict_5000` | ~3.3 ms | ~3.1 ms | ~6% faster |
| `boosted_prediction/continuous_predict_proba_5000` | ~7.2 ms | ~7.0 ms | ~3% faster |
| `boosted_prediction/categorical_predict_5000` | ~3.3 ms | ~3.4 ms | flat/noisy |
| `boosted_prediction/categorical_predict_proba_5000` | ~5.0 ms | ~5.0 ms | flat |

The full Criterion suite had a few noisy outliers in backend and prediction
microbenchmarks, so focused reruns were used for those rows.

Scratch wide-data fits, with 5,000 rows, 32 features, 8 boosting rounds,
depth 6, and 16 leaves:

| Task | Earlier report | Current tree | Speedup |
|---|---:|---:|---:|
| 10-class classification | ~145 ms/fit | ~80 ms/fit | ~1.8x |
| 20-class classification | ~179 ms/fit | ~81 ms/fit | ~2.2x |
| regression, adaptive target splits | ~297 ms/fit | ~183 ms/fit | ~1.6x |
| regression, fixed target grid | ~309 ms/fit | ~197 ms/fit | ~1.6x |

These measurements refine, but do not overturn, the original conclusion:
runtime still scales strongly with feature count, tree depth/leaves, and number
of boosting rounds. The current changes substantially reduce constant factors in
the exact path, particularly for multiclass classification. Target-grid scan
itself is now even cheaper; the expensive part remains X-side growth and, for
regression, continuous backend state maintenance.

## Main code paths

Boosted estimator fit loops:

- `crates/partition_tree/src/estimators/boosted_tree.rs:695`
  `fit_categorical`
- `crates/partition_tree/src/estimators/boosted_tree.rs:1085`
  `fit_continuous`
- `crates/partition_tree/src/estimators/boosted_tree.rs:888`
  categorical backend update
- `crates/partition_tree/src/estimators/boosted_tree.rs:1316`
  continuous backend update

Generic correction-tree growth:

- `crates/partition_tree/src/correction/grow.rs:163`
  `grow_correction_tree_from_root`
- `crates/partition_tree/src/correction/grow.rs:269`
  X split propagation in the normal growth path
- `crates/partition_tree/src/correction/grow.rs:1057`
  `RowMembership`
- `crates/partition_tree/src/correction/grow.rs:1147`
  `XSortedState::split_by_left_rows`
- `crates/partition_tree/src/correction/grow.rs:1292`
  `RowPositionLookup`
- `crates/partition_tree/src/correction/grow.rs:1437`
  `right_rows_from_sorted_left_rows`
- `crates/partition_tree/src/correction/grow.rs:1572`
  `best_x_split_for_column`
- `crates/partition_tree/src/correction/grow.rs:1701`
  `best_x_split_for_categorical_column`

Target split scanning:

- `crates/partition_tree/src/correction/scan.rs:40`
  `scan_continuous`
- `crates/partition_tree/src/correction/scan.rs:125`
  `scan_categorical`

Categorical backend:

- `crates/partition_tree/src/correction/exact_categorical.rs:187`
  `make_node_state`
- `crates/partition_tree/src/correction/exact_categorical.rs:320`
  `row_weights_for_x`
- `crates/partition_tree/src/correction/exact_categorical.rs:421`
  `propagate_x_split`
- `crates/partition_tree/src/correction/exact_categorical.rs:478`
  `update_with_correction_tree`
- `crates/partition_tree/src/correction/exact_categorical.rs:589`
  `compile_categorical_tree`

Continuous 1D backend:

- `crates/partition_tree/src/correction/exact_continuous_1d.rs:243`
  `rebuild_row_caches`
- `crates/partition_tree/src/correction/exact_continuous_1d.rs:264`
  `rebuild_root_cache`
- `crates/partition_tree/src/correction/exact_continuous_1d.rs:301`
  `aggregate_subset_sparse`
- `crates/partition_tree/src/correction/exact_continuous_1d.rs:348`
  `aggregate_subset_grid`
- `crates/partition_tree/src/correction/exact_continuous_1d.rs:486`
  `row_weights_for_x`
- `crates/partition_tree/src/correction/exact_continuous_1d.rs:625`
  `update_with_correction_tree`
- `crates/partition_tree/src/correction/exact_continuous_1d.rs:825`
  `x_row_from_dataset`
- `crates/partition_tree/src/correction/row_step.rs:275`
  TODO about removing per-interval midpoint binary searches
- `crates/partition_tree/src/correction/row_step.rs:282`
  `multiply_in_place`

## Classification profile

In the 20-class wide classification profile, nearly all useful CPU time was in
`fit_categorical -> grow_correction_tree`. `update_with_correction_tree` was
small by comparison.

The largest observed costs were:

1. `best_x_split_for_column`

   This function scans a feature for a node, materializes row/value/weight
   tuples, evaluates candidate gains, and finally materializes the selected
   left child rows.

   Original profile highlights included heavy time in:

   - `best_x_split_for_column`;
   - its candidate-evaluation closure;
   - `libm`/`log`;
   - unstable sorting;
   - iterator folds;
   - `get_f64` access;
   - hashing.

   Current-tree status: this path now uses `RowPositionLookup` instead of
   repeated binary search, increments the continuous prefix accumulators instead
   of allocating full prefix arrays, computes parent `H(m, q)` once, and checks
   feasibility before computing child logarithms. The remaining structural cost
   is still the raw scan of every candidate feature for every candidate node.

2. `XSortedState::split_by_left_rows`

   The original implementation built a `HashSet<u32>` of left rows and then
   scanned every feature's sorted row list, testing membership with
   `left_set.contains`. The current tree has improved this with
   `RowMembership`, which uses dense membership for compact row ranges and a
   sorted sparse fallback for high sparse row ids. It also derives right-child
   rows by linear difference from sorted left rows.

   Remaining cost: after every committed X split the implementation still
   repartitions every feature's sorted row list. That is better than the earlier
   hash-heavy path, but it still scales with `features * rows_in_node`.

3. Dense multiclass row weights

   `CategoricalBackend::row_weights_for_x` sums current model mass over the
   active target categories for every row in the node. This scales with the
   active Y-cell size and becomes visible as the class count grows, but it was
   still secondary to generic X-side growth in the original profile.

   Current-tree status: the scratch 10-class and 20-class probes now both land
   around `80 ms/fit`, where the earlier profile had `145 ms/fit` and
   `179 ms/fit`. The class-count penalty has been reduced substantially, likely
   because the compiled categorical update path and X-scan changes remove
   overhead that previously grew with multiclass state. Flat row-major
   categorical storage is still a useful next step.

4. Categorical target scanning

   `scan_categorical` was not a primary bottleneck in the sampled multiclass
   run. It still has a smaller improvement opportunity because it clones growing
   category prefix vectors for candidates, but that should not be the first
   optimization target.

## Regression profile

Regression has the same X-side growth bottleneck, plus a more expensive
continuous update path. The current tree improved end-to-end regression
wall-clock time by about 1.6x in the scratch probes, but less dramatically than
classification.

In wide continuous profiling, the dominant split was approximately:

- larger share in `grow_correction_tree`, mostly X-side split search;
- smaller but significant share in `update_with_correction_tree`;
- inside update, visible time in `rebuild_root_cache`, row cache rebuilding,
  row aggregation, and dynamic per-row X map construction.

Important regression-specific costs:

1. Dynamic row routing during update

   `x_row_from_dataset` constructs a `HashMap<String, Option<DynValue>>` for
   each training row while applying a correction tree. This is expensive for a
   hot inner loop and prevents the update path from looking like a compiled
   tree traversal over typed column arrays.

2. Full cache rebuild after correction updates

   `Continuous1DBackend::update_with_correction_tree` applies a correction and
   then rebuilds root caches. The current fixed-grid path now has row-grid beta
   caches and direct grid correction application, which explains the improved
   fixed-grid regression probe and the faster `grid_64` scan microbenchmark.
   Full cache rebuilds remain a visible cost and should still be made
   incremental where possible.

3. Row interval multiplication

   `row_step::multiply_in_place` still matters for non-grid/adaptive rows. The
   fixed-grid path now has a direct common-grid application route, but adaptive
   rows can still accumulate more pieces across boosting rounds and should use a
   linear merge-style multiplication path.

4. Sparse aggregation

   `aggregate_subset_sparse` uses event aggregation and sorting. For continuous
   targets this is algorithmically reasonable, but speed-oriented modes should
   favor fixed-grid arrays and preallocated buffers.

## Why XGBoost is faster

XGBoost does not usually rescan every exact threshold for every node in the hot
path. Its fast path is histogram based:

1. Quantize continuous features into bins.
2. Build per-node histograms of gradient/hessian-like statistics per feature
   bin.
3. Find best splits by scanning histograms, not raw rows.
4. Use histogram subtraction: if parent and one child histograms are known, the
   sibling histogram is `parent - child`.
5. Use compact arrays and cache-friendly memory layouts.

The boosted partition tree correction objective has different statistics
(`m`, `q`, feasibility floors, and target-cell structure), but the same systems
idea applies. For an X split, the split search needs aggregates over rows by
feature bin. Those aggregates can be maintained as histograms rather than rebuilt
from row scans every time.

## Recommended roadmap

### 1. Add a histogram-based X grower

This is the highest-impact change.

Summary:

- add an explicit `x_split_backend = Exact | Histogram` path while keeping exact as the default;
- pre-bin X features once per fit into compact numeric/categorical bin ids;
- build per-node histograms of `m`, `q`, and X support from `row_weights_for_x`;
- scan histogram bins for X candidates and materialize child row ids only for the selected split;
- use sibling histogram subtraction after X splits, while rebuilding histograms after Y splits because the active target cell changes.

This remains the change most likely to move the package toward XGBoost-class speed on wide data.

### 2. Finish hash-free exact X partitioning

This is partly addressed in the current tree. `XSortedState::split_by_left_rows`
now uses `RowMembership` rather than always building a `HashSet`, and
`right_rows_from_sorted_left_rows` removes hash membership from right-child row
construction.

Remaining work:

- benchmark dense marker arrays or bitsets against the current dense/sorted
  membership approach;
- avoid allocating new child sorted-row vectors where an in-place or reusable
  partition buffer is feasible;
- consider child assignment arrays that can be reused across features.

### 3. Reduce exact split-search allocation

This is also partly addressed in the current tree. Continuous X scans no longer
allocate full prefix arrays, and candidate positions are iterated instead of
materializing an intermediate vector. The path still allocates scan rows and
selected row vectors.

Remaining improvements:

- thread-local scratch buffers for scan rows and prefixes;
- reusable prefix buffers sized to the largest node encountered;
- avoid sorting or repeated allocation when deriving `left_rows`;
- use compact row/value/weight structs and reserve buffers based on node size.

### 4. Reduce repeated gain math

Profiles showed substantial time in logarithms during candidate evaluation. The
current tree already computes parent `H(m, q)` once and checks feasibility
before evaluating the split gain.

Remaining improvements:

- compute child `H` only for feasible candidates;
- consider specialized fast paths for common cases where counts/masses are
  positive and floors are already known to hold.

This is not a substitute for histogramming, but it is a useful improvement for
both exact and histogram paths.

### 5. Compile continuous correction-tree updates

The categorical update path now has a compiled-tree traversal. Continuous
updates should get the same treatment and avoid per-row
`HashMap<String, Option<DynValue>>` construction.

Design sketch:

- compile correction tree rules into column indices and typed predicates;
- traverse rows using typed column access, not string maps;
- pre-resolve rule columns once;
- use array-backed missing-value handling.

This should reduce the regression update cost substantially.

### 6. Specialize fixed-grid continuous targets

Fixed-grid target mode should be the speed-oriented regression path. The current
tree has already started this direction with row-grid beta caches and direct
grid correction application.

Remaining improvements:

- represent row densities as flat arrays over target bins;
- apply leaf corrections by multiplying affected bin ranges;
- update aggregate caches incrementally when possible;
- use vectorized loops over bin slices;
- avoid sparse event rebuilding for fixed-grid mode;
- avoid per-row temporary `covered` allocations in grid correction application.

The existing benchmark already shows grid target scanning is very cheap. The
remaining cost is state maintenance and X-side growth.

### 7. Improve multiclass categorical storage

For classification, especially multiclass:

- replace `Vec<Vec<f64>>` row mass storage with a flat row-major `Vec<f64>`;
- keep active class sets as bitsets or compact sorted class lists;
- specialize common Y cells:
  - all classes;
  - single class;
  - small contiguous/ordered class groups;
- precompute or cache active-class mass sums when the same Y cell is evaluated
  repeatedly.

This will help multiclass classification, but it should come after the generic
X-side improvements because the profile shows the X engine dominates first.

### 8. Tune Rayon granularity

Profiles showed many waiting/scheduling samples. Some of this is normal for a
sampled Rayon workload, but it suggests the current parallelism may be too fine
for smaller nodes.

Improvements:

- raise thresholds for parallel feature scans on small nodes;
- use thread-local scratch buffers;
- avoid nested or overly fine-grained parallel sections;
- benchmark with fixed `RAYON_NUM_THREADS` values.

## Expected priority order

1. Histogram/quantized X split engine with sibling subtraction.
2. Finish allocation-light exact X partitioning and child-row materialization.
3. Scratch-buffer reuse in exact split scanning.
4. Compiled continuous update path.
5. Complete fixed-grid continuous backend specialization and incremental cache updates.
6. Flat multiclass categorical mass storage and active-class acceleration.
7. Smaller gain-math and Rayon-granularity optimizations.

## Practical target

Even after the current constant-factor speedups, the implementation is still
closer to an exact research implementation than a production gradient-boosting
engine. To be competitive with XGBoost, the core growth loop needs to become
histogram-first, cache-friendly, and allocation-light.

The most important performance milestone is:

> On wide 5k x 32 multiclass and regression probes, correction-tree growth should
> stop scaling like repeated exact row scans over every feature and instead scale
> like histogram construction plus bin scans.

Once that is in place, the remaining regression update and multiclass storage
optimizations should become the next limiting factors.
