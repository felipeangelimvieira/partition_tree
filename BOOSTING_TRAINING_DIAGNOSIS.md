# Boosted Partition Tree — training performance diagnosis

Worktree: `.worktrees/boost-train-perf` (branch `perf/boost-training`).
Profiler: `samply` (main-thread self/inclusive time), symbolicated with `atos`.
Harness: `crates/partition_tree/examples/profile_boost.rs`
(`N`=rows, `F`=features, `R`=rounds, `HIST=1` histogram X backend,
`GRID=<bins>` quantile target grid, `CHECKSUM=1` prints Σ log-pdf).
Machine: 12 cores (Apple). All timings depth=6, max_leaves=32, generic full-row growth.

## Headline: two independent scaling regimes

Per-round training cost, 20k rows × 20 features:

| Rounds | Adaptive-Y / exact-X | Grid-256-Y / exact-X | **Hist-X + Grid-256-Y** (target) |
|-------:|---------------------:|---------------------:|--------------------------------:|
| 25     | 79 ms/round          | 48 ms/round          | 185 ms/round                    |
| 50     | 89                   | 44                   | 163                             |
| 100    | 125                  | 39                   | 140                             |
| 200    | 182                  | 35                   | 135                             |

* **Adaptive target grid is O(N·R²).** Each correction inserts its cut points
  into *every* row's piecewise density (`multiply_in_place`), so per-row
  breakpoint arrays grow every round; `rebuild_root_cache` then re-aggregates
  all of them. Per-round cost climbs with the round index.
* **A bounded target grid (`quantile_bins`/`fixed_grid`) is O(N·R).** Row
  breakpoints are pinned to the grid, so per-round cost is flat. At R=200 this
  is **5.2× faster** than adaptive (6.9 s vs 36 s).
* The X-split backend does **not** change this: the quadratic term is on the
  **Y-density** side, shared by exact-X and histogram-X.

## Implemented optimizations (in this worktree)

All three are pure dead-work removal. Verified **bit-identical** Σ log-pdf
(baseline vs optimized) in both adaptive and grid modes, and the full crate
test suite passes (471 lib + all integration targets, 0 failures).

### 1. Fast hasher for sparse Y-aggregation — `exact_continuous_1d.rs`
`aggregate_subset_sparse` accumulated per-row boundary events in a
`HashMap<u64,…>` under the default SipHash. SipHash was ~9% of total training.
Swapped in a tiny FxHash `BuildHasher` (keys are already-diffused `f64` bit
patterns) + capacity pre-size.

* Adaptive / exact-X: 15.5 s → 12.6 s (**−18%**), and 50k×5: 33.0 → 27.0 s.
* Adaptive / hist-X: 17.3 s → 14.3 s (**−17%**).
* **No effect on grid mode** (grid uses `aggregate_subset_grid`, no HashMap).

### 2. Don't recompute per-row weights during histogram search — `grow.rs` / `x_histogram.rs`
`best_x_split_histogram` called `row_weights_for_x` (an O(rows) integral scan)
on **every node**, but the result was only needed to *build* histograms when
absent — which only happens at the root; children reuse histograms cached at
split time. In the search path the weights fed only a `debug_assert`. Made the
weight computation lazy and dropped the dead `weights` parameter from
`best_histogram_x_split_for_columns`.

### 3. Only materialize the smaller child's weights on a split — `grow.rs` / `x_histogram.rs`
`split_x_state_after_x_split` computed `row_weights_for_x` for **both**
children, but `split_by_left_rows_with_parent_hists` builds only the smaller
child from weights and derives the larger by parent−child histogram
subtraction. Passed both weights as `FnOnce` closures so the larger child's
integral scan runs only on the rare subtraction-fallback path.

### Combined effect on the target config (Hist-X + Grid-256-Y)

| Rounds | baseline | +opt#2 | +opt#2,3 | speedup |
|-------:|---------:|-------:|---------:|--------:|
| 50     | 8.14 s   | 6.29 s | 4.48 s   | **1.8×** |
| 100    | 14.04 s  | 11.15 s| 7.49 s   | **1.9×** |
| 200    | 27.06 s  | 20.53 s| 14.24 s  | **1.9×** |
| 50k×5, 100 | 34.95 s | 27.36 s | 17.69 s | **2.0×** |

## Round 2 optimizations (target config: Hist-X + Grid-256-Y)

After the round-1 fixes, env-gated phase timers (temporary, since removed)
showed the real hot phase — overturning the guess from symbol profiling:

```
ROW_WEIGHTS  3725 ms   <- per-row integral scans
X_SEARCH     3522 ms   (histogram column search, incl. root ROW_WEIGHTS)
PROPAGATE    1777 ms
SPLIT_X_STATE 1186 ms
BUILD_HIST    219 ms
Y_SEARCH       10 ms   <- negligible in grid mode
```

`row_weights_for_x` was ~58% of wall time, and `Row1D::integral` spent almost
all of it in a per-interval `exp()` (≤256 per row per call).

### 4. Height-based weights — `exact_continuous_1d.rs`
In grid mode the interval densities are already `exp()`'d and cached in
`row_grid_betas`. Computing `Σ height·overlap` reproduces `integral(a,b)`
**bit-for-bit** (row breaks == grid) with no `exp()`. Adaptive mode still uses
`integral`. → `ROW_WEIGHTS` 3725 → 1680 ms.

### 5. O(1) grid-aligned weights via prefix sums — `exact_continuous_1d.rs`
Grid-mode Y-cells are grid-aligned (Y-cuts come straight from the grid), so a
cell's mass is a prefix-sum difference `cum[kb] − cum[ka]` — O(1) per row after
locating `ka`/`kb` once per node. Added a per-row cumulative-mass cache
(`GridBetaCache.cum`, rebuilt with the height cache). The O(intervals) height
loop is kept as an exact fallback for any non-aligned cell. → `ROW_WEIGHTS`
1680 → **72 ms** (23×). Σ log-pdf remained bit-identical in all tested configs
(full-domain nodes sum in identical order; sub-cells differ only by ~1e-16,
which perturbed no split in the test suite).

### 6. Parallel histogram column search — `x_histogram.rs`
`best_histogram_x_split_for_columns` scanned features in a serial loop while
the *exact* X backend already parallelized columns. Converted to a rayon
`par_iter` + order-independent `reduce` (winner = max gain, then min column
name — the same total order as the serial tie-break), guarded to stay serial
for < 4 columns. Bit-identical.

### Cumulative effect on the target config (Hist-X + Grid-256-Y)

| Rounds | baseline | round 1 | +weights | +prefix | +par search | total |
|-------:|---------:|--------:|---------:|--------:|------------:|------:|
| 50     | 8.14 s   | 4.48 s  | —        | —       | 1.69 s      | **4.8×** |
| 100    | 14.04 s  | 7.49 s  | ~5.0 s   | 3.43 s  | 2.87 s      | **4.9×** |
| 200    | 27.06 s  | 14.24 s | —        | —       | 5.36 s      | **5.0×** |
| 50k×5, 100 | 34.95 s | 17.69 s | —     | —       | 5.56 s      | **6.3×** |

All numerically verified (Σ log-pdf bit-identical vs baseline in grid and
adaptive configs); full crate test suite green (558 tests).

## Round 3 — `rebuild_root_cache` (target config)

Precise phase timers corrected the earlier estimate: `rebuild_root_cache` is
~13% of wall (the earlier "~26%" conflated the propagate-path `aggregate_subset`
for X-split children). Its breakdown (20k×20, R=100), **378 ms** total:

```
rebuild_row_caches  307 ms  (per-row exp of betas/heights/cum, already parallel)
root density        69 ms   (sum betas over rows -> events -> prefix)
observed-y sort     ~112 ms (part of the old aggregate; see below)
```

Two components were **provably redundant** and removed **bit-identically**:

### 7. Cache the invariant observed-y ordering — `exact_continuous_1d.rs`
The root aggregate re-sorted all observed rows by `(y_obs, row_id)` every round,
but `y_obs`/`is_observed`/the full row set never change during a fit. Computed
once (`root_sorted_obs`) and reused; only the density events/prefix are rebuilt
per round. (Refactored the shared obs logic into `sorted_observed_view` and the
density into `root_density_grid`/`root_density_sparse`, so the subset/propagate
path is unchanged.)

### 8. Reuse the grid-cache buffers — `exact_continuous_1d.rs`
`rebuild_row_caches` allocated and zero-filled ~3·N·intervals f64 (~120 MB at
20k×256) every round. Since `write_row_grid_cache` overwrites every slot, the
buffer is now reused in place when the shape is unchanged. → `rebuild_row_caches`
307 → 256 ms.

**Isolated A/B (REPS=4 averaged, bit-identical Σ log-pdf):**

| Config | opts off | opts on | speedup |
|--------|---------:|--------:|--------:|
| 50k×5, R=100 | 5645 ms | 5013 ms | **−11.2%** |
| 20k×20, R=100 | 3265 ms | 3110 ms | **−4.7%** |

The win scales with N (obs-sort is O(N log N)/round; buffer reuse is
O(N·intervals)), so it is larger on wide-N datasets.

### What is *not* cheaply reducible in `rebuild_root_cache`
The residual ~256 ms is the per-row `exp()` in `rebuild_row_caches`. It cannot
be skipped incrementally without changing results: a correction tree partitions
the full Y-domain, so nearly every grid interval of every row changes each
round. The multiplicative shortcut `h·exp(Δ)` is not bit-identical to
`exp(log h + Δ)`, and a parallel/tree reduction of the beta-sum reorders the
float accumulation. The loop is already `rayon`-parallel. Fusing it into the
correction-application pass could remove one traversal but keeps the `exp` cost
and couples the modules — deferred.

## Remaining bottlenecks (after round 3, target config)

1. **Propagate-path `aggregate_subset` (`AGG_BETAS` ~408 ms).** The smaller
   X-split child's Y-inner is re-aggregated at every split. This is the largest
   single remaining aggregation cost (larger than the root rebuild). Reducible
   only by an incremental/subtractive scheme, which reorders float sums.
2. **`rebuild_row_caches` per-row `exp()` (~256 ms).** Inherent (see above);
   already parallel.
3. **Multicore scaling is 2.4×** on 12 cores. Boosting is sequential across
   rounds, so the ceiling is intra-tree parallelism; ~15% is still rayon
   `in_worker_cold`/`wait_and_reset`.

## Recommended follow-ups (not yet implemented — higher risk)

* **Bound per-row breakpoints in adaptive mode** (coarsen/merge to a cap) to
  recover O(N·R) there, or document `quantile_bins` as the recommended setting
  for many-round runs.
* **Coarser parallelism** to lift multicore scaling past 2.4× — e.g. process
  independent leaves of the current frontier in parallel rather than
  parallelizing each node's column scan.
* **Fuse correction-application with cache rebuild** to remove one full
  traversal of the row×interval grid (keeps the `exp` cost; couples modules).

## Round 4 — compile continuous grid updates

Fresh profiling of the target configuration with 265 target bins exposed a
training-only routing cost that the earlier rounds did not remove. Continuous
grid updates rebuilt a `HashMap<String, Option<DynValue>>` containing every
feature for every training row on every boosting round. They then routed that
map through the correction tree, allocated a leaf-interval vector, recomputed
`learning_rate * ln(c)`, and located every leaf interval on the same fixed grid.
The categorical backend had already eliminated the analogous work with a
compiled correction-tree representation.

The continuous grid path now compiles each fitted correction tree once per
round:

* feature names become stable column indices;
* X nodes borrow their left routing rule directly;
* Y nodes visit both children;
* leaves store their pre-resolved grid range and log correction;
* the row loop reads only features encountered during tree traversal and writes
  directly to the row's grid heights.

The old row-map/midpoint implementation remains as a defensive fallback for a
manually constructed or deserialized tree whose Y leaves are not aligned with
the fitted grid. Adaptive-Y training is unchanged.

### Results

All measurements use histogram X growth, generic full-row growth, 265 quantile bins,
`max_depth=6`, `max_leaves=32`, and `x_max_bins=256`.

| Workload | Before | Compiled update | Improvement |
|----------|-------:|----------------:|------------:|
| 5k rows × 20 features × 25 rounds (Criterion) | 379.8 ms | 189.1 ms | **2.0×** |
| 20k rows × 20 features × 100 rounds | 3186 ms | 2313 ms | **−27.4%** |

The 20k-row checksum is unchanged:
`sum_logpdf=37971.1059588492`, `mean=1.8985552979`. Hashing the IEEE-754
`to_bits()` value of every one of the 20,000 log-density outputs also gives the
same baseline and optimized hash, `f09b27ca63325acb`. A focused unit test
compares the compiled and legacy update paths bit-for-bit on a correction tree
containing both X and Y splits. The full `cargo test -p partition_tree` suite
passes (472 library tests plus all integration and doc-test targets).

### Remaining profile after round 4

The eliminated `x_row_from_dataset` hotspot no longer appears among the top
compiled-binary frames. Remaining useful work is concentrated in:

1. correction-tree growth, especially histogram candidate evaluation;
2. `aggregate_subset` while materializing the smaller X child;
3. histogram construction and propagation allocations;
4. the unavoidable grid-cache `exp()` pass after each correction update.

Rayon worker waiting is still prominent, so the next meaningful speedup is
more likely to come from coarser parallel growth/frontier work than from
further micro-optimizing the now-compiled row router. Subtractive or
incremental subset aggregation remains attractive but higher risk because it
can reorder floating-point sums and change split decisions.
