# What Flow can share with Balancing Tree

**Start with numeric cut enumeration.** Flow can use Balancing’s streaming scan to avoid building several vectors for every histogram column. Balancing can use Flow’s selective root construction to avoid copying row lists it immediately discards. Both changes fit the existing builders and can be measured independently. Keep each estimator in charge of what a split means and which leaf grows next.

## Where the methods meet

Paths below are relative to [the Rust crate](../crates/partition_tree/src/). Continuous Flow uses `TreeBuilder` for each layer. Quantized Flow uses `flow/projected_builder.rs` and the same `SplitSearcher` for X. Both use `growth::best_first`. Balancing has its own scheduler. All three already use `GrowingTree` for commitment and X/Y budgets, `CellStats` and `ScoreContext` for scoring, and the selection machinery in `selection.rs`.

The useful common invariant is that a split changes the joint population and **one** marginal. The other marginal survives intact.

| Split | Reusable state | What the children need |
| --- | --- | --- |
| X | Y membership and marginal statistics, including projected Y cuts and their marginal masses | Partition X and XY rows. Recompute joint mass at Y cuts for each child. |
| Balancing or continuous Flow Y | X membership and X histograms | Partition Y and XY rows. Each occurrence goes to one child. |
| Projected Flow Y | X membership and X histograms | Intersect each law with both target intervals. Rebuild Y candidates for each interval. |

For example, a uniform law on `[0.2, 0.8]` cut at `0.5` contributes half its mass to each child. The same row occurs in both. Subtracting **row counts** to infer the sibling would lose a real observation. Routing the law’s midpoint would also corrupt its mass.

## First changes

1. **Share the scan up to each valid cut.** Move the identical ordered-column mapping from `balancing/histogram.rs` and `x_split/histogram.rs` to `binning.rs`. Walk consecutive occupied bins using marginal occurrence counts, skipping gaps and tracking the last occurrence index below each cut. Let each caller filter unrepresentable cuts before clipping. Move Balancing’s `visit_clipped` to `column_split/mod.rs` and share the rank calculation with `clip_candidate_positions`. Keep the indexed path for already materialized positions.

   In `HistogramXSplitStrategy::scan`, accumulate X and XY masses in bin order as `HistogramGrowth::scan` does. Retain just the clipped boundaries with their running masses for the two missing-value passes. This replaces the prefix, active-bin and candidate-index vectors. Keep `RightMass` for uncertain right tails and allocate the owned operation only for the winner.

   Preserve two observable differences. Balancing’s `interpolate_strictly_between` admits a midpoint between `0` and `1e-17`. The X histogram’s `histogram_midpoint` rejects that gap below machine epsilon. Balancing visits missing routes inside each boundary, while X visits all boundaries for each route. Changing either rule can change capped candidates, ties and seeded uniform draws.

2. **Build only the root lists that will be read.** In `balancing/builder.rs`, resolve `HistogramLayout::new` before allocating the root. When all coordinates are binned, pass only the original first column to `Node::root_for_columns` or `root_bootstrap_for_columns`. This preserves weighted bootstrap summation order. `HistogramGrowth::root` takes one XY multiset and sorts by row ID with duplicates intact. Keep all root cell rules and the full sorted fallback for mixed or exact searches.

3. **Transfer the unchanged marginal.** In `flow/projected_builder.rs`, let `propagate_projected_y` consume its parent like `Node::into_children`. Move the X row lists into one child and clone once for the other. Keep the two independent membership checks for Y and XY. This applies Balancing’s ownership rule within the existing `Node` representation.

## Second stage for continuous Flow

Start in [TreeBuilder](../crates/partition_tree/src/tree_builder.rs), which also trains ordinary Partition Trees and Forests. Keep the sorted target index for each layer and the per-column order required by exact and categorical scanners. Binned X features can all use one row list per measure. Select those features with the same eligibility checks as [SplitSearcher](../crates/partition_tree/src/split_searcher.rs), including the dtype provider’s histogram support. Keep the original traversal order for weighted sums where rounding can affect split selection.

Once compact membership matches the full-list baseline, test Balancing’s smaller-child rule on columns with a materialized parent histogram. On an X split, X and XY can have different smaller children. On a Y split, only XY needs new feature bins. Choose the cheaper side separately for each changed measure and derive its sibling by subtraction. Benchmark against lazy scans under feature subsampling, where either child may never request that column.

Share the per-column accumulation and checked subtraction functions if both callers can use them directly. Keep storage layout and lifetime decisions in each builder. A useful review criterion is whether the change deletes duplicate loops without adding estimator switches to the bin loop. Reject a common leaf type if it forces continuous Flow to bin its changing target or projected Flow to assign each row to one child.

## Where to stop

- **Cache ownership.** Balancing’s `Family::partition` builds the smaller child eagerly and `release_bins` bounds retention. Projected Flow’s `ProjectedColumn` scans the first sibling requesting a feature and tries subtraction for the second. Sampling may leave the other sibling untouched. Keep lazy construction. Measure retained parent bins on skewed trees before adding a release policy. Pass the membership key from the projected builder so the generic X scanner need not know `flow_target_name()`.
- **Numerical safety.** Borrow Balancing’s practice of checking inherited masses near child minima. Compare projected bins with direct law sums near zero and `min_samples_xy`. If admission differs, rescan the affected column from routed rows. Balancing’s error bound assumes disjoint removed rows. Projected overlaps require their own analysis. A suffix sum over already inaccurate bins cannot recover lost mass.
- **Scheduling.** Balancing retains alternatives by split kind when a budget expires. `best_first` searches live leaves again. Reusing a sampled winner can change feature draws and downstream randomness. Keep the rescan, Balancing’s cyclic exploration, near-zero gain handling and canonical ties local.
- **Statistical meaning.** Balancing uses empirical target summaries and density ratios. Flow owns its projected break sampling, interval integration, smoothing and damping, transport across layers, and prediction from composed maps. Share fitted X bins across layers. Scope projected masses to the current laws. Keep public settings and saved models unchanged.

## Acceptance

Take a baseline including the quantized Flow optimizations. Check each change separately against direct row scans and seeded fits. Exercise missing bins, duplicated bootstrap rows, adjacent floats, caps of zero and one, overlapping laws, both sibling orders, feature sampling, both selection policies and exhausted budgets. Compare candidate counts, selected rules, per-layer split histories, held-out likelihood, quantized probabilities and means.

Follow the [growth measurement protocol](superpowers/plans/2026-12-10-modular-tree-growth.md#performance-and-predictive-acceptance). Run release tests including `search_allocations` and `balancing_growth_heap`. Pair `balancing_bench` and `flow_bench` runs at fixed thread counts. Set `FLOW_X_SPLIT_BACKEND` explicitly to `histogram` and `exact` for `flow_quantized_targets`. Add a wide, subsampled case and a skewed tree to expose cache costs. Compare fit time, peak live heap and allocations at equal tree complexity. Investigate median regressions above 5%. The [recorded measurements](superpowers/plans/2026-12-10-modular-tree-growth-evidence.md) cover exact-X Flow and cannot establish a histogram speedup.
