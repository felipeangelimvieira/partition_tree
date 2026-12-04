# Performance Diagnostic: Boosted Partition Tree Scaling with Rounds

## Summary

For the **continuous 1-D backend**, fit time scales **quadratically with `n_rounds`** due to
breakpoint accumulation in per-row step functions. The **categorical backend** does not
suffer from this: its per-round cost is constant.

---

## Root Cause — Continuous Backend

### Breakpoint accumulation in `Row1D`

Each training row carries a piecewise-constant log-density slice (`Row1D`) over the outcome
domain `(L, U]`. After each boosting round, `update_with_correction_tree`
(`exact_continuous_1d.rs`) calls `multiply_in_place` for every row, which merges the row's
existing breakpoints with the correction tree's new breakpoints. After T rounds with L leaves
per tree, each row accumulates up to `O(T × L)` breakpoints.

Every subsequent call that touches breakpoints therefore becomes more expensive:

| Operation                                 | Location                 | Cost per row      | Grows with T?  |
| ----------------------------------------- | ------------------------ | ----------------- | -------------- |
| `multiply_in_place`                       | `row_step.rs`            | `O(T·L·log(T·L))` | ✅ super-linear |
| `rebuild_root_cache` → `aggregate_subset` | `exact_continuous_1d.rs` | `O(T·L)`          | ✅ linear       |
| `Row1D::integral` in `row_weights_for_x`  | `exact_continuous_1d.rs` | `O(T·L)`          | ✅ linear       |
| `aggregate_subset` in `propagate_x_split` | `exact_continuous_1d.rs` | `O(T·L)`          | ✅ linear       |

`rebuild_root_cache` is called **after every round**, aggregating all row events into a root
`Continuous1DInner`. Since each row's event count grows with T, the aggregate cost grows
too, making total fit time **approximately quadratic in T**.

### Known TODO in `multiply_in_place`

`row_step.rs:258` already notes:

```
TODO: remove the per-interval midpoint binary searches by carrying row and
multiplier interval pointers through the merged sweep, making the full
update truly linear in the total number of breakpoints.
```

Currently midpoint binary searches add a `log` factor on top of the linear merge.

### `x_row_from_dataset` HashMap allocations

Inside `update_with_correction_tree` and `row_weights_for_x`, each row triggers a
`HashMap<String, Option<DynValue>>` allocation (see `x_row_from_dataset` in
`exact_continuous_1d.rs`). This is `O(n_rows × n_cols)` per round and does not grow with T,
but it is a constant-factor overhead that adds up.

---

## Categorical Backend — No Scaling Problem

The categorical backend stores a fixed `row_cat_mass: Vec<Vec<f64>>` matrix of shape
`n_rows × n_cats`. `update_with_correction_tree` (`exact_categorical.rs`) iterates
`leaves × rows × active_categories` — no accumulation occurs. Per-round cost is constant,
which is confirmed by the benchmark results:

| Target      | Rows  | Before refactor | After refactor | Change |
| ----------- | ----- | --------------- | -------------- | ------ |
| continuous  | 1 000 | 5.36 ms         | 5.55 ms        | ~par   |
| continuous  | 5 000 | 28.48 ms        | 28.98 ms       | ~par   |
| categorical | 1 000 | 108.4 ms        | 2.31 ms        | −97.9% |
| categorical | 5 000 | 2.55 s          | 11.75 ms       | −99.5% |

---

## Proposed Fix — Fixed Y-Split Grid

Fixing a global grid of K candidate Y-split thresholds before the boosting loop eliminates
breakpoint accumulation entirely.

### Why it works

If all correction trees can only cut at a fixed set of K positions:

- `multiply_in_place` reduces to an `O(K)` elementwise addition — no merge, no new
  breakpoints
- Each `Row1D` stays at exactly `K+1` intervals for all T rounds
- `rebuild_root_cache`, `aggregate_subset`, and `row_weights_for_x::integral` all become
  `O(n_rows × K)` — **constant per round**

Total fit cost becomes **`O(T × n_rows × K)`** — linear in T.

### Complexity comparison

| Aspect                             | Current (adaptive splits) | Fixed grid (K bins) |
| ---------------------------------- | ------------------------- | ------------------- |
| Breakpoints per row after T rounds | `O(T × L)`                | `K` (constant)      |
| `multiply_in_place` cost per row   | `O(T·L·log(T·L))`         | `O(K)`              |
| `rebuild_root_cache` per round     | `O(n_rows × T × L)`       | `O(n_rows × K)`     |
| Total fit cost in T                | **O(T²)**                 | **O(T)**            |
| Y-split expressiveness             | Anywhere in y-domain      | K fixed thresholds  |

### Implementation sketch

1. Before the boosting loop, compute K quantile thresholds from the training `y` values.
2. Initialize every `Row1D` with those K thresholds as its fixed breakpoint grid.
3. In `scan_continuous`, replace the per-node adaptive candidate enumeration with
   a fixed grid resolved by `TargetSplitStrategy`.
4. In `multiply_in_place`, detect when both operands share the same grid and take the
   fast elementwise path instead of the merge.

This is the **histogram binning** approach used by LightGBM and XGBoost. With K ≈ 255
bins, quality loss versus adaptive splits is negligible in practice.

### Trade-off

The only cost is reduced model expressiveness for the continuous density: splits are
restricted to K pre-chosen y-thresholds instead of the full real line. Choosing K large
enough relative to the observed response range makes this difference immaterial.
