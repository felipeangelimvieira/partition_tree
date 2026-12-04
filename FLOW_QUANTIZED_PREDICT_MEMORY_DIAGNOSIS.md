# Flow quantized predict_proba memory blow-up — diagnosis and fix plan

Repo: `/Users/felipeangelim/Workspace/boosting_partition_tree`
Date diagnosed: 2026-08-24. Diagnosed against branch `feat/boosting_exact`
(clean tree at `83c220d`). None of the fixes below have been applied.

**Read this first.** `FlowPartitionTree.predict_proba` on the quantized target
path costs **~2.3 MB of resident memory per test row**, held live for the whole
lifetime of the returned distribution — which is exactly when CRPS/LogLoss run.
On a 9,146-row test fold that is ~21 GB, which exceeded RAM, pushed the host
into swap thrashing, and stalled a benchmark run for 55 minutes with **no error
ever raised**. The root cause is representation overhead, not a leak: every
per-row lattice segment (logically three numbers, 24 bytes) is materialized
twice with ~775 bytes of combined overhead — once as a Rust `ConditionedCell`
carrying a single-entry `HashMap` + cloned `String` + `Box<dyn DynRule>`, and
once eagerly on the Python side as tuple lists plus slot-less dataclasses.
Every claim below was verified experimentally; the evidence is quoted inline.

---

## Environment

```bash
# Rust tests — ALWAYS scope to the package.
# Workspace-wide `cargo test` is known-broken (polars/pyo3 feature unification
# makes it fail at link time).
cargo test -p partition_tree

# Rebuilding the Python extension after ANY Rust change (several minutes):
cd pyo3_partition_tree && \
  VIRTUAL_ENV=/Users/felipeangelim/Workspace/boosting_partition_tree/partition_tree/.venv \
  maturin develop --release
```

**The compiled `.so` does not track git checkouts.** A stale extension has
twice before produced convincing-but-fake results (all-NaN Optuna trials, a
phantom truncated-support bug). Rebuild before trusting any measurement.

The reproduction script lives in the *experiments* repo:

```bash
cd /Users/felipeangelim/Workspace/experiments/experiment_boosting_partition_tree
uv run python sandbox/flow_predict_memory/repro.py --sweep        # ~3 min, <6 GB
uv run python sandbox/flow_predict_memory/repro.py --rows 12000 --criterion nll
```

Every repro run self-aborts before exceeding `--cap-gb` (default 8), so
debugging cannot repeat the swap exhaustion. `BASELINE` in that script holds
the pre-fix measurements for regression-testing.

---

## Incident scenario

The `flow_partition_tree_default_crps` logloss benchmark (2026-08-23, in the
experiments repo) processed six datasets normally, then hit
`physicochemical_protein` — the first dataset with a ~9,100-row test fold:

- ~50 GB of swap consumed; CPU collapsed from 1076% to 2.6%;
- the process sat in uninterruptible page-fault waits, alive but making
  effectively zero progress — **no exception, no crash, no traceback**;
- killed after 55 minutes with no result written; a relaunch reproduced the
  stall in 7 minutes.

The estimator config was the experiments repo's `FLOW_DEFAULT_PARAMS`:
`base_cdf="affine"`, `target_smoothing="auto"` (so `target_kind_ ==
"quantized_continuous"`), `n_members=9`, `max_leaves=32`, `n_rounds=1000`,
early stopping on a 0.2 validation fraction. Below the memory cliff the same
code path completes correctly in seconds — this is purely a
working-set-exceeds-RAM failure mode.

## Measured behaviour

From the repro (protein subsample, NLL criterion — the *cheaper* config):

```
protein @ 12k rows, NLL      seconds   peak after MB   added MB   live after MB
fit                              4.6             609        214             531
predict_proba                    4.6            3114       2505            3114
dist.pdf(y_test)                 3.7            4357       1243            3147
CRPS()(y_test, dist)             8.1            5646       1289            3211
LogLoss()(y_test, dist)          7.3            5647          0            3216
```

Fit is not the hog. `predict_proba` retains ~3.1 GB *live* for 2,400 test
rows; pdf/CRPS each add ~1.2 GB transiently and free it. Scaling:

```
rows    crit   n_test   rounds/member   peak final   MB/test row
6000    nll      1200        46           2275 MB       1.90
6000    crps     1200       170           2931 MB       2.44
12000   nll      2400        68           5203 MB       2.17
12000   crps     2400       292           5539 MB       2.31
```

MB/test-row *grows* with n because the auto lattice resolution gets finer
(0.016 at 6k rows → 0.009 at 12k → more bins) on top of test rows growing.
Extrapolated to protein's real fold: ~21 GB.

## Root cause

### The code path

`skpro/flow.py::predict_proba` with a quantized target and non-normal base →
`PyFlowPartitionTree::predict_proba` (`pyo3_partition_tree/src/lib.rs:2630`) →
`FlowPartitionTree::predict_quantized_proba`
(`crates/partition_tree/src/flow/flow_tree.rs:1172`):

1. `ensemble_terminal_maps` (`flow/predict.rs:191`) composes, per test row,
   one `PiecewiseLinearMap` from all retained rounds of all 9 members
   (composition and `weighted_average` union the knot sets, so knots grow with
   rounds x members — measured **~967 knots-derived segments per row at 6k
   rows**, capped by the lattice bin count).
2. `distribution_from_map` (`flow/quantized_predict.rs:70`) explodes each map
   into one `ConditionedCell` **per constant-mass run** and wraps them in a
   `PiecewiseConstantDistribution`.
3. Back in Python, `QuantizedDistribution.__init__`
   (`partition_tree/src/partition_tree/skpro/quantized_distribution.py:158-183`)
   **eagerly** calls `quantized_mass_segments()` on every row and stores both
   `_segments` (nested lists of 3-tuples of boxed Python numbers) and
   `_summaries` (`_RowSummary`/`_NormalizedSegment` frozen dataclasses,
   **no `__slots__`**, so every instance carries a `__dict__`).

### The cost per segment

A segment is logically `(low_idx, high_idx, atom_mass)` = 24 bytes. What is
actually allocated, per segment, per row:

- **Rust** (`quantized_predict.rs:96-107`): a `ConditionedCell`
  (`predict/conditioned_cell.rs:32`) holding a freshly built single-entry
  `HashMap<String, Box<dyn DynRule>>` — the `y_col` `String` is re-cloned for
  *every cell* — plus a boxed 7-field `QuantizedContinuousInterval`
  (`rules.rs:637`). ~400 heap bytes.
- **Python**: a 3-tuple of boxed numbers in `_segments` plus a slot-less
  dataclass instance in `_summaries`. ~350 bytes.

That is ~775 bytes for 24 bytes of information, times ~1,000 segments/row,
times the test-fold size.

### Attribution experiment (6k rows, 1,200 test rows)

```
retained by predict_proba:            899 MB   (767 KB/row; 967 segments/row mean)
after del dist._segments/_summaries:  -409 MB  → the eager Python structures
after del dist entirely:              -6 MB    → remainder sits in allocator pool
```

Arithmetic check: 899 MB / (1,200 x 967 segments) ≈ 775 B/segment — matching
the per-segment cost model above. The Python half is 409 MB / 1.16M segments ≈
352 B/segment.

### It is NOT a leak

Four repeated predict → delete cycles on the same fitted estimator:

```
round 0: after predict 1422 MB   after del 1010 MB
round 1: after predict 1427 MB   after del  951 MB
round 2: after predict 1414 MB   after del  964 MB
round 3: after predict 1415 MB   after del  980 MB
```

RSS plateaus — the allocator keeps ~0.5 GB of pages pooled after the millions
of tiny frees (fragmentation) but reuses them on the next call. The problem is
the live representation while the distribution exists, which is precisely when
skpro metrics are evaluated against it.

### Why the metrics are also slow

`QuantizedDistribution._eval_outcomes` / `_ppf` loop in Python, row by row,
one pyo3 call per (row, value). At 2,400 rows that is 4-12 s per metric and is
the source of the ~1.2 GB transient spikes during pdf/CRPS/LogLoss.

## Secondary issue (compounds, does not cause)

`validation_criterion="crps"` early stopping does not converge: rounds/member
climb 170 → 292 → 643 as rows go 6k → 12k → 24k (NLL: 46 → 68 → 110), still
rising at the 1,000-round cap. This multiplies knots (hence segments), fit time
(8 s → 25 s → 127 s), and pickled model size (2.3-7.2x). It needs its own fix
(patience/min-delta on the CRPS criterion) but the NLL rows above show the
memory blow-up exists without it.

---

## Fix plan

Ordered by leverage; 1-3 are the intended fix, 4 is optional.

1. **Rust: compact representation for the quantized flow path** (~50x on the
   Rust half). In `distribution_from_map`, stop building per-run
   `ConditionedCell` HashMaps. Introduce a packed quantized-runs distribution —
   `{ domain_low: i64, resolution: f64, runs: Vec<(i64, i64, f64)> }` — and
   implement on it the only methods the Python wrapper uses:
   `quantized_mass_segments`, `quantized_pdf/mass/cdf/quantile`, `mean`,
   `n_cells`, `total_mass`. Nothing in `QuantizedDistribution` needs the
   `DynRule` machinery. (`PyPiecewiseDistribution` in `lib.rs` is the wrapper
   to split or specialize.)

2. **Rust→Python: one batched object instead of n_test pyo3 objects.**
   Concatenate all rows' runs into flat arrays with row offsets and return
   them as numpy arrays in a single call. Kills per-object overhead and the
   per-row-per-value Python loops in `_eval_outcomes`/`_ppf`, fixing the
   metric-time and transient-spike problems in the same stroke.

3. **Python: `QuantizedDistribution` stores packed numpy arrays.** Drop
   `_segments` entirely (after `__init__` it exists only to build
   `_summaries`); replace the per-segment dataclasses with per-row (or
   concatenated + offsets) `low/high/prob/anchor` arrays. `_mean`, `_var`,
   `_energy_x`, `_energy_self` vectorize over them. Cheap stopgap if needed
   before the real fix: `slots=True` on both dataclasses and `del`eting
   `_segments` after normalization already saves a few hundred MB per fold.

4. **Optional: prune ε-collinear knots during map composition/averaging**
   (`flow/transport.rs`). ~1,000 knots/row is what forces ~1,000 segments;
   dropping knots whose removal changes no bin mass beyond float noise would
   shrink both memory and time. This trades exactness guarantees, so it must
   be opt-in or provably below representable error — per the standing
   no-silent-fallback directive, do not make it a silent default.

Not in scope: the `base_cdf="normal"` quantized path
(`predict_quantized_transformed_proba` → `QuantizedBaseTransformedDistribution`)
shares the knot-growth mechanism but was not measured; check it after fixing
the affine path.

## Verification

A fix is verified when, in the experiments repo:

```bash
uv run python sandbox/flow_predict_memory/repro.py --rows 24000 --criterion crps --cap-gb 12
```

lands **well below 2 MB peak per test row** and under the `BASELINE` numbers
recorded in that script (24k/crps peak final was 9,645 MB). Then re-run the
`--sweep` and confirm `live after` for `predict_proba` collapses toward the
packed-array size (~24 B/segment, i.e. tens of MB, not GB). Existing behaviour
gates: `cargo test -p partition_tree` plus the Python `QuantizedDistribution`
tests must pass unchanged — the fix is representational, so pdf/cdf/mean/CRPS
values must be bit-identical (or within float-noise) to the current path.
