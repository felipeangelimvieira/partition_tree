# Forest / PDF-accessor defects — diagnosis and fix handoff

Repo: `/Users/felipeangelim/Workspace/boosting_partition_tree`
Date diagnosed: 2026-08-18. Diagnosed against branch `feat/boosting_exact`.

**Read this first.** Three defects were found while benchmarking an unrelated
feature. All three reproduce on code that predates that feature and reproduce
on both `x_split_backend="exact"` and `"histogram"`, so **none of them are
caused by the histogram X-split work**. Every root cause below was verified
experimentally, not inferred — the evidence is quoted inline so you can
re-derive it. Two of the three were initially mis-described in the benchmark
that surfaced them; the corrections are called out under each heading, because
the wrong framing sends you to the wrong file.

None of the fixes below have been applied. The working tree currently carries
the unrelated histogram X-split change plus repo-wide `cargo fmt` churn — check
`git status` before you start so you can tell your edits from what was already
there.

---

## Environment

```bash
# Python (run from the partition_tree/ directory)
/Users/felipeangelim/Workspace/boosting_partition_tree/partition_tree/.venv/bin/python

# Rust tests — ALWAYS scope to the package.
# Workspace-wide `cargo test` is known-broken (polars/pyo3 feature unification
# makes it fail at link time). This is not something you introduced.
cargo test -p partition_tree

# Rebuilding the Python extension after ANY Rust change (several minutes):
cd pyo3_partition_tree && \
  VIRTUAL_ENV=/Users/felipeangelim/Workspace/boosting_partition_tree/partition_tree/.venv \
  maturin develop --release
```

The installed `.so` is at
`partition_tree/.venv/lib/python3.12/site-packages/pyo3_partition_tree/pyo3_partition_tree.cpython-312-darwin.so`.
Check its **mtime**, not the dist-info, to confirm a rebuild actually landed —
this venv has silently served a stale extension before.

Put scratch scripts outside the repo, e.g. under `/tmp`.

---

## Bug 1 — `PartitionForestClassifier` returns exactly uniform probabilities

**Severity: high.** Classifier is unusable in the affected configuration.
**Layer: Python wrapper + a missing pyo3 binding. The Rust core is correct.**

### Correction to the original report

It was first reported as *multiclass-specific*, on the evidence that a
synthetic **binary** task passed. That is wrong, and chasing it will send you
into the categorical merge code, which is innocent. The binary "pass" was a
config artifact: that run used `min_samples_y=1`.

### Symptom

`PartitionForestClassifier.predict_proba` returns exactly `1/k` for every row —
per-column standard deviation across rows is 0. `predict` therefore always
emits the first class. On wine-quality-red (6 classes): accuracy 0.0063,
logloss 1.7918 = ln(6) exactly.

### Actual trigger: `min_samples_y >= 5`

Sweep on wine-quality-red, `test_size=0.2, random_state=42`:

```
 msy=1.0 : forest_raw_std=2.871e-01 forest_acc=0.6281 | tree_raw_std=3.583e-01 tree_acc=0.5875
 msy=3.0 : forest_raw_std=2.670e-02 forest_acc=0.4062 | tree_raw_std=4.534e-02 tree_acc=0.4938
 msy=5.0 : forest_raw_std=6.939e-16 forest_acc=0.0031 | tree_raw_std=6.939e-16 tree_acc=0.5500
 msy=10.0: forest_raw_std=6.939e-16 forest_acc=0.0031 | tree_raw_std=6.939e-16 tree_acc=0.5500
```

Class-count sweep at `min_samples_y=10` (synthetic) — **binary breaks too**:

```
  k=2  forest_raw_std=0.000e+00  acc=0.5000
  k=3  forest_raw_std=1.554e-15  acc=0.3330
  k=4  forest_raw_std=0.000e+00  acc=0.2500
  k=6  forest_raw_std=7.772e-16  acc=0.1670
```

The same `k` values at `min_samples_y=1.0` give accuracy 0.996–0.999.

### Root cause

At `min_samples_y >= 5` the target-space split is blocked, so every leaf's
`BelongsTo` rule spans the whole target domain and the density model is uniform
**by construction — for the tree and the forest alike**.

> **The *reason* `min_samples_y` blocks those splits is NOT yet established —
> see "Open question" below. Do not assume the obvious explanation; it was
> measured and disproved.** The uniform-density consequence is solid; the gate's
> mechanism is not.

Instrumented at `min_samples_y=10`:

```
TREE   raw probs row0: [0.1667]*6  std 6.9e-16  (n_cells=1)
TREE   refined row0:   [1e-8, 1e-8, 0.99999, 1e-8, 1e-8, 1e-8]   -> acc 0.55
FOREST raw probs row0: [0.1667]*6  std 6.7e-16  (n_cells=20, total_mass=1.0)
FOREST domain names:   ['3','4','5','6','7','8']    <- labels DO survive the merge
TREE   has apply: True   leaf_class_probs None: False
FOREST has apply: False  leaf_class_probs None: True
```

The merge is fine: labels survive, `total_mass = 1.0`, and forest raw
probabilities track the tree's at every `min_samples_y`.

The tree only *appears* to work because **all of its discriminative power comes
from the Python-side leaf-frequency refinement**, and that refinement is
unconditionally dead on the forest:

- `partition_tree/src/partition_tree/sklearn/partition_tree.py:149-150`
  — in `_build_leaf_class_probs`:
  ```python
  if not hasattr(backend, "apply"):
      return None
  ```
  → `self._leaf_class_probs = None`
- `partition_tree/src/partition_tree/sklearn/partition_tree.py:622-627`
  — in `PartitionForestClassifier.predict_proba`:
  ```python
  if hasattr(self.partition_forest_, "apply"):
      leaf_ids = _call_with_pyo3_panic_translation(...)
  else:
      leaf_ids = None
  ```
- `pyo3_partition_tree/src/lib.rs` — **`impl PyPartitionForest` has no `apply`
  method.** (`PyPartitionTree::apply` is at lib.rs:810.)

Both `hasattr` guards silently degrade to a no-op, so
`_probabilities_from_piecewise` emits an all-uniform row, `argmax` picks index
0, and logloss is exactly ln(k).

The Rust core already has what is needed:
`PartitionForest::apply` at
`crates/partition_tree/src/estimators/forest.rs:284`, returning
`Result<Vec<Vec<Vec<usize>>>, PredictError>` (per-tree × per-row × leaf-list).

### Proposed minimal fix (not applied)

1. **`pyo3_partition_tree/src/lib.rs`, inside `impl PyPartitionForest`** — add
   an `apply` binding. There is a direct precedent to copy at lib.rs:1769,
   `PyMutualInformationPartitionForest::apply`, which returns
   `Vec<Vec<Vec<usize>>>` by forwarding `self.inner.apply(&x)` and mapping the
   error. Decide the per-row collapse policy explicitly (see blast radius).
2. **`partition_tree.py:141-163` (`_build_leaf_class_probs`)** — build one
   frequency table per tree and average them. Do **not** key on the raw k-tuple
   of leaf ids: that fragments badly (483 distinct leaves for 1279 rows
   already, so nearly every row would get its own key).
3. **`partition_tree.py:149` and `:622`** — replace the `hasattr` guards with a
   hard failure or an explicit capability flag. The silent degradation is what
   hid this bug; leaving it in place lets the next missing binding hide the
   same way.

### Blast radius

`_build_leaf_class_probs` / `_refine_probabilities_with_leaf_frequencies` are
used by `PartitionTreeClassifier` (partition_tree.py:367, 406) and
`PartitionForestClassifier` (:587, :628). Fixing this **changes forest
classifier outputs everywhere** — expect any test asserting current forest
classifier numbers to move.

Note `PyPartitionTree::apply` **errors** when a row maps to more than one leaf
(lib.rs:820-826, `"Row {row_idx} mapped to multiple leaves"`). A forest binding
inherits that failure mode across k trees, so it needs a defined policy rather
than the tree's error path copied verbatim.

### Open question / likely third defect: why does `min_samples_y` gate so hard?

**This is unresolved and is worth its own investigation.** `min_samples_y` has
exactly one use in non-test code —
`crates/partition_tree/src/split_result.rs:457`:

```rust
if left.w_y < self.min_samples_y || right.w_y < self.min_samples_y {
    return false;
}
```

Documented as "Minimum w_y in each child". Candidate `w_y` during search is a
plain weighted count (`crates/partition_tree/src/column_split/continuous.rs:266-274`,
`wyr = w_y_parent - wyl`). **But the observed behaviour does not match that.**

Measured on wine-quality-red (1279 train rows, classes
`{'3':9, '4':43, '5':551, '6':506, '7':157, '8':13}`), config
`max_depth=8, min_samples_split=20, min_samples_xy=10, min_samples_x=10,
boundaries_expansion_factor=0.1, random_state=42`:

```
msy=1.0   root_split=YSplit  col=target   gain=0.51679  child w_y=(222.0,1057.0)   totalYSplits=5
msy=3.0   root_split=YSplit  col=target   gain=0.49222  child w_y=(65.0,1214.0)    totalYSplits=1
msy=5.0   root_split=XSplit  col=alcohol  gain=0.00000  child w_y=(1279.0,1279.0)  totalYSplits=0
msy=10.0  root_split=XSplit  col=alcohol  gain=0.00000  child w_y=(1279.0,1279.0)  totalYSplits=0
msy=22.0  root_split=XSplit  col=alcohol  gain=0.00000  child w_y=(1279.0,1279.0)  totalYSplits=0
```

All `w_y` values in the msy=1.0 tree: `[22, 43, 65, 157, 222, 506, 551, 1057, 1279]`
— the minimum is **22**, nowhere near a floor of 3 or 5.

Two facts that together rule out the naive reading:

1. The msy=1.0 root winner has children `(222, 1057)`. Both are ≥ 3, so it
   should still be legal at msy=3.0 — yet at msy=3.0 a *different*, lower-gain
   split wins (0.49222 < 0.51679). The root is path-independent and growth is
   greedy argmax (`split_top_k=1`), so raising the floor can only *remove*
   candidates. A surviving higher-gain candidate would still win. It did not,
   so it was rejected — at a threshold of 3, with both children holding
   hundreds of rows.
2. At msy ≥ 5 the root falls back to an X split of **gain exactly 0.00000** —
   the target axis is closed completely, not merely thinned. The tree then
   makes 84 zero-gain X splits (default `min_gain=0.0` admits them).

So the gate is far more aggressive than "minimum w_y in each child" accounts
for. Either the restriction is evaluated against candidate stats that differ
from the `w_y` reported by `get_nodes_info`, or the Y-candidate path consults
the restriction indirectly somewhere not found by grepping `min_samples_y`.

**Crucial narrowing: this affects CATEGORICAL targets only.** The identical
config on continuous regression targets is completely unaffected — the trees
are byte-identical at msy=1.0 and msy=5.0:

```
  concrete     msy=1.0  splits=38   YSplits=8   root=YSplit  root_gain=0.12912  RMSE=10.7019
  concrete     msy=5.0  splits=38   YSplits=8   root=YSplit  root_gain=0.12912  RMSE=10.7019
  california   msy=1.0  splits=133  YSplits=20  root=YSplit  root_gain=0.12570  RMSE=0.7147
  california   msy=5.0  splits=133  YSplits=20  root=YSplit  root_gain=0.12570  RMSE=0.7147
```

So the defect lives in the **categorical** Y-split path, not the shared
restriction check. Start at `crates/partition_tree/src/column_split/categorical.rs`
and compare how it builds candidate `CellStats` against
`column_split/continuous.rs:266-274` (which is demonstrably fine). The likely
shape: for a categorical target the candidate `w_y` is computed per *category
cell* rather than per *child*, so a class with 9 rows makes the whole candidate
fail a floor of 5 even though the child holds 222 rows. **Verify before
fixing** — that is a hypothesis, not a finding.

**Next step for whoever picks this up:** instrument
`SplitRestrictions::is_valid` (split_result.rs:440-460) to log the rejected
candidate's `(w_xy, w_x, w_y)` and split kind at the root on this exact config,
and compare against the values `get_nodes_info` reports for the accepted split.
That single log line should resolve it.

Downstream impact already observed: the exact-vs-histogram benchmark of
2026-08-18 used `min_samples_y=5` in its shared config, so **all of its
classification results were produced in this degenerate regime**. Its
regression results are unaffected (per the table above).

This matters beyond Bug 1: a user setting `min_samples_y=5` — a value that
looks utterly innocuous next to `min_samples_x=10` — silently gets a model with
a uniform conditional density and zero-gain splits, with no warning. For the
tree the Python leaf-frequency refinement masks it (accuracy still 0.55); for
the forest, which has no such refinement, it is fatal. **This is what made
Bug 1 look multiclass-specific when it is not.**

Reproduce with the probes at the end of this document.

---

## Bug 2a — `pdf_segments()` spuriously rejects valid ensembled distributions

**Severity: medium.** Blocks NLL evaluation on affected forests.
**Layer: Rust core.**

### Symptom

```
ValueError: quantized PDF segment bounds or density are not coherently
representable in f64 at this lattice offset; use quantized_mass_segments()
for index-exact sparse output
```

Raised on the **forest** for kin8nm, on all test rows. The single tree on the
same data is fine.

### Root cause

`quantized_pdf_segments` builds segment bounds via
`split_boundary_from_index(idx, res) = (idx - 0.5) * res`
(`crates/partition_tree/src/rules.rs:698`), then checks coherence at
`crates/partition_tree/src/predict/piecewise_distribution.rs:296-303`:

```rust
let width_tolerance = 16.0
    * f64::EPSILON
    * exact_width.abs().max(resolution.abs()).max(f64::MIN_POSITIVE);
let mass_tolerance = 32.0 * f64::EPSILON * exact_mass.abs().max(f64::MIN_POSITIVE);
```

The tolerance is scaled to the segment **width**, but the f64 rounding error of
`(idx - 0.5) * res` is scaled to the segment's absolute **lattice offset**.
kin8nm has `resolution = 1e-9` with indices ~5e8–1.4e9, so bounds are ~0.5 and
carry ~1e-16 absolute error regardless of how narrow the segment is.

Ensembling exposes it by subdividing the domain into many narrow segments:

```
tree:   7 mass segments, atoms/segment 140,507,000 .. 340,393,001
        segments failing width-coherence: 0/7
forest: 45 mass segments, atoms/segment min 203,130
        segments failing width-coherence: 14/45
        worst: err/tol=71.1  idx=[513458040,513661169]  exact_w=2.0313e-4  tol=7.2e-19
```

The rejected data is **correct**. Reconstructed by hand from the raw segments:

```
sum of atom masses over segments = 1.0000000000000009
y=0.41266335: quantized_pdf=2.220466602  reconstructed=2.220466602  (exact, 5/5 rows)
```

A magnitude-scaled tolerance clears every segment:

```
CURRENT check:           width fails 14/45, mass fails 11/45
MAGNITUDE-SCALED check:  width fails  0/45, mass fails  0/45
```

**The crate already contains the correct tolerance shape**, 200 lines away at
`crates/partition_tree/src/rules.rs:690-692`:

```rust
fn boundary_tolerance(boundary: f64, resolution: f64) -> f64 {
    f64::EPSILON * boundary.abs().max(resolution.abs()).max(1.0) * 16.0
}
```

### Proposed minimal fix (not applied)

`crates/partition_tree/src/predict/piecewise_distribution.rs:296-303` — include
the boundary magnitudes in both tolerances:

```rust
let width_tolerance = 16.0
    * f64::EPSILON
    * exact_width
        .abs()
        .max(low.abs())
        .max(high.abs())
        .max(resolution.abs())
        .max(f64::MIN_POSITIVE);
let mass_tolerance = 32.0
    * f64::EPSILON
    * exact_mass
        .abs()
        .max((density * low).abs())
        .max((density * high).abs())
        .max(f64::MIN_POSITIVE);
```

Verified numerically: 0/45 spurious rejections, and it still rejects genuinely
incoherent offsets, since the error there exceeds the boundary ulp.

### Blast radius

`checked_pdf_segments` backs `PyPiecewiseDistribution.pdf_segments` and is
asserted in `crates/partition_tree/tests/forest_test.rs:172,255`.
`quantized_pdf_segments` is unwrapped at
`crates/partition_tree/src/tree.rs:1812`. Loosening a tolerance can only turn
errors into values, so no currently-passing path changes — but review any test
that asserts the error *fires*. `skpro/quantized_distribution.py:159-180` uses
the index-exact route and is untouched.

### Suggested regression test

Construct an ensembled quantized distribution with `resolution=1e-9` and
indices ~5e8 (kin8nm's regime, reproducible synthetically) and assert
`pdf_segments()` returns without error and its segment masses sum to 1 within
tolerance. It must fail before the fix.

---

## Bug 2b — `quantized_pdf()` error message (NOT a bug)

**Do not "fix" this by loosening the check.** It is a legitimate precondition
with a bad error message.

```
ValueError: target rule is not quantized-continuous
```

raised by `quantized_geometry`
(`crates/partition_tree/src/predict/piecewise_distribution.rs:495`) on
concrete, diabetes, energy-efficiency. Concrete's target has 938 distinct
values out of 1030 with irregular decimals, so no lattice is inferred and the
rule is a plain `ContinuousInterval`. `quantized_pdf` genuinely does not apply
there — and `pdf_segments()` works fine on those datasets (integral = 1.000000).

Whether diabetes/energy-efficiency are quantized depends on preprocessing: in a
clean load they *were* inferred as quantized and both accessors agreed to 4
decimals. Same failure class either way.

### Proposed minimal fix (not applied)

- `piecewise_distribution.rs:495` and `:515` — reword to name the remedy rather
  than the internal type:
  `"target rule is not quantized-continuous (this target is continuous; use pdf_segments() instead)"`.
- Optionally add a `PyPiecewiseDistribution.is_quantized()` predicate near
  `pyo3_partition_tree/src/lib.rs:1834` so callers can branch instead of
  catching `ValueError` to decide which accessor to use.

---

## Bug 3 — `pdf_segments()` returns overlapping segments after ensembling

**Severity: medium — silent wrong numbers, not an error.**
**Layer: neither, strictly. The Rust output is correct; its contract is unstated.**

### Correction to the original report

Reported as "the forest's ensembled density is mis-normalized on small data",
on the evidence that concrete forest NLL was 7.98 vs the tree's 3.83. **The
density is not mis-normalized.** Do not go looking for a normalization bug.

### Evidence

```
tree       NLL sum=3.6647  first=3.6647  max=3.6647   mean(int segments)=1.000000  n_cells=6
forest10   NLL sum=3.4223  first=6.4278  max=4.8033   mean(int segments)=1.000000  n_cells=59
forest100  NLL sum=3.3535  first=8.7346  max=6.7236   mean(int segments)=1.000000  n_cells=556
```

`mean(∫segments) = 1.000000` for tree and forest at every ensemble size — the
density integrates to exactly 1. Under the correct rule (sum the densities of
**all** covering segments) the forest **beats** the tree: 3.42 / 3.35 vs 3.66,
which is what a forest should do.

### Root cause

`pdf_segments()` on an ensembled distribution returns **overlapping** segments —
one per contributing leaf per tree — and a consumer that treats them as a
partition (taking a single covering segment) gets an inflated NLL.

```
tree:   n_segments=6   overlapping_adjacent_pairs=0    integral=1.0000000000
        first 4: [(2.332,11.377), (11.377,23.515), (23.515,35.163), (35.163,44.472)]
forest: n_segments=59  overlapping_adjacent_pairs=58   integral=1.0000000000
        first 4: [(2.332,12.456), (2.332,12.114), (2.332,12.316), (2.332,11.414)]
```

A tree's segments tile the domain disjointly, so sum / first / max coincide —
which is exactly why this is invisible on trees and why the two accessors agree
on tree distributions. The reported 7.98 falls between `first=8.73` and
`max=6.72` at the default `n_estimators=100`, consistent with a single-segment
pick.

`PiecewiseConstantDistribution::ensemble`
(`crates/partition_tree/src/predict/piecewise_distribution.rs:187-205`)
concatenates cells and divides masses by k; `pdf_segments` (:216) emits one
segment per cell without merging, as does `checked_pdf_segments` (:253), which
is what the Python accessor actually calls.

The repo already knows this: the supported skpro forest path at
`partition_tree/src/partition_tree/skpro/partition_tree.py:190` uses
`predict_proba_merged_segments`, whose `merge_segments_for_sample`
(`crates/partition_tree/src/estimators/forest.rs:404`) produces non-overlapping
output.

### Proposed minimal fix (not applied)

Document the contract:
- `crates/partition_tree/src/predict/piecewise_distribution.rs:216` (and
  `checked_pdf_segments` at :253) and the pyo3 docstring at
  `pyo3_partition_tree/src/lib.rs:1851-1856` — state that
  segments may overlap after ensembling, that densities of all covering
  segments must be summed, and point forest callers at
  `predict_proba_merged_segments`
  (`crates/partition_tree/src/estimators/forest.rs:589`, exposed at
  `pyo3_partition_tree/src/lib.rs:1180`).

If a non-overlapping guarantee is wanted instead, route
`PyPiecewiseDistribution.pdf_segments` through the existing
`merge_segments_for_sample` when `n_cells > 1` — **but that is a behavior
change, not a minimal fix**, and needs sign-off before you do it.

### Blast radius

`pdf_segments()` has ~18 call sites across `crates/partition_tree/tests/` and
`crates/partition_tree/examples/`, plus `crates/partition_tree/src/tree.rs:1667`.

Python consumers worth auditing — these feed `pdf_segments()` into
`IntervalDistribution` after sorting by lower bound, so **any of them handed an
ensembled distribution shows this same inflation**:
- `partition_tree/src/partition_tree/skpro/partition_tree.py:196` (tree only — safe)
- `partition_tree/src/partition_tree/skpro/flow.py:560`
- `partition_tree/src/partition_tree/skpro/boosted_regressor.py:527`

---

## Do Bugs 1 and 3 share a root cause?

**No.** Different layers, different mechanisms, disjoint fixes.

- Bug 1's categorical merge is *correct* — labels survive, `total_mass=1.0`,
  and forest raw-probability spread tracks the tree's at every `min_samples_y`.
  It fails only because a Python refinement layer is missing its `apply()`
  binding.
- Bug 3's density is *also* correct (integral exactly 1.0). It fails because of
  an unstated overlap contract.

They share one ancestor: `PiecewiseConstantDistribution::ensemble` concatenates
cells rather than canonicalizing them, which is what creates 59 overlapping
segments (Bug 3) and 20 tied cells (Bug 1). But Bug 1 would persist verbatim on
a **single tree** with the refinement removed, and Bug 3 would persist verbatim
with categoricals absent — so the shared ancestor is not a common *cause*, and
canonicalizing `ensemble` would not fix Bug 1.

---

## Suggested order of work

1. **Bug 2a** — the only self-contained code defect, with a correct precedent
   in the same crate. Cheapest real win. Needs a Rust rebuild to verify from
   Python.
2. **Bug 3 + 2b** — documentation and error-message changes; no behavior
   change, no rebuild needed for the doc parts.
3. **Bug 1** — highest severity but the largest blast radius: a new pyo3
   binding, a Python aggregation change, and it moves forest classifier outputs
   everywhere. Do it last and expect to update tests.

## Known-affected downstream results

Any forest NLL figure computed through `pdf_segments()` without summing
covering segments is inflated (Bug 3). A benchmark of exact-vs-histogram X
splits run on 2026-08-18 has this defect in its forest NLL column; its RMSE
columns are unaffected. Recompute via `predict_proba_merged_segments` before
trusting those numbers.

---

## Appendix — reproduction probe for the `min_samples_y` question

```python
import warnings; warnings.filterwarnings("ignore")
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from partition_tree.sklearn.partition_tree import PartitionTreeClassifier

d = fetch_openml("wine-quality-red", version=1, as_frame=True, parser="auto")
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.2, random_state=42)

for msy in [1.0, 3.0, 5.0, 10.0, 22.0]:
    est = PartitionTreeClassifier(
        max_leaves=None, max_depth=8, min_samples_split=20,
        min_samples_xy=10, min_samples_x=10, min_samples_y=msy,
        boundaries_expansion_factor=0.1, random_state=42)
    est.fit(Xtr, ytr)
    nodes = est.partition_tree_.get_nodes_info()
    hist = est.partition_tree_.get_split_history()
    root = [h for h in hist if h["parent_index"] == 0][0]
    ny = sum(1 for h in hist if str(h.get("split_kind")) == "YSplit")
    l, r = root["left_child_index"], root["right_child_index"]
    print(f"msy={msy:<5} root={str(root['split_kind']):<7} col={root['col_name']:<10} "
          f"gain={root['gain']:.5f} childW_y=({nodes[l]['w_y']},{nodes[r]['w_y']}) totalY={ny}")
```

`get_split_history()` and `get_nodes_info()` are exposed on `PyPartitionTree`
(reachable as `est.partition_tree_`) and are the fastest way to see which axis
the tree is actually splitting on.
