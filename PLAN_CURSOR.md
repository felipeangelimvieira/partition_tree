# PLAN_CURSOR.md

Unified exact-mass correction-tree refactor for `crates/partition_tree/`.

**Spec:** [`task/UNIFIED_ALGORITHM.md`](task/UNIFIED_ALGORITHM.md)  
**Appendix formulas:** `task/neurips_2026_appendix.tex` (`app:denom-1d-continuous`, multi-D, mixed)  
**Status:** Core refactor **complete** (M0–M5). Generalization backends and polish **pending** (M6+).

---

## 1. Goal

Replace the old boosting correction-tree stack (two parallel builders, bloated
`ModelMassBackend` trait, 1D continuous backend with global `alpha`/`gamma`) with
a **single generalized algorithm** where:

- Every candidate split is evaluated through a **projected one-coordinate mass**
  object (`ProjectedMass`).
- Generic scanners dispatch only on projection type (continuous vs categorical).
- All backends implement one small trait (`ExactMassBackend`).
- One generic best-first builder (`grow_correction_tree`) drives every outcome
  type.

### Success criteria (original task)

| Criterion                                                 | Status                                                                         |
| --------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Predictions numerically match pre-refactor implementation | **Met** — `tests/boosting_equivalence_test.rs` golden snapshots pass at `1e-9` |
| Continuous fit speed ≈ baseline                           | **Met** — ~par (1k: 5.55 ms vs 5.36 ms; 5k: 28.98 ms vs 28.48 ms)              |
| Categorical fit speed ≈ baseline (must not regress)       | **Exceeded** — 1k: 2.31 ms vs 108 ms; 5k: 11.75 ms vs 2.55 s                   |
| Code simpler and more general                             | **Met** — five legacy modules deleted; one trait + one builder                 |

---

## 2. Target architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  BoostedPartitionTree (estimators/boosted_tree.rs)              │
│    fit → CategoricalBackend | Continuous1DBackend               │
│    loop: grow_correction_tree → update_with_correction_tree     │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│  grow.rs — grow_correction_tree<B: ExactMassBackend>            │
│    best-first heap; per node:                                   │
│      Y-splits: project_y → scan_projection → split_gain         │
│      X-splits: row_weights_for_x → feature-sorted prefix scan   │
└────────────────────────────┬────────────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
   scan.rs              exact.rs           projection.rs
   scan_continuous      ExactMassBackend   ProjectedMass
   scan_categorical                         RowWeights, YCut, …
         │                   │
         ▼                   ▼
 exact_continuous_1d   exact_categorical   [M6: exact_continuous_md]
                       [M6: exact_mixed]
```

**Design principles** (from spec §2–§5, §13):

1. **Projected mass is the only split-search input.** Backends never expose
   prefix vectors or streaming scan callbacks to the builder.
2. **Local-origin convention for 1D continuous** (§6): left-edge hinge at `L`
   with `β = c₀`; no closing event at `U`; no global `alpha`/`gamma`.
   Scanner init uses `slope0`/`intercept0` instead of prepending a synthetic
   opening event — zero-copy `Cow::Borrowed` events for 1D.
3. **Y-split propagation is O(1) for 1D** via `Arc<Continuous1DInner>` sharing;
   only `(a,b]` view indices change.
4. **X-split propagation uses coefficient subtraction** on the smaller child
   (1D events) or per-category subtraction (categorical); larger child derived
   as `parent − small`.
5. **Builder calls `row_weights_for_x` once per node**, reuses weights across
   all X-coordinate scans.

---

## 3. Module map (current)

| Module                              | Role                                                                                                                            |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `correction/projection.rs`          | `ProjectedMass`, `ContinuousProjection`, `CategoricalProjection`, `RowWeights`, `YCut`, `YPoint`, `CandidatePolicy`, `ScanFlow` |
| `correction/scan.rs`                | `scan_projection`, `scan_continuous`, `scan_categorical`                                                                        |
| `correction/exact.rs`               | `ExactMassBackend` trait                                                                                                        |
| `correction/exact_continuous_1d.rs` | 1D continuous backend (local-origin events, fixed learning-rate updates)                                                        |
| `correction/exact_categorical.rs`   | Categorical backend (dense row matrix, fixed learning-rate updates)                                                             |
| `correction/grow.rs`                | `grow_correction_tree`, `GrowthConfig`                                                                                          |
| `correction/gain.rs`                | `split_gain`, `is_valid_split`, `h`                                                                                             |
| `correction/row_step.rs`            | `Row1D`, `StepFn`, multiplicative update helpers                                                                                |
| `correction/tree.rs`                | `FittedCorrectionTree`, `FittedCorrectionLeaf`                                                                                  |
| `estimators/boosted_tree.rs`        | Top-level estimator wiring                                                                                                      |

**Deleted (legacy):**

- `backend.rs` (`ModelMassBackend`, prefix APIs)
- `backend_continuous_1d.rs`, `backend_categorical.rs`
- `builder.rs`, `builder_generic.rs`

---

## 4. Milestones

### M0 — Baseline capture ✅

- Golden snapshot tests: `tests/boosting_equivalence_test.rs`
  (continuous predictions + categorical probabilities, pre-refactor values).
- Benchmark: `benches/boosting_bench.rs`; baseline recorded in
  `benches/RESULTS.md`.

### M1 — Projection + generic scanners ✅

- `projection.rs`, `scan.rs`
- Unit tests with brute-force oracles (`q_left` hinge evaluation, categorical
  subset enumeration, sorted-prefix monotonicity).
- Peer-review fixes:
  - Categorical sorted-prefix: drop empty categories; `q_c = 0, m_c > 0` →
    infinite ratio (not `1e-300` fudge).
  - Subset enumeration: symmetry convention (pin cat 0 to right); `n < 63` guard.
  - Trait docs for sorted row lists and single `row_weights_for_x` call per node.

### M2 — `ExactMassBackend` + 1D continuous backend ✅

- `exact.rs`, `exact_continuous_1d.rs`
- Local-origin event encoding algebraically equivalent to old `alpha`/`gamma`.
- Tests: uniform root `q = n`, Y-split additivity, X-split subtraction +
  cancellation, `project_y` + scanner vs brute force, `row_weights` alignment.
- Peer review: continuous core confirmed correct; no blockers.

### M3 — Categorical backend on new trait ✅

- `exact_categorical.rs`
- Tests: `parent_stats`, `project_y` table, scan additivity, X-subtraction vs
  fresh rebuild, Y-split active-set narrowing, missing labels, `c ≤ 0` panic.
- Peer-review hardening applied:
  - `debug_assert_eq!(left.len + right.len, parent.row_ids_x.len())` on X-split.
  - Clamp subtracted `cat_mass[c] < 0` to `0.0` (spec §14).
  - X-split weights summed in ascending category order (float-order parity).

### M4 — Unified builder ✅

- `grow.rs` replaces `builder.rs` + `builder_generic.rs`
- Y-splits: `project_y` + `scan_projection`
- X-splits: generic prefix scan over `row_weights_for_x`
- `narrow_y_cells`: dispatches `ContinuousInterval` vs `BelongsTo`
- Tests ported: max_leaves, concentrated Y-split, min_volume_fraction,
  NLL monotonicity (continuous + categorical), min_samples_x rejection.
- Peer review: faithful unification; no blockers; golden snapshots pass.

### M5 — Estimator wiring + cleanup ✅

- `boosted_tree.rs` uses `CategoricalBackend`, `Continuous1DBackend`,
  `grow_correction_tree`.
- Categorical root cell built as `BelongsTo` (was implicit in old builder).
- Continuous `growth.merge_tol = 1e-12 * (hi − lo)` (matches backend).
- Legacy modules deleted; `correction/mod.rs` re-exports unified API.
- `pyo3_partition_tree`: `CandidatePolicy` import updated to `projection`.
- Full suite green (~275+ tests); golden equivalence confirmed; benchmarks recorded.

### M6 — Multi-D continuous + mixed backends ✅ core / 🚧 dispatch blocked

Spec: `UNIFIED_ALGORITHM.md` §7–§9, §15 consistency checks.

| Step | Deliverable                                                                                                                       | Tests (TDD)                                                                                                           | Status                                                                        |
| ---- | --------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| M6.1 | `exact_continuous_md.rs` — row blocks, clipped-event projections, overlap products, conservative split propagation/update support | Brute-force rectangle intersection oracle on small blocks; `q_l + q_r = q_A`; clipped/nested/left-boundary edge cases | ✅ Complete — core backend; estimator initialization/eval/line-search deferred |
| M6.2 | Cross-backend: 1D ≡ multi-D with `p_cont = 1`                                                                                     | Same `(m,q)`, `q_left`, `m_left`, split gains, child stats, and row weights on shared fixtures                        | ✅ Complete                                                                    |
| M6.3 | `exact_mixed.rs` — continuous bounds + categorical supports per row block                                                         | Brute-force block enumeration; mixed partial-overlap and zero-overlap edge cases                                      | ✅ Complete — core backend; estimator initialization/eval/line-search deferred |
| M6.4 | Cross-backend: categorical ≡ mixed (cat-only coordinates)                                                                         | `(m,q)`, categorical projection, split-gain, child-stat, and row-weight parity                                        | ✅ Complete                                                                    |
| M6.5 | Estimator dispatch for multi-target / mixed schemas (if product needs it)                                                         | Golden snapshots for a small mixed dataset                                                                            | 🚧 **BLOCKED** — see §5.1                                                      |

Production path should still **dispatch to specialized 1D / categorical backends**
when applicable (spec §13 closing note).

---

## 5. Missing steps and follow-ups

These are **not required** for the original “replace existing code, keep speed”
goal. Status below reflects the peer-reviewed follow-up pass.

### 5.1 Generalization (M6)

M6.1–M6.4 core backends and equivalence tests are complete. M6.5 estimator
dispatch remains blocked by public API gaps listed below.

#### M6.5 — Blocked: estimator dispatch for multi-target / mixed schemas

Investigation (2026-05-30) confirmed that **M6.5 cannot be wired cleanly with current public APIs**.
Both `MultiDContinuousBackend` and `MixedBackend` exist and pass their own unit tests, but the
following API gaps block any production dispatch through the estimator:

**Blocker 1 — `initialize_from_f0` is `unimplemented!` for both M6 backends.**

`BoostedPartitionTree::fit_categorical` / `fit_continuous` both start with
`backend.initialize_from_f0(f0, dataset, cfg)`.  The `Tree` type exposes only 1-D scalar
predictions; there is no multi-D slice evaluation method that the backends could use to build
their initial per-row block structures.  The workaround (`from_row_blocks`) requires the caller
to supply precomputed blocks, which the estimator cannot produce.

Required work: Either expose a multi-D slice API on `Tree`, or define a separate "uniform initial
model" path in both backends (a single full-domain block of height `1/volume` per row) and call
that from a new `initialize_uniform` method distinct from `initialize_from_f0`.

**Blocker 2 — `YPoint` cannot represent multi-D or mixed coordinates; `eval_point` panics.**

`YPoint` carries only `Continuous(f64)` or `Categorical(usize)`.  Both M6 backends' `eval_point`
implementations immediately panic with a descriptive message.  `eval_point` would be needed by any
predict path that evaluates the model pointwise (e.g., computing expected value).

Required work: Extend `YPoint` with at least `MultiDContinuous(Vec<f64>)` and
`Mixed { cont: Vec<f64>, cat: Vec<usize> }` variants, then implement `eval_point` in both
backends.

**Blocker 3 — `_fit_impl` enforces exactly one target column.**

```rust
if targets.len() != 1 {
    return Err(FitError::InvalidInput(format!(
        "BoostedPartitionTree requires exactly one target column; got {}",
        targets.len()
    )));
}
```

Multi-target dispatch needs a schema-detection step that groups multiple target columns into a
single multi-D or mixed outcome space, plus new `TargetKind::MultiDContinuous` and
`TargetKind::Mixed` variants.

Required work: Define the multi-column target schema convention (column naming, dtype
homogeneity, domain metadata), relax the single-column guard, and extend `TargetKind`.

**Blocker 4 — No prediction API for multi-D / mixed targets.**

`predict_continuous_df`, `predict_proba_continuous`, `predict_categorical_df`, and
`predict_proba_categorical` all assume `TargetKind::Continuous` or `TargetKind::Categorical` with
a single target column.  Multi-D prediction would require a different output shape (a
`DataFrame` with one column per outcome dimension for point predictions; a multi-D distribution
object for probabilistic outputs) that does not yet exist.

Required work: Design and implement multi-D predict/predict_proba, likely as new public methods
on `BoostedPartitionTree` gated on the new `TargetKind` variants.

**Recommended sequencing once blockers are resolved:**

```
B1: Add initialize_uniform to M6 backends (or expose Tree::eval_slice_md)
B2: Extend YPoint; implement eval_point in both M6 backends  [predict/eval API blocker]
B3: Extend TargetKind; relax _fit_impl single-column guard
B4: Implement multi-D predict / predict_proba
    → then: wire M6 estimator dispatch + smoke/golden tests (M6.5)
```

Until these are complete, **do not wire partial dispatch** that panics in normal fit/predict
paths.  The specialized `Continuous1DBackend` and `CategoricalBackend` production paths remain
unchanged and unaffected.

### 5.2 Stagewise normalization ✅

- `NormalizationMode::Stagewise` is accepted by `BoostedPartitionTree::_fit_impl`.
- Backends already implement `update_with_correction_tree(..., normalize_stagewise:
  true)`; estimator now passes `true` for stagewise mode in both categorical and
  continuous fit loops.
- Rust, PyO3, and sklearn tests cover successful stagewise fitting and valid
  probability/density outputs.

### 5.3 Config surface gaps ✅ / ⏸️

| Knob                | Status                                                                                                                                               |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `subset_enum_cap`   | ✅ Exposed on `BoostedPartitionTree`, PyO3 binding, and sklearn wrapper; default remains `8`; wired into `GrowthConfig`.                              |
| `merge_tol`         | ⏸️ Intentionally kept auto-derived from continuous domain width (`1e-12 * (hi - lo)`) to preserve backend invariants.                                 |
| `GrowthConfig` docs | ✅ Current module/file map documented in `PLAN_EXECUTED.md` and `task/UNIFIED_ALGORITHM.md`; broader public `GrowthConfig` exposure remains optional. |

### 5.4 Test coverage gaps (from peer review) ✅ / ⏸️

| Gap                                                  | Status                                                                       |
| ---------------------------------------------------- | ---------------------------------------------------------------------------- |
| Categorical exact gain tie / symmetry-halved enum    | ✅ Regression test documents cat-0-pinned orientation.                        |
| Categorical Y-split orientation flip                 | ✅ Covered as intentional / prediction-invariant by scan regression coverage. |
| Sorted-prefix path with `\|active\| > 8` and zero-mass categories | ✅ Regression test covers `m_c > 0, q_c = 0` sorting first and empty categories being dropped. |
| Structural tree snapshot (topology, not predictions) | ⏸️ Still optional; only needed if debugging split order.                      |
| `grow.rs` early-out when no X feature columns        | ✅ Implemented before `row_weights_for_x` allocation, with regression test.   |

### 5.5 Performance / polish

- [ ] Re-run `cargo bench --bench boosting_bench` on CI or before release; keep
  `benches/RESULTS.md` updated.
- [ ] Consider caching `row_weights_for_x` on `NodeState` (old 1D backend used
  `OnceLock`) if profiling shows repeated calls — current builder calls once per
  node, so low priority.
- [ ] Categorical scan: reduce `Arc::new(codes.clone())` allocations in prefix
  path (nit from M1 review).

### 5.6 Documentation / repo hygiene ✅

- [x] Updated `PLAN_EXECUTED.md` to match unified M0–M5 milestones and live modules.
- [x] Added implementation file map to `task/UNIFIED_ALGORITHM.md` §13 with current
  and planned backend file names.
- [ ] Optional: `BackendChoice` enum in `boosting/config.rs` if runtime
  multi-backend dispatch is needed (spec §13 `OutcomeBackend` enum).

### 5.7 Out of scope (original PLAN_EXECUTED.md deferrals)

- Histogram / Phantom backends
- Integer / quantized-continuous targets in `BoostedPartitionTree`
- skpro distributional regressor for continuous targets

---

## 6. Test plan (what guarantees correctness)

### 6.1 Regression (must stay green)

```bash
cargo test -p partition_tree
cargo test -p partition_tree --test boosting_equivalence_test
cargo bench -p partition_tree --bench boosting_bench
```

**Golden snapshots** (`tests/boosting_equivalence_test.rs`):

- Continuous: 5 query points, `n_rounds=8`, `max_depth=4`, fixed synthetic data.
- Categorical: 3×3 probability grid at `x ∈ {0.1, 0.5, 0.9}`.

Tolerance: `1e-9` (not bit-exact; continuous backend uses different FP evaluation
order than old `alpha`/`gamma`).

### 6.2 Unit tests by layer

| Layer                    | Invariants                                                                                                |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| `scan.rs`                | `q_l` vs brute hinge oracle; categorical subset vs direct sum; prefix monotonicity; zero-denom sort order |
| `exact_continuous_1d.rs` | `q` additivity; Arc-sharing on Y-split; X-split subtraction; scanner agreement                            |
| `exact_categorical.rs`   | `(m,q)` definitions; X-subtraction ≡ rebuild; missing labels; update invariants                           |
| `grow.rs`                | max_leaves, min_volume_fraction, min_samples_x, NLL monotone (cont + cat)                                 |
| `boosted_tree.rs`        | fit/predict/proba, learning rate, auto-η, stagewise normalization                                         |

### 6.3 Property / oracle tests (M6+)

From spec §15:

- `q_A = Σ_i row_mass(i, A_Y)` brute force
- `q_l + q_r = q_A` for every emitted candidate
- 1D ≡ multi-D (`p=1`); cat ≡ mixed (cat-only)
- Edge cases: nonzero density at `L`, nested `(a,b]`, clipped multi-D blocks,
  `m_c > 0, q_c = 0` smoothing/infeasible policy

---

## 7. Performance record

See [`crates/partition_tree/benches/RESULTS.md`](crates/partition_tree/benches/RESULTS.md).

**Pre-refactor baseline** (2026-05-30, before unified stack):

| Target      | 1k rows  | 5k rows  |
| ----------- | -------- | -------- |
| continuous  | 5.36 ms  | 28.48 ms |
| categorical | 108.4 ms | 2.55 s   |

**Post-refactor** (same bench config: `n_rounds=8`, `max_depth=4`):

| Target      | 1k rows | 5k rows  |
| ----------- | ------- | -------- |
| continuous  | 5.55 ms | 28.98 ms |
| categorical | 2.31 ms | 11.75 ms |

Categorical speedup sources: single `row_weights_for_x` per node; X-child
subtraction instead of double rebuild; halved Y-subset enumeration.

---

## 8. Intentional behavioral deltas (documented)

These differ from the **old** implementation by design. Golden **predictions**
are unchanged on the reference fixtures; tree **structure** may differ.

1. **Categorical subset enumeration symmetry** — only one orientation per
   unordered partition (cat 0 pinned right). Halves work; gain-symmetric;
   predictions invariant; exact ties between *distinct* partitions may pick
   differently (measure zero).

2. **Zero-denominator categorical prefix sort** — empty cats dropped;
   `q_c = 0, m_c > 0` sorts first via `INFINITY`, not `m_c / 1e-300`.

3. **1D continuous representation** — local-origin events vs `alpha`/`gamma`;
   mathematically identical, ~ULP float differences only.

4. **Categorical X-split larger child** — subtracted from parent instead of
   rebuilt; hardened with partition-completeness assert and mass clamp.

---

## 9. Remaining execution order

```
Priority A (if multi-target product support is needed):
  Resolve M6.5 blockers B1/B3/B2/B4/B5, then wire estimator dispatch
  with smoke/golden tests.

Priority B (before release):
  Re-run cargo bench -p partition_tree --bench boosting_bench on a stable
  machine and update crates/partition_tree/benches/RESULTS.md only with
  captured output.

Priority C (optional polish):
  Structural tree snapshots if split-order debugging becomes important;
  benchmark-driven categorical prefix allocation reduction if profiling
  shows a real win; optional BackendChoice enum once runtime dispatch exists.
```

---

## 10. Quick reference — key entry points

```rust
// Build one correction tree (any ExactMassBackend)
use partition_tree::correction::{
    grow_correction_tree, GrowthConfig,
    Continuous1DBackend, CategoricalBackend,
    MultiDContinuousBackend, MixedBackend,
};

// Scan a projection (usually via builder, not called directly)
use partition_tree::correction::{scan_projection, CandidatePolicy};

// Trait all backends implement
use partition_tree::correction::ExactMassBackend;
```

```bash
# Verify equivalence after any change
cargo test -p partition_tree --test boosting_equivalence_test
cargo test -p partition_tree --lib correction::
cargo bench -p partition_tree --bench boosting_bench
```

---

*Last updated: 2026-05-30 — reflects unified-stack refactor through M6.4 core
backend completion, M6.5 dispatch blockers, stagewise/config wiring,
robustness hardening, and documentation hygiene.*
