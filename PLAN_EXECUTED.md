# PLAN_EXECUTED.md

Execution record for the unified exact-mass correction-tree refactor in
`crates/partition_tree/`, as specified by `task/UNIFIED_ALGORITHM.md` and
summarized in `PLAN_CURSOR.md`.

Status: **M0–M5 complete**. The repository now uses one projected-mass scanner
stack, one `ExactMassBackend` trait, one generic best-first grower, and two
production backends: 1D continuous and categorical. Generalization backends
(M6+) remain future work.

## Milestones delivered

| Milestone                                           | Delivered stack                                                                                                                                                                                                                                                                                                           | Verification / review outcome                                                                                                                                                                                                                                                           |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **M0 — Baseline capture**                           | Golden equivalence snapshots in `crates/partition_tree/tests/boosting_equivalence_test.rs`; `boosting_bench` baseline recorded in `crates/partition_tree/benches/RESULTS.md`.                                                                                                                                             | Pre-refactor continuous predictions and categorical probabilities captured for regression at `1e-9` tolerance.                                                                                                                                                                          |
| **M1 — Projection + generic scanners**              | `correction/projection.rs` defines `ProjectedMass`, continuous/categorical projections, row weights, Y-cut payloads, and scan policy types. `correction/scan.rs` implements the shared continuous threshold and categorical subset/prefix scanners.                                                                       | Scanner unit tests cover brute-force continuous hinge mass, categorical subset enumeration, sorted-prefix order, zero-denominator behavior, and review hardening around symmetry and empty categories.                                                                                  |
| **M2 — `ExactMassBackend` + 1D continuous backend** | `correction/exact.rs` provides the compact backend trait. `correction/exact_continuous_1d.rs` implements `Continuous1DBackend` with local-origin events, O(1) Y-view propagation via shared inner state, X-child coefficient subtraction, and line-search support.                                                        | Tests cover root mass, Y-split additivity, X-split subtraction/cancellation, scanner agreement, and row-weight alignment. Peer review found no remaining continuous-core blockers.                                                                                                      |
| **M3 — Categorical backend on the new trait**       | `correction/exact_categorical.rs` implements `CategoricalBackend` with dense row/category mass storage, categorical projection, active-set narrowing, X-child subtraction, missing-label handling, and line-search support.                                                                                               | Tests cover parent stats, `project_y`, scan additivity, X-subtraction versus rebuild, active-set narrowing, missing labels, and invalid class count. Review hardening added partition-completeness assertions, tiny negative-mass clamping, and deterministic category-order summation. |
| **M4 — Unified builder**                            | `correction/grow.rs` implements `grow_correction_tree<B: ExactMassBackend>` and `GrowthConfig`. It evaluates Y-splits through `project_y` + `scan_projection` and X-splits through one per-node `row_weights_for_x` pass reused across feature scans.                                                                     | Builder tests cover leaf/depth limits, concentrated Y-splits, min-volume and min-sample rejection, and NLL monotonicity for continuous and categorical outcomes. Golden equivalence snapshots pass.                                                                                     |
| **M5 — Estimator wiring + cleanup**                 | `estimators/boosted_tree.rs` dispatches to `Continuous1DBackend` or `CategoricalBackend`, calls `grow_correction_tree`, applies correction trees, and keeps categorical roots explicit with `BelongsTo` cells. `correction/mod.rs` exports the unified stack. PyO3 imports were updated to the new `projection` location. | Legacy modules were deleted (`backend.rs`, `backend_continuous_1d.rs`, `backend_categorical.rs`, `builder.rs`, `builder_generic.rs`). Full Rust/Python suites were reported green during the refactor; `boosting_equivalence_test` remains the targeted regression for this stack.      |

## Current implementation map

| File                                                          | Current role                                                                                                                         |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `crates/partition_tree/src/correction/exact.rs`               | `ExactMassBackend` trait shared by all exact-mass backends.                                                                          |
| `crates/partition_tree/src/correction/projection.rs`          | `ProjectedMass`, `ContinuousProjection`, `CategoricalProjection`, `RowWeights`, `YCut`, `YPoint`, `CandidatePolicy`, and `ScanFlow`. |
| `crates/partition_tree/src/correction/scan.rs`                | Generic continuous and categorical projection scanners plus `scan_projection`.                                                       |
| `crates/partition_tree/src/correction/exact_continuous_1d.rs` | Production 1D continuous exact backend (`Continuous1DBackend`).                                                                      |
| `crates/partition_tree/src/correction/exact_categorical.rs`   | Production categorical exact backend (`CategoricalBackend`).                                                                         |
| `crates/partition_tree/src/correction/grow.rs`                | Single generic best-first correction-tree builder (`grow_correction_tree`).                                                          |
| `crates/partition_tree/src/estimators/boosted_tree.rs`        | Top-level estimator dispatch and boosting loop wiring.                                                                               |

## Verification record

Canonical regression commands for this refactor:

```bash
cargo test -p partition_tree --test boosting_equivalence_test
cargo test -p partition_tree
cargo bench -p partition_tree --bench boosting_bench
```

The benchmark record lives in `crates/partition_tree/benches/RESULTS.md`. Do not
change the recorded benchmark numbers unless `cargo bench -p partition_tree
--bench boosting_bench` is actually run and its output is captured. This
documentation-hygiene pass does **not** change benchmark results.

## Remaining / deferred work

These items are outside the completed M0–M5 unified-stack replacement:

- **M6 generalization backends** — future `exact_continuous_md.rs` and
  `exact_mixed.rs` implementations for multidimensional continuous and mixed
  outcome schemas, with cross-backend parity tests.
- Optional config-surface polish (`subset_enum_cap`, `merge_tol`, broader
  `GrowthConfig` exposure).
- Low-priority review follow-ups: categorical tie documentation, zero-mass
  prefix regression, optional structural tree snapshots, and no-X-feature
  allocation cleanup.
- Out-of-scope research/product ideas: histogram/phantom backends,
  integer/quantized-continuous targets, and skpro distributional regressors.
