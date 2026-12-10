# Modular Tree Growth Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Each major task requires an independent spec-compliance and quality review before the next dependent task starts.

**Goal:** Make tree candidate search, measure interpretation, evaluation, selection, and growth independently changeable while preserving predictive quality and efficient native execution.

**Architecture:** Column-specific scanners stream feasible candidates into local selection reducers. Explicit measure interpretation and scoring supply candidate evaluations; tree growth consumes selected candidates and uses shared commitment/bookkeeping. Preserve specialized presorted, histogram, categorical, and projected algorithms and balancing exploration scheduling.

**Tech Stack:** Rust, Rayon, Arrow, PyO3, Python adapters, existing pytest/Cargo/Criterion tools. No new dependencies.

**Spec:** The Design section in this file is the binding specification. This plan is authorized for execution by the user's request to write the plan and orchestrate implementation; no additional approval checkpoint is required.

## Global Constraints

- No backwards compatibility is required. Replace superseded interfaces and update callers directly; do not add aliases, transitional flags, or tests asserting removed APIs are absent.
- Preserve existing default estimator semantics, reference-measure units, numerical protections, seeded tie behavior, and lazy exploration unless a demonstrated defect requires a documented correction.
- No per-candidate boxed operation, cloned column name, heap-allocated fitted distribution, shared selector lock, or collection of every feasible split in the ordinary maximum-gain path.
- Preserve presorting and moving cursors, histogram subtraction, fitted-bin sharing, and inherited-family buffer reuse.
- Built-in selection loops use static dispatch where practical. The existing dtype plugin extension boundary must remain usable; an object-safe callback boundary is allowed where necessary and must be measured.
- Selection population, candidate feasibility, gain admission, tie-breaking, and leaf scheduling have separate explicit responsibilities.
- No new dependencies. Respect AGENTS.md, including path-independent artifacts and observable-behavior tests.
- Never claim performance or predictive guarantees without measured results. An unavailable check leaves its gate unpassed and must be reported.
- Do not push, merge, publish, or modify other worktrees. Commit completed stages on feat/modular-tree-growth.

## Review Focus

- Missing values: distinct routing variants are evaluated consistently; equivalent routing has a defined multiplicity for sampling.
- Bootstrap duplicates and sample weights: reference mass, counts, and normalization retain their units; zero/nonfinite mass cannot produce invalid predictions.
- Categorical and quantized targets: reference interpretation affects category ordering and volumes correctly; scan-only metadata cannot silently default to an incorrect boundary.
- Projected outcomes: one law may overlap both target children; integration and propagation must agree and preserve total mass.
- Parallelism and exhausted X/Y budgets: selection is reproducible under its documented random-stream contract; queued candidates cannot violate current eligibility.

## Design

### Current implementation

`column_split/mod.rs::ColumnSplitSearcher::search` and `split_searcher.rs::XSplitStrategy::search` return one winner per column. Exact continuous/integer/quantized/categorical scans combine enumeration, child-stat computation, restrictions, objective, gain thresholds, and maximum selection. `SplitSearcher` executes columns with Rayon and maximizes their winners. This prevents a selector from seeing lower-ranked feasible splits.

`LossFunc::uses_empirical_y_measure` couples scoring to reference interpretation, including categorical prefix ordering. Existing `CellStats` already stores joint, X and Y masses plus volume. `loss.rs` contains stable mass-score and regularized-ratio formulas worth reusing.

Balancing sorted and histogram growth already visit candidates using callbacks and maintain gain/exploration winner reducers. Balancing has a distinct global exploration budget and coordinate schedule. Projected Flow integrates laws rather than exclusively routing outcomes. Standard and projected builders duplicate best-first bookkeeping; sorted standard and balancing growth already use consuming propagation.

Flow exposes unconstrained, smoothing-aware, learning-rate-aware, and realized scoring modes. Prediction also applies slice normalization and density floors. A local score must not claim to model operations requiring the whole conditional slice.

### Responsibilities

1. **Search space:** dtype/backend determines representable partitions (exact boundaries, bins, categorical score-prefix family, projected candidates). Candidate clipping limits this space before selection; it is not a shortlist of evaluated gains.
2. **Measure interpretation:** explicit geometric/empirical target-reference semantics and normalization. Keep raw marginal weights available for minimum-sample restrictions even under geometric scoring. Inverse scoring is an objective transformation, not a different set of row memberships.
3. **Leaf realization:** pure scalar formulas from cell statistics, regularization, and damping. Reuse these formulas for prediction and realization-aware scoring without creating prediction objects during search.
4. **Evaluation:** compute feasible child statistics, score parent/children, apply explicit split penalties, and reject invalid numerical scores. Preserve specialized stable gain formulas where subtraction would lose precision.
5. **Selection:** a stream reducer retains a sufficient summary, with an explicit admission rule and tie policy. Initial concrete policies are maximum gain and uniform sampling. Arbitrary future policy lists are not implemented now.
6. **Growth:** schedule leaves, apply global budgets, and determine stopping/exploration. Shared arena commitment creates children, updates parents, and records history. Propagation remains specific to sorted rows, histograms, or projected laws.

### Candidate and reducer contract

Use a lightweight borrowed candidate view containing an operation/boundary reference, missing routing, left/right `CellStats`, gain, and cheap backend metadata. Column identity and parent statistics live in the per-column context. Expensive canonical child partitions are computed lazily for policies that need them.

The reducer receives every feasible, finite-scored candidate in the declared search space. It owns admission (for example minimum exploitation gain), tie handling, and retention. Only retained candidates are materialized as owned `SplitPoint`s. Numeric operations are stack values; categorical scanning retains a prefix descriptor and copies its subset only when needed. Do not retain references into a mutable scanner after its next advance.

Provide local accumulation and merge semantics. Maximum gain merges maxima. Uniform sampling uses a retained sample plus candidate count, or independent reproducible random priorities, with a precise unbiased population. One best per column is an explicit compositional restriction, not an implicit scanner behavior. Define candidate multiplicity to match generated partitions and routing variants; do not add expensive whole-population deduplication.

Use concrete reducer implementations in built-in scanner functions. At runtime dispatch policy once per search/column, not repeatedly through a universal boxed selector where static specialization is possible. Dtype plugins can expose object-safe visitation; there must be a working integration test for an externally implemented column searcher.

Independent column RNG state is derived deterministically from the node search seed and stable column identity/order. No shared mutable RNG in Rayon tasks. Ordinary default argmax does not consume new randomness or change established tie behavior. Document exact reproducibility promises for sampling, including repeated searches following budget invalidation.

Do not implement speculative pruning. The contract may support early termination only when the policy and scanner can establish it preserves the selection result; no argmax cutoff is applied to sampling.

### Measures and objective contract

Move reference Y interpretation out of objective introspection into explicit configuration/context. Map estimator defaults to geometric or empirical reference consistently in scanning, category ordering, scoring, prediction, and serialization. Reuse `CellStats`; avoid redundant conversions or a second mass accumulator.

Concrete scoring interface: `ScoreContext { reference: ReferenceMeasure, normalization_mass: f64 }` replaces the scalar normalization argument to `LossFunc::cell_loss` and `LossFunc::gain`. `ReferenceMeasure` has geometric and empirical Y variants. Built-in forward objectives evaluate either measure through this context; inverse objectives retain their empirical interpretation. Custom objectives receive the context and may override gain. Builders own the context; categorical scans use the same reference for ordering. Balancing validates its empirical context rather than inferring it through a loss hook.

Keep objective scoring and leaf realization related but independently configured. Realized scoring uses the same pure regularized-ratio and damping formulas as prediction. Unconstrained scoring remains a deliberate surrogate. Keep numerical fallback protections and stable built-in gain calculations. Minimum gain is admission; child mass/depth/geometry restrictions are feasibility.

### Growth and public API

Share fitted-node creation, split recording/commitment, and global split-budget bookkeeping. Standard and projected best-first loops should share a driver if the resulting interface remains small and preserves backend state ownership, errors, and per-node histogram strategy inheritance. Balancing retains its exploration scheduler and consumes shared selection/evaluation primitives.

Expose the implemented split-selection choices consistently through native estimator configuration, PyO3, and Python adapters, with maximum gain as default. Validate selection values at input boundaries. Keep policy knobs minimal: no unused shortlist, temperature, or weighting parameters. Exports, documentation, model state and persistence must describe the final configuration; no compatibility shim is required.

### Performance and predictive acceptance

Record baseline commit e83d96ca, compiler, hardware, thread settings, dataset seeds, and build flags. Use existing `estimator_performance`, `search_allocations`, heap tests, and Criterion forest/balancing/Flow benchmarks. Add only missing representative coverage (exact/categorical/quantized/projected selection) needed to evaluate this refactor.

Compare default-mode held-out likelihood and representative predictions under identical seeds. Require existing quality thresholds to pass, and numerical/default output parity within existing tolerances. Any intentional tie or bug correction needs explicit evidence of preserved quality and a ledger ruling. Sampling is validated for reproducibility, population reachability, and unbiased selection on a small exhaustive example; it is not required to predict identically to argmax.

Measure release-mode end-to-end fit, prediction, peak live heap, and candidate allocations. Use paired serial runs on the same machine and thread count, at least three repetitions for custom measurements; use Criterion confidence intervals where available. Investigate any median regression over 5%; a confirmed regression over 5% or an added allocation scaling with candidate count blocks the final gate. Noise requires more paired measurements, not weakening the threshold. Compare equivalent tree complexity so faster early stopping cannot masquerade as an optimization.

The final reviewer must distinguish measured evidence from extrapolation. These checks protect the measured workloads, not every possible dataset or machine.

## Task 1: Capture baseline and freeze contracts

**Files:** Existing benchmark/test files read-only; baseline evidence under `/tmp/modular-growth-baseline/`; this plan and per-plan progress ledger.

**Interfaces:** Produces baseline results and final concrete scanner/reducer/measure signatures for subsequent workers. No source changes before baseline capture finishes.

- [x] Run `cargo test --locked --release -p partition_tree`; record preexisting failures and environment limits.
- [x] Run `estimator_performance` serially with `--nocapture`, plus `search_allocations`; retain predictive, timing and heap evidence. Obtain representative Criterion baselines when affordable.
- [x] Independently review this design against actual scan, categorical, loss, Flow, builder, and plugin interfaces. Resolve concrete interface conflicts in the ledger before source implementation.
- [x] Gate 1: reviewer approves architecture and the baseline comparison matrix. Missing required performance cases must be added before their source path changes.

## Task 2: Separate measure interpretation and scalar leaf/scoring formulas

**Files:** `crates/partition_tree/src/loss.rs`, `column_split/categorical.rs`, `balancing/{config,exploration}.rs`, `flow/{split_gain,layer,flow_tree}.rs`, relevant estimator/configuration/prediction callers; native loss and estimator tests.

**Interfaces:** Introduce an explicit `ReferenceMeasure` configuration/context (geometric or empirical Y) used by scanners and built-in scoring. Keep `CellStats`. Replace `uses_empirical_y_measure` callers directly. Reuse the existing `regularized_ratio`/`realized_cell_score` rather than duplicate formulas.

- [x] Write observable tests separating the same objective under geometric and empirical reference, including categorical reference ordering, weighted normalization, and zero masses.
- [x] Implement explicit measure wiring through all affected callers. Introduce a small scalar leaf-realization helper only where current prediction and scoring duplicate the same formula.
- [x] Verify realized versus surrogate Flow scoring modes and regularization against existing tests; preserve floors and cross-slice normalization semantics.
- [x] Run focused tests and full Rust suite once, format, self-review, commit, and report commands/results.
- [x] Gate 2: independent spec and numerical-quality review. Fix important findings before Task 3.

## Task 3: Stream standard candidates into modular selection

**Files:** `column_split/{mod,continuous,integer,quantized_continuous,categorical}.rs`, `split_searcher.rs`, `split_result.rs`, `x_split/histogram.rs`, `dtype_plugin/`, `lib.rs`; add `selection.rs` for reducer responsibilities; tests under crate `tests/` and focused module tests.

**Interfaces:** Define borrowed candidate context/view, owned winner materialization, maximum and uniform reducers, and merge summaries. Replace winner-only search interfaces. `SplitSearcher` owns eligible-column tasks and deterministic policy dispatch; scanners own enumeration/stat accumulation.

- [x] Test exhaustive small-column maximum and uniform populations, including a nonmaximum threshold being selected, unequal candidate counts per column, missing routing multiplicity, deterministic ties, and plugin visitation.
- [x] Implement reducers with local state and correct parallel merges. Define independent stable sampling randomness; keep argmax RNG consumption unchanged.
- [x] Convert all four exact column scanners and histogram X scans. Preserve moving cursors, bin reuse, category prefix preparation and lazy operation materialization.
- [x] Separate numerical/structural feasibility from gain admission. Replace wrapper overloads with a coherent context-based search call; update every caller and test.
- [x] Verify focused tests, allocation scaling, all Rust tests, and representative standard benchmarks; self-review and commit.
- [x] Gate 3: independent selection-probability, object-safety, allocation and default-behavior review.

## Task 4: Integrate balancing and projected Flow selection

**Files:** `balancing/{exploration,scan,histogram_growth,builder}.rs`, `flow/{projected_split,projected_builder,projected_dataset,member}.rs`; existing balancing/projected growth tests and any focused new behavioral tests.

**Interfaces:** All scanners feed the shared candidate/reducer contract. Balancing admission/ties retain gain versus exploration semantics, coordinate order, imbalance, and lazy canonical metadata. Projected integration remains fallible and may route laws into both children.

- [x] Test projected candidate selection, additive target mass and crossing laws; balancing sorted/histogram equivalent candidate statistics and exploration fallback budgets.
- [x] Adapt sorted and histogram balancing scans and reducers without collecting all candidates or eagerly running exploration searches.
- [x] Adapt projected Y scans and X candidate composition; use consuming child propagation where parent ownership permits it.
- [x] Verify default golden/quality tests and new sampling behavior; benchmark balancing and projected Flow paths against baseline.
- [x] Self-review, commit, and report numerical/performance evidence.
- [x] Gate 4: independent review of histogram subtraction, canonical ties, exploration laziness, projected overlap, and policy composition.

## Task 5: Share growth bookkeeping and expose final configuration

**Files:** `tree.rs`, `node.rs`, `tree_builder.rs`, `flow/projected_builder.rs`, `balancing/builder.rs`, `estimators/`, `artifact/` where configuration is stored, PyO3 native estimator classes, Python adapter constructors/config, API documentation, relevant exports/tests.

**Interfaces:** Shared fitted-node/arena split commitment and X/Y budget state; compact shared best-first driver for standard/projected growth where justified. `SplitSelection` has `MaxGain` and `Uniform` choices; Python uses `split_selection="max_gain"|"uniform"`, validated and round-trippable. Existing estimators default to maximum gain. Balancing exploration fallback retains its explicit policy.

- [x] Test global X/Y budgets, stale-candidate invalidation, max-leaf limits, sampling search lifetime, and native/Python configuration round trips with predictions.
- [x] Share arena bookkeeping and standard/projected scheduling without erasing specialized backend state or error propagation. Preserve per-node histogram strategy inheritance.
- [x] Wire implemented policies through each estimator family and all applicable Python frameworks; honor sklearn constructor/get_params conventions and clone behavior.
- [x] Update documentation and final persisted configuration directly. Replace superseded signatures/exports rather than keeping compatibility overloads.
- [x] Rebuild PyO3, run native binding, adapter, integration and Rust suites; self-review, commit, report.
- [x] Gate 5: independent end-to-end API, growth correctness, and scope/duplication review.

## Task 6: Final predictive and performance acceptance gate

**Files:** Existing quality/performance tests and benchmark harnesses; add missing focused quality coverage only; tracked final evidence summary beside this plan.

**Interfaces:** Produces a reproducible baseline/final comparison table and independent whole-branch verdict. No gate passes on source inspection alone.

- [x] Run `cargo fmt --all -- --check` and `cargo test --locked --release -p partition_tree`, including relevant heap/allocation and predictive tests.
- [x] Rebuild native extension in the available supported Python environment; run `pyo3_partition_tree/tests/`, `partition_tree/tests/`, and root `tests/`. Record unavailable environments/dependencies explicitly.
- [x] Repeat the baseline matrix serially, same settings and seeds. Compare held-out likelihood, representative predictions, tree complexity, fit/predict medians, peak heap, and allocation scaling. Investigate and fix any confirmed >5% regression.
- [x] Run representative Criterion comparisons for standard, balancing and Flow; ensure projected and categorical paths have actual measurements.
- [x] Dispatch an independent whole-branch reviewer with the plan, complete diff, stage reports and measured comparison. Require separate predictive-quality, runtime-quality, spec and maintainability verdicts.
- [x] Fix blocking findings, rerun affected measurements/tests, and obtain scoped re-review. Record any unmet gate as unmet; do not claim completion until required checks pass.
- [x] Commit final evidence/docs. Leave branch ready for review without pushing or merging.

## Execution and review protocol

One source implementer at a time because these stages share interfaces. Read-only baseline/design work may run concurrently. Each implementer receives this file, its task brief, baseline SHA, and prior gate decisions. Implementers self-review and commit but do not spawn reviewers. The controller dispatches a fresh reviewer for each major stage with the full stage diff and test report. Critical/important findings block dependent stages until fixed and re-reviewed.

Track baseline, task ranges, gate verdicts, and any design rulings in the per-plan SDD ledger. Keep benchmark raw logs outside product source; commit a concise evidence summary with exact commands and limitations. No migration-history comments or absence tests in source.

## Completion

Implemented and independently approved through source commit `4dd83b95`. Every stage passed its review gate after required corrections. The final specification, predictive, runtime and maintainability verdicts passed. See [acceptance evidence](2026-12-10-modular-tree-growth-evidence.md) for measurements, the documented projected Flow numerical correction, decisions and coverage limits. The branch and existing worktree are preserved; no push or merge was performed.
