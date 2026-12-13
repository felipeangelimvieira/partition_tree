# Behavioral testing for Partition Trees

## Release objective

An implementer should be able to replace a split searcher, change node storage, vectorize a distribution query, or rework an adapter while retaining the same tests of public behavior. A plausible mathematical error in any of those changes should fail a small test that identifies the violated property.

This specification covers the Rust core, native Python extension, Python package, repository workflows, fixtures and CI. The implementation agent may reorganize all of them. There is no published release to emulate. Define the first release by what users can rely on. Avoid freezing incidental defaults, internal structures and development snapshots. Keep explicitly specified guarantees, including those for supported file formats. Document deliberate changes to user-visible semantics in the API guides and review them separately from test simplification.

Deliver executable tests, reproducible mutation and timing commands, CI jobs and a short contributor guide. Supply the coverage inventory, comparison results and unresolved decisions as review artifacts. Keep historical migration records out of the permanent suite.

## Establish the baseline

1. Use commit `7ce49402` for the initial inventory. Compare two test suites against **identical production sources**, dependencies, features, build profile, seeds and worker settings. If production must change, isolate that change and rebaseline both suites on the common implementation wherever possible. Report incomparable cases separately.
2. Discover inline Rust tests, crate integrations, doctests, examples used as probes, all three pytest roots, framework-generated checks, fixture files, benchmarks and workflow selectors. Include parameter variants, platform gates, skipped, ignored and expected failures. Run the existing suites before moving tests. Record baseline failures and reproduce flakes. A failing baseline cannot establish a mutation kill.
3. Group assertions by behavior. For each distinct guarantee record the source of the requirement, supported inputs, edge cases, failure behavior, owning layer, independent expected result, replacement test and verification status. Split multi-purpose tests across rows. Many tests can map to one row. Include statistical, resource, docs and packaging checks even when they live outside the fast suite.
4. Reconcile the guides in `partition_tree/docs/`, public signatures, Rust API docs and observed behavior. For a conflict, write down a minimal example and the proposed release semantics. Resolve it explicitly before counting the case as covered. Every existing assertion needs a disposition in review, including duplicates, incidental details and deliberate scope decisions.
5. Establish source and branch coverage by domain where measurable. Inspect newly unexecuted production paths during migration. A covered line alone provides no evidence that the result was checked.

For example, the class mapping contract includes numeric labels with gaps, strings, differing dictionary orders and members missing a class. A single check that rows sum to one leaves all four mappings unverified.

## Ownership and discovery

| Location | Responsibility |
| --- | --- |
| `crates/partition_tree/src/` | Local mathematical primitives, validation and algorithms with a well-defined input and result. Keep access to private types local. |
| `crates/partition_tree/tests/` | Public estimator semantics, distributions, kernels, reproducibility, persistence and resource contracts. Share small data builders and independent oracles through the existing support modules. |
| `pyo3_partition_tree/tests/` | Native classes, Python to Rust conversions, defaults and parameter forwarding where observable, ownership, error translation and native persistence. Must run with only the extension and its test dependencies. |
| `partition_tree/tests/` | Public package behavior and framework compliance. Place framework-specific properties under sklearn, skpro and skcausal. |
| `tests/` | Installed-package workflows crossing boundaries, including import, fit, save, load and predict in a fresh process. |
| Benchmarks and dedicated jobs | Statistical learning quality, throughput, memory and long randomized campaigns. Keep deterministic resource limits in regular checks where stable. |

Choose the lowest layer that can observe the entire guarantee. Repeat an example across layers only for an additional failure mode, such as a large integer surviving Arrow conversion. Route raw extension tests by their imports and behavior. Keep the four existing CI entry points independently runnable. Inspect workflow path filters, dependency sets and test discovery after every move.

## Contract catalogue

Use this as the minimum inventory. Expand it from the baseline. Apply each property only to estimators and domains supporting the operation.

| Area | Required examples and independent checks |
| --- | --- |
| Frame and domain | Preserve names, row pairing, target identity, dictionary labels with remapped codes, missing values and exact integers around 2⁵³. Cover explicit and inferred resolution, constant columns, mixed multivariate targets and invalid schema, length, support and weight inputs. Distinguish missing, unseen and out-of-support values according to the API. |
| Splits and growth | On tiny data enumerate legal partitions, compute weighted child statistics directly from rows and evaluate the objective from its definition. Cover each supported loss, missing routing, duplicate values, tied gains, sampling, support floors, depth, leaf and axis budgets. Check both sides of each active limit. For maximum gain accept every legal optimum within justified numerical error. Restrict histogram comparisons to admissible bins. For uniform selection check eligibility and test frequency separately. |
| Tree predictions | Verify disjoint membership and conservation of training weight, boundary closure, apply_x versus apply_xy, leaf inspection, feature importance and fitted support. Compare returned IDs with the same fitted model's public leaves. Check analytical means, variances, intervals and supported density or mass queries. |
| Distribution laws | Cover continuous intervals, integer atoms, categories, lattices, mixtures, gaps, extreme probabilities, close knots and point targets where supported. Check normalized laws using their proper measure. Test raw mass separately. Check right continuity and monotonicity on ordered domains. For discrete quantiles verify the first support point reaching the requested probability, with endpoints handled by the documented convention. Check joint dependence with correlated targets. |
| Forest and reference prediction | Average ordinary forest member laws with equal weights. Verify means and probabilities and invert the mixture CDF for quantiles. For reference marginalization enumerate donors matching all observed columns together, including nulls. Normalize positive matching weight, preserve repeated donors and reject zero matching weight. Include an empty observed set and an unmatched query. |
| Kernels and piecewise prediction | Enumerate a finite joint table for composition, conditioning, integration and selection. Check support under the actual outer law, preservation of dependence, row alignment and equivalence before and after supported persistence. Include empty intersections and boundaries. |
| Balancing | Derive raw ratios from small weighted joint and marginal tables. Integrate conditional ratios against the empirical treatment reference when normalized. Check joint treatments, sampling, coordinate budgets, arithmetic, geometric and harmonic aggregation and zeros. Geometric and harmonic combinations need not integrate to one. For xy scaling check a weighted mean inverse ratio of one on fitting pairs and reject undefined scaling. |
| Flow | Check base laws, smoothing, schedules, sampling, layer budgets, objectives, member mixtures and quantized cell probabilities. Compose small noncommuting maps independently, integrate density over their breakpoints and compare CDF increments. Stress deep compositions, near-flat regions and finite tails within support. Verify fitted predictions and refit behavior. |
| Flow validation | Internal holdout rows may affect the base law and numeric bins. Hold setup fixed when checking exclusion from growth. External holdout uses training setup. Score tiny prefixes independently using transformed NLL, original-scale median MAE and the documented CRPS quantile grid. With patience check earliest best prefix per member, including ties. Exercise disabled validation and invalid holdouts. |
| Reproducibility | Compare independent seeded fits in the same process, across processes and across supported worker counts where promised. Include sampled modes and worker budget validation. Compare public results. Different seeds may legitimately produce identical predictions. |
| Persistence | Exercise all five estimator kinds, profiles, native files, Python pickle and forecast objects. Test fit-independent loading, semantic round trips, schema and kind errors, corruption, truncation and load limits. Keep canonical encoding tests at the codec boundary. |
| Native Python | Exercise Arrow, Polars and PTFrame conversions, observation shapes, returned dtypes, labels, exception classes and object lifetimes after source objects are released. Use nondefault parameters with distinguishable outcomes to detect ignored arguments. |
| sklearn | Run framework checks, cloning, parameter setting, fitted state, refit, feature names, singleton and batch shapes, labels and probability alignment. Establish class identity from known observations independently of predict. |
| skpro | Run framework checks. Verify index and column preservation, selection and reordering, distribution methods, packed quantized predictions, interval batches, mixtures and persisted forecasts. |
| skcausal | Check public treatment and conditional density interfaces, mixed containers, scalar and joint pairing, ratio modes, normalization and propagation of input errors. Test core weighted mathematics in Rust when the adapter lacks that input. |

## Building general tests

Define shared tests by capability. Parameterize compatible constructors at collection time with descriptive IDs. Keep estimator-specific cases local. Add explicit cases for interacting risks such as quantization with large offsets, weights with null donors and subsampling with rare classes. Avoid multiplying unrelated axes. Check each public estimator has an owner and review framework check exclusions individually.

Prefer small explicit tables. Use local seeded generators for broader inputs and emit the seed, minimal failing rows, parameters and violated property. Bound generated cases in pull requests. Run larger campaigns independently. Keep a reduced counterexample when it illustrates a general contract. Share data construction only when it leaves the reason for the expected value visible. Never share mutable fitted state across independent tests.

Use three complementary forms of evidence.

1. **Analytical examples.** For a uniform law on [2, 6], density at 3 is 1/4 and CDF at 3 is 1/4. For four equal lattice atoms spaced by 0.5, mass at each is 1/4 and density is 1/2. For an equal mixture of point masses at 0 and 10 the lower 0.25 quantile is 0, while averaging member quantiles gives 5. Construct these laws directly or constrain the fit to guarantee the premise.
2. **Independent references.** Use direct sums, enumeration or simple integration. Never call the production scorer, binning routine or normalization helper to calculate its own expected output. When comparing optimized and reference paths, anchor the reference with an analytical example.
3. **Transformations preserving behavior.** Reorder prediction rows and undo the permutation, split a batch and recombine, permute dictionary codes while retaining labels, or split a donor's weight between identical rows. Check a contrasting case where changing a relevant input must change the result. Avoid assuming training row order, weight scaling or duplicated training rows are immaterial under sampling and absolute count floors.

Compare discrete identities exactly. Check finiteness before approximate comparisons where finite results are required. Derive absolute tolerance near zero and relative tolerance away from zero from precision, operation count or integration error. Probe a boundary itself and its representable neighbors. Reserve bit equality for explicit reproducibility and encoding guarantees.

A refactor review must ask whether two correct implementations could differ on the asserted value. Examples include tied split winners, traversal order, equivalent segment decompositions, node numbering, random draw sequences, helper call counts and full exception text. Assert the resulting law, legal optimum, identity relation or error category instead. Keep a format or ordering assertion only where a consumer can rely on it. Replace training topology snapshots such as balancing goldens with independent laws and budget checks after accounting for their cases. Review the schema fixtures under `crates/partition_tree/tests/data/artifact/` separately. Preserve V0 canonical bytes while that contract stands. Do not regenerate fixtures merely to clear failures.

## Mutation protocol

Measure whether a suite distinguishes correct behavior from a plausible error. Use two populations. Generic operator mutations sample production Rust, binding code and Python adapters by domain. Curated faults represent specific mathematical or interface errors. Record them as behavior descriptions with a small witness input and the wrong result. Generate concrete patches against a fixed source revision in isolated worktrees. A rewrite of the implementation may require a new injection point. Tests must never refer to mutation IDs, patch text or tool internals.

Start with these critical faults. Confirm the witness reaches the changed behavior before scoring it.

| Fault | Witness that should distinguish it |
| --- | --- |
| Admit a split below a mass floor | Unique best candidate just below the floor and a legal alternative |
| Ignore sample weights | Unequal positive weights reversing the preferred split or mean |
| Exclude an atom at its CDF threshold | Query exactly at an interior atom |
| Return mass as quantized density | Resolution 0.5 and positive mass |
| Average member quantiles | Separated member laws with unequal lower quantiles |
| Match reference columns independently | Correlated donors and a missing joint combination |
| Break joint dependence | Diagonal joint support with positive marginal mass off the diagonal |
| Invert a balancing ratio | Nonunit positive ratio from unequal joint and product frequencies |
| Omit a Flow derivative factor | Two layers with nonunit slopes on the same query path |
| Select the last validation prefix | Earlier strict minimum followed by worse scores |
| Narrow an integer through a float | Adjacent integer labels 2⁵³ and 2⁵³ + 1 |
| Ignore a binding parameter | An explicit cap that binds on a separable dataset |
| Swap probability columns | Distinct class probabilities with noncontiguous labels |
| Drop forecast labels on slicing | Reordered nondefault index with distinct predictions |
| Accept a corrupt artifact | Alter a checked payload byte with the original checksum |

### Execution and validity

1. Record revision, tools, seed, selected source locations, domain, operator, witness, expected failure and split between development and evaluation. Freeze the population before comparing suites. Reserve an unseen stratified sample of additional faults for final evaluation. Keep related variants together to prevent leakage. Have a separate reviewer or blinded job retain the holdout until the candidate suite is frozen.
2. Run an unchanged control through the same build and selection path. Apply one mutation at a time. Rebuild the crate for Rust changes. Rebuild and install the extension in an isolated environment for Rust or PyO3 mutations exercised from Python. Verify the loaded module path and build identity in a fresh interpreter. Never reuse a process with a previously loaded extension.
3. For the pilot run every relevant layer independently, even after another layer detects the fault. Record all failing test IDs for the pilot, including parameter variants. For broader campaigns permit first failure per layer. Mark unrun pairs unknown. Rerun survivors against the full applicable suite before classifying them.
4. Count a kill only for a reproducible failure attributable to the mutation with a passing control. Keep compile failures, timeouts, infrastructure errors, flaky outcomes and unexercised injections visible. A valid reachable fault missed by the tests is a survivor, including uncovered code. Exclude equivalent mutants only with a documented argument. Treat uncertain equivalence conservatively as survival. Never silently discard unresolved runs.
5. Produce machine-readable rows containing mutant ID, domain, layer, test ID where known, outcome, duration and evidence. Aggregate by distinct fault, counting a fault detected across layers once in the suite total. Report generic, curated and held-out populations separately. Keep detailed matrices as CI artifacts. Limit expensive cross-language rebuilds to curated cases and a stratified sample.
6. Review survivors for missing inputs, missing assertions or unclear contracts. Add an independent general property when warranted. If held-out results drive edits, label that sample as development data and draw a fresh holdout for an independent claim.

Use existing runners and development-only tooling where possible. Evaluate cargo-mutants and a Python mutation runner on one vertical slice before adopting them. A small isolated patch campaign suffices for curated faults. Avoid production hooks, a custom mutation framework or an optimizer for test selection.

### Metrics and decisions

For each population and domain report valid faults N, distinct killed faults K, survivors, unresolved counts and exclusions with reasons. Report K/N, K/T and 1000K/L. Use “unmeasured” when the denominator is zero. Show raw counts with every ratio. T is the median wall time in seconds of five clean-process ordinary suite runs after a warm-up with prebuilt binaries on the same runner. Fix parallelism and record the range. Report clean build, collection and mutation campaign costs separately. L counts nonblank noncomment test source lines, including inline Rust tests, test helpers and reference implementations. Use the same counting method for both suites. Report data fixture sizes separately.

Compare fault identities on the common population. List gained and lost detections, including per-layer changes, and investigate every loss. Report the full scheduled suite as well as the pull request subset so moving tests cannot masquerade as a speedup. Use the kill matrix to find expensive overlaps. Before merging tests check unique contracts, failure localization and fixture setup time. Remeasure the actual reduced suite. Never delete solely on identical sampled kills or optimize a composite score.

## Delivery sequence and acceptance

1. **Pilot one vertical slice.** Use quantized conditional predictions from Rust through PyO3 and skpro. Include nonunit resolution, boundaries, invalid resolution, packed output and label alignment. Produce the inventory, independent oracle, baseline and candidate measurements, and cross-layer mutation results. Confirm both suites run against the intended binaries.
2. **Expand by contract.** Cover frame and splits, ordinary laws and forests, kernels and marginalization, Balancing, Flow, persistence, framework checks and end-to-end workflows. In each slice run replacements alongside existing checks, review coverage and mutation differences, then consolidate. Keep each slice independently reviewable.
3. **Prove refactor tolerance.** In a disposable checkout try one semantics-preserving Rust change and one Python change, such as a different traversal of tied legal candidates where ordering is unspecified or an equivalent batch conversion. Establish equivalence independently on representative inputs. Require unchanged public tests to pass. Pair each control with a behavior-changing fault that must fail. Discard experimental edits.
4. **Separate CI by purpose.** Run deterministic contracts, framework checks and installed-package smoke tests on pull requests. Run curated mutation checks for affected areas where affordable. Schedule broad mutation, statistical and resource campaigns and run them before release. For statistical checks specify generator, held-out data, seeds, effect size, uncertainty and failure rule before evaluation. Keep real-data smoke tests where they catch distinct risks. Measure performance on controlled hardware with repeated trials. Publish job commands, environment requirements and failure reproduction instructions.
5. **Verify from a clean checkout.** Follow the repository setup instructions and rebuild after native edits. Retain the following entry points and add documented commands for every dedicated job. Check that the installed-package smoke job imports the built distributions outside the checkout.

```sh
cargo fmt --all -- --check
cargo test --locked --release -p partition_tree
(cd pyo3_partition_tree && maturin develop --release)
python -m pytest pyo3_partition_tree/tests/
python -m pytest partition_tree/tests/
python -m pytest tests/
```

The rewrite is ready for release review when every retained contract has a passing owner, all critical faults are demonstrably killed, no previously detected valid fault is lost on the common population, and both refactor controls pass. Require no unresolved critical runs, unexplained coverage losses, new unexplained skips or hidden baseline failures. Report held-out results and investigate regressions before acceptance. Provide measured time and size changes with explanations for tradeoffs. Prefer a smaller, faster suite when detection and clarity are equal. A new correctness guarantee can justify extra cost.

## Contributor commands

Use a Python 3.11–3.13 environment prepared as in [AGENTS.md](../AGENTS.md). Run from the repository root with `maturin` on PATH. Use a fresh report directory for each run. The curated campaign needs temporary space for release builds. It copies source and tests, installs each built wheel into a private import directory, verifies imports and runs each layer in fresh processes. It leaves the active environment and source files alone.

```sh
# Check the locations of the 15 faults and two equivalent edits.
python scripts/check_mutations.py --validate

# Exercise the quantized-law pilot, forecast indexing and both controls.
python scripts/check_mutations.py lattice-density forecast-index control-rust control-python --report target/pilot

# Reproduce the weekly campaign.
python scripts/check_mutations.py --report target/curated
PT_CHECK_TIMING=1 cargo test --locked --release -p partition_tree --test accuracy_test --test estimator_performance --test search_allocations -- --test-threads=1 --nocapture
```

For a comparison, repeat with `--source /path/to/clean/checkout` and a separate `--report` path. Record each source revision and any local patches. Use the same script and dependencies in both runs. The runner checks each production edit matches once. When a refactor moves a calculation, locate the equivalent fault and review its witness before updating the campaign. Ordinary tests have no dependency on these edits.

Inspect `edits.json`, `results.jsonl` and the referenced logs. A fault requires at least one reproducible failing test. The loop-to-iterator control preserves multiplication order and the pandas control selects the same integer positions, including repeated positions. Both must pass. Review failures for relevance, especially when several independent assertions share a test. Treat missing rows, baseline errors and unstable failures as unresolved. Keep separate results for independent generic or held-out campaigns. The curated cases are public development examples.

To time the ordinary suite, prebuild the extension and warm the tests once. Set the same thread limits for both revisions. On an idle machine, run five fresh trials and report the median and range of the five real times. Measure the resource job separately on the same hardware. Build logs and repeat attempts in mutation reports are unsuitable as ordinary timings.

```sh
export RAYON_NUM_THREADS=2 RUST_TEST_THREADS=2
run_partition_checks() {
    cargo test --locked --release -p partition_tree &&
    python -m pytest -q pyo3_partition_tree/tests/ &&
    python -m pytest -q partition_tree/tests/ &&
    python -m pytest -q tests/
}
run_partition_checks || exit 1
for trial in 1 2 3 4 5; do
    time run_partition_checks || exit 1
done
```
