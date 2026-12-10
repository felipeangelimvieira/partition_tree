# Modular tree growth acceptance evidence

Status: implementation in progress; final predictive and runtime gates have not passed.

## Baseline

Source commit: `e83d96ca6c78e4d3f501add1fe0dded194e6c007`.
Execution branch: `feat/modular-tree-growth`.
Machine: Apple ARM64 macOS, Rust 1.89.0, Python 3.11.11.
Raw logs, archived source and exact executables: `/tmp/modular-growth-baseline/`.

The baseline Rust release suite passed 981 tests with eight ignored. Three serial runs of the existing estimator performance harness passed all five families. Each harness run contains three observations per family. Baseline had four compiler warnings.

| Estimator | Train/test NLL | Median fit/predict, ms | Max fit/predict peak live heap, bytes |
|---|---:|---:|---:|
| Balancing forest | 0.4153 / 0.4198 | 3.2610 / 2.4039 | 247714 / 7053819 |
| Balancing tree | 0.4168 / 0.4163 | 0.7368 / 0.3801 | 195565 / 1019354 |
| Flow | -0.2179 / -0.2028 | 5.5680 / 0.9553 | 339875 / 137545 |
| Partition forest | 0.4190 / 0.4113 | 1.6614 / 0.3532 | 205118 / 44747 |
| Partition tree | 0.4140 / 0.4228 | 0.6702 / 0.0862 | 165364 / 44747 |

NLL values above are the harness's rounded display. A separate deterministic replay captures exact IEEE-754 outputs for 17 cases, 64 held-out rows each, plus every tree/member-layer's complexity. Cases cover all five estimator families, default histogram and exact backends, categorical outcomes, and projected quantized Flow. Two processes reproduced the replay byte for byte. Expected record SHA-256: `fe178ebc5c11abfdda3f913b72fb770e3bd2b77d5b6a57f3ee053203d5502d0d`.

### Criterion baseline

All runs used `RAYON_NUM_THREADS=1` and `CRITERION_HOME=/tmp/modular-growth-baseline/criterion`. Commands start with `cargo bench --locked -p partition_tree`.

| Command suffix | Case | Estimate, ms |
|---|---|---:|
| `--bench forest_bench -- growth_optimization` | Exact | 74.785 |
| Same | Histogram | 27.640 |
| Same | Wide | 120.24 |
| Same | Target refinement | 5.9349 |
| Same | String categorical | 51.865 |
| `--bench balancing_bench -- balancing_tree` | Exact | 21.963 |
| Same | Histogram, 32 bins | 3.3119 |
| `--bench flow_bench -- 'flow_quantized_targets/(continuous\|explicit_quantized)/1000'` | Continuous | 17.441 |
| Same | Projected quantized | 17.081 |

Flow used `FLOW_X_SPLIT_BACKEND=exact`. Full intervals and exact commands are in the raw baseline report. Baseline executables are retained with SHA-256 checksums for contemporaneous paired comparisons, avoiding reliance on timings collected at different times.

### Allocation baseline

`cargo test --locked --release -p partition_tree --test search_allocations -- --nocapture --test-threads=1` passed. Histogram root searches allocated 143/155 times at 2/64 bins; categorical searches allocated 145/286 times at 8/128 categories. These counts include setup tracked by that harness and are compared using its scaling expectations.

## Stage gates

1. Architecture: independent review approved explicit measure/scoring context, streaming selection, and specialized backend storage. A numeric tie-rule correction preserves existing median-boundary replacement rather than applying a generic first-visit rule.
2. Measures/scoring: `a99bcabc`, correction `083ef275`. Release suite: 980 passed, eight ignored. Rebuilt PyO3 targeted checks: 44 passed. All 17 replay records, including complexity, match the baseline exactly. The correction rejects geometric-reference/inverse-objective pairs before fitting and artifact persistence; 42 focused tests and all-target workspace compilation passed. Independent scoped re-review approved. Full suite/replay/Python results predate that narrow correction; final acceptance must rerun the full checks.

## Final gate

Pending. Require full Rust and Python checks, exact replay comparison, held-out quality, allocation/heap evidence, paired timing comparisons, and an independent whole-branch review. A confirmed median runtime regression over 5% or an added allocation scaling with candidate count blocks acceptance.

Measured acceptance applies to these workloads and this machine; it cannot guarantee performance or accuracy on every dataset.
