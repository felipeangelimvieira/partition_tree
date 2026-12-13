# Modular tree growth acceptance evidence

Status: All staged and final independent gates passed. Source revision `4dd83b95`; baseline `e83d96ca`. The final specification, predictive-quality, runtime-quality and maintainability verdicts are approved with no remaining blocking findings.

Baseline revision: e83d96ca6c78e4d3f501add1fe0dded194e6c007.
Final source revision: `4dd83b95ab5a82af98ad0064fec103ab84cd7f7a`.

## Reproduction

Run from the clean final Git worktree after review approval.

1. `/tmp/modular-growth-final/checks.sh` archives the committed revision for checks, records tool versions and exit statuses, verifies baseline hashes, checks format and Rust tests, runs the replay comparison with the approved projected Flow exception, stages release test and benchmark binaries, rebuilds PyO3, and runs the three Python suites. It uses the worktree's Cargo target cache and keeps all source additions in /tmp.
   Use `checks.sh build-only` if the reviewed final SHA already has suite, replay, and rebuild evidence. Verify those logs and their revision separately.
2. With no other builds or benchmarks running, execute `/tmp/modular-growth-final/measure.sh`. This pairs three serial test-harness invocations with alternating side order, compares both allocation endpoints, and captures Criterion confidence intervals on matching release fixtures with one Rayon thread.
3. `python3 /tmp/modular-growth-final/summarize.py > /tmp/modular-growth-final/metrics.md`.
4. Investigate candidate-scaling increases and any median runtime regression over 5%. Rerun an affected harness case with `followup.sh estimator <name>` or a Criterion workload with `followup.sh criterion <bench-name> <filter>`. Keep the final gate pending on any confirmed regression.

Raw command output is in logs/. Criterion stores raw measurements under criterion-1/. Additional passes measure the complete set with independent baseline storage. check-status.tsv contains suite and replay status.

## Quality and coverage

The final correction verification used the following checks from the frozen source. The clean worktree resolved to the same SHA before the measurement snapshot.

| Check | Result | Log |
|---|---|---|
| Rust release suite | 996 passed, 0 failed, 8 ignored over 38 result groups | /tmp/finalfix-frozen-rust.log |
| PyO3 rebuild | CPython 3.11 arm64 wheel built and installed | /tmp/finalfix-frozen-maturin.log |
| Native Python suite | 215 passed, 4 skipped | /tmp/finalfix-frozen-bindings.log |
| Python adapters | 1,071 passed | /tmp/finalfix-frozen-adapters.log |
| Repository integration | 118 passed, 13 skipped | /tmp/finalfix-frozen-integration.log |
| Format and whitespace | Passed | /tmp/modular-growth-final/reviews/final-fix-report.md |
| Workspace all targets and Flow telemetry | Passed | /tmp/finalfix-frozen-telemetry.log |
| Default replay | 16 cases (1,024 held-out outputs) byte-identical, including complexity. One projected Flow case changes after the numerical correction. | /tmp/finalfix-frozen-replay.txt |

Independently ran `python3 compare_replay.py /tmp/modular-growth-baseline/growth-replay.expected.txt /tmp/finalfix-frozen-replay.txt`. The full checks script records the same comparison in `logs/replay-comparison.log`. The original baseline SHA-256 remains `fe178ebc5c11abfdda3f913b72fb770e3bd2b77d5b6a57f3ee053203d5502d0d`. The final record SHA-256 is `e5a671c209494555b51d0dbbb6ae88ebadd3373fd24a6dc693ddd134ba71749a`.

The changed case is `flow/projected_default`. Independently accumulating routed right-hand masses corrects the candidate admission decision when subtraction invents a negative weight for an empty joint-row child. The corrected feasible, higher-gain split changes 64 held-out masses by at most 0.0115047171, and held-out NLL improves from 1.1159217013303642 to 1.1115796989354623. The five changed member/layer split counts are in `replay-delta.txt`. The independent diagnostic trace and exact scope are documented in the final-fix report. Complexity for the other cases includes standard leaf/total-node counts, balancing leaf/split counts, and each Flow member's per-layer X/Y split counts.

The eight Rust ignores cover seven doctests and the standalone composition-timing test. The native Python skips cover three extended-float cases requiring unavailable `ml_dtypes` and the long-double check when NumPy's mantissa is binary64. The integration suite has existing explicit exclusions for 13 sklearn checks. All three adapter frameworks were installed. Validation used Python 3.11 only.

Criterion baseline and final use identical fixtures: five forest growth cases including string categorical, three balancing tree/forest cases, and two Exact-X continuous/projected Flow cases. Balancing categorical is covered by the exact replay and native tests. Existing Criterion balancing fixtures use numeric inputs.

## Weighted histogram fit

Release, one Rayon thread, 8,192 rows, eight continuous features, one continuous target, independent joint/X/Y weights sampled uniformly from [0.1, 1.1), data seed 20261210, build seed 42, 128 numeric bins and X-only growth to 96 leaves. Two gain fixtures favor balanced or repeatedly unbalanced cuts. Each of the six possible execution orders ran twice. Each binary warmed up once and measured four fits per shape on every round. The three release target directories were isolated. The pristine source adapter used the earlier scoring signature and equivalent empirical-Y setting.

| Shape | Splits / depth | Visited X mass | Pristine fit ms | Pre-correction fit ms | Final fit ms | Final vs pristine paired median | Final vs pre-correction paired median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced | 95 / 7 | 31682.348978 | 14.036 | 8.777 | 9.218 | −34.38% | +5.35% |
| Peeling | 95 / 95 | 329068.711030 | 28.959 | 15.934 | 17.412 | −39.77% | +8.76% |

Recomputed the statistics and checked all 288 measurements, the six orders, matched split counts, depths and visited mass from `/tmp/finalfix-weighted-pairs-final.log`. The final correction increases runtime relative to the internal revision `11a39dad`. The final revision is faster than the original acceptance baseline `e83d96ca` on both shapes. These weighted fits measured elapsed time without heap instrumentation. Source and commands are `/tmp/finalfix-weighted-fit.rs` and `/tmp/finalfix-weighted-{build,time}.sh`. Checksums are recorded in `weighted-and-replay-SHA256SUMS`. The complete earlier matrix for `11a39dad` is retained under `/tmp/modular-growth-final-11a39dad/`.

## Paired estimator performance

| Estimator | Train/test NLL baseline → final | Fit ms baseline → final | Paired fit Δ | Predict ms baseline → final | Paired predict Δ | Peak fit/predict heap bytes baseline → final |
|---|---:|---:|---:|---:|---:|---:|
| balancing_partition_forest | 0.4153/0.4198 → 0.4153/0.4198 | 3.2019 → 3.1400 | -4.25% | 2.2787 → 2.2344 | -1.70% | 247714/7053819 → 239404/7053819 |
| balancing_partition_tree | 0.4168/0.4163 → 0.4168/0.4163 | 0.7303 → 0.6947 | -4.88% | 0.3743 → 0.3817 | +2.24% | 195565/1019354 → 186835/1019354 |
| flow_partition_tree | -0.2179/-0.2028 → -0.2179/-0.2028 | 5.5443 → 5.5232 | +0.38% | 0.9355 → 0.9350 | -0.00% | 339875/137545 → 339875/137545 |
| partition_forest | 0.4190/0.4113 → 0.4190/0.4113 | 1.6565 → 1.6894 | +1.74% | 0.3855 → 0.3804 | -1.21% | 205118/44747 → 205118/44747 |
| partition_tree | 0.4140/0.4228 → 0.4140/0.4228 | 0.6781 → 0.6450 | -3.72% | 0.0877 → 0.0847 | -3.39% | 165364/44747 → 165858/44747 |

Timing columns pool observations. Paired changes use the median of the per-run median ratios. Heap columns show the largest observed peaks.

## Allocation endpoints

| Probe | Baseline endpoints | Final endpoints | Baseline → final endpoint spread |
|---|---:|---:|---:|
| Categorical | 145/286 | 89/229 | 141 → 140 |
| Histogram | 143/155 | 88/100 | 12 → 12 |

Endpoints are 2/64 bins for histogram and 8/128 categories for categorical. Compare spread to evaluate candidate-dependent overhead.

## Paired Criterion fit

### criterion-1

| Benchmark | Baseline ms [95% CI] | Final ms [95% CI] | Mean change % [95% CI] | Median change % [95% CI] |
|---|---:|---:|---:|---:|
| balancing_forest/n1000_d4_m8/8 | 34.910 [34.511, 35.269] | 34.762 [34.561, 34.950] | -0.23 [-1.33, +0.78] | +0.08 [-1.20, +1.41] |
| balancing_tree/exact/n2000_d4 | 21.242 [21.011, 21.515] | 17.622 [17.452, 17.769] | -17.01 [-18.15, -15.89] | -17.01 [-18.35, -15.46] |
| balancing_tree/histogram_32/n2000_d4 | 3.160 [3.136, 3.194] | 2.753 [2.719, 2.791] | -13.08 [-14.86, -11.28] | -13.50 [-14.37, -10.97] |
| flow_quantized_targets/continuous/1000 | 16.914 [16.750, 17.125] | 16.075 [15.806, 16.354] | -5.56 [-7.15, -3.93] | -5.87 [-6.86, -4.25] |
| flow_quantized_targets/explicit_quantized/1000 | 16.477 [16.280, 16.728] | 15.379 [15.185, 15.610] | -6.52 [-7.92, -5.07] | -6.20 [-8.75, -3.72] |
| growth_optimization/categorical | 50.992 [50.129, 52.638] | 50.420 [49.932, 51.304] | -1.12 [-4.89, +1.55] | -0.25 [-0.70, -0.05] |
| growth_optimization/exact | 74.084 [73.287, 75.505] | 66.757 [66.646, 66.865] | -9.89 [-11.60, -8.86] | -8.94 [-9.41, -8.69] |
| growth_optimization/histogram | 26.795 [26.674, 26.929] | 26.293 [26.244, 26.346] | -1.87 [-2.40, -1.39] | -1.97 [-2.33, -1.35] |
| growth_optimization/target_refinement | 6.034 [5.951, 6.181] | 6.012 [5.922, 6.178] | -0.37 [-3.78, +2.58] | -0.59 [-1.15, -0.05] |
| growth_optimization/wide | 119.257 [117.653, 121.288] | 120.322 [118.977, 122.429] | +0.89 [-1.19, +3.06] | +1.34 [-0.89, +2.23] |

## Scoped timing follow-up

One initial balancing forest test-harness pair contained two unusually slow fit and prediction observations on the final side. The final median was +85.89% fit and +59.69% predict in that pair. Both other initial pairs favored the final revision. The primary table keeps all observations.

Three additional isolated pairs for this case gave fit changes -8.42%, -4.47%, -3.92%, median -4.47%, and prediction changes -4.01%, -2.03%, -0.81%, median -2.03%. Raw logs are in `/tmp/modular-growth-final/followup.24jcBlRv`. The isolated medians and the larger Criterion balancing forest case did not reproduce a regression above the 5% threshold.

## Measured verdict

All paired test and Criterion processes exited successfully. None confirmed a fit or prediction median regression over 5% against the original baseline. The largest observed primary fit peak increase was 494 bytes (0.30%) for PartitionTree. All prediction peaks matched. Allocation counts fell at all endpoints, with stable or lower candidate-count growth.

Default replay changes are confined to the documented projected Flow numerical correction. The other cases and complexity records match exactly. These results cover the listed fixtures, one Rayon thread, Apple ARM64 macOS and Python 3.11. Independent whole-branch review and scoped numerical re-review approved this revision; the gate record follows.

## Review gates

| Gate | Implementation / correction | Independent result |
|---|---|---|
| 1 — architecture and baseline | Baseline `e83d96ca`; explicit measure, streaming reducers, specialized storage | Approved before source work |
| 2 — measures and scoring | `a99bcabc`, correction `083ef275` | Approved after rejecting incompatible geometric/inverse native configurations |
| 3 — standard streaming selection | `2b6a505e`, correction `59cfd714` | Approved after representable histogram cuts and independent categorical right mass |
| 4 — balancing and projected growth | `c2ddef56`, correction `35a19226` | Approved after releasing deferred candidates when their leaves commit |
| 5 — shared driver and public API | `11a39dad` | Specification and quality approved; all five native estimators and ten adapters covered |
| Final whole-branch / numerical re-review | `4dd83b95` | Specification, predictive quality, runtime and maintainability passed |

The final reviewer verified source, raw suite totals, replay digests, all 18 primary measurement process exits and weighted summaries. No remaining blocker was parked or deferred. Corrected child masses intentionally change one projected Flow model; strict 17/17 bit parity is not claimed. Preserved likelihood quality and the improved held-out score support that exception.

## Design decisions made during execution

These decisions complete the plan without adding compatibility layers or new dependencies.

| Decision, in execution order | Reason | Cost or risk if unsuitable |
|---|---|---|
| Use the existing linked worktree and create the requested branch | Isolation already existed; avoids changing other worktrees | The current workspace now presents the new branch's files |
| Track the requested plan despite the general planning-directory ignore rule | The user requested a reviewable file and committed work | Planning and evidence documents remain in repository history |
| Pass `ScoreContext` instead of a scalar normalization argument | Reference measure and normalization must agree across objectives and categorical ordering | Native Rust callers and persisted configuration require the new interfaces; compatibility was explicitly out of scope |
| Use streaming/merge contracts and specialized backends; share commitment and a compact best-first driver | Provides changeable selection without universal backend state | New backends implement the visitation/summary contract and retain their own propagation |
| Preserve the numeric median-boundary tie exception | Existing ordinary scans have meaningful seeded tie behavior | Maximum selection retains backend-specific cheap tie metadata |
| Condition cached independent per-kind balancing summaries on remaining budgets | Preserves sampled columns/cursors and avoids repeated scans | Conditioning must remain unbiased; deferred data must belong only to live leaves |
| Make the native selection property apply to the next fit | A fit policy should not resample or invalidate an already fitted model | Callers explicitly refit to obtain trees using the changed policy; other parameter mutations keep their contracts |
| Keep corrected independent masses despite the projected replay change | A true empty child has zero mass; tiny negative subtraction must not exclude it | Default projected predictions can change; the measured held-out score improved |
| Retain the reviewed numerical repair without another optimization trial | Original-baseline weighted fits improve and all correctness gates pass | Weighted fits cost 5.35–8.76% more than the intermediate refactor, while remaining 34.38–39.77% faster than the original baseline |

## Final state and limitations

The initial workspace snapshot is committed as `e83d96ca` on `feat/new-release-2`. Implementation and its fixes are on `feat/modular-tree-growth`; the final source commit is `4dd83b95`. Subsequent completion/evidence commits change documentation only. The worktree remains in place for review. No push, merge or publication was performed.

Rust and Python checks cover the frozen source, with Python 3.11 on Apple ARM64 macOS. Python 3.12/3.13, the documented ignored/skipped cases, other platforms and arbitrary datasets were not executed. Timing gates cover the listed release-mode, single-thread workloads. Ill-conditioned fractional histograms can require targeted coordinate reconstruction; the weighted timing table quantifies the measured correction cost. No universal predictive or runtime guarantee is claimed.

Python suites emitted dependency deprecation/data-conversion warnings and expected class-support/complex-cast warnings; they were not warning-free. Detailed independent review reports and the execution ledger are preserved under `/tmp/modular-growth-final/reviews/`; the complete per-plan review workspace is archived as `/tmp/modular-growth-final/review-workspace.tar.gz`.
