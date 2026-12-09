# A native dataframe for Partition Trees

Design and implementation plan · 8 December 2026 · release baseline c502e61e

**Decision.** Introduce an immutable, column-oriented `PTFrame` that a Python caller can construct once and reuse across estimators. Keep training-specific work in the existing `DatasetView`. Use Apache Arrow buffers for primitive interchange and PT-owned types for domain semantics. The first release stores uncertain observations losslessly in either X or y. Learning from them is a separate algorithm design.

## First official release

Backward compatibility with prerelease APIs, old Rust signatures and prerelease model encodings is outside the release requirements. Change signatures and fixtures directly when the new contract requires it. Preserve estimator capabilities, missing-value semantics, framework conventions and the ability to save and reload a model produced by this release. An existing regression test can still provide evidence about predictions even when its construction API changes.

## Release baseline

| Boundary | Current behavior to carry forward |
| --- | --- |
| `crates/estimators/src/api.rs` | Fit, weights and prediction results expose concrete Polars types. A replacement shared here must be usable by the estimator crate without importing the tree crate. |
| `crates/partition_tree/src/dataset_view.rs` | `ColumnView` offers nullable numeric and categorical access. `DatasetView` adds three weight vectors and presorted u32 row indices. The backend materializes nullable vectors and, for strings, temporary owned strings per row before producing codes. A second backend alone would leave the public boundaries dependent on Polars. |
| `flow/dataset.rs`, `estimators/`, `predict/` | Flow prepares reusable data for rounds. Fitting, validation, routing, marginal queries and result construction also consume frames directly. A zero-feature frame can have positive height. |
| `partition_tree/src/partition_tree/utils.py` | Framework preprocessing resolves names, integer versus continuous interpretation, quantization and category levels. Some density paths deliberately retain previously unseen levels. Preserve each adapter's observable policy. |
| `pyo3_partition_tree/src/{lib,conditional}.rs` | Direct Python callers also pass Polars frames and receive them from methods including predict and quantile. The binding uses a Polars allocator. |
| `predict/piecewise_distribution.rs` and the PyO3 piecewise class | General distributions retain cells, target-specific rules and masses. The binding also has a distinct packed quantized-run representation. A list of scalar intervals would lose information. |

The implementation branch starts from c502e61e, whose tree is identical to the committed local release c4a68954. That release removes the mutual-information estimators. Its five estimators are Partition Tree, Partition Forest, Balancing Tree, Balancing Forest and Flow. The baseline release performance suite passed all five cases, including quality, latency and peak heap limits, before estimator changes.

## Frame and preparation

The common Rust crate defines `PTFrame` around one Arrow record batch. Arrow fields carry column descriptors. Estimator-specific typed access lives in `partition_tree::dataset_view`. A frame owns its row count and an ordered collection of uniquely named, equal-length columns. Projection, renaming and attaching field metadata share immutable buffers. Expose just construction, ordered/name access and selection to start. Add row gathering where a real caller needs it. Keep sorting, weight validation, dtype plugins and feature/target naming in estimator preparation.

Use typed arrays with optional validity bitmaps. Retain the physical width of input floats and integers, and distinguish UTF-8 strings from categorical dictionaries at storage time. UTF-8 offsets and dictionary codes avoid a heap allocation per scalar. Carry dictionary order, unused levels and ordered-category information where supplied. Represent untyped and typed all-null columns, zero rows, and positive-height frames with zero columns explicitly. A validity bit is independent of the value bits, including NaNs, signed zero, infinities and empty strings. At the adapter boundary preserve today's normalization for each input route.

Handle binary16, binary32 and binary64 directly. For NumPy extended precision or a producer-specific float such as bfloat16, retain the exact dtype descriptor (format, width and byte order) and the raw fixed-width values if a native Arrow primitive cannot express them. Inspect the producer dtype since long double varies by platform. Define an explicit conversion for scalar kernels operating on f64: widen exact values at access time, check representability before narrowing wider values, and require an explicit user cast for precision loss. Apply the equivalent range check to integer kernels using i64, especially u64. Test values around 2^53 and the integer endpoints. Storage and projection must work across the full source range.

At fit, resolve each field once to a typed column accessor. Keep the existing logical kinds, category alignment, quantized resolution validation, stable tie order, nulls-last indices and three weight channels. Preserve existing observation filtering and routing for nulls at prediction. Validate the u32 index limit before presorting. For hot scans bind the concrete value buffer and validity view outside the row loop. Normalize multiple chunks once when random access requires contiguous memory. Keep the prepared buffers shared across forest members or Flow rounds wherever their data are identical. Predict should allocate only its required inputs and outputs, without training presorts.

**Why this shape.** A frame made of row objects would introduce tagging and indirection in every numeric scan. Implementing validity, slices, strings and cross-language lifetimes ourselves would duplicate an interchange format we already consume in Python. Use the minimal arrow-rs array, buffer and FFI components needed by the prototype. PT owns the public frame so dependency versions and storage details stay private.

## Uncertain observations

Represent each observation kind as an ordinary Arrow column with typed field metadata (`pt.observation`). The frame crate can project, share and export the buffers without depending on the tree crate. `PTFrame.from_observations(name, kind, values)` constructs a column, and `frame.observations(name)` reads its typed values.

Range rows contain numeric `low` and `high` of the same physical type plus `lower_closed` and `upper_closed`. Class sets carry ordered labels with optional aligned probabilities. Validate nonempty support, unique labels and finite nonnegative normalized probabilities. Use the piecewise form for a nonuniform continuous law. The piecewise constructor accepts native prediction objects and encodes each valid row into an Arrow large-binary value using the existing bincode dependency and rule-map serializer. A tagged row distinguishes general cells from quantized runs. Readback checks payload bounds and numerical invariants and retains exact floating-point values, axes, closure, overlap, resolution and masses. This encoding lets an exported batch carry the complete distribution across processes; it incurs a serialization cost when constructing or reading piecewise values. Scalar columns use their ordinary Arrow buffers.

A null observation, an empty support where valid, and a point mass are distinct. A scalar-only estimator must identify the unsupported field and role before preparation, on both fit and predict.

## Python API and field meaning

Proposed public usage:

```python
from partition_tree import PTFrame

X = PTFrame.from_data(features)
y = PTFrame.from_data(outcomes)
X = X.with_field("visits", logical_dtype="integer")
estimator.fit(X, y)
```

Implement the public Python type as a frozen PyO3 class holding an `Arc<PTFrame>`. Construction validates the schema and builds columns in Rust. Column selection, metadata updates, categorical remapping, preparation, fitting and prediction run in Rust. Python adapters handle framework input conventions and wrap the results. An already constructed frame passes its native handle directly through fit, validation and prediction. For foreign tabular inputs, acquire a buffer or Arrow export in bulk while attached to Python. Python sequences of scalar objects require a one-time extraction at construction. Release the GIL for CPU-bound Rust work once the buffers are safe to read independently. Rayon workers read native columns without calling into Python. Accept an existing PTFrame by reference. Accept pandas, NumPy, Python mappings of named columns, Python Polars and PyArrow through the same construction path where their semantics agree. Preserve adapter-specific index handling, fitted name ordering, target names and declared categorical levels before conversion. Use Arrow's C stream for tables and C array for arrays or record batches. Validate the actual schema, dictionary indices, length, offsets and masks. Borrow compatible immutable buffers with the release owner attached, including across GIL release. Snapshot writable or externally mutable storage unless immutability is guaranteed. Exercise sliced masks, differing dictionaries across chunks, source deletion, mutation and cross-thread destruction. [Apache Arrow PyCapsule interface](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html)

Field metadata describes **how to interpret an observation**. A field may carry a logical dtype, quantization resolution and a typed reference-measure descriptor. Counting on integers, Lebesgue measure on reals, and Lebesgue plus a specified atom at zero illustrate different measures. An atom's reference weight is distinct from the learned probability of observing zero. Validate the domain and atom weights and carry the descriptor through projection and renaming. Resolve fit-time kwargs and field metadata together: equal declarations agree, conflicts identify the field, and existing inference applies when both are absent. Persist the resolved interpretation needed for prediction. Reuse fitted semantics at validation and prediction and reject incompatible declarations. Support representation and readback of mixed measures initially. An estimator must reject a measure until its volume, density and probability-mass calculations implement it. Current integer, categorical, continuous and quantized semantics must continue working. Apply value-changing transformations explicitly before construction or by replacing the affected column with its transformed values and corresponding descriptor.

## Behavioral tests to implement with each milestone

Each case below names an input and an observable result. Use the existing estimator suites for model behavior and add focused Rust frame tests and PyO3 boundary tests for the new API. For small examples compute expectations independently of the importer and estimator. Compare against the release baseline during migration to cover broader compatibility.

| Milestone and owner | Input or operation | Expected observation |
| --- | --- | --- |
| 2 · Rust frame and PyO3 | Slice a nullable float array at a non-byte-aligned offset so the slice contains null, valid NaN, negative zero and infinity. Repeat for f16/f32/f64. | The Arrow-input route returns the exact validity pattern, dtype and valid value bits. A valid NaN stays valid. |
| 2 · Rust numerical access | Store consecutive i64 values at 2^53 and 2^53 + 1, plus u64::MAX in an unsigned column. On platforms with wider long double, include a finite value between adjacent f64s. | Integer reads distinguish the adjacent values. Storage retains the unsigned and extended values. A kernel requiring an inexact or out-of-range conversion identifies the offending field. |
| 2 · Rust construction | Project every column away from a three-row frame. Construct an empty typed frame. Supply duplicate field names and columns of unequal length. | The projections and empty frame report shapes (3, 0) and (0, k) respectively. Invalid inputs return construction errors identifying the duplicated field or the two lengths. |
| 2 · PyO3 import | Import two chunks whose dictionaries are [red, blue] and [blue, red]. Use codes [0, 1] and [0, null]. Exercise a declared unused category and a valid empty string separately. | Decoding yields [red, blue, blue, null]. The unused level survives field inspection and the empty string is valid. |
| 2 · PyO3 ownership | Import a writable NumPy view, mutate the backing array, then drop both Python objects. For Arrow, drop the producer and retain only a projected PTFrame. | Both frames still expose the originally imported values and masks. Repeated predictions from two threads on the same frame match the single-thread result. |
| 2 · Extension payloads | Store a null, an interval (0, 1], a categorical distribution with masses [0.25, 0.75], and actual general and packed quantized predictions in their respective typed columns. Release the original objects and read the values back. | Endpoint closure, label-to-mass mapping, general cell masses/rules and packed run boundaries/resolution match the originals. Invalid bounds or weights yield field-specific errors. Scalar-only fit rejects either X or y containing uncertain values and identifies the field and role. |
| 2–3 · Field metadata | Attach a reference measure with an atom at zero, rename and project the field, then try fitting a kernel that only implements continuous volume. Separately declare conflicting quantization resolutions in metadata and fit arguments. | The renamed field retains the atom and its weight. Fit explains which measure or declarations are unsupported or conflicting. Matching supported declarations produce the same predictions as a single declaration. |
| 3 · Dataset preparation | Presort [2, null, 1, 2, null] and supply distinct valid XY, X and Y weight vectors. Include a weight vector of the wrong length and one with a negative entry. | Sorted row IDs are [2, 0, 3, 1, 4]. Each measure returns its original weights in input row order. Invalid weights return a fit error. |
| 3–4 · Public estimators | Use a fixed trained model on a frame, a row permutation and two disjoint row batches. Include ties, nullable rows, reversed input field order on adapters supporting name alignment, and unseen categories. | Permuting rows permutes per-row predictions and leaf IDs identically. Concatenating the batch results recovers the full result. Assert the existing adapter-specific behavior for unknown levels. Run saved artifact fixtures against their recorded outputs to catch consistent but wrong routing. |

Put scalar and schema cases under `crates/estimators/tests/`, view invariants with the existing `dataset_view.rs` tests, and cross-language lifetimes under `pyo3_partition_tree/tests/`. Extend the existing categorical, weighted, marginal, quantized, causal and artifact tests at the public entry points they already exercise. Check masks, labels, shapes, leaf IDs and integer values exactly. Use the established numerical tolerances for derived floating predictions. Keep CPU, time and memory checks in the release benchmarks below.

## Implementation stages and review gates

| Stage | Implementation | Evidence required to close the gate |
| --- | --- | --- |
| 1. Release baseline | Resolve the intended estimator set. Inventory Polars in estimator signatures, bindings, result construction, fixtures and benchmarks. Capture baseline correctness, CPU, RSS and elapsed time before changing algorithms. | Record the source revision, pending release changes used, actual commands, results and workloads. Reviewers verify coverage of fit, predict, validation and serialization for each shipped family. |
| 2. Native frame | Implement Rust-owned storage, PyO3 ingestion, validity, projection and field metadata. Support uncertain values and exact float storage. | Run the stage 2 cases above. Inspect producer lifetimes, copies and dependency direction. An Arrow primitive or record batch operation should replace any redundant wrapper. |
| 3. Partition Tree | Port one end-to-end fit, prediction and apply path with the shared estimator signature and adapter. | Verify known leaf assignments, handling of weights and missing values, adapter behavior and same-release model round trips. Measure preparation, training and prediction separately. Review every materialization on this path. |
| 4. Remaining families | Migrate Forest, Balancing, Flow and all shipped bindings, including conditional/marginal queries and validation. Reuse shared preparation where semantics match. | Run native and Python suites for each family. Check prediction shapes, names, categories and derived statistics. Review dependency direction and delete parallel conversion paths when the last consumer moves. |
| 5. Release verification | Port examples and benches, remove Rust Polars dependencies, build the wheel and document the new API. | Inspect the resolved Rust dependency graph across targets/features. Run workspace suites and a clean-wheel smoke test. Compare fixed workloads against stage 1 for CPU, wall time and peak RSS. Record actual outcomes and open defects before declaring the migration complete. |

At each gate review the full accumulated change. Identify concrete callers for every new abstraction, check which crate owns each concept, and simplify code that duplicates an existing facility. A gate stays open until its evidence is available. Tests for current behavior and same-release serialization take precedence over preserving prerelease signatures.

## Performance decision

Benchmark the baseline and candidate as release builds on the same machine, compiler, seed and thread count. Measure construction, prepared fit, end-to-end fit, prediction on a reused frame and repeated fits separately. Use the forest and Flow benches plus representative Python calls on dense f32/f64, nullable mixed columns, high-cardinality strings, multi-chunk input, and a wide frame. Run each in a fresh process for peak resident memory, record wall and process CPU time, and record input size, shape and repetitions. Include parallel forest training to expose accidental per-worker copies.

Proposed review thresholds, subject to baseline repeatability: investigate any reproducible median increase above 5% in fit or prediction wall/CPU time, or 10% in peak RSS, per workload. Repeat paired runs when variation approaches a threshold. Inspect copies, dictionary alignment and repeated preparation before changing an algorithm. Record absolute values alongside percentages. The measurements below apply those review thresholds.

## Measured release performance, 2026-12-08

Compared the pending-release snapshot `c502e61e` and the native frame in release mode on the same macOS arm64 host with rustc 1.89.0. The Python wheels used CPython 3.13, NumPy 2.4.6, PyArrow 24 and Python Polars 1.33.1. The native wheel measured 4,066,079 bytes and the baseline wheel 8,484,316 bytes. Measurements are specific to this machine and Python allocator environment.

The native Rust test gate was `cargo test --locked --release -p partition_tree --test estimator_performance -- --nocapture --test-threads=1`. Twelve alternating process pairs supplied 36 measurements per family and revision. The fixture fixes the training and query data (1,024 and 512 rows), model seeds and a one-thread Rayon pool. Each cell below gives the baseline followed by the candidate median. Heap values are incremental peaks during that operation, in KiB.

| Family | Fit ms | Density prediction ms | Fit KiB | Prediction KiB | Train / test NLL, both builds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Partition Tree | 0.748 → 0.683 | 0.112 → 0.085 | 228.9 → 161.5 | 81.2 → 43.7 | 0.4140 / 0.4228 |
| Partition Forest | 1.791 → 1.761 | 0.398 → 0.359 | 261.1 → 200.3 | 81.2 → 43.7 | 0.4190 / 0.4113 |
| Balancing Partition Tree | 0.828 → 0.747 | 0.416 → 0.385 | 254.3 → 191.0 | 1007.2 → 995.5 | 0.4168 / 0.4163 |
| Balancing Partition Forest | 3.447 → 3.361 | 2.328 → 2.342 | 313.5 → 241.8 | 6888.3 → 6888.5 | 0.4153 / 0.4198 |
| Flow Partition Tree | 10.684 → 5.674 | 0.970 → 0.959 | 371.5 → 331.9 | 162.2 → 134.3 | -0.2179 / -0.2028 |

The Python boundary measurement used a four-member `PyPartitionForest` with seed 42, 12 leaves, depth 6, 4,096 rows and NumPy seed 3491. Both versions consumed the same Arrow tables. The baseline converted them with `pl.from_arrow` and cast plain string labels to `pl.Categorical`, as its fit requires. The candidate used `PTFrame.from_data`. Inputs were four numeric features, an eight-chunk mixed case with 10% missing values in one feature and an extra dictionary column, a 733-label string feature, or 32 f64 features. The response was the first feature plus Gaussian noise. Every prediction checksum matched between revisions.

Five fresh process pairs per case alternated revision order. Each process warmed up on 128 rows, ran four conversions and fits, and predicted twelve times on a prepared frame. The table shows medians across the process medians. `Wall / CPU` gives milliseconds measured by `perf_counter` and `process_time`. RSS is the process high-water mark including Python, input, and native modules, in MiB. Both processes imported the same Python packages. OpenBLAS and OMP used one thread and the Rayon and Polars pools allowed four workers.

| Input and Forest workers | Build | Conversion wall / CPU | Prepared fit wall / CPU | Conversion + fit wall / CPU | Reused prediction wall / CPU | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| f64, 1 | base | 0.08 / 0.13 | 27.25 / 28.24 | 27.32 / 28.38 | 27.36 / 27.29 | 361 |
| f64, 1 | native | 0.12 / 0.15 | 18.80 / 18.71 | 18.92 / 18.85 | 13.68 / 13.66 | 127 |
| f32, 1 | base | 0.08 / 0.12 | 26.89 / 27.79 | 26.96 / 27.94 | 27.42 / 27.39 | 372 |
| f32, 1 | native | 0.11 / 0.14 | 18.53 / 18.48 | 18.61 / 18.58 | 13.69 / 13.67 | 128 |
| mixed, 1 | base | 0.67 / 1.86 | 31.94 / 32.15 | 32.47 / 33.80 | 28.18 / 28.10 | 393 |
| mixed, 1 | native | 0.18 / 0.21 | 22.43 / 22.39 | 22.62 / 22.59 | 14.04 / 13.99 | 130 |
| strings, 1 | base | 0.44 / 0.66 | 41.58 / 42.38 | 42.70 / 43.27 | 32.77 / 31.79 | 340 |
| strings, 1 | native | 0.13 / 0.15 | 30.63 / 30.54 | 30.76 / 30.70 | 13.95 / 13.91 | 131 |
| wide, 1 | base | 0.20 / 0.26 | 109.05 / 109.89 | 109.38 / 110.11 | 36.42 / 36.28 | 378 |
| wide, 1 | native | 0.26 / 0.30 | 93.32 / 92.60 | 93.59 / 92.88 | 13.76 / 13.72 | 142 |
| f64, 4 | base | 0.09 / 0.27 | 8.81 / 31.95 | 8.87 / 32.29 | 38.05 / 33.38 | 374 |
| f64, 4 | native | 0.12 / 0.17 | 6.26 / 22.22 | 6.37 / 22.38 | 6.45 / 23.25 | 133 |

**Gate outcome.** All five Rust estimator workloads met their time, memory and NLL budgets. On this host the Python Forest’s median conversion plus fit time fell by 14–31%, reused point prediction time by 50–83%, and peak process RSS by 61–67% across the six cases. Dense numeric conversion alone cost an additional fraction of a millisecond to snapshot foreign buffers. The six cases passed the proposed fit, prediction and RSS thresholds. Timings on another operating system require a local benchmark.

**Review decisions.** Training scans read typed Arrow buffers with a shared validity bitmap, and borrow the non-null prefix of presorted rows. The macOS sampler traced a large share of fit time to freeing temporary rules used only to calculate a candidate interval’s volume. Calculating volume from the same typed child intervals on the stack preserves the rule’s treatment of zero widths, open endpoints and infinite bounds. Forest point and distribution queries now share each ensemble mixture across rows with the same reachable leaves. This removed a separate per-row deep-copy merge path.

The extension uses the system allocator. Before the interval change, seven alternating process pairs using the native frame measured 35.21 ms for single-worker prepared f64 fit and 186 MiB peak RSS with the system allocator, versus 26.82 ms and 422 MiB with an experimental namespaced jemalloc. Four-worker measurements were 11.04 ms and 203 MiB versus 8.41 ms and 326 MiB. A separate mimalloc trial conflicted with PyArrow’s bundled allocator. The shipped code achieves its measured improvements through sharing, borrowing and stack values.

## Release verification

The shared frame, all five estimator families, their public Python adapters, and stored-model fixtures passed their behavioral gates. The release Rust suites passed 982 tests with eight ignored. With the CPython 3.13 release wheel on macOS arm64, the native bindings passed 197 tests, the framework adapters passed 1,059, and repository integration passed 118. The host's binary64 NumPy long double accounts for the native skip. Thirteen sklearn checks are skipped by the repository suite. Real bfloat16 and float8 arrays were included.

The workspace compiles with all targets. Its locked Cargo graph across all target platforms, features, normal, development and build dependencies contains no Polars crates. The native wheel smoke test exercises fit and prediction using its declared runtime dependencies. The source distribution packages the workspace lockfile and accepts locked Cargo metadata resolution. Rustfmt validates the changed Rust files. Workspace-wide formatting still reports differences in six untouched baseline files.

For a fresh-process comparison, run `python partition_tree/benchmarks/native_frame.py mixed` with the release wheel. The driver accepts `f32`, `f64`, `mixed`, `strings` and `wide`, and `--workers 4` exercises parallel Forest. It reports construction, fitting and reused prediction in wall and CPU milliseconds plus peak RSS. Keep the environment and imported modules identical when comparing RSS across releases.
