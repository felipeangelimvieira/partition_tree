# Repository Guidelines

## Project structure

Partition Trees estimate conditional outcome distributions. Trace a Python API change from the framework adapter in `partition_tree/src/partition_tree/` (`sklearn/`, `skpro/`, or `skcausal/`) through the PyO3 bindings in `pyo3_partition_tree/src/` to the Rust estimator. Native classes are registered in `pyo3_partition_tree/src/lib.rs`.

The shared errors live in `crates/partition_tree/src/api.rs`, and `PTFrame` lives in `crates/partition_tree/src/frame.rs`. For training changes, start under `crates/partition_tree/src/`:

| Estimator family | Training code |
| --- | --- |
| Partition Tree and Forest | `tree_builder.rs`, `column_split/` |
| Balancing Tree and Forest | `balancing/` |
| Flow | `flow/flow_tree.rs` |

Update [API documentation](partition_tree/docs/) when public behavior changes. Follow [RELEASING.md](RELEASING.md) for publishing.

## Local development

From the repository root, activate a Python 3.11–3.13 virtual environment. Install the native extension and editable adapters into that environment:

```sh
python -m pip install maturin pytest
(cd pyo3_partition_tree && maturin develop --release)
python -m pip install -e "./partition_tree[all]"
```

Repeat the maturin command after Rust edits so Python exercises the rebuilt extension.

## Style and naming

Use four-space indentation, `snake_case` for functions and modules, and `PascalCase` for types and classes. Check Rust formatting with `cargo fmt --all -- --check`. Write tests for observable behavior. Keep compatibility code only when a published API, persisted model, or external configuration depends on it.

## Testing

Run the suites for the layers your change touches. Rust changes can affect all three Python suites.

```sh
cargo test --locked --release -p partition_tree
python -m pytest pyo3_partition_tree/tests/  # native bindings
python -m pytest partition_tree/tests/       # adapters and package behavior
python -m pytest tests/                      # repository integration
```

Name pytest files and functions `test_*`. Put Rust integration tests in the crate’s `tests/` directory. For serialization changes, check saved-model compatibility against the [artifact fixtures](crates/partition_tree/tests/data/artifact/).

## Commits and pull requests

Use a short, imperative commit subject. Recent history includes “Default partition tree split search to histograms” and scoped prefixes such as `perf(mi):`. In the PR description, state which estimators or APIs are affected, describe the behavior change, and list the checks you ran. Link the issue when one exists.
