# Releasing

This repository publishes three distinct artifacts with an explicit order:

1. `partition_tree` crate to crates.io via the `partition_tree-v*` tag.
2. `pyo3_partition_tree` wheels/sdist to PyPI via the `pyo3-v*` tag.
3. `partition_tree` Python package to PyPI via the `partition_tree-py-v*` tag.

The Python package workflow also updates the documentation website:

- Pull requests from the main repository publish preview docs to `previews/pr-<number>/`.
- Pushes to `main` publish the development docs to `dev/`.
- Published `partition_tree-py-v*` GitHub releases publish versioned docs to `/<version>/`,
  refresh `latest/`, and update the production root for `partitiontree.com`.
- The `Docs Latest CI` workflow can be triggered manually to rebuild `latest/` and
    the production root directly from the current `main` branch.

## Unreleased breaking changes

The 0.1.0 Rust crate introduces a compact Tree and Forest representation.
Replace direct reads of the published `tree`, `trees`, `schema`, and
`cat_labels` fields with the fitted predictor and its ordered schema. Existing
scalar fit parameters remain accessible on each estimator.

```rust
let predictor = tree.fitted_predictor()?;
let schema = predictor.schema();
let leaves = predictor.leaf_info()?;
let paths = predictor.leaf_path_constraints()?;
for member in forest.fitted_state().expect("fitted forest").members() {
    let member_paths = member.predictor().leaf_path_constraints()?;
}
```

`ArtifactOptions::production()` retains the serving predictor and leaf
summaries. Use `ArtifactOptions::research()` when saving split history and
training node details. Rust `PartitionTree::load` and `PartitionForest::load`
read standalone artifacts with caller-supplied `LoadOptions`. Python exposes
the same files through `PyPartitionTree.save/load` and
`PyPartitionForest.save/load`. For example, a fitted sklearn tree classifier
exports its native predictor with `model.partition_tree_.save("tree.pt")`.
Python pickle preserves the adapter metadata and original class labels as well.
The standalone loaders and Python pickle restore require versioned native artifacts.

Tree and Forest artifacts store side limits, explicit worker counts and
density-ratio loss selections in their single model schema.

Balancing tree and forest artifacts store the weighted joint target atoms required for
the empirical conditional law. Each forest stores the table and fitted axis dictionaries
once.

The Python pickle entry point is `partition_tree._restore_estimator`.
For standalone deployment, preserve
a classifier's `classes_` alongside its file when the adapter encodes labels before
native fitting. The file returns probabilities in the fitted native target dictionary.
The sklearn `PartitionTreeClassifier` pickle also holds the observed class frequencies
in each feature partition. Its `predict_proba` uses them to resolve ties inside a
target group. Retain the pickle when deploying this complete Python prediction rule.

## Release candidate checks

Configure branch protection to require the `Integration CI required` check.
It verifies the selected integration suites and GitHub Actions linting. Python
integration builds a wheel from the sdist and tests the base install and each
framework extra in a clean Python 3.12 environment.

Release workflows require the GitHub release tag version to match the artifact.
The native release also installs and exercises candidate wheels before publishing.
Windows ARM64 remains a build target. Its wheel is kept as a build artifact
until PyArrow provides a Windows ARM64 wheel for the runtime environment.

`partition_tree` 0.1.0, `pyo3_partition_tree` 0.1.0 and the Python
`partition_tree` 0.1.0 package form the release set. All model kinds support
standalone native files and Python adapter pickles.

The stable model-kind IDs are Tree 0, Forest 1, Balancing Tree 2,
Balancing Forest 3 and Flow 5. The container version
identifies the common header layout. The schema version identifies the
payload layout for its model kind. Each typed loader supports one schema.
When the payload layout changes, bump the schema version and verify model
predictions against stored fixture outputs.

## Required credentials

The release automation uses these credentials:

- Local notebook or terminal authentication for `gh release create`. Run `gh auth login`
    first, or provide a `GH_TOKEN` with repository write access.
- GitHub Actions repository secrets for package publishing.

Configure these repository secrets in Settings > Secrets and variables > Actions:

- `PYPI_API_TOKEN` for publishing `pyo3_partition_tree`.

The `partition_tree` Python package uses PyPI trusted publishing through GitHub
Actions OIDC. In the PyPI project's **Publishing** settings, add a GitHub publisher:

- Owner: `felipeangelimvieira`
- Repository: `partition_tree`
- Workflow filename: `python-package-ci.yml`
- Environment: `pypi`

The publishing job uses the GitHub Actions environment `pypi`; configure its
deployment rules in repository Settings > Environments. The same publisher
configuration covers GitHub releases and the local reusable workflow called by
`release-on-version-change.yml`.

The `partition_tree` Rust crate uses crates.io trusted publishing through GitHub
Actions OIDC. In the crate's **Settings > Trusted Publishing**, add GitHub
publishers with owner `felipeangelimvieira`, repository `partition_tree`, and
environment `crates-io` for each entry workflow:

- `rust-crates-ci.yml` for published GitHub releases.
- `release-on-version-change.yml` for releases from package version bumps.

Configure the `crates-io` GitHub Actions environment's deployment rules in
repository Settings > Environments. After a successful trusted publish, enable
**Trusted Publishing Only** in the crate's settings to disable API token uploads.

## Releasing from package version bumps

Merge the version bumps into `main` with the corresponding Cargo or Python
lockfile changes. The workflow compares the package versions before and after
the push and shows the selected packages in its summary. The two
`pyo3_partition_tree` manifests must declare the same version.

Set the repository Actions variable `PUBLISH_VERSION_BUMPS=true` to publish
automatically. Until then, pushes only report the plan. To rehearse or release a
specific change, run **Release Package Version Bumps** from `main` with
the before and source commit SHAs. For a manual upload, select a workflow ref
at the source commit and enable **Publish the selected package versions**.
The source must be in `main` history and match the workflow commit so that
build attestations identify the source correctly.

The release jobs run in the order listed above, skip unchanged versions, and
create GitHub releases at the source commit after successful publication. A
failed upstream job stops dependent releases. If a PyPI upload is interrupted,
rerun failed jobs in the original Actions run so that publishing reuses the
original wheels and sdist. PyPI retries accept identical existing files.
Crates.io retries verify the published source commit.

## Creating the GitHub release

The publish workflows are triggered by a published GitHub Release with the right tag.
You can create that release, with GitHub-generated release notes, from a notebook by
calling the helper script:

```sh
./scripts/create_github_release.sh partition_tree --wait
./scripts/create_github_release.sh pyo3 --wait
./scripts/create_github_release.sh python --wait
```

The script uses `gh release create --generate-notes` by default. Pass
`--notes-file <path>` if you want notebook-generated notes instead. If you omit
the version argument, the script infers it from the relevant manifest:
`Cargo.toml` for Rust crates, `pyproject.toml` for Python packages, and both
`pyo3_partition_tree/Cargo.toml` and `pyo3_partition_tree/pyproject.toml` for
the PyO3 package.

The `partition_tree` Python package workflow builds the package artifact, tests
that local artifact against the already-published `pyo3-partition-tree`
dependency from PyPI, and only then publishes the Python package itself.

Use the script in that order. The PyO3 package depends on the Rust core crate, and the Python package depends on the
published `pyo3-partition-tree` wheel. The `--wait` flag makes the notebook wait
for the matching GitHub Actions release workflow to finish before moving to the
next dependent release.

## Why this order

The binding crate depends on the Rust core crate, and the high-level Python
package depends on the published `pyo3-partition-tree` wheels. Releasing in any
other order creates avoidable version skew.

## Local checks

Run these from the repository root before tagging:

```sh
cargo test -p partition_tree
```

For Python packaging checks:

```sh
cd pyo3_partition_tree && maturin build --release --out dist
cd partition_tree && python -m build --outdir dist
```
