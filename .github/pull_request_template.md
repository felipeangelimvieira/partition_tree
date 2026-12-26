<!--
Use a Conventional Commit PR title: <type>[optional scope][!]: <description>
Write a short, imperative description. Use ! for breaking changes.
Types: feat, fix, perf, refactor, docs, test, build, ci, chore, revert.
Examples:
  feat(frame): support per-column outcome bounds
  fix(flow): handle empty conditioning batches
  docs: clarify model persistence

Keep the description proportional to the change. Remove sections that do not apply.
-->

## Summary

<!-- Describe the problem and resulting behavior. Name the affected estimators or APIs.
Include a before/after example when helpful, and link the issue if one exists. -->

## Validation

<!-- List checks run and their results, plus relevant checks not run and why.
Choose checks for the layers touched: Rust, native bindings, adapters, integration.
Rebuild the native extension before Python tests after Rust changes. -->

## Compatibility

<!-- Describe breaking changes, migration steps, or saved-model compatibility concerns.
Link updated API documentation when public behavior changes.
For serialization changes, report checks against the artifact fixtures. -->
