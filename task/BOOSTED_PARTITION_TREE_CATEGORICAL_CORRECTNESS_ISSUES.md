# Boosted Partition Tree: Categorical Correctness Issues

- **Status:** Resolved
- **Reviewed revision:** `3fb0722`
- **Review date:** 2026-09-03
- **Resolution date:** 2026-09-03

The “Current implementation” sections below describe the audited revision. The
resolution is summarized at the end of this document.

## Scope

This note records three correctness issues in the exact-mass
`BoostedPartitionTree` stack:

1. an unsmoothed leaf with zero observed count receives correction `1` instead
   of `0`;
2. arithmetic learning-rate damping and additive leaf regularization depend on
   how the same categorical outcome space is represented;
3. missing feature values are always routed to the right child instead of
   evaluating which routing direction has greater gain.

The first issue affects all target types when a zero-count leaf is admissible.
The second is exposed by comparing one joint categorical target with the same
outcome factorized into multiple categorical coordinates. The third affects
all correction-tree X-splits and therefore also affects models whose target is
multi-categorical.

This document distinguishes:

- **multiclass:** one categorical target column with $K>2$ labels;
- **multi-categorical:** a product target
  $Y=(Y_1,\ldots,Y_d)$, with one categorical column per coordinate;
- **missing feature:** a null feature value used in an X-split;
- **missing target:** an outcome coordinate that is not observed.

The core `MixedBackend` product-mass calculation is not one of the identified
problems. Its categorical projection integrates over all non-split axes as
specified in [`UNIFIED_ALGORITHM.md`](UNIFIED_ALGORITHM.md#82-mixed-categorical-coordinates)
and the paper appendix.

## Summary

| Issue | Affected configurations | Main failure |
|---|---|---|
| Zero-count leaf becomes neutral | An admissible leaf has $m=0,q>q_{\mathrm{eps}}$ and no additive smoothing | Realized correction disagrees with the gain and with $c=m/q$ |
| Arithmetic/reference-scale inconsistency | Arithmetic damping; additive smoothing or shrinkage under differently scaled references | Equivalent encodings of the same categorical outcome produce different laws |
| Missing values forced right | Any correction-tree X-split containing nulls; exact and histogram backends | The search can select a strictly suboptimal partition |

## 1. Zero-count leaves receive the wrong correction

### Required invariant

For a correction-tree cell $A=A_X\times A_Y$, define

\[
m(A)=\sum_i \mathbf 1\{x_i\in A_X,y_i\in A_Y\},
\qquad
q(A)=\sum_i \mathbf 1\{x_i\in A_X\}
      \int_{A_Y}g(x_i,y)\,d\mu_Y(y).
\]

When $q(A)>q_{\mathrm{eps}}$, the unsmoothed optimal leaf correction is

\[
c_A=\frac{m(A)}{q(A)}.
\]

Consequently,

\[
m(A)=0,\quad q(A)>q_{\mathrm{eps}}
\quad\Longrightarrow\quad c_A=0.
\]

This is also necessary for the exact-mass identity

\[
\sum_{A\in\mathcal L}q(A)c_A
=
\sum_{A\in\mathcal L}m(A)
\]

over the leaves of a correction tree.

The split objective already uses the convention

\[
H(m,q)=m\log(m/q),\qquad H(0,q)=0,
\]

so a child with $m=0,q>0$ is scored as having optimal correction zero.

### Current implementation

[`regularized_ratio`](../crates/partition_tree/src/loss.rs#L231) delegates to
`safe_ratio` when `leaf_smoothing_lambda == 0` and
`leaf_shrinkage_tau == 0`. `safe_ratio` currently returns `1.0` whenever
`m <= 0.0`:

```rust
fn safe_ratio(m: f64, q: f64, q_eps: f64) -> f64 {
    if m <= 0.0 || q <= q_eps {
        return 1.0;
    }
    // ...
}
```

Every fitted leaf receives that value in
[`grow_correction_tree`](../crates/partition_tree/src/correction/grow.rs#L638).
The gain tests, however, explicitly describe an empty child with $m=0,q>0$
as having $c=0$ in
[`correction/gain.rs`](../crates/partition_tree/src/correction/gain.rs#L309).
The categorical update backend already supports a literal zero correction, as
shown by
[`categorical_zero_correction_zeros_relevant_mass`](../crates/partition_tree/src/correction/exact_categorical.rs#L1371).

Thus the split is scored for one correction and fitted with another.

### Reachability

The default `min_samples_xy=1` normally prevents an accepted child from having
zero observed joint count. The defect becomes reachable when the mass floors
permit an empty child, for example with `min_samples_xy=0`, or when an X-child
has no observations inside the current Y-cell while retaining positive model
mass. Sparse Cartesian supports make this case especially relevant for
multi-categorical targets.

### Consequences

- An accepted split's recorded gain need not equal the improvement realized by
  its fitted leaves.
- A region the empirical correction says should be removed is left unchanged.
- The exact-mass conservation identity fails.
- Subsequent rounds compute denominators from a model different from the one
  implied by the split objective.

### Required correction

For the unsmoothed case:

- if $q>q_{\mathrm{eps}}$ is finite and $m=0$, return `0.0`;
- reserve the neutral value `1.0` for a deliberately unsupported or
  zero-denominator cell, or return a numerical error if such a cell should be
  impossible;
- retain the documented positive pseudo-count formula when
  `leaf_smoothing_lambda > 0`.

The gain and fitted-leaf paths must continue to call the same correction
function.

### Regression requirements

1. Unit-test `regularized_ratio(0, q, 0, 0, q_eps) == 0` for finite
   $q>q_{\mathrm{eps}}$.
2. Grow a tree with an admissible $m=0,q>0$ leaf and assert that its stored
   correction is zero.
3. Verify that the gain predicted for the split agrees with the realized
   objective change.
4. Verify $\sum_A q_Ac_A=\sum_A m_A$ for the fitted tree.
5. Exercise categorical, continuous, and pure multi-categorical mixed
   backends.

## 2. Arithmetic damping is not invariant to categorical factorization

### Required invariant

The fitted conditional law should not depend on whether the same finite
outcome space is represented as:

- one categorical variable with $K=\prod_j K_j$ joint labels; or
- a product of categorical coordinates with cardinalities $K_1,\ldots,K_d$.

Tree-capacity differences can change an unsaturated approximation, but a fully
refined correction over the same joint atoms must be representation-invariant.
The choice of an unnormalized reference scale must likewise disappear after
normalization.

### Current reference conventions

The specialized one-column categorical path initializes every atom with
`REFERENCE_ALPHA = 1.0` in
[`boosted_tree.rs`](../crates/partition_tree/src/estimators/boosted_tree.rs#L100)
and
[`exact_categorical.rs`](../crates/partition_tree/src/correction/exact_categorical.rs#L124).
For $N$ rows, its initial per-atom denominator is therefore $q_k=N$.

The multi-categorical path initializes a normalized uniform product with
height

\[
g_0(y)=\frac{1}{\prod_j K_j}
\]

in
[`exact_mixed.rs`](../crates/partition_tree/src/correction/exact_mixed.rs#L339).
For the same $K$ joint atoms, its initial per-atom denominator is
$q_k=N/K$.

If the empirical joint probability is $p_k=m_k/N$, the raw corrections are
therefore

\[
c_k^{\mathrm{joint\ label}}=p_k,
\qquad
c_k^{\mathrm{factorized}}=Kp_k.
\]

This difference is harmless for raw geometric updates because the reference
scale cancels after final normalization. It is not harmless for the arithmetic
multiplier implemented in
[`correction/tree.rs`](../crates/partition_tree/src/correction/tree.rs#L96):

\[
h_k=(1-\eta)u_D+\eta c_k,
\qquad u_D=1/K.
\]

This expression combines a raw density ratio with a normalized uniform mass.
It is not homogeneous under a change in reference scale.

### Counterexample

Consider four joint atoms with empirical probabilities

\[
p=(0.4,0.1,0.1,0.4)
\]

and one fully refined correction with $\eta=1/2$.

For one four-class categorical column:

\[
h_k=\frac18+\frac12p_k,
\]

which is already normalized and gives

\[
(0.325,0.175,0.175,0.325).
\]

For two binary categorical columns:

\[
h_k=\frac18+2p_k.
\]

After multiplying by the uniform base and normalizing, this gives

\[
(0.37,0.13,0.13,0.37).
\]

The two encodings describe the same outcome space but produce different
conditional laws.

### Interaction with regularization

Additive smoothing and shrinkage are also sensitive to the denominator's
reference scale. Expressions containing fixed additions such as

\[
\frac{m+\lambda+\tau q}{q+\lambda+\tau q}
\]

are not invariant when one representation uses $q_k=N$ and another uses
$q_k=N/K$. A pseudo-count also has a clear count-scale interpretation only
after the model mass convention has been fixed consistently.

### Required correction

The reference and damping semantics must be made consistent before arithmetic
mode can claim representation invariance. The recommended convention is:

1. initialize both specialized and mixed categorical paths with the normalized
   uniform law, so the root model mass is $N$;
2. treat `1` as the identity correction and damp the ratio as

   \[
   h=(1-\eta)+\eta c;
   \]

3. then, for a normalized uniform base $u$, one saturated first update is

   \[
   uh=(1-\eta)u+\eta p;
   \]

   which is the intended arithmetic mixture;
4. define pseudo-count units against the same count-scale $q$ in every
   backend.

If a different convention is selected, it must still satisfy dimensional
consistency, reference-scale invariance, and joint-versus-factorized parity.

### Regression requirements

1. Encode the same four-atom outcome once as a four-class column and once as
   two binary columns.
2. Fully refine both fits and compare normalized joint probabilities.
3. Run the parity test under geometric and arithmetic learning rates.
4. Repeat with nonzero `leaf_smoothing_lambda` and
   `leaf_shrinkage_tau`.
5. Check the root invariant $q(\mathcal X\times\mathcal Y)=N$ under the
   chosen normalized-model convention.

## 3. Missing feature values are always routed right

### Required behavior

For an X-split candidate, let the missing-value aggregates be

\[
(n_\varnothing,m_\varnothing,q_\varnothing),
\]

where $n_\varnothing$ is feature-row occupancy and
$(m_\varnothing,q_\varnothing)$ are the observed and current-model masses
for rows whose split feature is missing.

Each non-missing threshold or categorical subset should be evaluated twice:

1. add the missing aggregates to the left child;
2. add the missing aggregates to the right child.

Mass restrictions and gain must be evaluated independently for both variants.
The better valid variant should be stored in the fitted rule, with a stable
tie-break when both gains are equal.

### Current exact search

The exact ordered scanner builds `scan_rows` only from non-null feature values
in
[`grow.rs`](../crates/partition_tree/src/correction/grow.rs#L1853). The exact
categorical scanner likewise executes `continue` when `get_cat` returns `None`
in
[`grow.rs`](../crates/partition_tree/src/correction/grow.rs#L1965).

At each candidate:

- left occupancy and masses use only the non-null prefix;
- right occupancy is `total_x_rows - left_rows`;
- right masses are `parent - left`.

The missing rows are therefore always included in the right child. The chosen
split payload cannot express any other result because
[`ColumnBest`](../crates/partition_tree/src/correction/grow.rs#L1401) has no
`none_to_left` field.

Rule construction finally hard-codes:

- `accept_none=false` on the left;
- `accept_none=true` on the right.

This occurs for continuous, integer, and categorical X-rules in
[`build_x_rules`](../crates/partition_tree/src/correction/grow.rs#L2166).

### Current histogram search

Histogram construction discards `MISSING_BIN` rows in
[`x_histogram.rs`](../crates/partition_tree/src/correction/x_histogram.rs#L62).
Candidate evaluation then uses total-minus-prefix statistics, again assigning
the discarded mass to the right child. The categorical row materializer also
returns `false` explicitly for `MISSING_BIN` in
[`x_histogram.rs`](../crates/partition_tree/src/correction/x_histogram.rs#L807).

Thus exact and histogram modes implement the same forced-right policy.

### Prediction and unseen labels

Structural prediction tests the left child's rule and otherwise traverses the
right child in
[`correction/tree.rs`](../crates/partition_tree/src/correction/tree.rs#L118).
Because the left rule rejects `None`, replay is consistent with the forced-right
training assignment.

Prediction-time categorical labels that were not present in the fitted label
mapping are converted to `None` by
[`dataset_view.rs`](../crates/partition_tree/src/dataset_view.rs#L584).
Consequently, an unseen label also follows the hard-coded right path.

### Counterexample

Use 30 training rows with one categorical feature:

| Feature value | Positive target | Negative target |
|---|---:|---:|
| `A` | 10 | 0 |
| `B` | 1 | 9 |
| missing | 10 | 0 |

At the positive-target node, the NLL exact-mass gains are:

| Missing routing | Partition | Gain |
|---|---|---:|
| Right, current behavior | `A` versus `B + missing` | 0.030465560480 |
| Left | `A + missing` versus `B` | 0.172919624324 |

The missing-left gain is approximately $5.68$ times larger. Nevertheless,
both `x_split_backend="exact"` and `"histogram"` route missing values right.
With one round and the audited configuration, positive-class probabilities are

| Query feature | Predicted positive probability |
|---|---:|
| `A` | 0.76923076 |
| `B` | 0.64705882 |
| missing | 0.64705882 |
| unseen label | 0.64705882 |

The missing and unseen cases are therefore treated exactly like the right-side
category `B`, despite their training evidence aligning with `A`.

### Comparison with the non-boosted tree

The ordinary `PartitionTree` categorical search already evaluates both
`none_to_left=true` and `false` in
[`column_split/categorical.rs`](../crates/partition_tree/src/column_split/categorical.rs#L179).
Its continuous and integer searchers follow the same pattern. The boosted
implementation is therefore inconsistent with the established repository
behavior.

### Cases that are not this defect

- A known category with zero rows at a node has zero local training mass. Its
  side cannot change the fitted gain, so routing it right is a deterministic
  tie convention rather than a missed improvement.
- Missing target coordinates are not correction-tree X-routing decisions.
  They are treated as unobserved outcome points and excluded from the boosted
  Y-marginal state, as documented in
  [`correction/y_marginal.rs`](../crates/partition_tree/src/correction/y_marginal.rs#L21).
- A Y-split partitions the outcome integration domain. It does not assign each
  model row exclusively to one Y-child, because that row contributes current
  model mass to both outcome regions.

### Required correction

1. Accumulate missing occupancy, observed mass, and model mass alongside every
   exact and histogram feature scan.
2. Evaluate missing-left and missing-right for every candidate.
3. Apply all feasibility floors to the realized child statistics for each
   direction.
4. Store the winning `none_to_left` flag in `ColumnBest` and `SplitPayload`.
5. Construct child rules using that flag and preserve it through repeated-rule
   intersections and serialization.
6. Map unseen prediction labels to the learned missing direction, as happens
   naturally when they remain represented as `None`.

### Regression requirements

1. Add the counterexample above and require missing-left to win.
2. Assert exact/histogram parity for the selected split, gain, child rows, and
   fitted predictions.
3. Cover categorical, continuous, integer, and quantized-continuous features.
4. Test cases in which missing-right is genuinely better.
5. Test a gain tie and specify its deterministic direction.
6. Verify that null and unseen categorical values follow the stored direction
   during prediction and after a bincode round trip.
7. Exercise the same behavior with a pure multi-categorical target through
   `MixedBackend`.

## Cross-issue acceptance criteria

The three fixes should be considered complete only when all of the following
hold:

1. Every fitted unsmoothed leaf with finite $q>q_{\mathrm{eps}}$ stores
   $c=m/q$, including $m=0\Rightarrow c=0$.
2. Gain calculations and realized updates agree for every accepted split.
3. Joint-label and factorized categorical encodings agree after normalization
   whenever their correction partitions describe the same joint atoms.
4. Arithmetic damping and additive regularization are invariant to the chosen
   categorical factorization and reference scaling.
5. Missing X-routing maximizes the configured split objective subject to the
   same feasibility restrictions as non-missing candidates.
6. Exact and histogram X backends agree on missing routing when their
   non-missing candidate pools are equivalent.
7. Training-time routing, prediction replay, unknown-label handling, and
   serialization preserve the same learned missing direction.

## Verification performed during the audit

The repository's existing Rust and Python tests passed during the broader
categorical audit, including focused exact/mixed backend tests. Focused null
routing tests also passed, but they verify consistency with the current
forced-right behavior rather than optimal selection of the missing direction.

The counterexamples in this document were evaluated directly against the
current Python estimator. Both exact and histogram X-split modes reproduced
the forced-right probabilities shown above. No production code was modified as
part of the audit.

## Resolution

- Unsmoothed supported cells now store the exact ratio `m/q`, including a zero
  correction when `m=0`.
- The specialized categorical backend now starts from the normalized uniform
  law, and arithmetic learning rates blend the dimensionless correction ratio
  toward its identity value: `h=(1-eta)+eta*c`.
  `arithmetic_update_mode="legacy_uniform"` is an explicit formula-only
  compatibility option for the former `h=(1-eta)*u_D+eta*c` multiplier; it
  does not restore the unnormalized categorical reference.
- Exact and histogram X-split searches now score both null directions under the
  same constraints, use missing-right as the stable exact-tie convention, and
  preserve the selected direction in serialized child rules.

The regression suite exercises realized empty-leaf mass and gain, joint versus
factorized categorical parity (including regularization), all supported X
feature kinds, both missing directions, deterministic ties, unseen labels,
serialization, exact/histogram parity, and pure multi-categorical outcomes.
