# Unified Exact-Mass Algorithm

This document describes an efficient implementation interface for correction
trees whose denominators are current-model masses. The goal is to support:

- one-dimensional continuous outcomes with the fastest exact scan;
- multidimensional continuous outcomes with coordinatewise split scans;
- categorical outcomes;
- mixed continuous/categorical multidimensional outcomes;
- one generic tree-growing routine that does not know which backend is used.

The main design principle is:

```text
All candidate splits are evaluated through a projected one-coordinate mass
object.
```

For a continuous coordinate, the projected object is a one-dimensional hinge
event stream. For a categorical coordinate, it is a category mass table. The
backend is responsible for building these objects efficiently.

The one-dimensional continuous case should have its own specialized backend.
Do not force it through the general multidimensional rectangle code. The unified
interface should make the 1D backend easy to plug in while preserving its
`O(events + samples)` split search and cheap `Y`-split propagation.

This document is aligned with Appendix
`Details for denominator computation` in `neurips_2026_appendix.tex`,
specifically:

- `app:denom-1d-continuous`: one-dimensional continuous hinge splines;
- `app:denom-1d-categorical`: one-dimensional categorical mass tables;
- `app:denom-multidim-continuous`: coordinatewise continuous projections;
- `app:denom-multidim-mixed`: mixed continuous/categorical projections.

The document is written as an implementation contract for a future coding
agent. It uses code-like names, but every denominator formula is the count-scale
version of the appendix formulas.

## 1. Forward stage tree Statistics

At boosting stage `t`, let `g` denote the current model used to fit the next
correction. For final-only normalization, `g` is the current unnormalized prefix.
For stagewise normalization, `g` is the current normalized density.

For a product cell

```text
A = A_X x A_Y
```

the forward stage tree uses count-scale statistics

```text
m(A) = sum_i 1{x_i in A_X, y_i in A_Y}
q(A) = sum_i 1{x_i in A_X} integral_{A_Y} g(x_i, y) dmu_Y(y).
```

The leaf correction is

```text
c_A = m(A) / q(A)
```

when `q(A) > 0`. A candidate split `A -> L, R` is scored by

```text
gain =
  [m(L) log(m(L) / q(L))
   + m(R) log(m(R) / q(R))
   - m(A) log(m(A) / q(A))] / N.
```

Use `0 log 0 = 0`, and evaluate only feasible splits:

```text
m(child) >= min_count
q(child) > q_eps
optional: q(child) / q(A) >= min_mass_fraction
optional: m(child) / m(A) >= min_count_fraction
```

The denominator rows are rows with `x_i in A_X`. The numerator rows are rows
with `(x_i, y_i) in A`.

```text
row_ids_x(A)  = {i : x_i in A_X}
obs_ids_xy(A) = {i : x_i in A_X and y_i in A_Y}
```

For a `Y` split, `row_ids_x` is unchanged. For an `X` split, `row_ids_x`
changes.

## 2. Unified Backend Interface

The tree-growing code should interact with an exact-mass backend through a small
projection interface.

```text
ExactMassBackend:
    root_state() -> NodeMassState

    parent_stats(node) -> (m_A, q_A)

    project_y(node, y_coord) -> ProjectedMass
        # Returns the one-coordinate mass object needed to search splits on
        # outcome coordinate y_coord.

    row_weights_for_x(node) -> RowWeights
        # Returns w_i^A = integral_{A_Y} g(x_i, y) dmu_Y(y) for i in row_ids_x(A).
        # Used to evaluate X-coordinate splits.

    propagate_y_split(parent, y_coord, split_payload) -> (left_state, right_state)

    propagate_x_split(parent, x_split_payload) -> (left_state, right_state)

    update_with_forward_stage_tree(tree)
        # Multiplies the current model by the fitted correction and updates
        # row-level model representations for the next boosting stage.
```

The returned projected mass object has one of two forms.

```text
ProjectedMass =
    ContinuousProjection {
        events,          # grouped sorted local hinge events (tau, beta)
        obs_sorted,      # observed rows in node sorted by y_coord
        q_parent,        # denominator mass of the current node
        m_parent,        # observed count in the current node
        y_cell_bounds,   # active interval (a, b] for this coordinate
        origin,          # lower endpoint a
    }
  | CategoricalProjection {
        categories,      # active categories with (category, m_c, q_c)
        q_parent,        # denominator mass of the current node
        m_parent,        # observed count in the current node
        active_set,      # active category subset A_Y for this coordinate
    }
```

The generic split search dispatches only on this projection type. It does not
know whether the projection came from a 1D continuous backend, a multidimensional
rectangle backend, or a mixed-type backend.

The continuous projection must use a local-origin convention:

```text
for active interval (a,b], q_l(a) = 0 and q_l(b) = q_parent.
```

Equivalently, if a backend naturally stores a global cumulative `G(s)`, as in
the 1D appendix formula, it must convert it before returning the projection:

```text
q_l(s) = G(s) - G(a),  s in (a,b].
```

This can be implemented either by returning local events directly or by
returning scan-initialization fields. The recommended interface is local events,
because the generic scanner then has no backend-specific branch.

## 3. Generic Continuous Split Search

For a continuous outcome coordinate, the backend returns grouped hinge events

```text
events = [(tau_1, beta_1), ..., (tau_K, beta_K)]
```

for the active interval `(a,b]`, such that the left denominator for threshold
`s` is

```text
q_l(s) = G(s) = sum_{tau <= s} beta_tau (s - tau).
```

The backend must ensure that `G(a) = 0`. If the model mass is positive at the
left edge, the returned event list includes a synthetic opening event at `a`.
For example, given a global aggregate

```text
G_A(s) = sum_tau beta_A_tau (s - tau)_+
```

the local projection on `(a,b]` is obtained by setting

```text
H_a = sum_{tau <= a} beta_A_tau
local events = [(a, H_a)] + [(tau, beta_A_tau) for a < tau <= b]
q_parent = G_A(b) - G_A(a).
```

Then, for every `s in (a,b]`,

```text
sum_{local tau <= s} beta_tau (s - tau) = G_A(s) - G_A(a).
```

For multidimensional projections, the same convention is achieved by clipping
each contributing block to the node interval and emitting events at the clipped
endpoints `ell = max(a, block.lower[j])` and
`u = min(b, block.upper[j])`.

Continuous scan:

```text
scan_continuous_projection(proj, candidate_policy):
    events      = proj.events sorted by tau
    obs_sorted  = proj.obs_sorted sorted by observed y_coord
    q_parent    = proj.q_parent
    m_parent    = proj.m_parent
    (a,b]       = proj.y_cell_bounds
    O = finite observed responses in (a,b], sorted and tolerance-deduplicated
    K = finite active hinge knots strictly in (a,b), sorted and
        tolerance-deduplicated

    if O is empty:
        return no candidates

    candidates = choose by candidate_policy:
        piecewise_exact:
            distinct union of:
            - observed thresholds in O strictly below b
            - exact knots K
            - midpoint(a, first(O))
            - midpoint(last(O), b)

        observed_midpoints_with_knots:
            distinct union of:
            - midpoints of every adjacent pair in [a] + interior(O) + [b]
            - exact knots K

        pooled_midpoints:
            anchors = sorted tolerance-deduplicated
                      [a] + interior(O) + K + [b]
            candidates = midpoints of every adjacent anchor pair

    for midpoint policies, retain boundary-separated interior candidates,
    sort, and tolerance-deduplicate greedily, retaining the lowest
    representative. piecewise_exact retains its established enumeration and
    `< merge_tol` deduplication behavior for fitted-model compatibility.

    k = 0
    slope = 0
    intercept = 0
    m_l = 0
    best = none

    for each threshold s in candidates, increasing:
        if s <= a: continue
        if s >= b: break

        add observations with y_coord <= s not already counted to m_l

        while k < len(events) and events[k].tau <= s:
            slope += events[k].beta
            intercept -= events[k].beta * events[k].tau
            k += 1

        q_l = slope * s + intercept
        q_r = q_parent - q_l
        m_r = m_parent - m_l

        clamp tiny roundoff values near zero, but reject true negative q_l/q_r

        if feasible(m_l, q_l, m_r, q_r):
            score split
            update best
```

For the midpoint policies, borders `a` and `b` are protected anchors. Values
within `merge_tol` of a border do not replace it. Midpoints are computed as
`left + 0.5 * (right - left)` to avoid overflow. A singleton observation set
therefore yields the two observation-to-border midpoint gaps for both midpoint
policies. An observation equal to `b` is represented by the protected upper
border and never creates a candidate at `b`.

When a fixed or quantile target grid is configured, its interior cuts replace
the adaptive candidate policy above. The policy is ignored for categorical
targets. In every mode, the numerator update still comes from observed
responses and the denominator update comes from event locations.
Candidates with an empty-count child are emitted to the generic feasibility
check, where `min_samples_xy` and `min_count_fraction` decide whether they are
eligible.

Candidate generation produces `O(E_Aj + m_A)` anchors/cuts. The deterministic
sort and tolerance-deduplication cost:

```text
O((E_Aj + m_A) log(E_Aj + m_A))
```

where `E_Aj` is the number of active projected events for coordinate `j`, and
`m_A` is the number of observed responses in the node. The incremental mass
scan after candidates are ordered remains `O(E_Aj + number_of_candidates)`.

## 4. Generic Categorical Split Search

For a categorical outcome coordinate, the backend returns per-category target
and model-mass statistics:

```text
category_stats = [(c, m_c, q_c), ...]
```

For a subset split `S`,

```text
m_l(S) = sum_{c in S} m_c
q_l(S) = sum_{c in S} q_c
m_r(S) = m_A - m_l(S)
q_r(S) = q_A - q_l(S)
```

If the number of active categories is small, enumerate subsets subject to any
symmetry convention. Otherwise use the sorted-prefix rule:

```text
remove categories with m_c = q_c = 0 from the candidate ordering
if any remaining category has q_c = 0 and m_c > 0:
    either apply explicit smoothing or mark the unsmoothed score as infeasible
sort active categories with q_c > 0 by ratio m_c / q_c
scan prefix sums of (m_c, q_c)
score each prefix split
```

The zero-denominator case is not a numerical detail. It means the current model
assigns zero mass to an observed atom. The unregularized KL-style objective is
infinite there, so a production implementation must make the smoothing or
infeasibility policy explicit.

Complexity:

```text
build category table: backend-specific
sort-prefix search: O(K_A log K_A)
prefix scan: O(K_A)
```

where `K_A` is the number of active categories in the node.

## 5. Generic X Split Search

For an `X` split, the outcome cell is unchanged. The backend returns row weights

```text
w_i^A = integral_{A_Y} g(x_i, y) dmu_Y(y),  i in row_ids_x(A).
```

For a continuous covariate coordinate `x_j`, scan rows sorted by `x_ij`:

```text
m_l(s) = sum_i 1{x_i in A_X, y_i in A_Y, x_ij <= s}
q_l(s) = sum_i 1{x_i in A_X, x_ij <= s} w_i^A
```

The right child statistics are obtained by subtraction.

With maintained sorted covariate lists:

```text
O(n_A)
```

per covariate, after row weights are available. Sorting from scratch costs

```text
O(n_A log n_A)
```

per covariate.

For categorical `X` coordinates, build category statistics exactly as in the
categorical outcome case, except `q_c` aggregates row weights by covariate
category.

## 6. Fast Backend: One Continuous Outcome Coordinate

This backend handles `Y subset R` on a finite working interval

```text
(L, U].
```

It should be a first-class backend, not a special case inside the general
multidimensional rectangle backend.

### 6.1 Row Slice Representation

For each training covariate `x_i`, store the current row slice

```text
y -> g(x_i, y)
```

as a zero-extended step function:

```text
breaks_i  = [L = tau_0 < tau_1 < ... < tau_M < tau_{M+1} = U]
heights_i = [c_0, c_1, ..., c_M]

g(x_i, y) = c_m for y in (tau_m, tau_{m+1}]
g(x_i, y) = 0 outside (L, U].
```

Merge adjacent intervals with equal heights. Canonicalize nearly equal
breakpoints using a tolerance.

The cumulative row mass is

```text
F_i(s) = integral_{(L,s] cap (L,U]} g(x_i, y) dy.
```

Use boundary events:

```text
event at L:          +c_0
event at tau_m:      c_m - c_{m-1},  m = 1, ..., M
event at U:          -c_M
```

Then

```text
F_i(s) = sum_tau beta_i_tau (s - tau)_+.
```

This representation gives:

```text
F_i(s) = 0       for s <= L
F_i(s) correct   for L < s <= U
F_i(s) = F_i(U)  for s >= U
```

### 6.2 Node Aggregate State

For a node `A = A_X x (a,b]`, store:

```text
row_ids_x(A)
obs_ids_xy(A)
q_A
node_events(A) = grouped sorted aggregate events beta_A_tau
prefix slope sums B_A(k) = sum_{ell <= k} beta_ell
prefix moment sums C_A(k) = sum_{ell <= k} tau_ell beta_ell
obs_y_sorted(A)
optional row_weight_cache(A)
```

The aggregate cumulative is

```text
G_A(s) = sum_{i in row_ids_x(A)} F_i(s).
```

For split search inside `(a,b]`, return a projected event stream with origin at
`a`. One simple implementation computes:

```text
G_A^local(s) = G_A(s) - G_A(a).
```

To build the local event stream:

```text
k_a = max k with tau_k <= a
H_a = B_A(k_a)
local_events = [(a, H_a)] + raw aggregate events with a < tau <= b
q_A = G_A(b) - G_A(a)
```

If `H_a = 0`, the synthetic event at `a` can be omitted. This local event stream
is exactly what the generic continuous scanner expects. It avoids carrying
global constants such as `G_A(a)` into generic split-search code.

### 6.3 Y Split Search and Propagation

All candidate `Y` thresholds in a node are scored by one scan:

```text
O(e_A + m_A)
```

where:

```text
e_A = number of aggregate events in (a,b]
m_A = number of observed responses in the node
```

After a `Y` split at `s`, the row set is unchanged. Both children reuse the same
aggregate event array and prefix sums. Only interval views change:

```text
left:  (a,s]
right: (s,b]
```

The child denominators are immediate from the scan:

```text
q_left  = G_A(s) - G_A(a)
q_right = G_A(b) - G_A(s)
```

The response-sorted list splits by prefix/suffix. No resorting is needed.

Propagation cost for aggregate denominator state:

```text
O(1)
```

apart from lazy materialization of row weights for future `X` splits.

### 6.4 X Split Search and Propagation

For `X` splits, materialize row weights lazily:

```text
w_i^A = F_i(b) - F_i(a).
```

Then each continuous covariate scan costs `O(n_A)` with maintained sorted
covariate lists.

After an accepted `X` split, the row set changes. There are two implementation
options:

1. Build both child aggregates by summing row events for each child.
2. Build the smaller child aggregate and obtain the other by coefficient
   subtraction from the parent aggregate.

Option 1 is simpler:

```text
O(row-event mass of left child + row-event mass of right child)
```

Option 2 can be faster:

```text
O(row-event mass of smaller child + grouped parent event count)
```

The subtraction step is only for grouped aggregate coefficients:

```text
beta_large_child(tau) = beta_parent(tau) - beta_small_child(tau).
```

If the implementation needs row-tagged event streams for later propagation, keep
those streams separately from the grouped aggregate. The grouped aggregate loses
row identities. A simpler implementation may rebuild both children by summing
row event lists; it is less optimal but easier to audit.

## 7. General Backend: Multidimensional Continuous Outcomes

This backend handles `Y_cont subset R^p`, `p > 1`, with coordinatewise outcome
splits.

### 7.1 Row Block Representation

For each training covariate `x_i`, store the current row slice as a set of
axis-aligned rectangles:

```text
Block {
    row_id: i
    cont_lower[0..p)
    cont_upper[0..p)
    height
}
```

The block represents:

```text
height on product_j (lower[j], upper[j]]
```

Blocks with equal geometry and compatible heights can be merged. Zero-height
blocks should be dropped.

### 7.2 Immutable Presorted Endpoint Streams

For each continuous outcome coordinate `j`, keep row-tagged endpoint lists
sorted by that coordinate:

```text
EndpointRef {
    tau
    block_id
    row_id
    side      # lower or upper
}

lower_by_y_dim[j] = sorted Vec<EndpointRef with side = lower>
upper_by_y_dim[j] = sorted Vec<EndpointRef with side = upper>
```

This order is reusable across nodes. The event weights are not globally fixed:
they depend on the current node outcome box.

Do not build a node projection by scanning only endpoints that lie inside the
active interval. A block may span the whole interval `(a_j,b_j]`; it has no raw
endpoint inside the interval but still contributes a positive event at `a_j` and
a negative event at `b_j` after clipping. The implementation therefore needs an
active block view, or an interval-query data structure, that can enumerate every
block with nonzero intersection with the node outcome box.

For node

```text
A_Y = product_l (a_l, b_l]
```

and split coordinate `j`, a block `B` contributes the non-split overlap

```text
v_{B,-j}^A =
    product_{l != j} max(0, min(b_l, B.upper[l]) - max(a_l, B.lower[l])).
```

The clipped endpoints on coordinate `j` are

```text
ell = max(a_j, B.lower[j])
u   = min(b_j, B.upper[j])
```

If `v_{B,-j}^A = 0` or `ell >= u`, the block does not contribute to this
coordinate projection. Otherwise it contributes:

```text
+ height * v_{B,-j}^A at ell
- height * v_{B,-j}^A at u
```

The endpoints `ell` and `u` are clipped endpoints. They may be equal to node
boundaries `a_j` or `b_j`, even when no original block endpoint occurs there.

### 7.3 Projection Construction

For coordinate `j`, build:

```text
ContinuousProjection {
    events = grouped sorted (tau, beta)
    obs_sorted = observed rows in node sorted by y_j
    q_parent
    m_parent
    y_cell_bounds = (a_j,b_j]
}
```

Correct construction is block based:

```text
build_continuous_projection(node A, coordinate j):
    events = []

    for each active block B with row_id in row_ids_x(A)
        and B intersects A_Y:

        v = product over l != j of
            max(0, min(A.upper[l], B.upper[l])
                   - max(A.lower[l], B.lower[l]))

        ell = max(A.lower[j], B.lower[j])
        u   = min(A.upper[j], B.upper[j])

        if v > 0 and ell < u:
            weight = B.height * v
            events.push((ell, +weight))
            events.push((u, -weight))

    sort/group events by tau unless a presorted grouped view is available
    q_parent = evaluate grouped events at b_j
    obs_sorted = observed rows in obs_ids_xy(A) sorted by y_j
    return ContinuousProjection(events, obs_sorted, q_parent, m_parent, (a_j,b_j])
```

Presorted endpoint streams are an acceleration for sorting and filtering; they
are not a replacement for the active-block enumeration above. With presorted
data, one efficient construction uses four pieces:

```text
1. a boundary bucket at a_j for blocks with B.lower[j] <= a_j < B.upper[j];
2. interior lower endpoints with a_j < B.lower[j] <= b_j;
3. interior upper endpoints with a_j < B.upper[j] <= b_j;
4. a boundary bucket at b_j for blocks with B.lower[j] < b_j <= B.upper[j].
```

The interior endpoint lists can be merged in sorted order from
`lower_by_y_dim[j]` and `upper_by_y_dim[j]`, while the boundary buckets are
single grouped events. Every emitted weight still uses the current
non-split-coordinate overlap `v_{B,-j}^A`.

Implementation options:

1. Merge the presorted lower/upper endpoint streams for coordinate `j`, filter
   by row membership and block intersection with `A_Y`, while separately
   handling boundary-spanning blocks as described above.
2. Maintain a node-specific filtered endpoint view and refresh only dynamic
   weights when the outcome box changes.
3. Cache the projected event list `(node, j)` after first use and invalidate it
   according to the rules below.

The split search after projection construction is the same generic continuous
scan:

```text
O(E_Aj + m_A)
```

Projection construction without maintained filtered views is roughly:

```text
O(B_A * p + E_Aj)
```

where `B_A` is the number of active row blocks intersecting the node. The term
`B_A * p` covers computing overlap lengths in the non-split coordinates. If
overlap products or per-dimension overlap lengths are cached, the factor can
often be reduced in practice, but the worst-case dependence on dimension
remains.

Sorting from scratch adds:

```text
O(E_Aj log E_Aj + m_A log m_A)
```

Presorted streams remove these logarithmic factors but not the cost of computing
node-specific weights.

### 7.4 Propagation Rules

After a `Y_j` split:

- The row set is unchanged.
- Projections for the same coordinate `j` can be restricted by interval views.
- Observations sorted by `y_j` split by prefix/suffix.
- Projections for `k != j` keep their sorted event order, but their weights must
  be refreshed because the overlap in coordinate `j` changed.
- Observations sorted by `y_k`, `k != j`, can be stable-filtered eagerly or
  filtered lazily by the new `Y_j` interval.

After an `X` split:

- The outcome box is unchanged.
- The row set is partitioned.
- Row-tagged endpoint streams can be stable-filtered by child row membership.
- Grouped aggregates can be built for one child and subtracted from the parent,
  but row-tagged streams must still be materialized or represented lazily if
  later propagation requires row identities.

A practical policy:

```text
For 1D: maintain aggregate views eagerly.
For multiD: maintain row-tagged presorted streams and build grouped projections lazily.
```

## 8. Categorical Outcomes

For a finite categorical outcome coordinate, the projection is a mass table.

### 8.1 Row Category Masses

For a single categorical coordinate:

```text
beta_i[c] = g(x_i, c) * mu_Y({c})
```

For a node with active category set `A_Y`:

```text
q_c^A = sum_{i in row_ids_x(A)} beta_i[c]
m_c^A = number of observations in obs_ids_xy(A) with y_i = c

q_A = sum_{c in A_Y} q_c^A
m_A = sum_{c in A_Y} m_c^A
```

For a split on the categorical coordinate:

```text
q_l(S) = sum_{c in S} q_c^A
m_l(S) = sum_{c in S} m_c^A
```

Return:

```text
CategoricalProjection {
    categories = [(c, m_c^A, q_c^A)]
    q_parent = q_A
    m_parent = m_A
    active_set = A_Y
}
```

As in the appendix, categories with `q_c^A = 0` and `m_c^A > 0` must not be
silently sorted by an arbitrary ratio. They require explicit smoothing or must
make the unsmoothed split infeasible/infinite.

### 8.2 Mixed Categorical Coordinates

For multiple categorical coordinates, store row blocks with active category
sets:

```text
CatBlock {
    row_id
    height
    cat_sets[k]      # categories covered in categorical coordinate k
    cont_bounds[j]   # if mixed with continuous coordinates
}
```

For a categorical split coordinate `j`, a block contributes to categories in:

```text
cat_sets[j] intersection A_Y[j].
```

The block contribution is:

```text
height
* continuous_overlap_volume(block, A_Y)
* product_{k != j} categorical_mass(cat_sets[k] intersection A_Y[k])
```

Distribute this mass across categories in coordinate `j` according to the base
measure and the block representation. If categories are atomic and the block is
constant over the category set, category `c` receives:

```text
height
* mu_j({c})
* 1{c in cat_sets[j] intersection A_Y[j]}
* continuous_overlap_volume
* product_{k != j} categorical_overlap_mass
```

Then use the generic categorical sorted-prefix split search.

## 9. Mixed Continuous/Categorical Multidimensional Backend

A unified mixed backend stores row blocks with both continuous bounds and
categorical masks:

```text
MixedBlock {
    row_id
    height
    cont_lower[0..p_cont)
    cont_upper[0..p_cont)
    cat_sets[0..p_cat)
}
```

For a continuous split coordinate `j`, each block contributes endpoint events
with weight:

```text
height
* product continuous overlap lengths over continuous dims k != j
* product categorical overlap masses over all categorical dims
```

and clipped endpoints:

```text
ell = max(A_Y.cont_lower[j], block.cont_lower[j])
u   = min(A_Y.cont_upper[j], block.cont_upper[j])
```

Emit `(ell, +weight)` and `(u, -weight)` when `weight > 0` and `ell < u`.

For a categorical split coordinate `j`, each block contributes category masses
with weight:

```text
height
* product continuous overlap lengths over all continuous dims
* product categorical overlap masses over categorical dims k != j
```

For each active category `c in A_Y.cat_set[j]`, add

```text
height
* mu_j({c})
* 1{c in block.cat_sets[j]}
* product continuous overlap lengths over all continuous dims
* product categorical overlap masses over categorical dims k != j
```

to the denominator atom `q_c^A`.

The same `ProjectedMass` interface handles both cases.

## 10. Applying and Updating a Forward stage tree

Let `c_t(x, y)` be the raw fitted leaf correction and `eta_t` the
schedule-resolved rate for round `t`. The correction multiplier is

```text
geometric: h_t = c_t ^ eta_t
arithmetic: h_t = (1 - eta_t) + eta_t c_t
g_t = g_{t-1} h_t
```

Geometric mode is the compatibility default and accepts positive finite rates.
Arithmetic mode accepts `(0, 1]`, so its multiplier is a convex mixture of the
identity correction `1` and the raw dimensionless ratio `c_t`. Fixed, cosine,
and exponential schedules resolve `eta_t` independently for every round. This
update is per correction: it does not mix the accumulated model `g_{t-1}` with
a uniform law. Raw leaf state remains `c_t = m/q`.

Every fitted forward stage tree stores its resolved rate `eta_t` and mode.
Training updates and prediction replay use both with the same dimensionless
correction semantics. All categorical paths initialize with the
normalized uniform law, so the root model mass is `N` regardless of whether a
finite outcome is encoded jointly or as categorical coordinates.

| Outcome representation in working domain `D` | `u_D` |
|---|---:|
| Continuous uniform `(L, U]` | `1/(U-L)` |
| Categorical `K` atoms | `1/K` |
| Uniform quantized `n_bins` atoms | `1/n_bins` |
| Mixed | Product of per-axis uniform densities/masses |

For a continuous uniform base, `(L, U]` is the user-supplied domain or the
training range expanded by `boundaries_expansion_factor`. The expansion changes
`u_D`, and the identity correction ratio stays at one.

### 10.1 One-Dimensional Continuous Update

For each training row `i`, restrict `h_t(x_i, y)` to a one-dimensional step
function over `(L,U]`. Merge its breakpoint list with the current row slice:

```text
new_breaks = sorted union(current_breaks_i, correction_breaks_i)
new_height = old_height * h_t
```

Then:

- merge adjacent equal heights;
- drop zero-height intervals when allowed;
- rebuild boundary-event row events for the next stage.

This is linear in the sizes of the two sorted breakpoint lists.

### 10.2 Multidimensional Continuous Update

For each row `i`, restrict the forward stage tree to `x_i`. This gives a collection
of outcome rectangles with correction values. Intersect these rectangles with
the current row blocks:

```text
new_block = old_block intersection correction_rect
new_height = old_height * h_t
```

Drop empty intersections, merge compatible adjacent blocks when possible, and
rebuild or update endpoint references.

This can grow quickly because each update refines the row partition. Practical
implementations should:

- merge blocks with identical height and mergeable geometry;
- drop zero-height or negligible-mass blocks;
- canonicalize boundaries;
- impose optional compression if exactness is not required.

### 10.3 Categorical Update

For categorical rows, multiply category masses or block heights by the applied
multiplier `h_t` on the matching correction leaf. If the correction splits a
category set, refine the category mask. Merge equal-height masks when possible.

Prediction replays each fitted correction by walking its arena structure. At
an X-split, a fixed query `x` follows exactly one child. At a Y-split, both
children remain active while constructing the conditional distribution.
Consequently every complete `(x, y)` receives exactly one multiplier from each
forward stage tree. Stored leaf `Cell` rules retain full ancestor intersections
for inspection, but flat leaf scanning is not the routing authority.

## 11. Node Cache and Invalidation

Each node should cache:

```text
NodeState:
    row_ids_x
    obs_ids_xy
    y_cell
    m
    q
    sorted_x_views
    sorted_observed_y_views
    projection_cache: coord -> ProjectedMass
    row_weight_cache
```

Cache invalidation:

```text
Y split on continuous coord j:
    same coord j:
        interval views reusable
    other continuous coords:
        event order reusable, weights invalid because overlap changed
    categorical coords:
        mass tables invalid if their weights include overlap in coord j
    row weights for X:
        invalid

Y split on categorical coord j:
    same coord j:
        active category views reusable
    other coords:
        weights invalid if they include categorical overlap in coord j
    row weights for X:
        invalid

X split:
    outcome box unchanged
    all outcome projection weights remain geometrically valid
    row membership changes, so aggregates and row-weight caches invalid
```

Lazy strategy:

```text
Build projections only when a coordinate is actually considered.
Keep presorted row-tagged streams as immutable or view-filtered data.
Cache grouped aggregates per node and coordinate.
Invalidate only weights/aggregates, not the underlying sorted order.
```

For multidimensional continuous and mixed backends, a same-coordinate `Y` split
can reuse an already built projection for that coordinate as an interval view,
but a future projection for any coordinate must still respect clipped boundary
events at the new node boundaries. Do not reuse an old grouped event list for a
different active outcome box without rebuilding or refreshing the clipped
boundary contributions.

## 12. Complexity Summary

Notation:

```text
n_A      = number of denominator rows in node
m_A      = number of observed responses in node
d_X      = number of X coordinates considered
p_cont   = number of continuous outcome coordinates
p_cat    = number of categorical outcome coordinates
E_Aj     = active projected events for continuous outcome coordinate j
K_Aj     = active categories for categorical outcome coordinate j
B_A      = active row blocks intersecting the node outcome cell
```

One-dimensional continuous backend:

```text
Y split search:              O(e_A + m_A)
Y split propagation:         O(1) aggregate state, plus views
X row weights:               O(row events queried), usually lazy
X split search, maintained:  O(d_X n_A) after row weights
X split search, sorting:     O(d_X n_A log n_A) after row weights
X split propagation:         O(row-event mass materialized)
```

Multidimensional continuous backend:

```text
Build projection for coord j, naive:  O(B_A * p_cont + E_Aj)
Scan coord j after projection:        O(E_Aj + m_A)
Sorting from scratch:                 O(E_Aj log E_Aj + m_A log m_A)
All continuous Y coords, after build: sum_j O(E_Aj + m_A)
Y_j split, same coord reuse:          interval views
Y_j split, other coord reuse:         sorted order reusable, weights refreshed
X split propagation:                  stable filtering or child materialization
```

Categorical backend:

```text
Build category table:        O(active block/category memberships)
Sorted-prefix split search:  O(K_Aj log K_Aj)
Prefix scan:                 O(K_Aj)
Small-K subset enumeration:  O(2^K_Aj) if explicitly enabled
```

Mixed backend:

```text
Continuous projection build:
    O(active blocks * cost of non-split overlaps)

Categorical projection build:
    O(active block/category memberships)

Scan/search:
    same as continuous or categorical projection type
```

The most important performance distinction:

```text
Presorting removes repeated logarithmic sorting costs.
It does not remove the need to recompute node-specific weights when another
outcome coordinate changes.
It also does not remove the need to emit clipped boundary events at node
endpoints.
```

## 13. Recommended Implementation Layout

Use a generic tree grower plus backend enum (the current production code
dispatches directly to the specialized backends; this enum remains the
recommended shape once M6+ dispatch is needed):

```text
enum OutcomeBackend {
    Continuous1D(Continuous1DBackend),
    ContinuousMultiD(ContinuousMultiDBackend),
    Categorical(CategoricalBackend),
    Mixed(MixedBackend),
    Phantom(PhantomBackend),
}
```

Current and planned file map:

| File | Role |
| ---- | ---- |
| `exact.rs` | `ExactMassBackend` trait shared by all exact-mass backends. |
| `projection.rs` | `ProjectedMass`, projection payloads, row weights, and scan policy types. |
| `scan.rs` | Generic continuous-threshold and categorical-subset/prefix scanners. |
| `grow.rs` | Generic best-first builder (`grow_forward_stage_tree`). |
| `exact_continuous_1d.rs` | Current production 1D continuous backend (`Continuous1DBackend`). |
| `exact_categorical.rs` | Current production categorical backend (`CategoricalBackend`). |
| `exact_continuous_md.rs` | Future M6 multidimensional continuous backend. |
| `exact_mixed.rs` | Future M6 mixed continuous/categorical backend. |

All variants implement:

```text
project_y(node, coord) -> ProjectedMass
row_weights_for_x(node) -> RowWeights
propagate_y_split(...)
propagate_x_split(...)
update_with_forward_stage_tree(...)
```

The generic tree grower:

```text
grow_node(node):
    best = none

    for x_coord in X coordinates:
        weights = backend.row_weights_for_x(node)
        scan X candidates using weights
        update best

    for y_coord in Y coordinates:
        projection = backend.project_y(node, y_coord)
        if projection is ContinuousProjection:
            scan continuous thresholds
        else if projection is CategoricalProjection:
            scan categorical subsets or sorted prefixes
        update best

    if best is feasible and depth/leaf rules allow:
        if best is X split:
            children = backend.propagate_x_split(node, best.payload)
        else:
            children = backend.propagate_y_split(node, best.coord, best.payload)
        recurse
```

For every X-split candidate, the exact and histogram scanners aggregate null
feature occupancy, observed count, and current-model mass separately. Each
candidate is scored twice, with those null aggregates assigned once to each
child, and all feasibility floors are applied to the realized child statistics.
The greater valid gain wins; an exact tie routes nulls right. The selected
direction is stored in the child rules, so training propagation, prediction,
unseen categorical labels (which map to null), and serialization replay the
same decision.

The 1D continuous backend should be selected whenever the outcome has exactly
one continuous coordinate and no categorical outcome coordinates. This keeps the
fast path simple:

```text
Continuous1DBackend.project_y(node, only_y_coord):
    construct local events from aggregate G_A on (a,b]
    return local aggregate event range plus observed y-sorted view
```

No multidimensional clipping, no overlap products, and no per-coordinate weight
refresh are needed in this case.

## 14. Numerical and Representation Rules

Use half-open cells consistently:

```text
(a,b]
```

Canonicalize boundaries:

```text
round or intern split thresholds
merge equal endpoints
group events by endpoint after canonicalization
drop zero beta events
merge adjacent equal-height intervals or blocks
```

Mass positivity:

```text
reject split if q_child <= q_eps
optionally clamp tiny negative q values from roundoff to zero
never silently accept a negative denominator
```

Log-domain storage:

```text
Store log heights if products become numerically unstable.
Convert to ordinary heights before integrating masses.
```

Parallelism:

```text
Projection construction for different Y coordinates is independent.
X-coordinate split scans are independent after row weights are materialized.
```

Memory control:

```text
Use lazy projections.
Use view ranges instead of copying sorted arrays after same-coordinate splits.
Use stable filtering only when a child is actually materialized.
Compress row blocks after each boosting update.
```

## 15. Correctness Checks

For every backend, test the same invariants:

```text
q_A from backend equals sum_i row_mass(i, A_Y) for small brute-force examples
q_l + q_r = q_A for every candidate split
all emitted child denominators are nonnegative
1D backend matches numerical quadrature on random step functions
multiD backend matches brute-force rectangle intersection on small examples
categorical backend matches direct category summation
mixed backend matches brute-force block enumeration
```

Include edge cases that are easy to get wrong:

```text
1D continuous: nonzero density at L and closing event at U
1D continuous: split interval (a,b] strictly inside (L,U]
multiD continuous: block spans the entire node interval on split coordinate
multiD continuous: block starts before a_j or ends after b_j, requiring clipping
categorical: category with m_c = q_c = 0 is ignored in ordering
categorical: category with m_c > 0 and q_c = 0 triggers smoothing/infeasible path
mixed: continuous split with categorical overlap smaller than full category set
mixed: categorical split with nonzero continuous overlap and partial cat masks
```

Also test consistency between backends:

```text
1D continuous backend equals multiD backend with p_cont = 1 on the same blocks
categorical backend equals mixed backend with only categorical coordinates
```

The first consistency test is useful, but the production implementation should
still dispatch to the specialized 1D backend for speed.
