# Model artifact fixtures

The Partition Tree, Partition Forest, Balancing Tree, and Balancing Forest fixtures
use schema 5; Flow uses schema 4. All fixtures store the maximum-gain split
selection policy. Tree and forest fit options store `leaf_smoothing_lambda=0.0`.

## `partition_tree.bin`

- Source model: `max_leaves=3`, `boundaries_expansion_factor=0.1`,
  `min_samples_xy=min_samples_x=min_samples_y=1.0`, `min_gain=0.0`,
  `min_volume_fraction=0.0`, `max_depth=usize::MAX`,
  `min_samples_split=2.0`, `row_subsampling_per_tree=None`,
  `row_subsampling_per_tree_with_replacement=true`,
  `col_subsample_per_node=None`, `max_candidate_split_points=None`, exact X backend,
  `x_max_bins=256`, `loss=SplitObjective::Nll`, `seed=7`, and no dtype
  overrides.
- Header: container version 0, model schema version 5, Partition Tree kind, fixed-int
  little-endian bincode 1, Zstd level 3, Production profile.
- Total artifact length: 290 bytes.
- Stored compressed payload length: 250 bytes.
- Decoded uncompressed payload length: 758 bytes.
- Stored-payload CRC32C: `fc18cef0`; full-artifact CRC32C: `2fb46f43`.
- SHA-256:
  `18c014a9bda73d29cbc9db60cf6aa1a7797b1ac9d78bb64ed24c044abd51cfd6`.
- Query `x=[0.5,2.5]` retains prediction bits
  `[4603174215131657667,4603174215131657667]`, total-mass bits
  `[4605681218924227242;2]`, both exact ordered density-segment bit triples,
  and arena-node `apply_x=[[4,2],[4,2]]`.
- Joint query target `y=[0.0,1.0]` retains arena-node
  `apply_xy=[[4],[2]]`.
- Essential Production diagnostics retain unnormalized `x` importance gain
  bits `4589846840160344976`. Leaf arena node IDs are `[2,3,4]` with depths
  `[1,2,2]`; their dense payload IDs are `[0,1,2]`. The distinction is
  intentional: apply and leaf inspection expose arena `NodeId`, never dense
  `LeafId`.
- Research nodes and split history are absent by Production-profile contract.

## `partition_forest.bin`

- Source model: `n_estimators=3`, `max_leaves=5`, `max_depth=4`,
  `boundaries_expansion_factor=0.1`, all four mass/split floors plus
  `min_gain` and `min_volume_fraction` equal `0.0`, `row_subsampling_per_tree=0.75`,
  `row_subsampling_per_tree_with_replacement=true`, `col_subsample_per_node=None`,
  `max_candidate_split_points=None`, exact X backend, `x_max_bins=256`,
  `loss=SplitObjective::Nll`, `seed=19`, and no dtype overrides.
- Header: container version 0, model schema version 5, Partition Forest kind, fixed-int
  little-endian bincode 1, Zstd level 3, Production profile.
- Total artifact length: 506 bytes.
- Stored compressed payload length: 466 bytes.
- Decoded uncompressed payload length: 2539 bytes.
- Stored-payload CRC32C: `875b26b0`; full-artifact CRC32C: `4dcfc638`.
- SHA-256:
  `2d68be5d6525ac32394dc340c41306fb3f6178ded89dd85c0c11a92a16a805d8`.
- Query `x=[-0.1,0.25,2.25,3.0]` retains predictions
  `[red,red,blue,blue]`, the `[blue,red]` category order, exact one-hot
  probability bits, and each ordered member's arena-node apply result
  `[[7,5],[8,5],[4,6],[4,6]]`.
- Joint query target `[red,red,blue,blue]` retains its exact input
  `Enum([red,green,blue])` dictionary, gapped physical codes `[0,0,2,2]`, and
  ordered member arena-node `apply_xy` results
  `[[5],[5],[4],[4]]`, `[[7],[8],[6],[6]]`, and
  `[[5],[5],[4],[4]]`.
- Aggregate Production feature-importance bits are
  `__partition_tree_target__class=4587619238163867296` and `x=4609469472751580664`.
  Ordered per-member raw `(axis,gain_bits)` diagnostics are
  `[(0,4602815919395848747),(1,4571998659024299008)]` for members 0 and 1,
  and `[(0,4602271434831351602),(1,4586282078946213280)]` for member 2.
- Every member's leaf arena node IDs are `[4,5,6,7,8]`, while the corresponding
  dense payload IDs are `[0,1,2,3,4]`. Golden tests pin all leaf depths and
  mass/density/volume bits separately from that topology mapping.
- Research nodes and split histories are absent by Production-profile contract.


## Conditional-law fixtures

The Balancing Tree, Balancing Forest, and Flow files have paired densities,
CDFs and medians recorded in `conditional_outputs.json`.

Features were the numbers 0 through 7 in one Float64 column named `x`.
The Float64 target `y` was [0, 0.25, 0.25, 0.5, 0.75, 1, 0.75, 0.5].
Both frames were repeated twelve times for training. Query rows were 0, 2, 5
and 7 from the original eight rows. Every model used six leaves and seed 23.
The forest used three members. Flow used two members and three rounds.
