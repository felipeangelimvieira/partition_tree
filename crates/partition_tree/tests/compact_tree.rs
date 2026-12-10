use std::collections::{HashMap, HashSet};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{ArrayRef, Float64Array, Int64Array};
use partition_tree::PTFrame;
use partition_tree::artifact::{LoadError, LoadOptions, SaveError};
use partition_tree::cell::Cell;
use partition_tree::conf::target_name;
use partition_tree::dataset_view::{ColumnView, DatasetView, LogicalDType, NativeDataset};
use partition_tree::dtype_plugin::DTypeRegistry;
use partition_tree::estimators::partition_state::{
    FeatureImportances, PartitionLeaf, PartitionResearchDiagnostics, PartitionTreeDiagnostics,
    PartitionTreePredictor, ResearchNode,
};
use partition_tree::loss::{BalancedLogLoss, ConditionalLogLoss};
use partition_tree::predict::{
    AxisId, AxisRole, AxisSpec, CompactNode, CompactRule, CompactTree, ConditionedCell,
    OutcomeRegion, PiecewiseConstantDistribution, PredictionSchema,
};
use partition_tree::rule::{DynRule, DynValue};
use partition_tree::rules::{
    BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval,
};
use partition_tree::split_result::{SplitKind, SplitRestrictions};
use partition_tree::tree::{FittedNode, SplitRecord, Tree};
use partition_tree::{
    PartitionForest, PartitionForestFittedState, PartitionTree, PartitionTreeFittedState,
    TreeBuilder, TreeBuilderConfig,
};
use serde::Serialize;

fn node(
    cell: Cell,
    depth: usize,
    parent: Option<usize>,
    children: Option<(usize, usize)>,
    split: Option<(&str, SplitKind)>,
) -> FittedNode {
    FittedNode {
        cell,
        w_xy: 1.0,
        w_x: 1.0,
        w_y: 1.0,
        depth,
        parent,
        left_child: children.map(|children| children.0),
        right_child: children.map(|children| children.1),
        is_leaf: children.is_none(),
        split_col: split.map(|split| split.0.to_string()),
        split_kind: split.map(|split| split.1),
    }
}

fn continuous_rule(
    low: f64,
    high: f64,
    lower_closed: bool,
    upper_closed: bool,
    domain: (f64, f64),
    accept_none: bool,
) -> Box<ContinuousInterval> {
    Box::new(ContinuousInterval::new(
        low,
        high,
        lower_closed,
        upper_closed,
        Some(domain),
        accept_none,
    ))
}

/// Arena layout: root X-split -> left internal Y-split + right leaf.
/// Splitting the left child later deliberately makes dense leaf order differ
/// from arena node order, which catches substituting LeafId for NodeId.
fn continuous_xy_tree() -> Tree {
    let root = Cell::new()
        .with_rule("x", continuous_rule(0.0, 2.0, true, true, (0.0, 2.0), true))
        .with_rule(
            target_name("y"),
            continuous_rule(0.0, 10.0, true, true, (0.0, 10.0), true),
        );
    let left_x = Cell::new()
        .with_rule(
            "x",
            continuous_rule(0.0, 1.0, true, false, (0.0, 2.0), true),
        )
        .with_rule(
            target_name("y"),
            continuous_rule(0.0, 10.0, true, true, (0.0, 10.0), true),
        );
    let right_x = Cell::new()
        .with_rule(
            "x",
            continuous_rule(1.0, 2.0, true, true, (0.0, 2.0), false),
        )
        .with_rule(
            target_name("y"),
            continuous_rule(0.0, 10.0, true, true, (0.0, 10.0), true),
        );
    let left_y = Cell::new()
        .with_rule(
            "x",
            continuous_rule(0.0, 1.0, true, false, (0.0, 2.0), true),
        )
        .with_rule(
            target_name("y"),
            continuous_rule(0.0, 5.0, true, false, (0.0, 10.0), false),
        );
    let right_y = Cell::new()
        .with_rule(
            "x",
            continuous_rule(0.0, 1.0, true, false, (0.0, 2.0), true),
        )
        .with_rule(
            target_name("y"),
            continuous_rule(5.0, 10.0, true, true, (0.0, 10.0), true),
        );

    Tree {
        nodes: vec![
            node(root, 0, None, Some((1, 2)), Some(("x", SplitKind::XSplit))),
            node(
                left_x,
                1,
                Some(0),
                Some((3, 4)),
                Some((target_name("y").as_str(), SplitKind::YSplit)),
            ),
            node(right_x, 1, Some(0), None, None),
            node(left_y, 2, Some(1), None, None),
            node(right_y, 2, Some(1), None, None),
        ],
        leaves: vec![2, 3, 4],
        split_history: Vec::new(),
    }
}

fn continuous_training() -> (NativeDataset, PredictionSchema) {
    let frame = PTFrame::from_columns([
        (
            "x".to_owned(),
            Arc::new(Float64Array::from(vec![0.25_f64, 0.75, 1.25, 1.75])) as ArrayRef,
        ),
        (
            target_name("y"),
            Arc::new(Float64Array::from(vec![2.0_f64, 8.0, 2.0, 8.0])) as ArrayRef,
        ),
    ])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let overrides = HashMap::from([("x".to_string(), LogicalDType::Continuous)]);
    let schema = PredictionSchema::from_training(&dataset, &overrides, &HashMap::new()).unwrap();
    (dataset, schema)
}

fn compact_continuous_tree() -> (Tree, CompactTree<u32>, PredictionSchema) {
    let tree = continuous_xy_tree();
    let (_, schema) = continuous_training();
    let compact = CompactTree::try_from_tree(&tree, &schema, |node_id, _node| {
        u32::try_from(node_id).map_err(SaveError::not_representable)
    })
    .unwrap();
    (tree, compact, schema)
}

fn string_dictionary(domain: &[&str], values: &[&str]) -> ArrayRef {
    let keys = values
        .iter()
        .map(|value| domain.iter().position(|label| label == value).unwrap() as i32);
    let keys = arrow_array::Int32Array::from_iter_values(keys);
    let values = Arc::new(arrow_array::StringArray::from(domain.to_vec()));
    Arc::new(
        arrow_array::DictionaryArray::<arrow_array::types::Int32Type>::try_new(keys, values)
            .unwrap(),
    )
}

#[test]
fn continuous_routing_preserves_x_y_splits_and_arena_node_ids() {
    let (tree, compact, schema) = compact_continuous_tree();
    let (dataset, _) = continuous_training();

    assert_eq!(schema.axes()[0].name, "x");
    assert_eq!(schema.axes()[0].role, AxisRole::Feature);
    assert_eq!(schema.axes()[1].name, target_name("y"));
    assert_eq!(schema.axes()[1].role, AxisRole::Target);
    assert_eq!(compact.nodes().len(), tree.nodes.len());
    assert_eq!(compact.leaf_payloads(), &[2, 3, 4]);
    assert_eq!(
        compact.predict_leaves_x(&schema, &dataset).unwrap(),
        tree.predict_leaves_x(&dataset)
    );
    assert_eq!(
        compact.predict_leaves_xy(&schema, &dataset).unwrap(),
        tree.predict_leaves_xy(&dataset)
    );
    assert_eq!(
        compact.predict_leaves_x(&schema, &dataset).unwrap(),
        vec![vec![3, 4], vec![3, 4], vec![2], vec![2]]
    );
    assert_eq!(
        compact.predict_leaves_xy(&schema, &dataset).unwrap(),
        vec![vec![3], vec![4], vec![2], vec![2]]
    );
}

#[test]
fn missing_column_routing_still_explores_both_subtrees() {
    let (tree, compact, schema) = compact_continuous_tree();
    let target_only = PTFrame::from_columns([(
        target_name("y"),
        Arc::new(Float64Array::from(vec![2.0_f64, 8.0])) as ArrayRef,
    )])
    .unwrap();
    let dataset = NativeDataset::presorted(&target_only, &Default::default()).unwrap();

    assert_eq!(
        compact.predict_leaves_xy(&schema, &dataset).unwrap(),
        tree.predict_leaves_xy(&dataset)
    );
    assert_eq!(
        compact.predict_leaves_xy(&schema, &dataset).unwrap(),
        vec![vec![3, 2], vec![4, 2]]
    );
}

#[test]
fn null_routing_preserves_accept_none_on_feature_and_target_splits() {
    let (tree, compact, schema) = compact_continuous_tree();
    let query = PTFrame::from_columns([
        (
            "x".to_owned(),
            Arc::new(Float64Array::from(vec![None::<f64>])) as ArrayRef,
        ),
        (
            target_name("y"),
            Arc::new(Float64Array::from(vec![None::<f64>])) as ArrayRef,
        ),
    ])
    .unwrap();
    let dataset = NativeDataset::presorted(&query, &Default::default()).unwrap();

    assert_eq!(tree.predict_leaves_xy(&dataset), vec![vec![4]]);
    assert_eq!(
        compact.predict_leaves_xy(&schema, &dataset).unwrap(),
        vec![vec![4]]
    );
}

struct CategoricalColumn {
    name: String,
    values: Vec<Option<usize>>,
    labels: Vec<String>,
}

impl ColumnView for CategoricalColumn {
    fn name(&self) -> &str {
        &self.name
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn logical_dtype(&self) -> LogicalDType {
        LogicalDType::Categorical
    }

    fn get_f64(&self, _idx: usize) -> Option<f64> {
        None
    }

    fn get_cat(&self, idx: usize) -> Option<usize> {
        self.values[idx]
    }

    fn get_i64(&self, _idx: usize) -> Option<i64> {
        None
    }

    fn is_null(&self, idx: usize) -> bool {
        self.values[idx].is_none()
    }

    fn cat_labels(&self) -> Option<&[String]> {
        Some(&self.labels)
    }
}

struct CategoricalDataset {
    column: CategoricalColumn,
    sorted: Vec<u32>,
    weights: Vec<f64>,
}

impl CategoricalDataset {
    fn new(values: Vec<Option<usize>>) -> Self {
        Self::with_name_and_labels("category", values, vec!["a".into(), "b".into(), "c".into()])
    }

    fn with_name_and_labels(name: &str, values: Vec<Option<usize>>, labels: Vec<String>) -> Self {
        let len = values.len();
        Self {
            column: CategoricalColumn {
                name: name.to_string(),
                values,
                labels,
            },
            sorted: (0..u32::try_from(len).unwrap()).collect(),
            weights: vec![1.0; len],
        }
    }
}

impl DatasetView for CategoricalDataset {
    fn n_rows(&self) -> usize {
        self.column.len()
    }

    fn n_columns(&self) -> usize {
        1
    }

    fn column(&self, name: &str) -> Option<&dyn ColumnView> {
        (name == self.column.name()).then_some(&self.column)
    }

    fn columns(&self) -> Vec<&dyn ColumnView> {
        vec![&self.column]
    }

    fn feature_columns(&self) -> Vec<&dyn ColumnView> {
        (!self.column.is_target())
            .then_some(&self.column as &dyn ColumnView)
            .into_iter()
            .collect()
    }

    fn target_columns(&self) -> Vec<&dyn ColumnView> {
        self.column
            .is_target()
            .then_some(&self.column as &dyn ColumnView)
            .into_iter()
            .collect()
    }

    fn column_names(&self) -> Vec<&str> {
        vec![self.column.name()]
    }

    fn sorted_indices(&self, col: &str) -> &[u32] {
        assert_eq!(col, self.column.name());
        &self.sorted
    }

    fn weights_xy(&self) -> &[f64] {
        &self.weights
    }

    fn weights_x(&self) -> &[f64] {
        &self.weights
    }

    fn weights_y(&self) -> &[f64] {
        &self.weights
    }
}

fn categorical_tree() -> Tree {
    let domain = Arc::new(vec![0_usize, 1, 2]);
    let names = Arc::new(vec!["a".into(), "b".into(), "c".into()]);
    let root_rule = BelongsTo::new(
        HashSet::from([0, 1, 2]),
        Arc::clone(&domain),
        Arc::clone(&names),
        true,
    );
    let left_rule = BelongsTo::new(
        HashSet::from([1]),
        Arc::clone(&domain),
        Arc::clone(&names),
        true,
    );
    let right_rule = BelongsTo::new(
        HashSet::from([0, 2]),
        Arc::clone(&domain),
        Arc::clone(&names),
        false,
    );

    Tree {
        nodes: vec![
            node(
                Cell::new().with_rule("category", Box::new(root_rule)),
                0,
                None,
                Some((1, 2)),
                Some(("category", SplitKind::XSplit)),
            ),
            node(
                Cell::new().with_rule("category", Box::new(left_rule)),
                1,
                Some(0),
                None,
                None,
            ),
            node(
                Cell::new().with_rule("category", Box::new(right_rule)),
                1,
                Some(0),
                None,
                None,
            ),
        ],
        leaves: vec![1, 2],
        split_history: Vec::new(),
    }
}

#[test]
fn categorical_routing_preserves_domain_and_out_of_domain_semantics() {
    let training = CategoricalDataset::new(vec![Some(0), Some(1), Some(2)]);
    let labels = HashMap::from([(
        "category".to_string(),
        vec!["a".into(), "b".into(), "c".into()],
    )]);
    let schema = PredictionSchema::from_training(&training, &HashMap::new(), &labels).unwrap();
    let tree = categorical_tree();
    let compact = CompactTree::try_from_tree(&tree, &schema, |node_id, _node| {
        u32::try_from(node_id).map_err(SaveError::not_representable)
    })
    .unwrap();
    let query = CategoricalDataset::new(vec![Some(0), Some(1), Some(2), Some(9), None]);

    assert_eq!(schema.axes()[0].categories.as_ref(), ["a", "b", "c"]);
    match &compact.nodes()[0] {
        CompactNode::Split {
            rule:
                CompactRule::Categorical {
                    accepted,
                    domain,
                    accept_none,
                },
            ..
        } => {
            assert_eq!(accepted.as_ref(), [1]);
            assert_eq!(domain.as_ref(), [0, 1, 2]);
            assert!(*accept_none);
        }
        other => panic!("unexpected compact root: {other:?}"),
    }
    assert_eq!(
        tree.predict_leaves_x(&query),
        vec![vec![2], vec![1], vec![2], vec![1], vec![1]]
    );
    assert_eq!(
        compact.predict_leaves_x(&schema, &query).unwrap(),
        tree.predict_leaves_x(&query)
    );
}

fn compact_from_builder(tree: &Tree, schema: &PredictionSchema) -> CompactTree<u32> {
    CompactTree::try_from_tree(tree, schema, |node_id, _node| {
        u32::try_from(node_id).map_err(SaveError::not_representable)
    })
    .unwrap()
}

fn permissive_builder_config(max_leaves: usize) -> TreeBuilderConfig {
    TreeBuilderConfig {
        max_leaves,
        boundaries_expansion_factor: 0.1,
        restrictions: SplitRestrictions {
            min_samples_xy: 1.0,
            min_samples_x: 1.0,
            min_samples_y: 1.0,
            min_gain: 0.0,
            min_volume_fraction: 0.0,
            max_depth: 4,
            min_samples_split: 2.0,
        },
        seed: Some(17),
        ..Default::default()
    }
}

fn built_continuous_tree_fixture() -> (Tree, PTFrame, PredictionSchema) {
    let frame = PTFrame::from_columns([
        (
            "x".to_owned(),
            Arc::new(Float64Array::from(vec![
                0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            ])) as ArrayRef,
        ),
        (
            target_name("y"),
            Arc::new(Float64Array::from(vec![
                0.0_f64, 0.1, 0.2, 0.3, 0.4, 0.5, 9.0, 9.2, 0.0, 0.2, 9.0, 9.1, 9.2, 9.3, 9.4, 9.5,
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    let training = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let schema =
        PredictionSchema::from_training(&training, &HashMap::new(), &HashMap::new()).unwrap();
    let tree = TreeBuilder::new(
        permissive_builder_config(6),
        Box::new(ConditionalLogLoss),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap()
    .build(&training);
    assert!(
        tree.split_history
            .iter()
            .any(|split| split.split_kind == SplitKind::XSplit),
        "continuous fixture must contain an X split"
    );
    assert!(
        tree.split_history
            .iter()
            .any(|split| split.split_kind == SplitKind::YSplit),
        "continuous fixture must contain a Y split"
    );
    (tree, frame, schema)
}

fn built_categorical_tree_fixture() -> (Tree, CategoricalDataset, PredictionSchema) {
    let labels = vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()];
    let training = CategoricalDataset::with_name_and_labels(
        &target_name("category"),
        vec![
            Some(0),
            Some(0),
            Some(0),
            Some(2),
            Some(2),
            Some(2),
            Some(4),
            Some(4),
            Some(4),
        ],
        labels,
    );
    let schema =
        PredictionSchema::from_training(&training, &HashMap::new(), &HashMap::new()).unwrap();
    let tree = TreeBuilder::new(
        TreeBuilderConfig {
            reference: partition_tree::ReferenceMeasure::Empirical,
            ..permissive_builder_config(5)
        },
        Box::new(BalancedLogLoss),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap()
    .build(&training);
    assert!(
        tree.split_history
            .iter()
            .any(|split| split.col_name == target_name("category")),
        "categorical fixture must contain a target split"
    );
    (tree, training, schema)
}

#[derive(Serialize)]
enum RuleValueSnapshot {
    Continuous(u64, u64, bool, bool, u64, u64, bool),
    Categorical(Vec<usize>, Vec<usize>, Vec<String>, bool),
    Integer(i64, i64, i64, i64, bool),
    Quantized(i64, i64, bool, bool, u64, i64, i64, bool),
}

#[derive(Serialize)]
struct CellValueSnapshot {
    mass: u64,
    rules: Vec<(String, RuleValueSnapshot)>,
}

fn conditioned_cell_snapshot(cell: &ConditionedCell) -> CellValueSnapshot {
    let mut rules = cell
        .target_rules
        .iter()
        .map(|(name, rule)| {
            let value = if let Some(interval) = rule.as_any().downcast_ref::<ContinuousInterval>() {
                RuleValueSnapshot::Continuous(
                    interval.low.to_bits(),
                    interval.high.to_bits(),
                    interval.lower_closed,
                    interval.upper_closed,
                    interval.domain.0.to_bits(),
                    interval.domain.1.to_bits(),
                    interval.accept_none,
                )
            } else if let Some(rule) = rule.as_any().downcast_ref::<BelongsTo>() {
                let mut accepted = rule.values.iter().copied().collect::<Vec<_>>();
                accepted.sort_unstable();
                RuleValueSnapshot::Categorical(
                    accepted,
                    rule.domain.as_ref().clone(),
                    rule.domain_names.as_ref().clone(),
                    rule.accept_none,
                )
            } else if let Some(interval) = rule.as_any().downcast_ref::<IntegerInterval>() {
                RuleValueSnapshot::Integer(
                    interval.low,
                    interval.high,
                    interval.domain.0,
                    interval.domain.1,
                    interval.accept_none,
                )
            } else if let Some(interval) =
                rule.as_any().downcast_ref::<QuantizedContinuousInterval>()
            {
                RuleValueSnapshot::Quantized(
                    interval.low_idx,
                    interval.high_idx,
                    interval.lower_closed,
                    interval.upper_closed,
                    interval.resolution.to_bits(),
                    interval.domain.0,
                    interval.domain.1,
                    interval.accept_none,
                )
            } else {
                panic!("fixture contains an unsupported target rule: {rule:?}")
            };
            (name.clone(), value)
        })
        .collect::<Vec<_>>();
    rules.sort_by(|left, right| left.0.cmp(&right.0));
    CellValueSnapshot {
        mass: cell.mass.to_bits(),
        rules,
    }
}

fn distribution_bytes(distributions: &[PiecewiseConstantDistribution]) -> Vec<u8> {
    let snapshot = distributions
        .iter()
        .map(|distribution| {
            distribution
                .cells
                .iter()
                .map(conditioned_cell_snapshot)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    bincode::serialize(&snapshot).unwrap()
}

fn assert_leaf_info_parity(tree: &Tree, compact: &PartitionTreePredictor) {
    let expected = tree.leaf_info();
    let actual = compact.leaf_info().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.index, expected.index);
        assert_eq!(actual.depth, expected.depth);
        assert_eq!(actual.w_xy.to_bits(), expected.w_xy.to_bits());
        assert_eq!(actual.w_x.to_bits(), expected.w_x.to_bits());
        assert_eq!(actual.w_y.to_bits(), expected.w_y.to_bits());
        assert_eq!(
            actual.conditional_density.to_bits(),
            expected.conditional_density.to_bits()
        );
        assert_eq!(
            actual.target_volume.to_bits(),
            expected.target_volume.to_bits()
        );
    }
}

fn assert_partition_predictor_parity(
    tree: &Tree,
    dataset: &dyn DatasetView,
    schema: PredictionSchema,
) {
    let predictor = PartitionTreePredictor::try_from_tree(tree, schema.clone()).unwrap();
    assert_eq!(
        predictor.predict_leaves_x(dataset).unwrap(),
        tree.predict_leaves_x(dataset)
    );
    assert_eq!(
        predictor.apply_x(dataset).unwrap(),
        tree.predict_leaves_x(dataset)
    );
    assert_eq!(
        predictor.predict_leaves_xy(dataset).unwrap(),
        tree.predict_leaves_xy(dataset)
    );
    assert_eq!(
        predictor.apply_xy(dataset).unwrap(),
        tree.predict_leaves_xy(dataset)
    );
    assert_eq!(
        distribution_bytes(&predictor.predict_distributions(dataset).unwrap()),
        distribution_bytes(&tree.predict_distributions(dataset)),
    );
    assert_eq!(
        predictor.predict_mean_vectors(dataset).unwrap(),
        tree.predict_mean_vectors(dataset)
    );
    assert_eq!(predictor.target_schema(), tree.target_schema());
    assert_leaf_info_parity(tree, &predictor);
    for (node_id, node) in tree
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| node.is_leaf)
    {
        let leaf = predictor
            .tree()
            .leaf_payload(u32::try_from(node_id).unwrap())
            .unwrap();
        assert_eq!(
            leaf.conditional_density().unwrap().to_bits(),
            node.conditional_density().to_bits()
        );
        assert_eq!(
            leaf.balanced_weight().to_bits(),
            node.balanced_weight().to_bits()
        );
    }
    let expected_paths = tree
        .leaves
        .iter()
        .map(|node_id| {
            let rules = schema
                .axes()
                .iter()
                .enumerate()
                .filter_map(|(axis_id, axis)| {
                    tree.nodes[*node_id].cell.get_rule(&axis.name).map(|rule| {
                        Ok((
                            AxisId::try_from(axis_id).unwrap(),
                            CompactRule::try_from_dyn_rule(rule)?,
                        ))
                    })
                })
                .collect::<Result<Vec<_>, SaveError>>()?;
            Ok((u32::try_from(*node_id).unwrap(), rules.into_boxed_slice()))
        })
        .collect::<Result<Vec<_>, SaveError>>()
        .unwrap();
    assert_eq!(predictor.leaf_path_constraints().unwrap(), expected_paths);

    let diagnostics = PartitionTreeDiagnostics::try_from_tree(tree, &schema).unwrap();
    assert_eq!(
        diagnostics.feature_importances(&schema, false),
        tree.feature_importances(false)
    );
    assert_eq!(
        diagnostics.feature_importances(&schema, true),
        tree.feature_importances(true)
    );
    assert!(
        diagnostics
            .feature_importances
            .raw()
            .windows(2)
            .all(|pair| pair[0].0 < pair[1].0)
    );

    let research = PartitionResearchDiagnostics::try_from_tree(tree, &predictor).unwrap();
    assert_eq!(research.nodes().len(), tree.nodes.len());
    assert_eq!(research.split_history().len(), tree.split_history.len());
    let gains = tree
        .split_history
        .iter()
        .map(|split| (split.parent_index, split.gain))
        .collect::<HashMap<_, _>>();
    for (node_id, (actual, expected)) in research.nodes().iter().zip(&tree.nodes).enumerate() {
        assert_eq!(usize::try_from(actual.node_id).unwrap(), node_id);
        assert_eq!(usize::try_from(actual.depth).unwrap(), expected.depth);
        assert_eq!(
            actual.parent.map(|id| usize::try_from(id).unwrap()),
            expected.parent
        );
        assert_eq!(actual.w_xy.to_bits(), expected.w_xy.to_bits());
        assert_eq!(actual.w_x.to_bits(), expected.w_x.to_bits());
        assert_eq!(actual.w_y.to_bits(), expected.w_y.to_bits());
        assert_eq!(
            actual.gain.map(f64::to_bits),
            gains.get(&node_id).map(|gain| gain.to_bits())
        );
        assert_eq!(
            actual.split_axis,
            expected
                .split_col
                .as_deref()
                .map(|name| schema.axis_id(name).unwrap())
        );
        let expected_path = schema
            .axes()
            .iter()
            .enumerate()
            .filter_map(|(axis_id, axis)| {
                expected.cell.get_rule(&axis.name).map(|rule| {
                    (
                        AxisId::try_from(axis_id).unwrap(),
                        CompactRule::try_from_dyn_rule(rule).unwrap(),
                    )
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(actual.path_constraints(), expected_path);
    }
    for (actual, expected) in research.split_history().iter().zip(&tree.split_history) {
        assert_eq!(actual.parent_index, expected.parent_index);
        assert_eq!(actual.col_name, expected.col_name);
        assert_eq!(actual.split_kind, expected.split_kind);
        assert_eq!(actual.gain.to_bits(), expected.gain.to_bits());
        assert_eq!(actual.left_child_index, expected.left_child_index);
        assert_eq!(actual.right_child_index, expected.right_child_index);
    }
}

#[test]
fn continuous_builder_predictor_preserves_distribution_mean_apply_schema_and_diagnostics() {
    let (tree, frame, schema) = built_continuous_tree_fixture();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    assert_partition_predictor_parity(&tree, &dataset, schema);
}

#[test]
fn categorical_builder_predictor_preserves_distribution_mean_apply_schema_and_diagnostics() {
    let (tree, dataset, schema) = built_categorical_tree_fixture();
    assert_partition_predictor_parity(&tree, &dataset, schema);
}

#[test]
fn predictor_root_rules_preserve_unsplit_continuous_and_gapped_categorical_axes() {
    let unused_category = (
        "unused_category".to_owned(),
        string_dictionary(&["a", "b", "c", "d", "e"], &["a", "c", "e", "a", "c", "e"]),
    );
    let frame = PTFrame::from_columns([
        (
            "unused_continuous".to_owned(),
            Arc::new(Float64Array::from(vec![3.5_f64; 6])) as ArrayRef,
        ),
        unused_category.into(),
        (
            target_name("y"),
            Arc::new(Float64Array::from(vec![0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0])) as ArrayRef,
        ),
    ])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let schema =
        PredictionSchema::from_training(&dataset, &HashMap::new(), &HashMap::new()).unwrap();
    let tree = TreeBuilder::new(
        permissive_builder_config(1),
        Box::new(ConditionalLogLoss),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap()
    .build(&dataset);
    assert!(tree.split_history.is_empty());

    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema.clone()).unwrap();
    let expected_root = schema
        .axes()
        .iter()
        .enumerate()
        .map(|(axis_id, axis)| {
            (
                AxisId::try_from(axis_id).unwrap(),
                CompactRule::try_from_dyn_rule(tree.root().cell.get_rule(&axis.name).unwrap())
                    .unwrap(),
            )
        })
        .collect::<Vec<_>>();

    assert_eq!(predictor.root_rules(), expected_root);
    assert_eq!(
        predictor.leaf_path_constraints().unwrap(),
        vec![(0, expected_root.into_boxed_slice())]
    );
}

#[test]
fn gapped_categorical_point_predictions_match_builder_domain_order_for_tree_and_forest() {
    let target = (
        target_name("class").to_owned(),
        string_dictionary(&["a", "b", "c", "d", "e"], &["a", "c", "e", "a", "c", "e"]),
    );
    let frame = PTFrame::from_columns([
        (
            "x".to_owned(),
            Arc::new(Float64Array::from(vec![0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0])) as ArrayRef,
        ),
        target.into(),
    ])
    .unwrap();
    let category_labels = HashMap::from([(
        target_name("class"),
        ["a", "b", "c", "d", "e"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>(),
    )]);
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let schema =
        PredictionSchema::from_training(&dataset, &HashMap::new(), &category_labels).unwrap();
    assert_eq!(
        schema.axes()[1].categories.as_ref(),
        ["a", "b", "c", "d", "e"]
    );
    let tree = TreeBuilder::new(
        TreeBuilderConfig {
            reference: partition_tree::ReferenceMeasure::Empirical,
            ..permissive_builder_config(1)
        },
        Box::new(BalancedLogLoss),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap()
    .build(&dataset);
    let root_domain = tree
        .root()
        .cell
        .get_rule(&target_name("class"))
        .unwrap()
        .as_any()
        .downcast_ref::<BelongsTo>()
        .unwrap()
        .domain
        .as_ref();
    assert_eq!(root_domain, &[0, 2, 4]);
    let builder_prediction = tree.predict_mean(&dataset);
    assert_eq!(
        builder_prediction
            .batch()
            .column_by_name(&target_name("class"))
            .unwrap()
            .as_string::<i32>()
            .iter()
            .next()
            .flatten(),
        Some("e")
    );

    let member =
        PartitionTreeFittedState::try_from_tree_with_shared_schema(&tree, Arc::new(schema.clone()))
            .unwrap();
    let fitted_tree = PartitionTree::try_from_parts(
        PartitionTree::with_defaults().params().clone(),
        Some(member.clone()),
        &LoadOptions::default(),
    )
    .unwrap();
    let forest_state = PartitionForestFittedState::try_from_parts(
        schema,
        vec![member.clone(), member.clone(), member],
        &LoadOptions::default(),
    )
    .unwrap();
    let mut forest_params = PartitionForest::with_defaults().params().clone();
    forest_params.n_estimators = 3;
    let fitted_forest =
        PartitionForest::try_from_parts(forest_params, Some(forest_state), &LoadOptions::default())
            .unwrap();
    let x = frame.select(&["x"]).unwrap();

    for predictions in [
        fitted_tree.predict(&x).unwrap(),
        fitted_forest.predict(&x).unwrap(),
    ] {
        let values = predictions
            .batch()
            .column_by_name("class")
            .unwrap()
            .as_string::<i32>();
        assert!(values.into_iter().all(|value| value == Some("e")));
    }

    for distributions in [
        fitted_tree.predict_proba(&x).unwrap(),
        fitted_forest.predict_proba(&x).unwrap(),
    ] {
        for distribution in distributions {
            assert_eq!(
                distribution.categorical_domain_names(&target_name("class")),
                Some(vec!["a".to_string(), "c".to_string(), "e".to_string()])
            );
            assert_eq!(
                distribution
                    .category_probabilities()
                    .get(&target_name("class"))
                    .unwrap(),
                &vec![1.0 / 3.0; 3]
            );
        }
    }
}

#[test]
fn late_multi_target_categorical_predictions_keep_gapped_domains_and_target_order() {
    let alpha = (
        target_name("alpha").to_owned(),
        string_dictionary(
            &["a", "b", "c", "d", "e", "f"],
            &["b", "d", "f", "b", "d", "f"],
        ),
    );
    let zeta = (
        target_name("zeta").to_owned(),
        string_dictionary(&["u", "v", "w", "x", "y"], &["u", "w", "y", "u", "w", "y"]),
    );
    let frame = PTFrame::from_columns([
        (
            "feature_0".to_owned(),
            Arc::new(Float64Array::from(vec![0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0])) as ArrayRef,
        ),
        (
            "feature_1".to_owned(),
            Arc::new(Int64Array::from(vec![5_i64, 4, 3, 2, 1, 0])) as ArrayRef,
        ),
        (
            "feature_2".to_owned(),
            Arc::new(Float64Array::from(vec![1.0_f64; 6])) as ArrayRef,
        ),
        (
            "feature_3".to_owned(),
            Arc::new(Int64Array::from(vec![2_i64; 6])) as ArrayRef,
        ),
        alpha.into(),
        zeta.into(),
    ])
    .unwrap();
    let category_labels = HashMap::from([
        (
            target_name("alpha"),
            ["a", "b", "c", "d", "e", "f"]
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>(),
        ),
        (
            target_name("zeta"),
            ["u", "v", "w", "x", "y"]
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>(),
        ),
    ]);
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let schema =
        PredictionSchema::from_training(&dataset, &HashMap::new(), &category_labels).unwrap();
    assert_eq!(schema.axes()[4].name, target_name("alpha"));
    assert_eq!(schema.axes()[5].name, target_name("zeta"));
    let tree = TreeBuilder::new(
        TreeBuilderConfig {
            reference: partition_tree::ReferenceMeasure::Empirical,
            ..permissive_builder_config(1)
        },
        Box::new(BalancedLogLoss),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap()
    .build(&dataset);
    for (target, expected_domain) in [
        (target_name("alpha").as_str(), &[1_usize, 3, 5][..]),
        (target_name("zeta").as_str(), &[0_usize, 2, 4][..]),
    ] {
        let domain = tree
            .root()
            .cell
            .get_rule(target)
            .unwrap()
            .as_any()
            .downcast_ref::<BelongsTo>()
            .unwrap()
            .domain
            .as_ref();
        assert_eq!(domain, expected_domain);
    }
    let builder_prediction = tree.predict_mean(&dataset);
    assert_eq!(
        builder_prediction
            .batch()
            .column_by_name(&target_name("alpha"))
            .unwrap()
            .as_string::<i32>()
            .iter()
            .next()
            .flatten(),
        Some("f")
    );
    assert_eq!(
        builder_prediction
            .batch()
            .column_by_name(&target_name("zeta"))
            .unwrap()
            .as_string::<i32>()
            .iter()
            .next()
            .flatten(),
        Some("y")
    );

    let member =
        PartitionTreeFittedState::try_from_tree_with_shared_schema(&tree, Arc::new(schema.clone()))
            .unwrap();
    let fitted_tree = PartitionTree::try_from_parts(
        PartitionTree::with_defaults().params().clone(),
        Some(member.clone()),
        &LoadOptions::default(),
    )
    .unwrap();
    let forest_state = PartitionForestFittedState::try_from_parts(
        schema,
        vec![member.clone(), member.clone(), member],
        &LoadOptions::default(),
    )
    .unwrap();
    let mut forest_params = PartitionForest::with_defaults().params().clone();
    forest_params.n_estimators = 3;
    let fitted_forest =
        PartitionForest::try_from_parts(forest_params, Some(forest_state), &LoadOptions::default())
            .unwrap();
    let x = frame
        .select(&["feature_0", "feature_1", "feature_2", "feature_3"])
        .unwrap();

    for predictions in [
        fitted_tree.predict(&x).unwrap(),
        fitted_forest.predict(&x).unwrap(),
    ] {
        assert_eq!(
            predictions.column_names().collect::<Vec<_>>(),
            &["alpha", "zeta"]
        );
        assert!(
            predictions
                .batch()
                .column_by_name("alpha")
                .unwrap()
                .as_string::<i32>()
                .into_iter()
                .all(|value| value == Some("f"))
        );
        assert!(
            predictions
                .batch()
                .column_by_name("zeta")
                .unwrap()
                .as_string::<i32>()
                .into_iter()
                .all(|value| value == Some("y"))
        );
    }

    for distributions in [
        fitted_tree.predict_proba(&x).unwrap(),
        fitted_forest.predict_proba(&x).unwrap(),
    ] {
        for distribution in distributions {
            assert_eq!(
                distribution.categorical_domain_names(&target_name("alpha")),
                Some(vec!["b".to_string(), "d".to_string(), "f".to_string()])
            );
            assert_eq!(
                distribution.categorical_domain_names(&target_name("zeta")),
                Some(vec!["u".to_string(), "w".to_string(), "y".to_string()])
            );
            assert_eq!(
                distribution
                    .category_probabilities()
                    .get(&target_name("alpha"))
                    .unwrap(),
                &vec![1.0 / 3.0; 3]
            );
            assert_eq!(
                distribution
                    .category_probabilities()
                    .get(&target_name("zeta"))
                    .unwrap(),
                &vec![1.0 / 3.0; 3]
            );
        }
    }
}

#[test]
fn predictor_checked_constructor_rejects_noncanonical_or_partial_root_rules_without_unwinding() {
    let (tree, _, schema) = built_continuous_tree_fixture();
    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema).unwrap();

    for root_rules in [
        Vec::new(),
        {
            let mut rules = predictor.root_rules().to_vec();
            rules.swap(0, 1);
            rules
        },
        {
            let mut rules = predictor.root_rules().to_vec();
            let CompactRule::Continuous {
                high, upper_closed, ..
            } = &mut rules[0].1
            else {
                unreachable!()
            };
            *high = high.midpoint(0.0);
            *upper_closed = false;
            rules
        },
    ] {
        let result = catch_unwind(AssertUnwindSafe(|| {
            PartitionTreePredictor::try_from_parts(
                predictor.schema().clone(),
                root_rules,
                predictor.tree().clone(),
                &LoadOptions::default(),
            )
        }));
        assert!(result.is_ok());
        assert!(result.unwrap().is_err());
    }
}

#[test]
fn outcome_region_requires_every_target_axis_in_schema_order() {
    let schema = PredictionSchema::try_from_axes(
        vec![
            AxisSpec {
                name: "feature".into(),
                role: AxisRole::Feature,
                dtype: LogicalDType::Continuous,
                categories: Box::new([]),
            },
            AxisSpec {
                name: target_name("one").into(),
                role: AxisRole::Target,
                dtype: LogicalDType::Continuous,
                categories: Box::new([]),
            },
            AxisSpec {
                name: target_name("two").into(),
                role: AxisRole::Target,
                dtype: LogicalDType::Continuous,
                categories: Box::new([]),
            },
        ],
        &LoadOptions::default(),
    )
    .unwrap();
    let target_rule = || CompactRule::Continuous {
        low: 0.0,
        high: 1.0,
        lower_closed: true,
        upper_closed: true,
        domain_low: 0.0,
        domain_high: 1.0,
        accept_none: true,
    };

    assert!(OutcomeRegion::try_from_parts(Vec::new(), &schema).is_err());
    assert!(OutcomeRegion::try_from_parts(vec![(1, target_rule())], &schema).is_err());
    assert!(
        OutcomeRegion::try_from_parts(vec![(1, target_rule()), (2, target_rule())], &schema)
            .is_ok()
    );
}

#[test]
fn predictor_rejects_leaf_outcomes_that_contradict_propagated_target_paths_without_unwinding() {
    let (tree, _, schema) = built_continuous_tree_fixture();
    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema.clone()).unwrap();
    let target_axis = schema.axis_id(&target_name("y")).unwrap();
    let root_target = predictor.root_rules()[usize::try_from(target_axis).unwrap()]
        .1
        .clone();
    let mut payloads = predictor.tree().leaf_payloads().to_vec();
    let changed = payloads
        .iter_mut()
        .find(|leaf| leaf.outcome.rules()[0].1 != root_target)
        .unwrap();
    changed.outcome =
        OutcomeRegion::try_from_parts(vec![(target_axis, root_target)], &schema).unwrap();
    let compact = CompactTree::try_from_parts(
        predictor.tree().nodes().to_vec(),
        payloads,
        &schema,
        &LoadOptions::default(),
    )
    .unwrap();

    let result = catch_unwind(AssertUnwindSafe(|| {
        PartitionTreePredictor::try_from_parts(
            schema,
            predictor.root_rules().to_vec(),
            compact,
            &LoadOptions::default(),
        )
    }));
    assert!(result.is_ok());
    assert!(result.unwrap().is_err());
}

#[test]
fn builder_conversion_rejects_a_leaf_missing_any_target_rule() {
    let (mut tree, _, schema) = built_continuous_tree_fixture();
    let leaf_id = tree.leaves[0];
    tree.nodes[leaf_id].cell.rules.remove(&target_name("y"));

    assert!(PartitionTreePredictor::try_from_tree(&tree, schema).is_err());
}

#[test]
fn predictor_conversion_rejects_an_empty_builder_tree_without_unwinding() {
    let (_, schema) = continuous_training();
    let malformed = Tree {
        nodes: Vec::new(),
        leaves: Vec::new(),
        split_history: Vec::new(),
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        PartitionTreePredictor::try_from_tree(&malformed, schema)
    }));
    assert!(result.is_ok());
    assert!(result.unwrap().is_err());
}

fn assert_research_parts_rejected(
    nodes: Vec<ResearchNode>,
    history: Vec<SplitRecord>,
    predictor: &PartitionTreePredictor,
) {
    let result = catch_unwind(AssertUnwindSafe(|| {
        PartitionResearchDiagnostics::try_from_parts(
            nodes,
            history,
            predictor,
            &LoadOptions::default(),
        )
    }));
    assert!(result.is_ok());
    assert!(result.unwrap().is_err());
}

#[test]
fn research_diagnostics_reject_fabricated_topology_and_history_incoherence() {
    let (tree, _, schema) = built_continuous_tree_fixture();
    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema).unwrap();
    let research = PartitionResearchDiagnostics::try_from_tree(&tree, &predictor).unwrap();
    let baseline_nodes = research.nodes().to_vec();
    let baseline_history = research.split_history().to_vec();

    assert_research_parts_rejected(Vec::new(), Vec::new(), &predictor);

    let mut cyclic = baseline_nodes.clone();
    cyclic[1].parent = Some(1);
    assert_research_parts_rejected(cyclic, baseline_history.clone(), &predictor);

    let mut wrong_depth = baseline_nodes.clone();
    wrong_depth[1].depth += 1;
    assert_research_parts_rejected(wrong_depth, baseline_history.clone(), &predictor);

    let split_node = baseline_nodes
        .iter()
        .position(|node| node.split_axis.is_some())
        .unwrap();
    let old_axis = baseline_nodes[split_node].split_axis.unwrap();
    let other_axis = predictor
        .schema()
        .axes()
        .iter()
        .enumerate()
        .map(|(axis, _)| AxisId::try_from(axis).unwrap())
        .find(|axis| *axis != old_axis)
        .unwrap();
    let mut wrong_axis = baseline_nodes.clone();
    wrong_axis[split_node].split_axis = Some(other_axis);
    assert_research_parts_rejected(wrong_axis, baseline_history.clone(), &predictor);

    let mut wrong_kind = baseline_history.clone();
    wrong_kind[0].split_kind = match wrong_kind[0].split_kind {
        SplitKind::XSplit => SplitKind::YSplit,
        SplitKind::YSplit => SplitKind::XSplit,
    };
    assert_research_parts_rejected(baseline_nodes.clone(), wrong_kind, &predictor);

    let mut wrong_gain = baseline_history.clone();
    wrong_gain[0].gain += 1.0;
    assert_research_parts_rejected(baseline_nodes.clone(), wrong_gain, &predictor);

    let mut wrong_children = baseline_history.clone();
    let left = wrong_children[0].left_child_index;
    wrong_children[0].left_child_index = wrong_children[0].right_child_index;
    wrong_children[0].right_child_index = left;
    assert_research_parts_rejected(baseline_nodes.clone(), wrong_children, &predictor);

    let mut wrong_order = baseline_history.clone();
    wrong_order.reverse();
    assert_research_parts_rejected(baseline_nodes.clone(), wrong_order, &predictor);

    let path_node = baseline_nodes
        .iter()
        .position(|node| node.parent.is_some())
        .unwrap();
    let mut wrong_path = baseline_nodes[path_node].path_constraints().to_vec();
    let changed_axis = usize::try_from(baseline_nodes[path_node].split_axis.unwrap_or(0)).unwrap();
    wrong_path[changed_axis].1 = predictor.root_rules()[changed_axis].1.clone();
    let old = &baseline_nodes[path_node];
    let replacement = ResearchNode::try_new(
        old.node_id,
        old.depth,
        old.parent,
        old.split_axis,
        old.w_xy,
        old.w_x,
        old.w_y,
        old.gain,
        wrong_path,
        predictor.schema(),
    )
    .unwrap();
    let mut path_nodes = baseline_nodes;
    path_nodes[path_node] = replacement;
    assert_research_parts_rejected(path_nodes, baseline_history, &predictor);
}

#[test]
fn research_diagnostics_reject_internal_mass_incoherence_for_x_and_y_splits() {
    let (tree, _, schema) = built_continuous_tree_fixture();
    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema).unwrap();
    let research = PartitionResearchDiagnostics::try_from_tree(&tree, &predictor).unwrap();
    let baseline_nodes = research.nodes().to_vec();
    let history = research.split_history().to_vec();

    assert!(
        PartitionResearchDiagnostics::try_from_parts(
            baseline_nodes.clone(),
            history.clone(),
            &predictor,
            &LoadOptions::default(),
        )
        .is_ok()
    );
    assert!(history.iter().any(|record| record.parent_index == 0));
    assert!(
        history
            .iter()
            .any(|record| record.parent_index > 0 && record.split_kind == SplitKind::XSplit)
    );
    assert!(
        history
            .iter()
            .any(|record| record.parent_index > 0 && record.split_kind == SplitKind::YSplit)
    );

    // The default 10,000,000-term forward-error bound is about 7.11e-8
    // at this fixture's root mass of 16. Bracket that boundary directly.
    const WITHIN_DEFAULT_SUM_BOUND: f64 = 5e-8;
    const JUST_ABOVE_DEFAULT_SUM_BOUND: f64 = 1e-7;
    let mut within_tolerance = baseline_nodes.clone();
    within_tolerance[0].w_xy += WITHIN_DEFAULT_SUM_BOUND;
    within_tolerance[0].w_x += WITHIN_DEFAULT_SUM_BOUND;
    within_tolerance[0].w_y += WITHIN_DEFAULT_SUM_BOUND;
    assert!(
        PartitionResearchDiagnostics::try_from_parts(
            within_tolerance,
            history.clone(),
            &predictor,
            &LoadOptions::default(),
        )
        .is_ok()
    );

    for record in &history {
        let mut wrong_joint = baseline_nodes.clone();
        wrong_joint[record.parent_index].w_xy += JUST_ABOVE_DEFAULT_SUM_BOUND;
        assert_research_parts_rejected(wrong_joint, history.clone(), &predictor);

        let mut wrong_partitioned_marginal = baseline_nodes.clone();
        let mut wrong_inherited_marginal = baseline_nodes.clone();
        match record.split_kind {
            SplitKind::XSplit => {
                wrong_partitioned_marginal[record.parent_index].w_x += JUST_ABOVE_DEFAULT_SUM_BOUND;
                wrong_inherited_marginal[record.parent_index].w_y += JUST_ABOVE_DEFAULT_SUM_BOUND;
            }
            SplitKind::YSplit => {
                wrong_partitioned_marginal[record.parent_index].w_y += JUST_ABOVE_DEFAULT_SUM_BOUND;
                wrong_inherited_marginal[record.parent_index].w_x += JUST_ABOVE_DEFAULT_SUM_BOUND;
            }
        }
        assert_research_parts_rejected(wrong_partitioned_marginal, history.clone(), &predictor);
        assert_research_parts_rejected(wrong_inherited_marginal, history.clone(), &predictor);
    }
}

#[test]
fn research_diagnostics_accept_large_weighted_builder_summation_drift() {
    const ROWS: usize = 100_000;
    const X_PATTERN: [f64; 16] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    const Y_PATTERN: [f64; 16] = [
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 9.0, 9.2, 0.0, 0.2, 9.0, 9.1, 9.2, 9.3, 9.4, 9.5,
    ];
    let x = (0..ROWS)
        .map(|row| X_PATTERN[row % X_PATTERN.len()])
        .collect::<Vec<_>>();
    let y = (0..ROWS)
        .map(|row| Y_PATTERN[row % Y_PATTERN.len()])
        .collect::<Vec<_>>();
    let frame = PTFrame::from_columns([
        ("x".to_owned(), Arc::new(Float64Array::from(x)) as ArrayRef),
        (
            target_name("y"),
            Arc::new(Float64Array::from(y)) as ArrayRef,
        ),
    ])
    .unwrap();
    let weights = vec![0.1; ROWS];
    let training = NativeDataset::presorted(&frame, &Default::default())
        .unwrap()
        .with_measure_weights([Some(weights.clone()), Some(weights.clone()), Some(weights)])
        .unwrap();
    let schema =
        PredictionSchema::from_training(&training, &HashMap::new(), &HashMap::new()).unwrap();
    let tree = TreeBuilder::new(
        permissive_builder_config(6),
        Box::new(ConditionalLogLoss),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap()
    .build(&training);
    assert!(
        tree.split_history
            .iter()
            .any(|split| split.split_kind == SplitKind::XSplit)
    );
    assert!(
        tree.split_history
            .iter()
            .any(|split| split.split_kind == SplitKind::YSplit)
    );

    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema).unwrap();
    let diagnostics = PartitionResearchDiagnostics::try_from_tree(&tree, &predictor);
    assert!(
        diagnostics.is_ok(),
        "valid weighted builder diagnostics were rejected: {diagnostics:?}"
    );
}

#[test]
fn checked_partition_load_bounds_before_derived_path_work_without_unwinding() {
    let (tree, _, schema) = built_continuous_tree_fixture();
    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema).unwrap();
    let research = PartitionResearchDiagnostics::try_from_tree(&tree, &predictor).unwrap();
    let mut too_small = LoadOptions::default();
    too_small.max_nodes = u32::try_from(predictor.tree().nodes().len() - 1).unwrap();

    let predictor_result = catch_unwind(AssertUnwindSafe(|| {
        PartitionTreePredictor::try_from_parts(
            predictor.schema().clone(),
            Vec::new(),
            predictor.tree().clone(),
            &too_small,
        )
    }));
    assert!(predictor_result.is_ok());
    assert!(matches!(
        predictor_result.unwrap(),
        Err(LoadError::SizeLimitExceeded { .. })
    ));

    let research_result = catch_unwind(AssertUnwindSafe(|| {
        PartitionResearchDiagnostics::try_from_parts(
            research.nodes().to_vec(),
            research.split_history().to_vec(),
            &predictor,
            &too_small,
        )
    }));
    assert!(research_result.is_ok());
    assert!(matches!(
        research_result.unwrap(),
        Err(LoadError::SizeLimitExceeded { .. })
    ));
}

#[test]
fn checked_partition_load_accounts_validation_scratch_without_unwinding() {
    let (tree, _, schema) = built_continuous_tree_fixture();
    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema).unwrap();
    let research = PartitionResearchDiagnostics::try_from_tree(&tree, &predictor).unwrap();
    let mut no_scratch = LoadOptions::default();
    no_scratch.max_allocated_bytes = 1;

    let predictor_result = catch_unwind(AssertUnwindSafe(|| {
        PartitionTreePredictor::try_from_parts(
            predictor.schema().clone(),
            predictor.root_rules().to_vec(),
            predictor.tree().clone(),
            &no_scratch,
        )
    }));
    assert!(predictor_result.is_ok());
    assert!(matches!(
        predictor_result.unwrap(),
        Err(LoadError::SizeLimitExceeded { .. })
    ));

    let research_result = catch_unwind(AssertUnwindSafe(|| {
        PartitionResearchDiagnostics::try_from_parts(
            research.nodes().to_vec(),
            research.split_history().to_vec(),
            &predictor,
            &no_scratch,
        )
    }));
    assert!(research_result.is_ok());
    assert!(matches!(
        research_result.unwrap(),
        Err(LoadError::SizeLimitExceeded { .. })
    ));
}

#[test]
fn checked_predictor_load_uses_one_bounded_path_instead_of_dense_node_paths() {
    const DEPTH: usize = 8;
    const FEATURE_AXES: usize = 256;
    let target_axis = u32::try_from(FEATURE_AXES).unwrap();
    let full_rule = || CompactRule::Continuous {
        low: 0.0,
        high: 1.0,
        lower_closed: true,
        upper_closed: true,
        domain_low: 0.0,
        domain_high: 1.0,
        accept_none: true,
    };
    let mut axes = (0..FEATURE_AXES)
        .map(|index| AxisSpec {
            name: format!("feature_{index}"),
            role: AxisRole::Feature,
            dtype: LogicalDType::Continuous,
            categories: Box::new([]),
        })
        .collect::<Vec<_>>();
    axes.push(AxisSpec {
        name: target_name("y").into(),
        role: AxisRole::Target,
        dtype: LogicalDType::Continuous,
        categories: Box::new([]),
    });
    let schema = PredictionSchema::try_from_axes(axes, &LoadOptions::default()).unwrap();
    let root_rules = (0..=FEATURE_AXES)
        .map(|axis| (u32::try_from(axis).unwrap(), full_rule()))
        .collect::<Vec<_>>();

    let split_count = (1_usize << DEPTH) - 1;
    let node_count = (1_usize << (DEPTH + 1)) - 1;
    let mut nodes = Vec::with_capacity(node_count);
    let mut payloads = Vec::with_capacity(node_count - split_count);
    for node_id in 0..node_count {
        if node_id < split_count {
            let depth = usize::try_from((node_id + 1).ilog2()).unwrap();
            nodes.push(CompactNode::Split {
                axis: u32::try_from(depth).unwrap(),
                rule: CompactRule::Continuous {
                    low: 0.0,
                    high: 0.5,
                    lower_closed: true,
                    upper_closed: false,
                    domain_low: 0.0,
                    domain_high: 1.0,
                    accept_none: true,
                },
                left: u32::try_from(2 * node_id + 1).unwrap(),
                right: u32::try_from(2 * node_id + 2).unwrap(),
            });
        } else {
            let payload = u32::try_from(payloads.len()).unwrap();
            nodes.push(CompactNode::Leaf { payload });
            payloads.push(
                PartitionLeaf::try_new(
                    OutcomeRegion::try_from_parts(vec![(target_axis, full_rule())], &schema)
                        .unwrap(),
                    1.0,
                    1.0,
                    1.0,
                )
                .unwrap(),
            );
        }
    }
    let compact =
        CompactTree::try_from_parts(nodes, payloads, &schema, &LoadOptions::default()).unwrap();
    let dense_path_bytes = u64::try_from(node_count)
        .unwrap()
        .saturating_mul(u64::try_from(schema.axes().len()).unwrap())
        .saturating_mul(u64::try_from(std::mem::size_of::<CompactRule>()).unwrap());
    let mut bounded = LoadOptions::default();
    bounded.max_allocated_bytes = dense_path_bytes / 8;
    assert!(bounded.max_allocated_bytes < dense_path_bytes);

    let result = catch_unwind(AssertUnwindSafe(|| {
        PartitionTreePredictor::try_from_parts(schema, root_rules, compact, &bounded)
    }));
    assert!(result.is_ok());
    assert!(result.unwrap().is_ok());
}

#[test]
fn compact_partition_predictor_preserves_missing_columns_and_null_routing() {
    let (tree, _, schema) = built_continuous_tree_fixture();
    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema).unwrap();

    let target_only = PTFrame::from_columns([(
        target_name("y"),
        Arc::new(Float64Array::from(vec![Some(0.2_f64), None])) as ArrayRef,
    )])
    .unwrap();
    let missing_feature = NativeDataset::presorted(&target_only, &Default::default()).unwrap();
    assert_eq!(
        predictor.predict_leaves_xy(&missing_feature).unwrap(),
        tree.predict_leaves_xy(&missing_feature)
    );

    let nulls = PTFrame::from_columns([
        (
            "x".to_owned(),
            Arc::new(Float64Array::from(vec![None::<f64>])) as ArrayRef,
        ),
        (
            target_name("y"),
            Arc::new(Float64Array::from(vec![None::<f64>])) as ArrayRef,
        ),
    ])
    .unwrap();
    let null_dataset = NativeDataset::presorted(&nulls, &Default::default()).unwrap();
    assert_eq!(
        predictor.predict_leaves_x(&null_dataset).unwrap(),
        tree.predict_leaves_x(&null_dataset)
    );
    assert_eq!(
        predictor.predict_leaves_xy(&null_dataset).unwrap(),
        tree.predict_leaves_xy(&null_dataset)
    );
    assert_eq!(
        distribution_bytes(&predictor.predict_distributions(&null_dataset).unwrap()),
        distribution_bytes(&tree.predict_distributions(&null_dataset))
    );
}

#[test]
fn compact_partition_runtime_constructors_reject_invalid_numeric_and_ordered_state() {
    let (_, frame, schema) = built_continuous_tree_fixture();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let tree = TreeBuilder::new(
        permissive_builder_config(2),
        Box::new(ConditionalLogLoss),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap()
    .build(&dataset);
    let outcome = OutcomeRegion::try_from_cell(&tree.nodes[tree.leaves[0]].cell, &schema).unwrap();

    assert!(PartitionLeaf::try_new(outcome.clone(), f64::NAN, 1.0, 1.0).is_err());
    assert!(PartitionLeaf::try_new(outcome, 1.0, -1.0, 1.0).is_err());
    assert!(FeatureImportances::try_from_raw(vec![(1, 1.0), (0, 2.0)], &schema).is_err());
    assert!(FeatureImportances::try_from_raw(vec![(0, f64::INFINITY)], &schema).is_err());
    assert!(
        ResearchNode::try_new(
            0,
            0,
            None,
            None,
            1.0,
            1.0,
            1.0,
            Some(f64::NAN),
            Vec::new(),
            &schema,
        )
        .is_err()
    );

    let mut zero_nodes = LoadOptions::default();
    zero_nodes.max_nodes = 0;
    let predictor = PartitionTreePredictor::try_from_tree(&tree, schema).unwrap();
    assert!(
        PartitionTreePredictor::try_from_parts(
            predictor.schema().clone(),
            predictor.root_rules().to_vec(),
            predictor.tree().clone(),
            &zero_nodes,
        )
        .is_err()
    );
}

#[test]
fn builder_categorical_gapped_domain_converts_and_preserves_routing() {
    let labels = vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()];
    let training = CategoricalDataset::with_name_and_labels(
        &target_name("category"),
        vec![
            Some(0),
            Some(0),
            Some(0),
            Some(2),
            Some(2),
            Some(2),
            Some(4),
            Some(4),
            Some(4),
        ],
        labels.clone(),
    );
    let schema =
        PredictionSchema::from_training(&training, &HashMap::new(), &HashMap::new()).unwrap();
    let tree = TreeBuilder::new(
        TreeBuilderConfig {
            reference: partition_tree::ReferenceMeasure::Empirical,
            ..permissive_builder_config(5)
        },
        Box::new(BalancedLogLoss),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap()
    .build(&training);
    assert!(
        tree.split_history
            .iter()
            .any(|split| split.col_name == target_name("category")),
        "fixture must produce a categorical split: {:?}",
        tree.split_history
    );

    let compact = compact_from_builder(&tree, &schema);
    let (categorical_node_id, fitted_node) = tree
        .nodes
        .iter()
        .enumerate()
        .find(|(_, node)| node.split_col.as_deref() == Some(target_name("category").as_str()))
        .expect("builder categorical split must exist");
    let fitted_left_rule = tree.nodes[fitted_node.left_child.unwrap()]
        .cell
        .get_rule(&target_name("category"))
        .unwrap()
        .as_any()
        .downcast_ref::<BelongsTo>()
        .unwrap();
    let mut fitted_accepted = fitted_left_rule
        .values
        .iter()
        .map(|value| u32::try_from(*value).unwrap())
        .collect::<Vec<_>>();
    fitted_accepted.sort_unstable();
    let fitted_domain = fitted_left_rule
        .domain
        .iter()
        .map(|value| u32::try_from(*value).unwrap())
        .collect::<Vec<_>>();
    let categorical_rule = match &compact.nodes()[categorical_node_id] {
        CompactNode::Split {
            rule:
                CompactRule::Categorical {
                    accepted,
                    domain,
                    accept_none,
                },
            ..
        } => (accepted, domain, accept_none),
        other => panic!("builder categorical split did not convert: {other:?}"),
    };
    assert_eq!(categorical_rule.0.as_ref(), fitted_accepted);
    assert_eq!(categorical_rule.1.as_ref(), [0, 2, 4]);
    assert_eq!(categorical_rule.1.as_ref(), fitted_domain);
    assert_eq!(*categorical_rule.2, fitted_left_rule.accept_none);

    let query = CategoricalDataset::with_name_and_labels(
        &target_name("category"),
        vec![Some(0), Some(1), Some(2), Some(3), Some(4), None],
        labels,
    );
    assert_eq!(
        compact.predict_leaves_xy(&schema, &query).unwrap(),
        tree.predict_leaves_xy(&query)
    );
    assert_eq!(compact.nodes().len(), tree.nodes.len());
    assert_eq!(
        compact.leaf_payloads(),
        tree.leaves
            .iter()
            .map(|node| u32::try_from(*node).unwrap())
            .collect::<Vec<_>>()
    );
}

#[test]
fn builder_continuous_x_y_tree_conversion_preserves_boundaries_nulls_and_ids() {
    let frame = PTFrame::from_columns([
        (
            "x".to_owned(),
            Arc::new(Float64Array::from(vec![
                0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            ])) as ArrayRef,
        ),
        (
            target_name("y"),
            Arc::new(Float64Array::from(vec![
                0.0_f64, 0.1, 0.2, 0.3, 0.4, 0.5, 9.0, 9.2, 0.0, 0.2, 9.0, 9.1, 9.2, 9.3, 9.4, 9.5,
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    let training = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let schema =
        PredictionSchema::from_training(&training, &HashMap::new(), &HashMap::new()).unwrap();
    let tree = TreeBuilder::new(
        permissive_builder_config(6),
        Box::new(ConditionalLogLoss),
        Arc::new(DTypeRegistry::default()),
    )
    .unwrap()
    .build(&training);
    assert!(
        tree.split_history
            .iter()
            .any(|split| split.split_kind == SplitKind::XSplit),
        "fixture must produce an X split: {:?}",
        tree.split_history
    );
    assert!(
        tree.split_history
            .iter()
            .any(|split| split.split_kind == SplitKind::YSplit),
        "fixture must produce a Y split: {:?}",
        tree.split_history
    );

    let compact = compact_from_builder(&tree, &schema);
    for (node_id, node) in tree
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| !node.is_leaf)
    {
        let left = &tree.nodes[node.left_child.unwrap()];
        let split_col = node.split_col.as_deref().unwrap();
        let original = left
            .cell
            .get_rule(split_col)
            .unwrap()
            .as_any()
            .downcast_ref::<ContinuousInterval>()
            .unwrap();
        match &compact.nodes()[node_id] {
            CompactNode::Split {
                rule:
                    CompactRule::Continuous {
                        low,
                        high,
                        lower_closed,
                        upper_closed,
                        domain_low,
                        domain_high,
                        accept_none,
                    },
                ..
            } => {
                assert_eq!(low.to_bits(), original.low.to_bits());
                assert_eq!(high.to_bits(), original.high.to_bits());
                assert_eq!(*lower_closed, original.lower_closed);
                assert_eq!(*upper_closed, original.upper_closed);
                assert_eq!(domain_low.to_bits(), original.domain.0.to_bits());
                assert_eq!(domain_high.to_bits(), original.domain.1.to_bits());
                assert_eq!(*accept_none, original.accept_none);
            }
            other => panic!("node {node_id} lost its continuous rule: {other:?}"),
        }
    }

    let x_split = tree
        .split_history
        .iter()
        .find(|split| split.split_kind == SplitKind::XSplit)
        .unwrap();
    let x_boundary = tree.nodes[x_split.left_child_index]
        .cell
        .get_rule(&x_split.col_name)
        .unwrap()
        .as_any()
        .downcast_ref::<ContinuousInterval>()
        .unwrap()
        .high;
    let y_split = tree
        .split_history
        .iter()
        .find(|split| split.split_kind == SplitKind::YSplit)
        .unwrap();
    let y_boundary = tree.nodes[y_split.left_child_index]
        .cell
        .get_rule(&y_split.col_name)
        .unwrap()
        .as_any()
        .downcast_ref::<ContinuousInterval>()
        .unwrap()
        .high;
    let query_frame = PTFrame::from_columns([
        (
            "x".to_owned(),
            Arc::new(Float64Array::from(vec![Some(x_boundary), None])) as ArrayRef,
        ),
        (
            target_name("y"),
            Arc::new(Float64Array::from(vec![Some(y_boundary), None])) as ArrayRef,
        ),
    ])
    .unwrap();
    let query = NativeDataset::presorted(&query_frame, &Default::default()).unwrap();
    assert_eq!(
        compact.predict_leaves_x(&schema, &query).unwrap(),
        tree.predict_leaves_x(&query)
    );
    assert_eq!(
        compact.predict_leaves_xy(&schema, &query).unwrap(),
        tree.predict_leaves_xy(&query)
    );
    assert_eq!(compact.nodes().len(), tree.nodes.len());
    assert_eq!(
        compact.leaf_payloads(),
        tree.leaves
            .iter()
            .map(|node| u32::try_from(*node).unwrap())
            .collect::<Vec<_>>()
    );
}

#[test]
fn checked_schema_and_outcome_constructors_rebuild_valid_runtime_values() {
    let schema = PredictionSchema::try_from_axes(
        vec![
            AxisSpec {
                name: "x".into(),
                role: AxisRole::Feature,
                dtype: LogicalDType::Continuous,
                categories: Box::default(),
            },
            AxisSpec {
                name: target_name("class").into(),
                role: AxisRole::Target,
                dtype: LogicalDType::Categorical,
                categories: vec!["no".into(), "yes".into()].into_boxed_slice(),
            },
        ],
        &LoadOptions::default(),
    )
    .unwrap();
    let region = OutcomeRegion::try_from_parts(
        vec![(
            1,
            CompactRule::Categorical {
                accepted: vec![1].into_boxed_slice(),
                domain: vec![0, 1].into_boxed_slice(),
                accept_none: false,
            },
        )],
        &schema,
    )
    .unwrap();

    assert_eq!(schema.axes()[1].categories.as_ref(), ["no", "yes"]);
    assert_eq!(region.rules().len(), 1);
    assert_eq!(region.rules()[0].0, 1);
}

#[test]
fn checked_schema_constructor_rejects_malformed_axis_metadata() {
    let duplicate_names = vec![
        AxisSpec {
            name: "x".into(),
            role: AxisRole::Feature,
            dtype: LogicalDType::Continuous,
            categories: Box::default(),
        },
        AxisSpec {
            name: "x".into(),
            role: AxisRole::Target,
            dtype: LogicalDType::Categorical,
            categories: vec!["a".into()].into_boxed_slice(),
        },
    ];
    assert!(PredictionSchema::try_from_axes(duplicate_names, &LoadOptions::default()).is_err());

    let duplicate_categories = vec![AxisSpec {
        name: "category".into(),
        role: AxisRole::Feature,
        dtype: LogicalDType::Categorical,
        categories: vec!["same".into(), "same".into()].into_boxed_slice(),
    }];
    assert!(
        PredictionSchema::try_from_axes(duplicate_categories, &LoadOptions::default()).is_err()
    );

    let categories_on_numeric = vec![AxisSpec {
        name: "x".into(),
        role: AxisRole::Feature,
        dtype: LogicalDType::Continuous,
        categories: vec!["invalid".into()].into_boxed_slice(),
    }];
    assert!(
        PredictionSchema::try_from_axes(categories_on_numeric, &LoadOptions::default()).is_err()
    );
}

#[test]
fn checked_schema_validation_handles_large_unique_and_late_duplicate_names_and_labels() {
    const AXIS_COUNT: usize = 16_384;
    let axes = (0..AXIS_COUNT)
        .map(|index| AxisSpec {
            name: format!("axis_{index}"),
            role: AxisRole::Feature,
            dtype: LogicalDType::Continuous,
            categories: Box::default(),
        })
        .collect::<Vec<_>>();
    let unique = catch_unwind(AssertUnwindSafe(|| {
        PredictionSchema::try_from_axes(axes.clone(), &LoadOptions::default())
    }));
    assert!(unique.is_ok());
    assert!(unique.unwrap().is_ok());

    let mut late_duplicate = axes;
    late_duplicate.last_mut().unwrap().name = "axis_0".into();
    let duplicate = catch_unwind(AssertUnwindSafe(|| {
        PredictionSchema::try_from_axes(late_duplicate, &LoadOptions::default())
    }));
    assert!(duplicate.is_ok());
    assert!(matches!(
        duplicate.unwrap(),
        Err(LoadError::InvalidArtifact { .. })
    ));

    let categories = (0..AXIS_COUNT)
        .map(|index| format!("category_{index}"))
        .collect::<Vec<_>>();
    let categorical_axis = |categories: Vec<String>| AxisSpec {
        name: "category".into(),
        role: AxisRole::Feature,
        dtype: LogicalDType::Categorical,
        categories: categories.into_boxed_slice(),
    };
    let unique = catch_unwind(AssertUnwindSafe(|| {
        PredictionSchema::try_from_axes(
            vec![categorical_axis(categories.clone())],
            &LoadOptions::default(),
        )
    }));
    assert!(unique.is_ok());
    assert!(unique.unwrap().is_ok());

    let mut late_duplicate = categories;
    *late_duplicate.last_mut().unwrap() = "category_0".into();
    let duplicate = catch_unwind(AssertUnwindSafe(|| {
        PredictionSchema::try_from_axes(
            vec![categorical_axis(late_duplicate)],
            &LoadOptions::default(),
        )
    }));
    assert!(duplicate.is_ok());
    assert!(matches!(
        duplicate.unwrap(),
        Err(LoadError::InvalidArtifact { .. })
    ));
}

#[test]
fn checked_schema_validation_charges_uniqueness_scratch_before_allocation() {
    let axes = vec![AxisSpec {
        name: target_name("class").into(),
        role: AxisRole::Target,
        dtype: LogicalDType::Categorical,
        categories: vec!["a".into(), "b".into()].into_boxed_slice(),
    }];
    let mut tiny = LoadOptions::default();
    tiny.max_allocated_bytes = 64;
    let result = catch_unwind(AssertUnwindSafe(|| {
        PredictionSchema::try_from_axes(axes, &tiny)
    }));
    assert!(result.is_ok());
    assert!(matches!(
        result.unwrap(),
        Err(LoadError::SizeLimitExceeded { limit: 64, .. })
    ));
}

#[test]
fn checked_outcome_constructor_rejects_noncanonical_or_incompatible_rules() {
    let schema = PredictionSchema::try_from_axes(
        vec![
            AxisSpec {
                name: "x".into(),
                role: AxisRole::Feature,
                dtype: LogicalDType::Continuous,
                categories: Box::default(),
            },
            AxisSpec {
                name: target_name("a").into(),
                role: AxisRole::Target,
                dtype: LogicalDType::Continuous,
                categories: Box::default(),
            },
            AxisSpec {
                name: target_name("b").into(),
                role: AxisRole::Target,
                dtype: LogicalDType::Integer,
                categories: Box::default(),
            },
        ],
        &LoadOptions::default(),
    )
    .unwrap();
    let continuous = || CompactRule::Continuous {
        low: 0.0,
        high: 1.0,
        lower_closed: true,
        upper_closed: true,
        domain_low: 0.0,
        domain_high: 1.0,
        accept_none: false,
    };
    let integer = || CompactRule::Integer {
        low: 0,
        high: 1,
        domain_low: 0,
        domain_high: 1,
        accept_none: false,
    };

    assert!(OutcomeRegion::try_from_parts(vec![(0, continuous())], &schema).is_err());
    assert!(OutcomeRegion::try_from_parts(vec![(99, continuous())], &schema).is_err());
    assert!(
        OutcomeRegion::try_from_parts(vec![(2, integer()), (1, continuous())], &schema).is_err()
    );
    assert!(
        OutcomeRegion::try_from_parts(vec![(1, continuous()), (1, continuous())], &schema).is_err()
    );
    assert!(OutcomeRegion::try_from_parts(vec![(2, continuous())], &schema).is_err());
}

#[test]
fn checked_categorical_rule_reconstruction_rejects_noncanonical_subdomains() {
    let schema = PredictionSchema::try_from_axes(
        vec![AxisSpec {
            name: "category".into(),
            role: AxisRole::Feature,
            dtype: LogicalDType::Categorical,
            categories: vec!["a".into(), "b".into(), "c".into()].into_boxed_slice(),
        }],
        &LoadOptions::default(),
    )
    .unwrap();
    let categorical = |accepted: Vec<u32>, domain: Vec<u32>| CompactRule::Categorical {
        accepted: accepted.into_boxed_slice(),
        domain: domain.into_boxed_slice(),
        accept_none: false,
    };

    for rule in [
        categorical(vec![0], vec![1, 0]),
        categorical(vec![0], vec![0, 0]),
        categorical(vec![3], vec![0, 3]),
        categorical(vec![1], vec![0, 2]),
    ] {
        assert!(
            CompactTree::try_from_parts(
                vec![
                    CompactNode::Split {
                        axis: 0,
                        rule,
                        left: 1,
                        right: 2,
                    },
                    CompactNode::Leaf { payload: 0 },
                    CompactNode::Leaf { payload: 1 },
                ],
                vec!["left", "right"],
                &schema,
                &LoadOptions::default(),
            )
            .is_err()
        );
    }
}

#[test]
fn all_builtin_rule_families_keep_complete_value_state() {
    let continuous = ContinuousInterval::new(1.0, 3.0, false, true, Some((-2.0, 8.0)), true);
    let integer = IntegerInterval::new(-4, 9, Some((-10, 20)), false);
    let mut quantized = QuantizedContinuousInterval::new(2, 8, 0.25, Some((-3, 12)), true);
    quantized.lower_closed = false;
    quantized.upper_closed = true;

    assert!(matches!(
        CompactRule::try_from_dyn_rule(&continuous).unwrap(),
        CompactRule::Continuous {
            low: 1.0,
            high: 3.0,
            lower_closed: false,
            upper_closed: true,
            domain_low: -2.0,
            domain_high: 8.0,
            accept_none: true,
        }
    ));
    assert!(matches!(
        CompactRule::try_from_dyn_rule(&integer).unwrap(),
        CompactRule::Integer {
            low: -4,
            high: 9,
            domain_low: -10,
            domain_high: 20,
            accept_none: false,
        }
    ));
    assert!(matches!(
        CompactRule::try_from_dyn_rule(&quantized).unwrap(),
        CompactRule::QuantizedContinuous {
            low_index: 2,
            high_index: 8,
            lower_closed: false,
            upper_closed: true,
            resolution: 0.25,
            domain_low_index: -3,
            domain_high_index: 12,
            accept_none: true,
        }
    ));
}

fn compact_stump(rule: CompactRule, schema: &PredictionSchema) -> CompactTree<&'static str> {
    CompactTree::try_from_parts(
        vec![
            CompactNode::Split {
                axis: 0,
                rule,
                left: 1,
                right: 2,
            },
            CompactNode::Leaf { payload: 0 },
            CompactNode::Leaf { payload: 1 },
        ],
        vec!["left", "right"],
        schema,
        &LoadOptions::default(),
    )
    .unwrap()
}

#[test]
fn integer_and_quantized_rules_route_with_original_boundary_semantics() {
    let integer_frame = PTFrame::from_columns([(
        "integer".to_owned(),
        Arc::new(Int64Array::from(vec![
            Some(-3_i64),
            Some(-2),
            Some(0),
            Some(2),
            Some(3),
            None,
        ])) as ArrayRef,
    )])
    .unwrap();
    let integer_dataset = NativeDataset::presorted(&integer_frame, &Default::default()).unwrap();
    let integer_schema =
        PredictionSchema::from_training(&integer_dataset, &HashMap::new(), &HashMap::new())
            .unwrap();
    let integer_tree = compact_stump(
        CompactRule::Integer {
            low: -2,
            high: 2,
            domain_low: -3,
            domain_high: 3,
            accept_none: true,
        },
        &integer_schema,
    );
    assert_eq!(
        integer_tree
            .predict_leaves_x(&integer_schema, &integer_dataset)
            .unwrap(),
        vec![vec![2], vec![1], vec![1], vec![1], vec![2], vec![1]]
    );

    let quantized_frame = PTFrame::from_columns([(
        "quantized".to_owned(),
        Arc::new(Float64Array::from(vec![
            Some(1.25_f64),
            Some(1.5),
            Some(2.25),
            Some(2.5),
            None,
        ])) as ArrayRef,
    )])
    .unwrap();
    let quantized_dtype = LogicalDType::quantized_continuous(0.5).unwrap();
    let overrides = HashMap::from([("quantized".to_string(), quantized_dtype)]);
    let quantized_dataset = NativeDataset::presorted(&quantized_frame, &overrides).unwrap();
    let quantized_schema =
        PredictionSchema::from_training(&quantized_dataset, &overrides, &HashMap::new()).unwrap();
    let quantized_tree = compact_stump(
        CompactRule::QuantizedContinuous {
            low_index: 2,
            high_index: 4,
            lower_closed: false,
            upper_closed: true,
            resolution: 0.5,
            domain_low_index: 2,
            domain_high_index: 4,
            accept_none: false,
        },
        &quantized_schema,
    );
    assert_eq!(
        quantized_tree
            .predict_leaves_x(&quantized_schema, &quantized_dataset)
            .unwrap(),
        vec![vec![2], vec![1], vec![1], vec![2], vec![2]]
    );
}

#[derive(Debug)]
struct UnsupportedRule;

impl fmt::Display for UnsupportedRule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("UnsupportedRule")
    }
}

impl DynRule for UnsupportedRule {
    fn volume(&self) -> f64 {
        1.0
    }

    fn domain_volume(&self) -> f64 {
        1.0
    }

    fn relative_volume(&self) -> f64 {
        1.0
    }

    fn phi_volume(&self) -> f64 {
        1.0
    }

    fn mean(&self) -> Vec<f64> {
        vec![0.0]
    }

    fn accept_none(&self) -> bool {
        false
    }

    fn contains(&self, _value: Option<&DynValue>) -> bool {
        false
    }

    fn clone_box(&self) -> Box<dyn DynRule> {
        Box::new(Self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn is_continuous(&self) -> bool {
        false
    }
}

#[test]
fn unsupported_custom_rule_is_not_representable_without_typed_hook() {
    let error = CompactRule::try_from_dyn_rule(&UnsupportedRule).unwrap_err();
    assert!(matches!(error, SaveError::NotRepresentable { .. }));
    assert!(error.to_string().contains("typed artifact extension"));
}

fn compact_continuous_decision() -> CompactRule {
    CompactRule::Continuous {
        low: 0.0,
        high: 1.0,
        lower_closed: true,
        upper_closed: false,
        domain_low: 0.0,
        domain_high: 2.0,
        accept_none: false,
    }
}

#[test]
fn checked_construction_rejects_invalid_topology_and_references() {
    let (_, schema) = continuous_training();
    let options = LoadOptions::default();

    let invalid_cases = [
        ("empty root", Vec::new(), Vec::<u32>::new()),
        (
            "child out of bounds",
            vec![
                CompactNode::Split {
                    axis: 0,
                    rule: compact_continuous_decision(),
                    left: 1,
                    right: 9,
                },
                CompactNode::Leaf { payload: 0 },
            ],
            vec![1],
        ),
        (
            "cycle",
            vec![
                CompactNode::Split {
                    axis: 0,
                    rule: compact_continuous_decision(),
                    left: 0,
                    right: 1,
                },
                CompactNode::Leaf { payload: 0 },
            ],
            vec![1],
        ),
        (
            "unreachable node",
            vec![
                CompactNode::Leaf { payload: 0 },
                CompactNode::Leaf { payload: 0 },
            ],
            vec![1],
        ),
        (
            "payload out of bounds",
            vec![CompactNode::Leaf { payload: 1 }],
            vec![1],
        ),
        (
            "axis out of bounds",
            vec![
                CompactNode::Split {
                    axis: 99,
                    rule: compact_continuous_decision(),
                    left: 1,
                    right: 2,
                },
                CompactNode::Leaf { payload: 0 },
                CompactNode::Leaf { payload: 1 },
            ],
            vec![1, 2],
        ),
    ];

    for (case, nodes, payloads) in invalid_cases {
        let error =
            CompactTree::try_from_parts(nodes, payloads, &schema, &options).expect_err(case);
        assert!(
            error.to_string().contains("invalid model artifact"),
            "{case}: {error}"
        );
    }

    let mut one_node_only = LoadOptions::default();
    one_node_only.max_nodes = 1;
    let error = CompactTree::try_from_parts(
        vec![
            CompactNode::Split {
                axis: 0,
                rule: compact_continuous_decision(),
                left: 1,
                right: 2,
            },
            CompactNode::Leaf { payload: 0 },
            CompactNode::Leaf { payload: 1 },
        ],
        vec![1, 2],
        &schema,
        &one_node_only,
    )
    .expect_err("node limit");
    assert!(error.to_string().contains("exceeds limit 1"), "{error}");
}

#[test]
fn payload_count_is_bounded_before_validation_scratch_allocation() {
    let (_, schema) = continuous_training();
    let mut one_item_only = LoadOptions::default();
    one_item_only.max_nodes = 1;

    let result = catch_unwind(AssertUnwindSafe(|| {
        CompactTree::try_from_parts(
            vec![CompactNode::Leaf { payload: 0 }],
            vec![10_u32, 20],
            &schema,
            &one_item_only,
        )
    }));
    let error = result
        .expect("hostile payload counts must not unwind")
        .expect_err("payload count must be limited before scratch allocation");
    assert!(
        matches!(
            error,
            LoadError::SizeLimitExceeded {
                limit: 1,
                actual: 2
            }
        ),
        "unexpected error: {error}"
    );

    let error = CompactTree::try_from_parts(
        vec![CompactNode::Leaf { payload: 0 }],
        vec![10_u32, 20],
        &schema,
        &LoadOptions::default(),
    )
    .expect_err("payload count cannot exceed node count");
    assert!(
        matches!(
            error,
            LoadError::InvalidArtifact { ref path, ref reason }
                if path == "tree.leaf_payloads"
                    && reason.contains("payload count 2 exceeds node count 1")
        ),
        "unexpected error: {error}"
    );
}

#[test]
fn malformed_builder_topology_returns_save_error_without_panicking() {
    let (_, schema) = continuous_training();
    let malformed = Tree {
        nodes: vec![node(
            Cell::new().with_rule(
                "x",
                continuous_rule(0.0, 2.0, true, true, (0.0, 2.0), false),
            ),
            0,
            None,
            Some((1, 7)),
            Some(("x", SplitKind::XSplit)),
        )],
        leaves: Vec::new(),
        split_history: Vec::new(),
    };

    assert!(
        CompactTree::<u32>::try_from_tree(&malformed, &schema, |node_id, _node| {
            u32::try_from(node_id).map_err(SaveError::not_representable)
        })
        .is_err()
    );
}
