use arrow_array::{ArrayRef, Float64Array, StringArray};
use partition_tree::column_split::ColumnScanContext;
use partition_tree::selection::{CandidateView, SelectionRequest, SplitSelection};
use partition_tree::split_searcher::{NodeSearchContext, SplitKinds};
use partition_tree::{
    CategoricalColumnSplitSearcher, Cell, CellStats, ColumnSplitSearcher, ColumnView,
    ContinuousColumnSplitSearcher, ContinuousPlugin, DTypePlugin, DTypeRegistry, DatasetView,
    DynRule, LogicalDTypeKind, LossFunc, NativeDataset, Node, PTFrame, ReferenceMeasure,
    ScoreContext, SplitKind, SplitPoint, SplitRestrictions, SplitSearcher, TreeBuilder,
    TreeBuilderConfig,
};
use rand::{SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;
use std::sync::Arc;

fn root(dataset: &NativeDataset, registry: &DTypeRegistry) -> Node {
    let mut cell = Cell::new();
    for col in dataset.columns() {
        cell.set_rule(
            col.name(),
            registry
                .get_or_panic(col.logical_dtype())
                .default_rule(col, 0.1),
        );
    }
    Node::root(dataset, cell)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct LeftMass;
#[typetag::serde]
impl LossFunc for LeftMass {
    fn cell_loss(&self, _: &CellStats, _: ScoreContext) -> f64 {
        0.0
    }
    fn gain(&self, _: &CellStats, left: &CellStats, _: &CellStats, _: ScoreContext) -> f64 {
        left.w_x
    }
    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(Self)
    }
}

#[test]
fn unequal_columns_and_distinct_null_routes_sample_the_combined_population() {
    let frame = PTFrame::from_columns([
        (
            "a",
            Arc::new(Float64Array::from(vec![0., 0., 1., 1., 1.])) as ArrayRef,
        ),
        (
            "b",
            Arc::new(Float64Array::from(vec![
                Some(0.),
                Some(1.),
                Some(2.),
                None,
                None,
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let registry = Arc::new(DTypeRegistry::default());
    let node = root(&dataset, &registry);
    let searcher = SplitSearcher::new(registry);
    let restrictions = SplitRestrictions::default();
    let mut rng = StdRng::seed_from_u64(42);
    let context = NodeSearchContext {
        node: &node,
        dataset: &dataset,
        loss: &LeftMass,
        restrictions: &restrictions,
        col_subsample_per_node: None,
        max_candidate_split_points: None,
        context: ReferenceMeasure::Geometric.context(node.w_xy),
        x_strategy: None,
        split_kinds: SplitKinds::ALL,
        selection: Default::default(),
    };
    let best = searcher.select(context, &mut rng).split.unwrap();
    assert_eq!(best.gain, 4.0);
    let mut hits = BTreeMap::new();
    let search = |seed, rng: &mut StdRng| {
        let summary = searcher.select(
            NodeSearchContext {
                selection: SelectionRequest {
                    policy: SplitSelection::Uniform,
                    seed,
                },
                ..context
            },
            rng,
        );
        assert_eq!(summary.count, 5);
        let split = summary.split.unwrap();
        (split.col_name, split.op.to_string(), split.none_to_left)
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        for seed in 0..8000 {
            *hits.entry(search(seed, &mut rng)).or_insert(0) += 1;
        }
    });
    let second_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for seed in 0..25 {
        assert_eq!(
            pool.install(|| search(seed, &mut rng)),
            second_pool.install(|| search(seed, &mut rng))
        );
    }
    assert_eq!(hits.len(), 5);
    for &count in hits.values() {
        assert!((1400..1800).contains(&count), "{hits:?}");
    }
}

struct FirstBoundary;
impl ColumnSplitSearcher for FirstBoundary {
    fn visit(&self, ctx: &ColumnScanContext<'_>, emit: &mut dyn FnMut(CandidateView<'_>)) {
        ContinuousColumnSplitSearcher::new().visit(ctx, &mut |v| {
            if v.left_stats.w_x == 1.0 {
                emit(v);
            }
        });
    }
}
impl DTypePlugin for FirstBoundary {
    fn logical_dtype_kind(&self) -> LogicalDTypeKind {
        LogicalDTypeKind::Continuous
    }
    fn split_searcher(&self) -> &dyn ColumnSplitSearcher {
        self
    }
    fn default_rule(&self, col: &dyn ColumnView, expansion: f64) -> Box<dyn DynRule> {
        ContinuousPlugin::new().default_rule(col, expansion)
    }
}

#[test]
fn registered_provider_controls_the_histogram_estimators_search_space() {
    let frame = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(vec![0., 1., 2., 3.])) as ArrayRef,
    )])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    let mut registry = DTypeRegistry::default();
    registry.register(Box::new(FirstBoundary));
    let tree = TreeBuilder::new(
        TreeBuilderConfig {
            max_leaves: 2,
            ..Default::default()
        },
        Box::new(LeftMass),
        Arc::new(registry),
    )
    .unwrap()
    .build(&dataset);
    assert_eq!(tree.split_history.len(), 1);
    assert_eq!(tree.nodes[1].w_x, 1.0);
}

#[test]
fn weighted_categorical_routes_match_joint_and_marginal_rows() {
    let frame = PTFrame::from_columns([
        (
            "x".to_owned(),
            Arc::new(StringArray::from(vec![
                Some("a"),
                Some("b"),
                None,
                Some("c"),
                None,
            ])) as ArrayRef,
        ),
        (
            partition_tree::conf::target_name("y"),
            Arc::new(StringArray::from(vec![
                Some("a"),
                None,
                Some("b"),
                Some("c"),
                None,
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default())
        .unwrap()
        .with_measure_weights([
            Some(vec![1., 2., 3., 4., 5.]),
            Some(vec![2., 4., 6., 0., 10.]),
            Some(vec![3., 6., 9., 12., 15.]),
        ])
        .unwrap();
    let registry = DTypeRegistry::default();
    let node = root(&dataset, &registry);
    for col in dataset.columns() {
        let split_kind = if col.is_target() {
            SplitKind::YSplit
        } else {
            SplitKind::XSplit
        };
        let ctx = ColumnScanContext {
            node: &node,
            cell: &node.cell,
            col,
            dataset: &dataset,
            loss: &LeftMass,
            restrictions: &SplitRestrictions::default(),
            context: ReferenceMeasure::Geometric.context(node.w_xy),
            max_candidate_split_points: None,
            split_kind,
            first_occurrence: false,
        };
        let mut count = 0;
        CategoricalColumnSplitSearcher.visit(&ctx, &mut |v| {
            count += 1;
            let split = SplitPoint {
                col_name: col.name().into(),
                split_kind,
                gain: v.gain,
                op: v.op.clone_box(),
                none_to_left: v.none_to_left,
                left_stats: v.left_stats,
                right_stats: v.right_stats,
            };
            let (lc, rc) = node.cell.apply_split(col.name(), v.op, v.none_to_left);
            let (l, r) = node.propagate_children(&split, &dataset, lc, rc);
            for (child, stats) in [(l, v.left_stats), (r, v.right_stats)] {
                let sum =
                    |rows: &[u32], w: &[f64]| rows.iter().map(|&i| w[i as usize]).sum::<f64>();
                assert_eq!(
                    stats.w_xy,
                    sum(&child.sorted.sorted_xy[col.name()], dataset.weights_xy())
                );
                assert_eq!(
                    stats.w_x,
                    sum(&child.sorted.sorted_x[col.name()], dataset.weights_x())
                );
                assert_eq!(
                    stats.w_y,
                    sum(&child.sorted.sorted_y[col.name()], dataset.weights_y())
                );
                assert_eq!(stats.volume, child.cell.target_volume());
            }
        });
        assert_eq!(count, if col.is_target() { 4 } else { 2 });
    }
}

#[test]
fn excluded_categorical_levels_retain_routed_joint_mass() {
    let frame = PTFrame::from_columns([(
        "x",
        Arc::new(StringArray::from(vec![
            Some("a"),
            Some("b"),
            Some("c"),
            None,
        ])) as ArrayRef,
    )])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default())
        .unwrap()
        .with_measure_weights([
            Some(vec![0., 0., 1., 1e17]),
            Some(vec![1., 1., 0., 1.]),
            None,
        ])
        .unwrap();
    let node = root(&dataset, &DTypeRegistry::default());
    let col = dataset.column("x").unwrap();
    let ctx = ColumnScanContext {
        node: &node,
        cell: &node.cell,
        col,
        split_kind: SplitKind::XSplit,
        dataset: &dataset,
        loss: &LeftMass,
        restrictions: &SplitRestrictions {
            min_samples_xy: 1.,
            ..Default::default()
        },
        max_candidate_split_points: None,
        context: ReferenceMeasure::Geometric.context(node.w_xy),
        first_occurrence: false,
    };
    for policy in [SplitSelection::MaxGain, SplitSelection::Uniform] {
        let summary =
            CategoricalColumnSplitSearcher.select(&ctx, SelectionRequest { policy, seed: 0 });
        assert_eq!(summary.count, 1);
        let split = summary.split.unwrap();
        assert!(split.none_to_left);
        let right: f64 = (0..dataset.n_rows())
            .filter(|&i| !split.op.go_left(col, i, split.none_to_left))
            .map(|i| dataset.weights_xy()[i])
            .sum();
        assert_eq!(right, 1.);
        assert_eq!(split.right_stats.w_xy, right);
    }
}

#[test]
fn numeric_children_use_the_mass_of_the_routed_rows() {
    use partition_tree::{LogicalDType, QuantizedContinuousSpec, XSplitBackend};
    for dtype in [
        LogicalDType::Integer,
        LogicalDType::Continuous,
        LogicalDType::QuantizedContinuous(QuantizedContinuousSpec::new(1.).unwrap()),
    ] {
        let values: ArrayRef = match dtype {
            LogicalDType::Integer => {
                Arc::new(arrow_array::Int64Array::from(vec![Some(0), Some(2), None]))
            }
            _ => Arc::new(Float64Array::from(vec![Some(0.), Some(2.), None])),
        };
        let target = partition_tree::conf::target_name("y");
        for (coordinate, other) in [("x", target.as_str()), (target.as_str(), "x")] {
            let is_x = coordinate == "x";
            let frame = PTFrame::from_columns([
                (coordinate, values.clone()),
                (other, Arc::new(Float64Array::from(vec![1.; 3])) as ArrayRef),
            ])
            .unwrap();
            for (joint, marginal, missing, min, feasible) in [
                (1., 3., 0., 1., true),
                (3., 3., 0., 4., false),
                (3., 1., 0., 1., true),
                (1., 3., 5., 4., true),
                (5001., 5001., 0., 5001., true),
                (4999., 4999., 0., 5000., false),
            ] {
                let dataset = NativeDataset::presorted(
                    &frame,
                    &[(coordinate.into(), dtype.clone())].into_iter().collect(),
                )
                .unwrap()
                .with_measure_weights([
                    Some(vec![2_f64.powi(54), joint, missing]),
                    is_x.then(|| vec![2_f64.powi(54), marginal, missing]),
                    (!is_x).then(|| vec![2_f64.powi(54), marginal, missing]),
                ])
                .unwrap();
                for x_split_backend in [XSplitBackend::Exact, XSplitBackend::Histogram] {
                    for split_selection in [SplitSelection::MaxGain, SplitSelection::Uniform] {
                        let restrictions = SplitRestrictions {
                            min_samples_xy: min,
                            min_samples_x: if is_x { min } else { 1. },
                            min_samples_y: if is_x { 1. } else { min },
                            ..Default::default()
                        };
                        let standard = TreeBuilder::new(
                            TreeBuilderConfig {
                                max_leaves: 2,
                                split_selection,
                                x_split_backend,
                                restrictions: restrictions.clone(),
                                max_y_splits: Some(usize::from(!is_x)),
                                max_x_splits: Some(usize::from(is_x)),
                                ..Default::default()
                            },
                            Box::new(LeftMass),
                            Arc::new(DTypeRegistry::default()),
                        )
                        .unwrap()
                        .build(&dataset);
                        let bins = (x_split_backend == XSplitBackend::Histogram).then_some(16);
                        let balancing = partition_tree::BalancingTreeBuilder {
                            config: partition_tree::BalancingTreeBuilderConfig {
                                max_leaves: Some(2),
                                max_y_splits: Some(usize::from(!is_x)),
                                max_x_splits: Some(usize::from(is_x)),
                                split_selection,
                                x_max_bins: bins,
                                y_max_bins: bins,
                                restrictions,
                                ..Default::default()
                            },
                            loss: Box::new(LeftMass),
                            registry: Arc::new(DTypeRegistry::default()),
                        }
                        .build(&dataset)
                        .unwrap()
                        .tree;
                        for tree in [standard, balancing] {
                            assert_eq!(
                                !tree.split_history.is_empty(),
                                feasible,
                                "{coordinate} {dtype:?} {x_split_backend:?} {split_selection:?}"
                            );
                            if feasible {
                                let right = &tree.nodes[2];
                                let missing_right =
                                    right.cell.get_rule(coordinate).unwrap().contains(None);
                                let routed = |weights: &[f64]| {
                                    weights[1] + if missing_right { weights[2] } else { 0.0 }
                                };
                                let (mass, weights) = if is_x {
                                    (right.w_x, dataset.weights_x())
                                } else {
                                    (right.w_y, dataset.weights_y())
                                };
                                assert_eq!(right.w_xy, routed(dataset.weights_xy()));
                                assert_eq!(mass, routed(weights));
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn continuous_candidate_cap_counts_representable_gaps() {
    let frame = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(vec![0., 2., 2_f64.next_up(), 4.])) as ArrayRef,
    )])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
    for split_selection in [SplitSelection::MaxGain, SplitSelection::Uniform] {
        let tree = TreeBuilder::new(
            TreeBuilderConfig {
                max_leaves: 2,
                split_selection,
                x_split_backend: partition_tree::XSplitBackend::Exact,
                max_candidate_split_points: Some(1),
                ..Default::default()
            },
            Box::new(LeftMass),
            Arc::new(DTypeRegistry::default()),
        )
        .unwrap()
        .build(&dataset);
        assert_eq!(tree.split_history.len(), 1);
    }
}

#[test]
fn positive_feature_mass_can_route_zero_joint_mass() {
    let frame = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(vec![0., 1., 1., 1., 2.])) as ArrayRef,
    )])
    .unwrap();
    let tiny = 2_f64.powi(-54);
    let dataset = NativeDataset::presorted(&frame, &Default::default())
        .unwrap()
        .with_measure_weights([Some(vec![1., tiny, tiny, tiny, 0.]), None, None])
        .unwrap();
    for split_selection in [SplitSelection::MaxGain, SplitSelection::Uniform] {
        let tree = TreeBuilder::new(
            TreeBuilderConfig {
                max_leaves: 2,
                split_selection,
                x_split_backend: partition_tree::XSplitBackend::Histogram,
                max_candidate_split_points: Some(1),
                restrictions: SplitRestrictions {
                    min_samples_split: 0.,
                    min_samples_xy: 0.,
                    ..Default::default()
                },
                ..Default::default()
            },
            Box::new(LeftMass),
            Arc::new(DTypeRegistry::default()),
        )
        .unwrap()
        .build(&dataset);
        assert_eq!(tree.split_history.len(), 1);
        let right = &tree.nodes[2];
        assert_eq!(right.w_x, 1.);
        assert_eq!(right.w_xy, dataset.weights_xy()[4]);
    }
}

#[test]
fn maximum_gain_matches_exhaustive_weighted_partitions() {
    use partition_tree::SplitObjective::*;

    let values = [Some(0.), Some(1.), Some(1.), Some(2.), Some(3.), None];
    let weights = [1., 1., 2., 4., 7., 1.];
    let reference = [5., 2., 2., 3., 1., 3.];
    let frame = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(values.to_vec())) as ArrayRef,
    )])
    .unwrap();
    let dataset = NativeDataset::presorted(&frame, &Default::default())
        .unwrap()
        .with_measure_weights([
            Some(weights.to_vec()),
            Some(reference.to_vec()),
            Some(weights.to_vec()),
        ])
        .unwrap();
    let registry = Arc::new(DTypeRegistry::default());
    let node = root(&dataset, &registry);
    let searcher = SplitSearcher::new(registry);
    let total: f64 = weights.iter().sum();
    let mut rng = StdRng::seed_from_u64(42);
    for objective in [Nll, Mise, SkewKl { weight: 0.25 }, JensenShannon, Hellinger] {
        let contribution = |p: f64, q: f64| match objective {
            Nll => p * (p.ln() - q.ln()),
            Mise => (p - q).powi(2) / q,
            SkewKl { weight } => p * (p.ln() - (weight * p + (1. - weight) * q).ln()),
            JensenShannon => {
                let m = (p + q) / 2.;
                (p * (p / m).ln() + q * (q / m).ln()) / 2.
            }
            Hellinger => (p.sqrt() - q.sqrt()).powi(2),
        };
        for floor in [1., 4., 7., 8., 9.] {
            let mut candidates = Vec::new();
            for boundary in [0.5, 1.5, 2.5] {
                for missing in [false, true] {
                    let routed = values.map(|v| v.map_or(missing, |x| x < boundary));
                    let sum = |masses: [f64; 6]| {
                        masses
                            .into_iter()
                            .zip(routed)
                            .filter_map(|(mass, left)| left.then_some(mass))
                            .sum::<f64>()
                    };
                    let left = sum(weights);
                    if left.min(total - left) < floor {
                        continue;
                    }
                    let p = left / total;
                    let q = sum(reference) / total;
                    let gain = contribution(p, q) + contribution(1. - p, 1. - q);
                    candidates.push((routed, gain));
                }
            }
            let restrictions = SplitRestrictions {
                min_samples_xy: floor,
                ..Default::default()
            };
            let context = NodeSearchContext {
                node: &node,
                dataset: &dataset,
                loss: &objective,
                restrictions: &restrictions,
                col_subsample_per_node: None,
                max_candidate_split_points: None,
                context: ReferenceMeasure::Empirical.context(total),
                x_strategy: None,
                split_kinds: SplitKinds::ALL,
                selection: Default::default(),
            };
            let result = searcher.select(context, &mut rng).split;
            assert_eq!(
                result.is_some(),
                !candidates.is_empty(),
                "{objective:?}, floor={floor}"
            );
            if let Some(selected) = result {
                let col = dataset.columns()[0];
                let actual = std::array::from_fn::<_, 6, _>(|i| {
                    selected.op.go_left(col, i, selected.none_to_left)
                });
                let best = candidates
                    .iter()
                    .map(|(_, gain)| *gain)
                    .reduce(f64::max)
                    .unwrap();
                assert!(
                    (selected.gain - best).abs() < 1e-12,
                    "{objective:?}, floor={floor}: {} vs {best}",
                    selected.gain
                );
                assert!(
                    candidates
                        .iter()
                        .any(|(route, gain)| *route == actual && (gain - best).abs() < 1e-12),
                    "{objective:?}, floor={floor}: {actual:?}"
                );
            }
        }
    }
}
