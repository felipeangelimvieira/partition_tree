//! Best-first tree growth for projected interval outcomes.

use std::cell::OnceCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::api::FitError;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::cell::Cell;
use crate::dataset_view::DatasetView;
use crate::dtype_plugin::DTypeRegistry;
use crate::loss::LossFunc;
use crate::node::{Node, SortedIndices};
use crate::rule::DynRule;
use crate::rules::ContinuousInterval;
use crate::split_result::{SplitKind, SplitPoint};
use crate::split_searcher::{SplitKinds, SplitSearcher, XSplitStrategy, sampled_feature_count};
use crate::tree::Tree;
use crate::tree_builder::TreeBuilderConfig;
use crate::x_split::histogram::HistogramXSplitStrategy;

use super::flow_target_name;
use super::projected_dataset::ProjectedFlowDataset;
use super::projected_split::{
    ProjectedTargetCandidate, ProjectedTargetCandidatePolicy, select_projected_y_split,
};

pub(super) fn build_projected_tree(
    config: TreeBuilderConfig,
    dataset: &ProjectedFlowDataset<'_>,
    registry: Arc<DTypeRegistry>,
    loss: &dyn LossFunc,
    target_policy: ProjectedTargetCandidatePolicy,
    x_strategy: Option<&HistogramXSplitStrategy>,
) -> Result<Tree, FitError> {
    let mut split_searcher = SplitSearcher::new(Arc::clone(&registry));
    let context = config.reference.context(dataset.n_rows() as f64);
    let mut rng = match config.seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_os_rng(),
    };

    let selection = config.split_selection.for_tree(&rng);
    let mut root_cell = Cell::new();
    for column in dataset.columns() {
        let rule: Box<dyn DynRule> = if column.name() == flow_target_name() {
            Box::new(ContinuousInterval::new(
                0.0,
                1.0,
                true,
                true,
                Some((0.0, 1.0)),
                true,
            ))
        } else {
            registry
                .get_or_panic(column.logical_dtype())
                .default_rule(column, config.boundaries_expansion_factor)
        };
        root_cell.set_rule(column.name(), rule);
    }
    let root = projected_root(dataset, root_cell, &config, &mut rng, x_strategy);
    let n_features =
        split_searcher.sample_tree_features(dataset, config.col_subsample_per_tree, &mut rng);
    let col_subsample_per_node = sampled_feature_count(config.col_subsample_per_node, n_features);

    crate::growth::best_first(
        root,
        (
            x_strategy.map(HistogramXSplitStrategy::projected_root),
            Rc::new(OnceCell::new()),
        ),
        &config,
        |index, node, (strategy, marginal), kinds| {
            candidate_for_node(
                node,
                dataset,
                &split_searcher,
                loss,
                &config,
                col_subsample_per_node,
                &mut rng,
                context,
                target_policy,
                marginal,
                strategy.as_ref().map(|s| s as &dyn XSplitStrategy),
                kinds,
                selection.for_index(index as u64),
            )
        },
        |parent, (strategy, marginal), split, left_cell, right_cell| {
            let (left, right) = if split.split_kind == SplitKind::YSplit {
                propagate_projected_y(&parent, split, dataset, left_cell, right_cell)?
            } else {
                let weights = dataset.node_weights(&parent)?;
                parent.into_children(split, &weights, left_cell, right_cell)
            };
            let (left_strategy, right_strategy) = strategy
                .map(|s| s.projected_children(split.split_kind))
                .unzip();
            // Only X splits preserve the target population, interval and mass.
            let (left_y, right_y) = match split.split_kind {
                SplitKind::XSplit => (Rc::clone(&marginal), marginal),
                SplitKind::YSplit => Default::default(),
            };
            Ok((
                (left, (left_strategy, left_y)),
                (right, (right_strategy, right_y)),
            ))
        },
    )
}

fn projected_root(
    dataset: &ProjectedFlowDataset<'_>,
    root_cell: Cell,
    config: &TreeBuilderConfig,
    rng: &mut StdRng,
    strategy: Option<&HistogramXSplitStrategy>,
) -> Node {
    // Binned columns share the target's row lists. Exact scanners need their own order.
    let columns = dataset
        .columns()
        .into_iter()
        .filter(|c| {
            c.is_target() || !strategy.is_some_and(|s| s.supports(c.logical_dtype().kind()))
        })
        .map(|c| c.name())
        .collect();
    match config.row_subsampling_per_tree {
        Some(row_subsampling_per_tree) => Node::root_bootstrap_for_columns(
            dataset,
            root_cell,
            columns,
            row_subsampling_per_tree,
            config.row_subsampling_per_tree_with_replacement,
            rng,
        ),
        None => Node::root_for_columns(dataset, root_cell, columns),
    }
}

#[allow(clippy::too_many_arguments)]
fn candidate_for_node(
    node: &Node,
    dataset: &ProjectedFlowDataset<'_>,
    searcher: &SplitSearcher,
    loss: &dyn LossFunc,
    config: &TreeBuilderConfig,
    col_subsample_per_node: Option<usize>,
    rng: &mut StdRng,
    context: crate::loss::ScoreContext,
    target_policy: ProjectedTargetCandidatePolicy,
    marginal: &OnceCell<Vec<ProjectedTargetCandidate>>,
    x_strategy: Option<&dyn XSplitStrategy>,
    split_kinds: SplitKinds,
    selection: crate::selection::SelectionRequest,
) -> Result<Option<SplitPoint>, FitError> {
    let x = if split_kinds.allow_x {
        let weights = dataset.node_weights(node)?;
        searcher.select(
            crate::split_searcher::NodeSearchContext {
                node,
                dataset: &weights,
                loss,
                restrictions: &config.restrictions,
                col_subsample_per_node,
                max_candidate_split_points: config.max_candidate_split_points,
                context,
                x_strategy,
                split_kinds: SplitKinds {
                    allow_x: true,
                    allow_y: false,
                },
                selection: selection.for_index(0),
            },
            rng,
        )
    } else {
        Default::default()
    };
    let y = if split_kinds.allow_y {
        select_projected_y_split(
            selection.for_index(1),
            marginal,
            node,
            dataset,
            loss,
            &config.restrictions,
            target_policy,
            config.max_candidate_split_points,
            context,
        )?
    } else {
        Default::default()
    };
    Ok(selection.merge([x, y]).split)
}

fn propagate_projected_y(
    parent: &Node,
    split: &SplitPoint,
    dataset: &ProjectedFlowDataset<'_>,
    left_cell: Cell,
    right_cell: Cell,
) -> Result<(Node, Node), FitError> {
    let left_rule = left_cell
        .get_rule(flow_target_name())
        .and_then(|rule| rule.as_any().downcast_ref::<ContinuousInterval>())
        .expect("projected left child requires a target interval");
    let right_rule = right_cell
        .get_rule(flow_target_name())
        .and_then(|rule| rule.as_any().downcast_ref::<ContinuousInterval>())
        .expect("projected right child requires a target interval");
    const LEFT: u8 = 1;
    const RIGHT: u8 = 2;
    let laws = dataset.laws();
    let target_rows = parent
        .sorted
        .sorted_y
        .get(flow_target_name())
        .expect("projected parent requires target membership");
    let mut routing = vec![0_u8; dataset.n_rows()];
    for &row in target_rows {
        let flags = routing.get_mut(row as usize).ok_or_else(|| {
            FitError::Numerical(format!(
                "projected target propagation row {row} is out of bounds"
            ))
        })?;
        if *flags != 0 {
            continue;
        }
        let law = laws.get(row as usize).ok_or_else(|| {
            FitError::Numerical(format!(
                "projected target propagation row {row} is out of bounds"
            ))
        })?;
        let membership = law
            .child_membership(left_rule, right_rule)
            .map_err(|error| {
                FitError::Numerical(format!(
                    "projected target routing failed for row {row}: {error}"
                ))
            })?;
        *flags = u8::from(membership.left) * LEFT + u8::from(membership.right) * RIGHT;
        if *flags == 0 {
            return Err(FitError::Numerical(format!(
                "projected law for parent row {row} overlaps neither target child"
            )));
        }
    }
    let mut left_sorted = SortedIndices::new();
    let mut right_sorted = SortedIndices::new();
    let mut column_names = parent.sorted.sorted_xy.keys().cloned().collect::<Vec<_>>();
    column_names.sort();
    for name in column_names {
        left_sorted
            .sorted_x
            .insert(name.clone(), parent.sorted.sorted_x[&name].clone());
        right_sorted
            .sorted_x
            .insert(name.clone(), parent.sorted.sorted_x[&name].clone());
        for (source, left_target, right_target) in [
            (
                &parent.sorted.sorted_xy[&name],
                &mut left_sorted.sorted_xy,
                &mut right_sorted.sorted_xy,
            ),
            (
                &parent.sorted.sorted_y[&name],
                &mut left_sorted.sorted_y,
                &mut right_sorted.sorted_y,
            ),
        ] {
            let mut left_rows = Vec::with_capacity(source.len());
            let mut right_rows = Vec::with_capacity(source.len());
            for &row in source {
                let flags = *routing.get(row as usize).ok_or_else(|| {
                    FitError::Numerical(format!(
                        "projected sorted membership row {row} is out of bounds"
                    ))
                })?;
                if flags & LEFT != 0 {
                    left_rows.push(row);
                }
                if flags & RIGHT != 0 {
                    right_rows.push(row);
                }
            }
            left_target.insert(name.clone(), left_rows);
            right_target.insert(name.clone(), right_rows);
        }
    }
    for value in [
        split.left_stats.w_xy,
        split.left_stats.w_y,
        split.right_stats.w_xy,
        split.right_stats.w_y,
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(FitError::Numerical(
                "projected target propagation produced invalid fractional mass".to_string(),
            ));
        }
    }
    Ok((
        Node {
            cell: left_cell,
            w_xy: split.left_stats.w_xy,
            w_x: parent.w_x,
            w_y: split.left_stats.w_y,
            depth: parent.depth + 1,
            sorted: left_sorted,
        },
        Node {
            cell: right_cell,
            w_xy: split.right_stats.w_xy,
            w_x: parent.w_x,
            w_y: split.right_stats.w_y,
            depth: parent.depth + 1,
            sorted: right_sorted,
        },
    ))
}

#[cfg(test)]
mod tests {
    use crate::PTFrame;
    use crate::flow::test_frame::floats;

    use std::collections::HashMap;

    use super::*;
    use crate::cell::Cell;
    use crate::dataset_view::NativeDataset;
    use crate::flow::fiber_law::ProjectedLaw;
    use crate::flow::interval_state::ProjectedObservation;
    use crate::loss::{CellStats, LossFunc, SplitObjective};
    use crate::split_result::ContinuousSplitOp;

    #[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
    struct ZeroGainLoss;

    #[typetag::serde(name = "ProjectedBuilderZeroGainLoss")]
    impl LossFunc for ZeroGainLoss {
        fn cell_loss(&self, _stats: &CellStats, _context: crate::loss::ScoreContext) -> f64 {
            0.0
        }

        fn clone_box(&self) -> Box<dyn LossFunc> {
            Box::new(self.clone())
        }
    }

    #[test]
    fn projected_histograms_share_sampled_membership_across_numeric_columns() {
        let x = PTFrame::from_columns([
            ("a", floats([1., 3., 2., 4.])),
            ("b", floats([4., 1., 3., 2.])),
        ])
        .unwrap();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let law =
            ProjectedLaw::from_observation(ProjectedObservation::new(0.2, 0.7).unwrap()).unwrap();
        let laws = vec![law; 4];
        let dataset = ProjectedFlowDataset::new(&features, &laws).unwrap();
        let bins = crate::x_split::histogram::HistogramXSplitStrategy::fit(&features, 4).unwrap();
        for (fraction, replace) in [(None, false), (Some(0.75), false), (Some(1.0), true)] {
            let config = TreeBuilderConfig {
                row_subsampling_per_tree: fraction,
                row_subsampling_per_tree_with_replacement: replace,
                ..Default::default()
            };
            let root = |strategy| {
                projected_root(
                    &dataset,
                    Cell::new(),
                    &config,
                    &mut StdRng::seed_from_u64(17),
                    strategy,
                )
            };
            let compact = root(Some(&bins));
            let full = root(None);
            assert_eq!(compact.w_xy, full.w_xy);
            for rows in [
                &compact.sorted.sorted_xy,
                &compact.sorted.sorted_x,
                &compact.sorted.sorted_y,
            ] {
                assert_eq!(rows.len(), 1);
                assert_eq!(
                    rows[flow_target_name()],
                    full.sorted.sorted_xy[flow_target_name()]
                );
            }
        }
    }

    #[test]
    fn projected_y_routing_keeps_crossing_laws_in_both_children() {
        let x = PTFrame::from_columns([("x", floats([50.0, 10.0, 40.0, 20.0, 30.0]))]).unwrap();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let laws = vec![
            ProjectedLaw::from_observation(ProjectedObservation::new(0.1, 0.4).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.6, 0.9).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.1, 0.6).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.4, 0.9).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.5, 0.5).unwrap()).unwrap(),
        ];
        let dataset = ProjectedFlowDataset::new(&features, &laws).unwrap();
        let mut root_cell = Cell::new();
        root_cell.set_rule(
            "x",
            Box::new(ContinuousInterval::new(
                f64::NEG_INFINITY,
                f64::INFINITY,
                true,
                true,
                None,
                true,
            )),
        );
        root_cell.set_rule(
            flow_target_name(),
            Box::new(ContinuousInterval::new(
                0.0,
                1.0,
                true,
                true,
                Some((0.0, 1.0)),
                true,
            )),
        );
        let mut parent = Node::root(&dataset, root_cell);
        for lists in [
            &mut parent.sorted.sorted_xy,
            &mut parent.sorted.sorted_y,
            &mut parent.sorted.sorted_x,
        ] {
            for rows in lists.values_mut() {
                let position = rows.iter().position(|&row| row == 2).unwrap();
                rows.insert(position + 1, 2);
            }
        }
        parent.w_xy = 6.0;
        parent.w_x = 6.0;
        parent.w_y = 6.0;
        let split = SplitPoint {
            col_name: flow_target_name().to_string(),
            split_kind: SplitKind::YSplit,
            none_to_left: true,
            gain: 1.0,
            left_stats: CellStats::new(2.8, 6.0, 2.8, 0.5),
            right_stats: CellStats::new(3.2, 6.0, 3.2, 0.5),
            op: Box::new(ContinuousSplitOp {
                threshold: 0.5,
                k_candidate: 0,
            }),
        };
        let (left_cell, right_cell) =
            parent
                .cell
                .apply_split(flow_target_name(), split.op.as_ref(), true);
        let left_rule = left_cell
            .get_rule(flow_target_name())
            .unwrap()
            .as_any()
            .downcast_ref::<ContinuousInterval>()
            .unwrap();
        let right_rule = right_cell
            .get_rule(flow_target_name())
            .unwrap()
            .as_any()
            .downcast_ref::<ContinuousInterval>()
            .unwrap();
        for (row, expected_left, expected_right) in [(2, 0.8, 0.2), (3, 0.2, 0.8)] {
            assert!((laws[row].mass_in_rule(left_rule).unwrap() - expected_left).abs() < 1e-12);
            assert!((laws[row].mass_in_rule(right_rule).unwrap() - expected_right).abs() < 1e-12);
        }
        let direct_left = parent.sorted.sorted_y[flow_target_name()]
            .iter()
            .map(|&row| laws[row as usize].mass_in_rule(left_rule).unwrap())
            .sum::<f64>();
        let direct_right = parent.sorted.sorted_y[flow_target_name()]
            .iter()
            .map(|&row| laws[row as usize].mass_in_rule(right_rule).unwrap())
            .sum::<f64>();
        assert!((direct_left - split.left_stats.w_y).abs() < 1e-12);
        assert!((direct_right - split.right_stats.w_y).abs() < 1e-12);

        let (left, right) =
            propagate_projected_y(&parent, &split, &dataset, left_cell, right_cell).unwrap();

        assert_eq!(left.sorted.sorted_xy[flow_target_name()], vec![0, 2, 2, 3]);
        assert_eq!(
            right.sorted.sorted_xy[flow_target_name()],
            vec![2, 2, 4, 3, 1]
        );
        assert_eq!(left.sorted.sorted_y[flow_target_name()], vec![0, 2, 2, 3]);
        assert_eq!(
            right.sorted.sorted_y[flow_target_name()],
            vec![2, 2, 4, 3, 1]
        );
        assert_eq!(left.sorted.sorted_xy["x"], vec![3, 2, 2, 0]);
        assert_eq!(right.sorted.sorted_xy["x"], vec![1, 3, 4, 2, 2]);
        assert_eq!(left.sorted.sorted_y["x"], vec![3, 2, 2, 0]);
        assert_eq!(right.sorted.sorted_y["x"], vec![1, 3, 4, 2, 2]);
        for column in ["x", flow_target_name()] {
            assert_eq!(left.sorted.sorted_x[column], parent.sorted.sorted_x[column]);
            assert_eq!(
                right.sorted.sorted_x[column],
                parent.sorted.sorted_x[column]
            );
        }
        assert_eq!((left.w_xy, left.w_y), (2.8, 2.8));
        assert_eq!((right.w_xy, right.w_y), (3.2, 3.2));
        assert_eq!((left.w_x, right.w_x), (parent.w_x, parent.w_x));
    }

    #[test]
    fn projected_builder_emits_additive_target_children() {
        let x = PTFrame::from_columns([("x", floats([0.0, 0.0, 0.0, 0.0]))]).unwrap();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let laws = vec![
            ProjectedLaw::from_observation(ProjectedObservation::new(0.1, 0.5).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.3, 0.7).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.4, 0.4).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.9, 0.9).unwrap()).unwrap(),
        ];
        let dataset = ProjectedFlowDataset::new(&features, &laws).unwrap();
        let config = TreeBuilderConfig {
            max_leaves: 3,
            restrictions: crate::split_result::SplitRestrictions {
                min_samples_xy: 0.1,
                min_samples_y: 0.1,
                ..Default::default()
            },
            seed: Some(7),
            ..Default::default()
        };
        let tree = build_projected_tree(
            config,
            &dataset,
            Arc::new(DTypeRegistry::default()),
            &SplitObjective::Hellinger,
            ProjectedTargetCandidatePolicy::Exhaustive,
            None,
        )
        .unwrap();
        let mut found_target = false;
        for record in &tree.split_history {
            if record.split_kind == SplitKind::YSplit {
                found_target = true;
                let parent = &tree.nodes[record.parent_index];
                let left = &tree.nodes[record.left_child_index];
                let right = &tree.nodes[record.right_child_index];
                assert!((left.w_xy + right.w_xy - parent.w_xy).abs() < 1e-10);
                assert_eq!(left.w_x, parent.w_x);
                assert_eq!(right.w_x, parent.w_x);
            }
        }
        assert!(
            found_target,
            "fixture must produce a projected target split"
        );
        let record = &tree.split_history[0];
        let parent = &tree.nodes[record.parent_index];
        let left = &tree.nodes[record.left_child_index];
        let right = &tree.nodes[record.right_child_index];
        let stats = |node: &crate::FittedNode| {
            CellStats::new(node.w_xy, node.w_x, node.w_y, node.cell.target_volume())
        };
        let gain = LossFunc::gain(
            &SplitObjective::Hellinger,
            &stats(parent),
            &stats(left),
            &stats(right),
            crate::ReferenceMeasure::Geometric.context(dataset.n_rows() as f64),
        );
        assert!((gain - record.gain).abs() < 1e-12);
    }

    #[test]
    fn projected_selection_propagates_invalid_integrated_mass() {
        let x = PTFrame::from_columns([("x", floats([0., 1.]))]).unwrap();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let laws: Vec<_> = [0.2, 0.8]
            .into_iter()
            .map(|v| {
                ProjectedLaw::from_observation(ProjectedObservation::new(v, v).unwrap()).unwrap()
            })
            .collect();
        let dataset = ProjectedFlowDataset::new(&features, &laws).unwrap();
        let mut cell = Cell::new();
        cell.set_rule(
            flow_target_name(),
            Box::new(ContinuousInterval::new(
                0.,
                1.,
                true,
                true,
                Some((0., 1.)),
                true,
            )),
        );
        let mut root = Node::root(&dataset, cell);
        root.w_y = f64::NAN;
        let result = select_projected_y_split(
            crate::selection::SelectionRequest::default(),
            &OnceCell::new(),
            &root,
            &dataset,
            &ZeroGainLoss,
            &Default::default(),
            ProjectedTargetCandidatePolicy::Exhaustive,
            None,
            crate::ReferenceMeasure::Geometric.context(2.),
        );
        assert!(matches!(result,Err(FitError::Numerical(msg)) if msg.contains("stored mass")));
    }

    #[test]
    fn uniform_projected_search_weights_x_and_y_by_feasible_cuts() {
        let x = PTFrame::from_columns([("x", floats([0., 0., 1., 1., 1.]))]).unwrap();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let laws: Vec<_> = [0.1, 0.3, 0.5, 0.7, 0.9]
            .into_iter()
            .map(|v| {
                ProjectedLaw::from_observation(ProjectedObservation::new(v, v).unwrap()).unwrap()
            })
            .collect();
        let dataset = ProjectedFlowDataset::new(&features, &laws).unwrap();
        let mut counts = [0usize; 5];
        for seed in 0..1000 {
            let config = TreeBuilderConfig {
                max_leaves: 2,
                seed: Some(seed),
                split_selection: crate::selection::SplitSelection::Uniform,
                restrictions: crate::split_result::SplitRestrictions {
                    min_gain: 0.,
                    min_samples_xy: 0.1,
                    min_samples_x: 0.1,
                    min_samples_y: 0.1,
                    ..Default::default()
                },
                ..Default::default()
            };
            let tree = build_projected_tree(
                config,
                &dataset,
                Arc::new(DTypeRegistry::default()),
                &ZeroGainLoss,
                ProjectedTargetCandidatePolicy::Exhaustive,
                None,
            )
            .unwrap();
            let split = &tree.split_history[0];
            let slot = if split.split_kind == SplitKind::XSplit {
                0
            } else {
                tree.nodes[split.left_child_index].w_y as usize
            };
            counts[slot] += 1;
        }
        assert!(
            counts.into_iter().all(|n| (150..=250).contains(&n)),
            "{counts:?}"
        );
    }

    #[test]
    fn projected_builder_rejects_zero_gain_at_positive_threshold() {
        let x = PTFrame::from_columns([("x", floats([0.0, 0.0, 0.0, 0.0]))]).unwrap();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let laws = vec![
            ProjectedLaw::from_observation(ProjectedObservation::new(0.1, 0.2).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.3, 0.4).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.6, 0.7).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.8, 0.9).unwrap()).unwrap(),
        ];
        let dataset = ProjectedFlowDataset::new(&features, &laws).unwrap();
        let config = TreeBuilderConfig {
            max_leaves: 3,
            restrictions: crate::split_result::SplitRestrictions {
                min_samples_xy: 0.0,
                min_samples_x: 0.0,
                min_samples_y: 0.0,
                min_samples_split: 0.0,
                min_gain: f64::from_bits(1),
                ..Default::default()
            },
            seed: Some(7),
            ..Default::default()
        };

        let tree = build_projected_tree(
            config,
            &dataset,
            Arc::new(DTypeRegistry::default()),
            &ZeroGainLoss,
            ProjectedTargetCandidatePolicy::Exhaustive,
            None,
        )
        .unwrap();

        assert!(tree.split_history.is_empty());
    }

    #[test]
    fn projected_builder_split_budgets_disable_only_the_capped_side() {
        let x = PTFrame::from_columns([("x", floats([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]))])
            .unwrap();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let observations = [0.05, 0.15, 0.30, 0.40, 0.60, 0.70, 0.85, 0.95];
        let laws = observations
            .into_iter()
            .map(|value| {
                ProjectedLaw::from_observation(ProjectedObservation::new(value, value).unwrap())
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let dataset = ProjectedFlowDataset::new(&features, &laws).unwrap();

        for (max_x_splits, max_y_splits, allowed_kind) in [
            (Some(0), None, SplitKind::YSplit),
            (None, Some(0), SplitKind::XSplit),
        ] {
            let config = TreeBuilderConfig {
                max_leaves: 6,
                max_x_splits,
                max_y_splits,
                restrictions: crate::split_result::SplitRestrictions {
                    min_samples_xy: 0.1,
                    min_samples_x: 0.1,
                    min_samples_y: 0.1,
                    min_gain: 0.0,
                    ..Default::default()
                },
                seed: Some(7),
                ..Default::default()
            };
            let tree = build_projected_tree(
                config,
                &dataset,
                Arc::new(DTypeRegistry::default()),
                &SplitObjective::Nll,
                ProjectedTargetCandidatePolicy::Exhaustive,
                None,
            )
            .unwrap();

            assert!(
                !tree.split_history.is_empty(),
                "the uncapped projected split side must remain available"
            );
            assert!(
                tree.split_history
                    .iter()
                    .all(|record| record.split_kind == allowed_kind),
                "the projected builder must exclude the capped split side"
            );
        }
    }

    #[test]
    fn projected_builder_split_budgets_are_global_per_kind() {
        let x = PTFrame::from_columns([("x", floats([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]))])
            .unwrap();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let observations = [0.05, 0.15, 0.30, 0.40, 0.60, 0.70, 0.85, 0.95];
        let laws = observations
            .into_iter()
            .map(|value| {
                ProjectedLaw::from_observation(ProjectedObservation::new(value, value).unwrap())
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let dataset = ProjectedFlowDataset::new(&features, &laws).unwrap();
        let config = TreeBuilderConfig {
            max_leaves: 6,
            max_x_splits: Some(1),
            max_y_splits: Some(1),
            restrictions: crate::split_result::SplitRestrictions {
                min_samples_xy: 0.1,
                min_samples_x: 0.1,
                min_samples_y: 0.1,
                min_gain: 0.0,
                ..Default::default()
            },
            seed: Some(7),
            ..Default::default()
        };
        let tree = build_projected_tree(
            config,
            &dataset,
            Arc::new(DTypeRegistry::default()),
            &SplitObjective::Nll,
            ProjectedTargetCandidatePolicy::Exhaustive,
            None,
        )
        .unwrap();
        let x_splits = tree
            .split_history
            .iter()
            .filter(|record| record.split_kind == SplitKind::XSplit)
            .count();
        let y_splits = tree
            .split_history
            .iter()
            .filter(|record| record.split_kind == SplitKind::YSplit)
            .count();

        assert_eq!(x_splits, 1);
        assert_eq!(y_splits, 1);
    }
}
