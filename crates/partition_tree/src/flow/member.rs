use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
#[cfg(feature = "flow-fit-telemetry")]
use std::time::Instant;

use crate::api::{FitError, PredictError};
use serde::{Deserialize, Serialize};

use crate::dataset_view::DatasetView;
use crate::dataset_view::NativeDataset;
use crate::dtype_plugin::DTypeRegistry;
#[cfg(feature = "flow-fit-telemetry")]
use crate::flow::FlowRoundTelemetry;
use crate::flow::dataset::FlowDatasetView;
use crate::flow::fiber_law::ProjectedLaw;
use crate::flow::flow_tree::FlowPartitionTree;
use crate::flow::interval_state::ProjectedObservation;
use crate::flow::layer::FlowLayer;
use crate::flow::projected_builder::build_projected_tree;
use crate::flow::projected_dataset::ProjectedFlowDataset;
use crate::flow::projected_split::ProjectedTargetCandidatePolicy;
#[cfg(feature = "flow-fit-telemetry")]
use crate::flow::telemetry::RoundCounters;
use crate::flow::transport::{CDF_ROUNDOFF, PiecewiseLinearMap, Wide};
use crate::flow::validation::{
    ContinuousValidationPayload, ContinuousValidationScorer, EarlyStoppingMonitor,
    ProjectedValidationScorer, QuantizedValidationPayload,
};
use crate::split_searcher::XSplitStrategy;
use crate::tree_builder::TreeBuilder;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowMember {
    pub layers: Vec<FlowLayer>,
    /// Attempted-layer validation scores for this member. Units follow the
    /// selected criterion: transformed-unit log loss for NLL, or original
    /// target units for exact predictive-median MAE and the ten-midpoint-quantile
    /// CRPS approximation.
    pub validation_losses: Vec<f64>,
    #[cfg(feature = "flow-fit-telemetry")]
    #[serde(skip)]
    pub fit_telemetry: Vec<FlowRoundTelemetry>,
}

impl FlowMember {
    pub(super) fn fitted_layers(&self) -> Result<&[FlowLayer], PredictError> {
        if self.layers.is_empty() {
            Err(PredictError::Numerical(
                "fitted flow member has no retained layers".into(),
            ))
        } else {
            Ok(&self.layers)
        }
    }

    /// Number of retained flow layers in this complete member path.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Per-layer learning rates for this complete member path.
    pub fn fitted_learning_rates(&self) -> Vec<f64> {
        self.layers.iter().map(|layer| layer.eta).collect()
    }

    /// Compose this member's complete ordered layer path into one terminal map
    /// per query row. Ensemble prediction averages only these completed maps.
    #[cfg(test)]
    pub(crate) fn terminal_maps(
        &self,
        view: &dyn DatasetView,
    ) -> Result<Vec<PiecewiseLinearMap>, PredictError> {
        self.terminal_maps_with_parallelism(view, true)
    }

    pub(super) fn terminal_maps_with_parallelism(
        &self,
        view: &dyn DatasetView,
        parallel: bool,
    ) -> Result<Vec<PiecewiseLinearMap>, PredictError> {
        self.fitted_layers()?;
        catch_unwind(AssertUnwindSafe(|| self.try_terminal_maps(view, parallel))).map_err(|_| {
            PredictError::Numerical(
                "fitted flow member map construction or composition panicked".to_string(),
            )
        })?
    }

    pub(crate) fn transport_values(
        &self,
        view: &dyn DatasetView,
        initial_values: &[f64],
    ) -> Result<Vec<f64>, PredictError> {
        self.fitted_layers()?;
        if initial_values.len() != view.n_rows() {
            return Err(PredictError::InvalidInput(format!(
                "flow member transport requires one value per query row; got {} values and {} rows",
                initial_values.len(),
                view.n_rows()
            )));
        }
        catch_unwind(AssertUnwindSafe(|| {
            let mut values = initial_values.to_vec();
            let mut errors = vec![0.0; values.len()];
            for layer in &self.layers {
                let maps = layer.damped_maps(view)?;
                if maps.len() != values.len() {
                    return Err(PredictError::Numerical(format!(
                        "flow layer produced {} maps for {} row states",
                        maps.len(),
                        values.len()
                    )));
                }
                for (row, map) in maps.iter().enumerate() {
                    validate_terminal_map(map)?;
                    (values[row], errors[row]) = map.eval_with_error(values[row], errors[row]);
                }
            }
            if errors.iter().any(|&error| error > CDF_ROUNDOFF) {
                let mut states = initial_values
                    .iter()
                    .copied()
                    .map(Wide::from)
                    .collect::<Vec<_>>();
                for layer in &self.layers {
                    for (row, map) in layer.damped_maps(view)?.iter().enumerate() {
                        if errors[row] > CDF_ROUNDOFF {
                            states[row] = states[row].eval(map);
                        }
                    }
                }
                for (row, state) in states.into_iter().enumerate() {
                    if errors[row] > CDF_ROUNDOFF {
                        values[row] = state.rounded();
                    }
                }
            }
            Ok(values)
        }))
        .map_err(|_| {
            PredictError::Numerical(
                "fitted flow member map construction or scalar transport panicked".to_string(),
            )
        })?
    }

    fn try_terminal_maps(
        &self,
        view: &dyn DatasetView,
        parallel: bool,
    ) -> Result<Vec<PiecewiseLinearMap>, PredictError> {
        let mut maps = compose_layer_range(&self.layers, view, parallel)?;
        if maps.iter().any(Option::is_none) {
            let mut paths = (0..maps.len()).map(|_| Vec::new()).collect::<Vec<_>>();
            for layer in &self.layers {
                for (row, layer_map) in layer.damped_maps(view)?.into_iter().enumerate() {
                    if maps[row].is_none() {
                        paths[row].push(layer_map);
                    }
                }
            }
            for (map, path) in maps.iter_mut().zip(paths) {
                if map.is_none() {
                    let composed =
                        PiecewiseLinearMap::compose_precisely(&path.iter().collect::<Vec<_>>());
                    validate_terminal_map(&composed)?;
                    *map = Some(composed);
                }
            }
        }
        Ok(maps.into_iter().map(Option::unwrap).collect())
    }

    #[cfg(test)]
    pub(crate) fn terminal_maps_reference(
        &self,
        view: &dyn DatasetView,
    ) -> Result<Vec<PiecewiseLinearMap>, PredictError> {
        let maps_by_layer = self
            .layers
            .iter()
            .map(|layer| layer.damped_maps(view))
            .collect::<Result<Vec<_>, _>>()?;
        for maps in &maps_by_layer {
            for map in maps {
                validate_terminal_map(map)?;
            }
        }
        Ok((0..view.n_rows())
            .map(|row| {
                PiecewiseLinearMap::compose_sequence(maps_by_layer.iter().map(|maps| &maps[row]))
            })
            .collect())
    }
}

fn compose_layer_range(
    layers: &[FlowLayer],
    view: &dyn DatasetView,
    parallel: bool,
) -> Result<Vec<Option<PiecewiseLinearMap>>, PredictError> {
    match layers {
        [] => Err(PredictError::Numerical(
            "fitted flow member has no retained layers".to_string(),
        )),
        [layer] => {
            let maps = layer.damped_maps(view)?;
            for map in &maps {
                validate_terminal_map(map)?;
            }
            Ok(maps.into_iter().map(Some).collect())
        }
        _ => {
            let midpoint = layers.len() / 2;
            let (earlier, later) = layers.split_at(midpoint);
            let (inner, outer) = if parallel {
                rayon::join(
                    || compose_layer_range(earlier, view, true),
                    || compose_layer_range(later, view, true),
                )
            } else {
                (
                    compose_layer_range(earlier, view, false),
                    compose_layer_range(later, view, false),
                )
            };
            compose_map_batches(inner?, outer?)
        }
    }
}

fn compose_map_batches(
    inner: Vec<Option<PiecewiseLinearMap>>,
    outer: Vec<Option<PiecewiseLinearMap>>,
) -> Result<Vec<Option<PiecewiseLinearMap>>, PredictError> {
    if inner.len() != outer.len() {
        return Err(PredictError::Numerical(format!(
            "flow layer composition row mismatch: {} inner maps and {} outer maps",
            inner.len(),
            outer.len()
        )));
    }
    inner
        .into_iter()
        .zip(outer)
        .map(|(inner, outer)| {
            let Some((inner, outer)) = inner.zip(outer) else {
                return Ok(None);
            };
            let composed = outer.try_compose(&inner);
            if let Some(map) = &composed {
                validate_terminal_map(map)?;
            }
            Ok(composed)
        })
        .collect()
}

pub(super) fn validate_terminal_map(map: &PiecewiseLinearMap) -> Result<(), PredictError> {
    let valid = map.knots_x.len() >= 2
        && map.knots_x.len() == map.knots_y.len()
        && map.knots_x.first() == Some(&0.0)
        && map.knots_x.last() == Some(&1.0)
        && map.knots_y.first() == Some(&0.0)
        && map.knots_y.last() == Some(&1.0)
        && map.knots_x.iter().all(|value| value.is_finite())
        && map.knots_y.iter().all(|value| value.is_finite())
        && map.knots_x.windows(2).all(|window| window[0] < window[1])
        && map.knots_y.windows(2).all(|window| window[0] < window[1]);
    if valid {
        Ok(())
    } else {
        Err(PredictError::Numerical(
            "fitted flow member produced an invalid terminal map".to_string(),
        ))
    }
}

pub(super) struct MemberFitInputs<'a> {
    pub training_features: &'a NativeDataset,
    pub initial_u_train: &'a [f64],
    pub validation: Option<ContinuousValidationInputs<'a>>,
    pub x_strategy: Option<&'a dyn XSplitStrategy>,
    pub registry: Arc<DTypeRegistry>,
    pub resolved_seed: Option<u64>,
}

pub(super) struct ContinuousValidationInputs<'a> {
    pub view: &'a dyn DatasetView,
    pub payload: ContinuousValidationPayload<'a>,
}

pub(super) struct ProjectedMemberFitInputs<'a> {
    pub target_policy: ProjectedTargetCandidatePolicy,
    pub training_features: &'a NativeDataset,
    pub initial_train: &'a [ProjectedObservation],
    pub validation: Option<QuantizedValidationInputs<'a>>,
    pub x_strategy: Option<&'a dyn XSplitStrategy>,
    pub registry: Arc<DTypeRegistry>,
    pub resolved_seed: Option<u64>,
}

pub(super) struct QuantizedValidationInputs<'a> {
    pub view: &'a dyn DatasetView,
    pub payload: QuantizedValidationPayload<'a>,
}

pub(super) fn fit_member(
    estimator: &FlowPartitionTree,
    inputs: MemberFitInputs<'_>,
) -> Result<FlowMember, FitError> {
    let mut u_train = inputs.initial_u_train.to_vec();
    let mut training_view = FlowDatasetView::new(inputs.training_features, &u_train)?;
    let mut validation = inputs
        .validation
        .map(|validation| {
            let scorer =
                ContinuousValidationScorer::new(validation.payload, validation.view.n_rows())?;
            Ok((
                validation.view,
                scorer,
                EarlyStoppingMonitor::new(estimator.early_stopping_rounds),
            ))
        })
        .transpose()?;
    let mut layers = Vec::with_capacity(estimator.n_rounds);
    let mut validation_losses = Vec::new();
    #[cfg(feature = "flow-fit-telemetry")]
    let fit_telemetry = Vec::new();
    for layer_index in 0..estimator.n_rounds {
        let eta = estimator
            .learning_rate
            .rate_at(layer_index, estimator.n_rounds);
        training_view.set_target(&u_train)?;
        let builder = TreeBuilder::new(
            estimator.layer_builder_config(inputs.resolved_seed, layer_index, eta),
            estimator.layer_loss(eta),
            Arc::clone(&inputs.registry),
        )?;
        let tree = match inputs.x_strategy {
            Some(strategy) => builder.build_with_x_strategy(&training_view, strategy),
            None => builder.build(&training_view),
        };
        let layer = FlowLayer::new(
            tree,
            eta,
            estimator.leaf_smoothing_lambda,
            estimator.leaf_density_floor,
        );

        let training_maps = layer
            .damped_maps(&training_view)
            .map_err(|error| FitError::Numerical(error.to_string()))?;
        for (u, map) in u_train.iter_mut().zip(&training_maps) {
            *u = map.eval(*u);
        }

        let layer_count = layers.len() + 1;
        let mut should_stop = false;
        if let Some((validation_view, scorer, monitor)) = validation.as_mut() {
            let validation_maps = layer
                .damped_maps(*validation_view)
                .map_err(|error| FitError::Numerical(error.to_string()))?;
            let loss = scorer.update(&validation_maps, layer_count)?;
            if !loss.is_finite() {
                return Err(FitError::Numerical(format!(
                    "Flow validation loss is non-finite at layer {layer_count}"
                )));
            }
            validation_losses.push(loss);
            should_stop = monitor.observe(loss, layer_count);
        }

        layers.push(layer);
        if should_stop {
            break;
        }
    }

    if let Some((_, _, monitor)) = validation.filter(|_| estimator.early_stopping_rounds.is_some())
    {
        let keep = monitor.best_layer_count();
        debug_assert!(keep > 0);
        layers.truncate(keep);
    }

    Ok(FlowMember {
        layers,
        validation_losses,
        #[cfg(feature = "flow-fit-telemetry")]
        fit_telemetry,
    })
}

pub(super) fn fit_projected_member(
    estimator: &FlowPartitionTree,
    inputs: ProjectedMemberFitInputs<'_>,
) -> Result<FlowMember, FitError> {
    let mut train = inputs
        .initial_train
        .iter()
        .copied()
        .map(ProjectedLaw::from_observation)
        .collect::<Result<Vec<_>, _>>()
        .map_err(FitError::Numerical)?;
    let mut validation = inputs
        .validation
        .map(|validation| {
            let scorer =
                ProjectedValidationScorer::new(validation.payload, validation.view.n_rows())?;
            Ok((
                validation.view,
                scorer,
                EarlyStoppingMonitor::new(estimator.early_stopping_rounds),
            ))
        })
        .transpose()?;
    let mut layers = Vec::with_capacity(estimator.n_rounds);
    let mut validation_losses = Vec::new();
    #[cfg(feature = "flow-fit-telemetry")]
    let mut fit_telemetry = Vec::with_capacity(estimator.n_rounds);
    for layer_index in 0..estimator.n_rounds {
        #[cfg(feature = "flow-fit-telemetry")]
        let counters = Arc::new(RoundCounters::default());
        let eta = estimator
            .learning_rate
            .rate_at(layer_index, estimator.n_rounds);
        let training_dataset = ProjectedFlowDataset::new(inputs.training_features, &train)?;
        let config = estimator.layer_builder_config(inputs.resolved_seed, layer_index, eta);
        let loss = estimator.layer_loss(eta);
        #[cfg(feature = "flow-fit-telemetry")]
        let tree_started = Instant::now();
        let tree = build_projected_tree(
            config,
            &training_dataset,
            Arc::clone(&inputs.registry),
            loss.as_ref(),
            inputs.target_policy,
            inputs.x_strategy,
            #[cfg(feature = "flow-fit-telemetry")]
            Arc::clone(&counters),
        )?;
        #[cfg(feature = "flow-fit-telemetry")]
        let tree_seconds = tree_started.elapsed().as_secs_f64();
        let layer = FlowLayer::new(
            tree,
            eta,
            estimator.leaf_smoothing_lambda,
            estimator.leaf_density_floor,
        );
        #[cfg(feature = "flow-fit-telemetry")]
        let map_started = Instant::now();
        let training_maps = layer
            .damped_maps(&training_dataset)
            .map_err(|error| FitError::Numerical(error.to_string()))?;
        #[cfg(feature = "flow-fit-telemetry")]
        let map_seconds = map_started.elapsed().as_secs_f64();
        drop(training_dataset);
        #[cfg(feature = "flow-fit-telemetry")]
        let transport_started = Instant::now();
        transport_projected_laws(&mut train, &training_maps, layer_index)?;
        #[cfg(feature = "flow-fit-telemetry")]
        let transport_seconds = transport_started.elapsed().as_secs_f64();

        let layer_count = layers.len() + 1;
        let mut should_stop = false;
        #[cfg(feature = "flow-fit-telemetry")]
        let mut validation_seconds = 0.0;
        if let Some((view, scorer, monitor)) = validation.as_mut() {
            #[cfg(feature = "flow-fit-telemetry")]
            let validation_started = Instant::now();
            let maps = layer
                .damped_maps(*view)
                .map_err(|error| FitError::Numerical(error.to_string()))?;
            let loss = scorer.update(&maps, layer_count)?;
            if !loss.is_finite() {
                return Err(FitError::Numerical(format!(
                    "projected validation loss is non-finite at layer {layer_count}"
                )));
            }
            validation_losses.push(loss);
            should_stop = monitor.observe(loss, layer_count);
            #[cfg(feature = "flow-fit-telemetry")]
            {
                validation_seconds = validation_started.elapsed().as_secs_f64();
            }
        }
        #[cfg(feature = "flow-fit-telemetry")]
        {
            let total_segments = train.iter().map(|law| law.segment_count().max(1)).sum();
            let max_segments_per_row = train
                .iter()
                .map(|law| law.segment_count().max(1))
                .max()
                .unwrap_or(0);
            let mut telemetry = counters.snapshot();
            telemetry.layer_index = layer_index;
            telemetry.tree_seconds = tree_seconds;
            telemetry.map_seconds = map_seconds;
            telemetry.transport_seconds = transport_seconds;
            telemetry.validation_seconds = validation_seconds;
            telemetry.total_segments = total_segments;
            telemetry.max_segments_per_row = max_segments_per_row;
            fit_telemetry.push(telemetry);
        }
        layers.push(layer);
        if should_stop {
            break;
        }
    }
    if let Some((_, _, monitor)) = validation.filter(|_| estimator.early_stopping_rounds.is_some())
    {
        let keep = monitor.best_layer_count();
        debug_assert!(keep > 0);
        layers.truncate(keep);
    }
    Ok(FlowMember {
        layers,
        validation_losses,
        #[cfg(feature = "flow-fit-telemetry")]
        fit_telemetry,
    })
}

fn transport_projected_laws(
    laws: &mut Vec<ProjectedLaw>,
    maps: &[PiecewiseLinearMap],
    layer_index: usize,
) -> Result<(), FitError> {
    if laws.len() != maps.len() {
        return Err(FitError::Numerical(format!(
            "projected law transport map count mismatch at layer {layer_index}: {} projected laws and {} maps",
            laws.len(),
            maps.len()
        )));
    }
    // Transport the complete batch before mutation so a malformed map cannot
    // leave only a prefix of rows transported.
    let transported = laws
        .iter()
        .zip(maps)
        .enumerate()
        .map(|(row, (law, map))| {
            law.uniform_reprojection(map).map_err(|error| {
                FitError::Numerical(format!(
                    "projected law transport failed at layer {layer_index}, row {row}: {error}"
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    *laws = transported;
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::PTFrame;
    use crate::flow::test_frame::floats;

    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::cell::Cell;
    use crate::dataset_view::{ColumnView, LogicalDTypeKind};
    use crate::flow::flow_tree::FlowPartitionTree;
    use crate::loss::LossFunc;
    use crate::node::Node;
    use crate::split_result::{SplitPoint, SplitRestrictions};

    use super::*;

    struct CountingNoSplitStrategy {
        calls: AtomicUsize,
    }

    impl XSplitStrategy for CountingNoSplitStrategy {
        fn supports(&self, kind: LogicalDTypeKind) -> bool {
            kind == LogicalDTypeKind::Continuous
        }

        fn search(
            &self,
            _node: &Node,
            _cell: &Cell,
            _col: &dyn ColumnView,
            _dataset: &dyn DatasetView,
            _loss: &dyn LossFunc,
            _restrictions: &SplitRestrictions,
            _max_candidate_split_points: Option<usize>,
            _context: crate::loss::ScoreContext,
        ) -> Option<SplitPoint> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    fn fitted_member_fixture(n_rounds: usize) -> (FlowMember, PTFrame) {
        let x0 = (0..96).map(|row| row as f64 / 95.0).collect::<Vec<_>>();
        let x1 = (0..96)
            .map(|row| ((row * 17) % 96) as f64 / 95.0)
            .collect::<Vec<_>>();
        let y_values = x0
            .iter()
            .zip(&x1)
            .map(|(&a, &b)| 2.0 * a + (3.0 * b).sin())
            .collect::<Vec<_>>();
        let x = PTFrame::from_columns([("x0", floats(x0)), ("x1", floats(x1))]).unwrap();
        let y = PTFrame::from_columns([("y", floats(y_values))]).unwrap();
        let mut estimator = FlowPartitionTree {
            n_rounds,
            max_depth: 3,
            max_leaves: 6,
            seed: Some(73),
            ..Default::default()
        };
        estimator.fit_frames(&x, &y).unwrap();
        (estimator.members.remove(0), x.slice(0, 12))
    }

    #[test]
    fn recursive_terminal_maps_match_layer_matrix_reference() {
        for n_rounds in [1, 6, 15] {
            let (member, query) = fitted_member_fixture(n_rounds);
            let features = NativeDataset::presorted(&query, &HashMap::new()).unwrap();
            let expected = member.terminal_maps_reference(&features).unwrap();
            let actual = member.terminal_maps(&features).unwrap();

            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(&expected) {
                let mut knots = actual.knots_x.clone();
                knots.extend_from_slice(&expected.knots_x);
                knots.sort_by(f64::total_cmp);
                knots.dedup();
                for knot in knots {
                    assert!((actual.eval(knot) - expected.eval(knot)).abs() <= 1e-12);
                }
            }
        }
    }

    #[test]
    fn direct_member_transport_matches_terminal_map_evaluation() {
        let (member, query) = fitted_member_fixture(7);
        let features = NativeDataset::presorted(&query, &HashMap::new()).unwrap();
        let initial = (0..query.height())
            .map(|row| 0.05 + 0.9 * row as f64 / query.height() as f64)
            .collect::<Vec<_>>();
        let maps = member.terminal_maps_reference(&features).unwrap();
        let expected = maps
            .iter()
            .zip(&initial)
            .map(|(map, &value)| map.eval(value))
            .collect::<Vec<_>>();
        let actual = member.transport_values(&features, &initial).unwrap();

        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-12);
        }
    }

    #[test]
    fn direct_member_transport_rejects_row_length_mismatch() {
        let (member, query) = fitted_member_fixture(1);
        let features = NativeDataset::presorted(&query, &HashMap::new()).unwrap();
        assert!(matches!(
            member.transport_values(&features, &[0.5]),
            Err(PredictError::InvalidInput(_))
        ));
    }

    #[test]
    fn projected_law_transport_reuniformizes_kinked_and_affine_fibers() {
        let mut laws = [
            ProjectedObservation::new(0.25, 0.75).unwrap(),
            ProjectedObservation::new(0.2, 0.4).unwrap(),
        ]
        .into_iter()
        .map(ProjectedLaw::from_observation)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
        let maps = [
            PiecewiseLinearMap::from_density_segments(&[(0.5, 0.0, 0.5), (1.5, 0.5, 1.0)]),
            PiecewiseLinearMap::from_density_segments(&[(1.0, 0.0, 1.0)]),
        ];

        transport_projected_laws(&mut laws, &maps, 7).unwrap();

        assert_eq!(laws[0].segment_count(), 1);
        assert_eq!(laws[0].support(), (0.125, 0.625));
        assert!((laws[0].mass_in_bounds(0.125, 0.25).unwrap() - 0.25).abs() < 1e-12);
        assert!((laws[0].mass_in_bounds(0.25, 0.625).unwrap() - 0.75).abs() < 1e-12);
        assert_eq!(laws[1].segment_count(), 1);
        assert_eq!(laws[1].support(), (0.2, 0.4));
        assert!((laws[1].mass_in_bounds(0.2, 0.4).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn projected_law_transport_rejects_map_count_mismatch() {
        let mut laws = vec![
            ProjectedLaw::from_observation(ProjectedObservation::new(0.2, 0.8).unwrap()).unwrap(),
        ];

        let error = transport_projected_laws(&mut laws, &[], 3).unwrap_err();

        assert!(matches!(
            error,
            FitError::Numerical(message)
                if message.contains("layer 3")
                    && message.contains("1 projected laws")
                    && message.contains("0 maps")
        ));
    }

    #[test]
    fn failed_projected_law_batch_transport_is_atomic_and_contextual() {
        let mut laws = [
            ProjectedObservation::new(0.2, 0.4).unwrap(),
            ProjectedObservation::new(0.6, 0.8).unwrap(),
        ]
        .into_iter()
        .map(ProjectedLaw::from_observation)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
        let original = laws.clone();
        let maps = [
            PiecewiseLinearMap::from_density_segments(&[(1.0, 0.0, 1.0)]),
            PiecewiseLinearMap {
                knots_x: vec![0.0, 1.0],
                knots_y: vec![0.0, f64::NAN],
            },
        ];

        let error = transport_projected_laws(&mut laws, &maps, 11).unwrap_err();

        assert!(matches!(
            error,
            FitError::Numerical(message)
                if message.contains("layer 11") && message.contains("row 1")
        ));
        assert_eq!(laws, original);
    }

    #[test]
    fn projected_fit_stops_after_patience_and_returns_best_prefix() {
        let training_frame = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0, 3.0]))]).unwrap();
        let validation_frame = PTFrame::from_columns([("x", floats([4.0]))]).unwrap();
        let labels = HashMap::new();
        let training_features = NativeDataset::presorted(&training_frame, &labels).unwrap();
        let validation_features = NativeDataset::presorted(&validation_frame, &labels).unwrap();
        let initial_train = [
            ProjectedObservation::new(0.0, 0.0).unwrap(),
            ProjectedObservation::new(0.25, 0.5).unwrap(),
            ProjectedObservation::new(0.5, 0.75).unwrap(),
            ProjectedObservation::new(0.75, 1.0).unwrap(),
        ];
        let validation_state = [ProjectedObservation::new(0.25, 0.75).unwrap()];
        let strategy = CountingNoSplitStrategy {
            calls: AtomicUsize::new(0),
        };
        let estimator = FlowPartitionTree {
            n_rounds: 10,
            max_leaves: 1,
            early_stopping_rounds: Some(2),
            seed: Some(19),
            ..Default::default()
        };

        let fitted = fit_projected_member(
            &estimator,
            ProjectedMemberFitInputs {
                target_policy: ProjectedTargetCandidatePolicy::Exhaustive,
                training_features: &training_features,
                initial_train: &initial_train,
                validation: Some(QuantizedValidationInputs {
                    view: &validation_features,
                    payload: QuantizedValidationPayload::Nll {
                        initial: &validation_state,
                    },
                }),
                x_strategy: Some(&strategy),
                registry: Arc::new(DTypeRegistry::default()),
                resolved_seed: Some(19),
            },
        )
        .unwrap();

        assert_eq!(strategy.calls.load(Ordering::Relaxed), 3);
        assert_eq!(fitted.layers.len(), 1);
        assert_eq!(fitted.validation_losses.len(), 3);
        assert_eq!(
            fitted.validation_losses[0].to_bits(),
            (-0.5_f64.ln()).to_bits()
        );
        #[cfg(feature = "flow-fit-telemetry")]
        {
            assert_eq!(fitted.fit_telemetry.len(), 3);
            assert!(fitted.fit_telemetry.len() > fitted.layers.len());
            assert!(
                fitted
                    .fit_telemetry
                    .iter()
                    .all(|round| round.total_segments >= initial_train.len())
            );
            assert!(
                fitted
                    .fit_telemetry
                    .iter()
                    .all(|round| round.max_segments_per_row >= 1)
            );
            assert!(fitted.fit_telemetry.iter().all(|round| {
                round.tree_seconds > 0.0
                    && round.map_seconds > 0.0
                    && round.transport_seconds > 0.0
                    && round.validation_seconds > 0.0
            }));
        }
    }

    #[test]
    fn monitor_without_patience_tracks_global_best_without_stopping() {
        let mut monitor = EarlyStoppingMonitor::new(None);

        assert!(!monitor.observe(0.8, 1));
        assert!(!monitor.observe(0.6, 2));
        assert!(!monitor.observe(0.7, 3));
        assert!(!monitor.observe(0.5, 4));
        assert_eq!(monitor.best_layer_count(), 4);
    }

    #[test]
    fn monitor_counts_equal_losses_as_misses_and_resets_on_improvement() {
        let mut monitor = EarlyStoppingMonitor::new(Some(2));

        assert!(!monitor.observe(1.0, 1));
        assert!(!monitor.observe(1.0, 2));
        assert!(!monitor.observe(0.9, 3));
        assert!(!monitor.observe(0.9, 4));
        assert!(monitor.observe(1.1, 5));
        assert_eq!(monitor.best_layer_count(), 3);
    }

    #[test]
    fn monitor_stops_after_exact_patience() {
        let mut monitor = EarlyStoppingMonitor::new(Some(3));

        assert!(!monitor.observe(0.5, 1));
        assert!(!monitor.observe(0.6, 2));
        assert!(!monitor.observe(0.7, 3));
        assert!(monitor.observe(0.8, 4));
        assert_eq!(monitor.best_layer_count(), 1);
    }
    #[test]
    fn layer_composition_rejects_short_and_extra_map_batches() {
        let short = compose_map_batches(
            vec![Some(PiecewiseLinearMap::identity())],
            vec![
                Some(PiecewiseLinearMap::identity()),
                Some(PiecewiseLinearMap::identity()),
            ],
        );
        assert!(matches!(
            short,
            Err(PredictError::Numerical(message))
                if message
                    == "flow layer composition row mismatch: 1 inner maps and 2 outer maps"
        ));

        let extra = compose_map_batches(
            vec![
                Some(PiecewiseLinearMap::identity()),
                Some(PiecewiseLinearMap::identity()),
            ],
            vec![Some(PiecewiseLinearMap::identity())],
        );
        assert!(matches!(
            extra,
            Err(PredictError::Numerical(message))
                if message
                    == "flow layer composition row mismatch: 2 inner maps and 1 outer maps"
        ));
    }
}
