use crate::api::FitError;

use crate::flow::base_cdf::BaseCdf;
use crate::flow::interval_state::ProjectedObservation;
use crate::flow::online_quantile::OnlineQuantileState;
use crate::flow::outcome_base::{FlowOutcomeBase, QuantizedFlowBase};
use crate::flow::transport::PiecewiseLinearMap;
use crate::validation::{CRPS_QUANTILE_LEVELS, crps10_from_quantiles};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuantileLossKind {
    Mae,
    Crps,
}

fn first_quantized_offset<F>(
    n_bins: usize,
    probability: f64,
    mut transformed_cdf_edge: F,
) -> Result<usize, String>
where
    F: FnMut(usize) -> Result<f64, String>,
{
    if n_bins == 0 || !probability.is_finite() || !(0.0..1.0).contains(&probability) {
        return Err("quantized validation needs bins and a probability in (0, 1)".to_string());
    }
    let mut low = 0usize;
    let mut high = n_bins;
    while low < high {
        let middle = low + (high - low) / 2;
        let cumulative = transformed_cdf_edge(middle + 1)?;
        if !cumulative.is_finite() || !(0.0..=1.0).contains(&cumulative) {
            return Err("quantized validation CDF edge is invalid".to_string());
        }
        if cumulative >= probability {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    Ok(low.min(n_bins - 1))
}

fn quantized_quantile(
    state: &OnlineQuantileState,
    base: &QuantizedFlowBase,
    probability: f64,
    unit_quantile: f64,
) -> Result<f64, String> {
    let transformed = |edge| state.eval(base.cdf_edge(edge)?);
    let n_bins = base.n_bins();
    let edge = ((unit_quantile * n_bins as f64).ceil() as usize).clamp(1, n_bins);
    // Rounding can move the inverse across a bin or put it inside a plateau.
    let offset = if transformed(edge)? >= probability
        && (edge == 1 || transformed(edge - 1)? < probability)
    {
        edge - 1
    } else {
        first_quantized_offset(n_bins, probability, transformed)?
    };
    base.representative_at_offset(offset)
}

fn scan_quantized_levels<const N: usize>(
    state: &OnlineQuantileState,
    base: &QuantizedFlowBase,
    mut levels: [f64; N],
) -> Result<[f64; N], String> {
    let bins = base.n_bins();
    let mut edge = 0;
    let mut cumulative = 0.0;
    for level in &mut levels {
        while cumulative < *level {
            edge += 1;
            cumulative = if edge == bins {
                1.0
            } else {
                state.eval(base.cdf_edge(edge)?)?
            };
        }
        *level = base.representative_at_offset(edge - 1)?;
    }
    Ok(levels)
}

fn quantized_crps_quantiles(
    state: &OnlineQuantileState,
    base: &QuantizedFlowBase,
) -> Result<[f64; 10], String> {
    // The sweep visits at most one interior edge per bin, versus two checks per inverse.
    if base.n_bins() <= 2 * CRPS_QUANTILE_LEVELS.len() {
        return scan_quantized_levels(state, base, CRPS_QUANTILE_LEVELS);
    }
    let mut quantiles = state.invert_crps_levels()?;
    for (quantile, tau) in quantiles.iter_mut().zip(CRPS_QUANTILE_LEVELS) {
        *quantile = quantized_quantile(state, base, tau, *quantile)?;
    }
    Ok(quantiles)
}

pub(super) enum ValidationData {
    PointNll(Vec<f64>),
    ProjectedNll(Vec<ProjectedObservation>),
    Mae(Vec<f64>),
    Crps(Vec<f64>),
}

pub(super) enum ValidationScorer<'a> {
    Continuous(ContinuousValidationScorer<'a>),
    Projected(ProjectedValidationScorer<'a>),
}

impl<'a> ValidationScorer<'a> {
    pub(super) fn new(
        data: &'a ValidationData,
        base: &'a FlowOutcomeBase,
        rows: usize,
        source_rows: Option<&'a [usize]>,
    ) -> Result<Self, FitError> {
        use ContinuousValidationPayload as Continuous;
        use QuantizedValidationPayload as Projected;
        let continuous =
            |payload| ContinuousValidationScorer::new(payload, rows).map(Self::Continuous);
        let projected =
            |payload| ProjectedValidationScorer::new(payload, rows).map(Self::Projected);
        match (data, base) {
            (ValidationData::PointNll(initial_u), _) => continuous(Continuous::Nll { initial_u }),
            (ValidationData::ProjectedNll(initial), _) => projected(Projected::Nll {
                initial,
                source_rows,
            }),
            (ValidationData::Mae(outcomes), FlowOutcomeBase::Continuous(base)) => {
                continuous(Continuous::Mae { outcomes, base })
            }
            (ValidationData::Crps(outcomes), FlowOutcomeBase::Continuous(base)) => {
                continuous(Continuous::Crps { outcomes, base })
            }
            (ValidationData::Mae(representatives), FlowOutcomeBase::Quantized(base)) => {
                projected(Projected::Mae {
                    representatives,
                    base,
                })
            }
            (ValidationData::Crps(representatives), FlowOutcomeBase::Quantized(base)) => {
                projected(Projected::Crps {
                    representatives,
                    base,
                })
            }
        }
    }

    pub(super) fn update(
        &mut self,
        maps: Vec<PiecewiseLinearMap>,
        round: usize,
    ) -> Result<f64, FitError> {
        match self {
            Self::Continuous(scorer) => scorer.update(maps, round),
            Self::Projected(scorer) => scorer.update(maps, round),
        }
    }
}

pub(super) enum ContinuousValidationPayload<'a> {
    Nll {
        initial_u: &'a [f64],
    },
    Mae {
        outcomes: &'a [f64],
        base: &'a BaseCdf,
    },
    Crps {
        outcomes: &'a [f64],
        base: &'a BaseCdf,
    },
}

pub(super) enum QuantizedValidationPayload<'a> {
    Nll {
        initial: &'a [ProjectedObservation],
        source_rows: Option<&'a [usize]>,
    },
    Mae {
        representatives: &'a [f64],
        base: &'a QuantizedFlowBase,
    },
    Crps {
        representatives: &'a [f64],
        base: &'a QuantizedFlowBase,
    },
}

pub(super) struct ContinuousQuantileScorer<'a> {
    outcomes: &'a [f64],
    base: &'a BaseCdf,
    kind: QuantileLossKind,
    rows: Vec<OnlineQuantileState>,
}

pub(super) struct QuantizedQuantileScorer<'a> {
    representatives: &'a [f64],
    base: &'a QuantizedFlowBase,
    kind: QuantileLossKind,
    rows: Vec<OnlineQuantileState>,
}

pub(super) enum ContinuousValidationScorer<'a> {
    Nll { u: Vec<f64>, cumulative_nll: f64 },
    Quantile(ContinuousQuantileScorer<'a>),
}

pub(super) enum ProjectedValidationScorer<'a> {
    Nll {
        states: Vec<ProjectedObservation>,
        source_rows: Option<&'a [usize]>,
        log_prob: Vec<f64>,
    },
    Quantile(QuantizedQuantileScorer<'a>),
}

#[derive(Debug)]
pub(super) struct EarlyStoppingMonitor {
    patience: Option<usize>,
    best_loss: f64,
    best_layer_count: usize,
    rounds_without_improvement: usize,
}

fn quantile_rows(row_count: usize) -> Result<Vec<OnlineQuantileState>, FitError> {
    if row_count == 0 {
        return Err(FitError::InvalidInput(
            "Flow validation requires at least one row".to_string(),
        ));
    }
    Ok((0..row_count).map(|_| OnlineQuantileState::new()).collect())
}

fn valid_unit_value(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

fn valid_projected_observation(state: ProjectedObservation) -> bool {
    valid_unit_value(state.left())
        && valid_unit_value(state.right())
        && state.left() <= state.right()
}

fn valid_piecewise_linear_map(map: &PiecewiseLinearMap) -> bool {
    map.knots_x.len() >= 2
        && map.knots_x.len() == map.knots_y.len()
        && map.knots_x.first() == Some(&0.0)
        && map.knots_x.last() == Some(&1.0)
        && map.knots_y.first() == Some(&0.0)
        && map.knots_y.last() == Some(&1.0)
        && map.knots_x.iter().all(|value| value.is_finite())
        && map.knots_y.iter().all(|value| value.is_finite())
        && map.knots_x.windows(2).all(|window| window[0] < window[1])
        && map.knots_y.windows(2).all(|window| window[0] < window[1])
}

impl<'a> ContinuousValidationScorer<'a> {
    pub(super) fn new(
        payload: ContinuousValidationPayload<'a>,
        row_count: usize,
    ) -> Result<Self, FitError> {
        match payload {
            ContinuousValidationPayload::Nll { initial_u } => {
                if initial_u.len() != row_count {
                    return Err(FitError::InvalidInput(
                        "continuous validation view and initial values must have equal lengths"
                            .to_string(),
                    ));
                }
                if row_count == 0 {
                    return Err(FitError::InvalidInput(
                        "Flow validation requires at least one row".to_string(),
                    ));
                }
                if initial_u.iter().any(|&value| !valid_unit_value(value)) {
                    return Err(FitError::InvalidInput(
                        "continuous validation initial values must be finite and in [0, 1]"
                            .to_string(),
                    ));
                }
                Ok(Self::Nll {
                    u: initial_u.to_vec(),
                    cumulative_nll: 0.0,
                })
            }
            ContinuousValidationPayload::Mae { outcomes, base } => {
                if outcomes.len() != row_count {
                    return Err(FitError::InvalidInput(
                        "continuous validation view and outcomes must have equal lengths"
                            .to_string(),
                    ));
                }
                if outcomes.iter().any(|value| !value.is_finite()) {
                    return Err(FitError::InvalidInput(
                        "continuous validation outcomes must be finite".to_string(),
                    ));
                }
                Ok(Self::Quantile(ContinuousQuantileScorer {
                    outcomes,
                    base,
                    kind: QuantileLossKind::Mae,
                    rows: quantile_rows(row_count)?,
                }))
            }
            ContinuousValidationPayload::Crps { outcomes, base } => {
                if outcomes.len() != row_count {
                    return Err(FitError::InvalidInput(
                        "continuous validation view and outcomes must have equal lengths"
                            .to_string(),
                    ));
                }
                if outcomes.iter().any(|value| !value.is_finite()) {
                    return Err(FitError::InvalidInput(
                        "continuous validation outcomes must be finite".to_string(),
                    ));
                }
                Ok(Self::Quantile(ContinuousQuantileScorer {
                    outcomes,
                    base,
                    kind: QuantileLossKind::Crps,
                    rows: quantile_rows(row_count)?,
                }))
            }
        }
    }
}

impl<'a> ProjectedValidationScorer<'a> {
    pub(super) fn new(
        payload: QuantizedValidationPayload<'a>,
        row_count: usize,
    ) -> Result<Self, FitError> {
        match payload {
            QuantizedValidationPayload::Nll {
                initial,
                source_rows,
            } => {
                if initial.len() != row_count {
                    return Err(FitError::InvalidInput(
                        "quantized validation view and states must have equal lengths".to_string(),
                    ));
                }
                if row_count == 0 {
                    return Err(FitError::InvalidInput(
                        "Flow validation requires at least one row".to_string(),
                    ));
                }
                if initial
                    .iter()
                    .copied()
                    .any(|state| !valid_projected_observation(state))
                {
                    return Err(FitError::InvalidInput(
                        "quantized validation states must satisfy 0 <= left <= right <= 1"
                            .to_string(),
                    ));
                }
                Ok(Self::Nll {
                    states: initial.to_vec(),
                    source_rows,
                    log_prob: initial
                        .iter()
                        .map(|state| {
                            if state.is_interval() {
                                state.width().ln()
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                })
            }
            QuantizedValidationPayload::Mae {
                representatives,
                base,
            } => {
                if representatives.len() != row_count {
                    return Err(FitError::InvalidInput(
                        "quantized validation view and representatives must have equal lengths"
                            .to_string(),
                    ));
                }
                if representatives.iter().any(|value| !value.is_finite()) {
                    return Err(FitError::InvalidInput(
                        "quantized validation representatives must be finite".to_string(),
                    ));
                }
                Ok(Self::Quantile(QuantizedQuantileScorer {
                    representatives,
                    base,
                    kind: QuantileLossKind::Mae,
                    rows: quantile_rows(row_count)?,
                }))
            }
            QuantizedValidationPayload::Crps {
                representatives,
                base,
            } => {
                if representatives.len() != row_count {
                    return Err(FitError::InvalidInput(
                        "quantized validation view and representatives must have equal lengths"
                            .to_string(),
                    ));
                }
                if representatives.iter().any(|value| !value.is_finite()) {
                    return Err(FitError::InvalidInput(
                        "quantized validation representatives must be finite".to_string(),
                    ));
                }
                Ok(Self::Quantile(QuantizedQuantileScorer {
                    representatives,
                    base,
                    kind: QuantileLossKind::Crps,
                    rows: quantile_rows(row_count)?,
                }))
            }
        }
    }
}

fn continuous_row_loss(
    state: &OnlineQuantileState,
    base: &BaseCdf,
    observation: f64,
    kind: QuantileLossKind,
) -> Result<f64, String> {
    match kind {
        QuantileLossKind::Mae => {
            let median = base.inverse(state.invert(0.5)?);
            let loss = (observation - median).abs();
            (median.is_finite() && loss.is_finite())
                .then_some(loss)
                .ok_or_else(|| "continuous MAE quantile or loss is non-finite".to_string())
        }
        QuantileLossKind::Crps => {
            let quantiles = state.invert_crps_levels()?.map(|u| base.inverse(u));
            crps10_from_quantiles(observation, &quantiles)
        }
    }
}

fn quantized_row_loss(
    state: &OnlineQuantileState,
    base: &QuantizedFlowBase,
    observation: f64,
    kind: QuantileLossKind,
) -> Result<f64, String> {
    match kind {
        QuantileLossKind::Mae => {
            let median = if base.n_bins() <= 3 {
                scan_quantized_levels(state, base, [0.5])?[0]
            } else {
                quantized_quantile(state, base, 0.5, state.invert(0.5)?)?
            };
            let loss = (observation - median).abs();
            loss.is_finite()
                .then_some(loss)
                .ok_or_else(|| "quantized MAE loss is non-finite".to_string())
        }
        QuantileLossKind::Crps => {
            crps10_from_quantiles(observation, &quantized_crps_quantiles(state, base)?)
        }
    }
}

fn checked_mean(total: f64, count: usize, context: &str) -> Result<f64, FitError> {
    let mean = total / count as f64;
    if mean.is_finite() && mean >= 0.0 {
        Ok(mean)
    } else {
        Err(FitError::Numerical(format!(
            "{context} validation mean is non-finite or negative"
        )))
    }
}

impl ContinuousQuantileScorer<'_> {
    fn update(
        &mut self,
        maps: Vec<PiecewiseLinearMap>,
        layer_count: usize,
    ) -> Result<f64, FitError> {
        if maps.len() != self.rows.len() || self.rows.len() != self.outcomes.len() {
            return Err(FitError::Numerical(
                "continuous quantile validation map count mismatch".to_string(),
            ));
        }
        for (row, (state, map)) in self.rows.iter_mut().zip(maps).enumerate() {
            state.append(map).map_err(|error| {
                FitError::Numerical(format!(
                    "continuous quantile validation failed at layer {layer_count}, validation row {row}: {error}"
                ))
            })?;
        }
        let total =
            self.rows
                .iter()
                .zip(self.outcomes)
                .enumerate()
                .try_fold(0.0, |total, (row, (state, &observation))| {
                    let loss = continuous_row_loss(state, self.base, observation, self.kind)
                        .map_err(|error| {
                            FitError::Numerical(format!(
                            "continuous quantile validation failed at layer {layer_count}, validation row {row}: {error}"
                        ))
                        })?;
                    let next = total + loss;
                    next.is_finite().then_some(next).ok_or_else(|| {
                        FitError::Numerical(format!(
                        "continuous quantile validation sum is non-finite at layer {layer_count}"
                    ))
                    })
                })?;
        checked_mean(total, self.rows.len(), "continuous quantile")
    }
}

impl QuantizedQuantileScorer<'_> {
    fn update(
        &mut self,
        maps: Vec<PiecewiseLinearMap>,
        layer_count: usize,
    ) -> Result<f64, FitError> {
        if maps.len() != self.rows.len() || self.rows.len() != self.representatives.len() {
            return Err(FitError::Numerical(
                "quantized quantile validation map count mismatch".to_string(),
            ));
        }
        for (row, (state, map)) in self.rows.iter_mut().zip(maps).enumerate() {
            state.append(map).map_err(|error| {
                FitError::Numerical(format!(
                    "quantized quantile validation failed at layer {layer_count}, validation row {row}: {error}"
                ))
            })?;
        }
        let total = self.rows.iter().zip(self.representatives).enumerate().try_fold(
            0.0,
            |total, (row, (state, &observation))| {
                let loss = quantized_row_loss(state, self.base, observation, self.kind).map_err(
                    |error| {
                        FitError::Numerical(format!(
                            "quantized quantile validation failed at layer {layer_count}, validation row {row}: {error}"
                        ))
                    },
                )?;
                let next = total + loss;
                next.is_finite().then_some(next).ok_or_else(|| {
                    FitError::Numerical(format!(
                        "quantized quantile validation sum is non-finite at layer {layer_count}"
                    ))
                })
            },
        )?;
        checked_mean(total, self.rows.len(), "quantized quantile")
    }
}

impl ContinuousValidationScorer<'_> {
    pub(super) fn update(
        &mut self,
        maps: Vec<PiecewiseLinearMap>,
        layer_count: usize,
    ) -> Result<f64, FitError> {
        match self {
            Self::Nll { u, cumulative_nll } => {
                if maps.len() != u.len() {
                    return Err(FitError::Numerical(
                        "Flow NLL validation map count mismatch".to_string(),
                    ));
                }
                if u.is_empty() {
                    return Err(FitError::Numerical(
                        "Flow NLL validation requires at least one state".to_string(),
                    ));
                }
                if !cumulative_nll.is_finite()
                    || u.iter().copied().any(|value| !valid_unit_value(value))
                {
                    return Err(FitError::Numerical(
                        "Flow NLL validation state is non-finite or outside [0, 1]".to_string(),
                    ));
                }
                if maps.iter().any(|map| !valid_piecewise_linear_map(map)) {
                    return Err(FitError::Numerical(format!(
                        "Flow validation map is malformed at layer {layer_count}"
                    )));
                }
                for (value, map) in u.iter_mut().zip(&maps) {
                    let (next_u, slope) = map.eval_with_slope(*value);
                    if !slope.is_finite() || slope <= 0.0 {
                        return Err(FitError::Numerical(format!(
                            "Flow validation map has non-positive or non-finite slope at layer {layer_count}: {slope}"
                        )));
                    }
                    if !valid_unit_value(next_u) {
                        return Err(FitError::Numerical(format!(
                            "Flow validation map produced an invalid value at layer {layer_count}: {next_u}"
                        )));
                    }
                    *cumulative_nll -= slope.ln();
                    if !cumulative_nll.is_finite() {
                        return Err(FitError::Numerical(format!(
                            "Flow NLL validation loss became non-finite at layer {layer_count}"
                        )));
                    }
                    *value = next_u;
                }
                let mean = *cumulative_nll / u.len() as f64;
                mean.is_finite().then_some(mean).ok_or_else(|| {
                    FitError::Numerical(format!(
                        "Flow NLL validation mean is non-finite at layer {layer_count}"
                    ))
                })
            }
            Self::Quantile(scorer) => scorer.update(maps, layer_count),
        }
    }
}

impl ProjectedValidationScorer<'_> {
    pub(super) fn update(
        &mut self,
        maps: Vec<PiecewiseLinearMap>,
        layer_count: usize,
    ) -> Result<f64, FitError> {
        match self {
            Self::Nll {
                states,
                log_prob,
                source_rows,
            } => {
                if maps.len() != states.len() || states.len() != log_prob.len() {
                    return Err(FitError::Numerical(
                        "projected NLL validation state count mismatch".to_string(),
                    ));
                }
                if states.is_empty() {
                    return Err(FitError::Numerical(
                        "projected NLL validation requires at least one state".to_string(),
                    ));
                }
                if states
                    .iter()
                    .copied()
                    .any(|state| !valid_projected_observation(state))
                    || log_prob.iter().any(|value| !value.is_finite())
                {
                    return Err(FitError::Numerical(
                        "projected NLL validation state is invalid or non-finite".to_string(),
                    ));
                }
                if maps.iter().any(|map| !valid_piecewise_linear_map(map)) {
                    return Err(FitError::Numerical(format!(
                        "projected validation map is malformed at layer {layer_count}"
                    )));
                }
                for (row, ((state, probability), map)) in states
                    .iter_mut()
                    .zip(log_prob.iter_mut())
                    .zip(&maps)
                    .enumerate()
                {
                    if state.is_interval() {
                        let row = source_rows.map_or(row, |indices| indices[row]);
                        let next = state.transport_endpoints_for_validation(map).map_err(
                            |error| {
                                FitError::Numerical(format!(
                                    "projected validation row {row} at round {layer_count}: {error}"
                                ))
                            },
                        )?;
                        if !next.is_interval() {
                            return Err(FitError::Numerical(format!(
                                "projected validation interval has zero likelihood at row {row}, round {layer_count}"
                            )));
                        }
                        // Endpoint subtraction preserves ordinary scores; integrate when cancellation dominates.
                        *probability = if next.width() < f64::EPSILON.sqrt() * next.right() {
                            map.interval_mass(state.left(), state.right()).ln()
                        } else {
                            next.width().ln()
                        };
                        if !probability.is_finite() {
                            return Err(FitError::Numerical(format!(
                                "projected validation interval likelihood is non-finite at row {row}, round {layer_count}"
                            )));
                        }
                        *state = next;
                    } else {
                        let (next, slope) = map.eval_with_slope(state.left());
                        if !slope.is_finite() || slope <= 0.0 {
                            return Err(FitError::Numerical(format!(
                                "projected validation map has invalid slope at layer {layer_count}: {slope}"
                            )));
                        }
                        *probability += slope.ln();
                        if !probability.is_finite() {
                            return Err(FitError::Numerical(format!(
                                "projected validation point likelihood is non-finite at layer {layer_count}"
                            )));
                        }
                        *state =
                            ProjectedObservation::new(next, next).map_err(FitError::Numerical)?;
                    }
                }
                let total = log_prob.iter().try_fold(0.0, |total, &value| {
                    let next = total + value;
                    next.is_finite().then_some(next).ok_or_else(|| {
                        FitError::Numerical(format!(
                            "projected NLL validation sum is non-finite at layer {layer_count}"
                        ))
                    })
                })?;
                let mean = -total / log_prob.len() as f64;
                mean.is_finite().then_some(mean).ok_or_else(|| {
                    FitError::Numerical(format!(
                        "projected NLL validation mean is non-finite at layer {layer_count}"
                    ))
                })
            }
            Self::Quantile(scorer) => scorer.update(maps, layer_count),
        }
    }
}

impl EarlyStoppingMonitor {
    pub(super) fn new(patience: Option<usize>) -> Self {
        Self {
            patience,
            best_loss: f64::INFINITY,
            best_layer_count: 0,
            rounds_without_improvement: 0,
        }
    }

    pub(super) fn observe(&mut self, loss: f64, layer_count: usize) -> bool {
        debug_assert!(loss.is_finite());
        debug_assert!(layer_count > 0);

        if loss < self.best_loss {
            self.best_loss = loss;
            self.best_layer_count = layer_count;
            self.rounds_without_improvement = 0;
            return false;
        }

        self.rounds_without_improvement += 1;
        self.patience
            .is_some_and(|patience| self.rounds_without_improvement >= patience)
    }

    pub(super) fn best_layer_count(&self) -> usize {
        self.best_layer_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset_view::QuantizedContinuousSpec;
    use crate::validation::pinball;

    fn approx_eq(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "actual {actual} != expected {expected}"
        );
    }

    fn map(left_density: f64) -> PiecewiseLinearMap {
        PiecewiseLinearMap::from_density_segments(&[
            (left_density, 0.0, 0.5),
            (2.0 - left_density, 0.5, 1.0),
        ])
    }

    fn malformed_maps() -> [PiecewiseLinearMap; 3] {
        [
            PiecewiseLinearMap {
                knots_x: Vec::new(),
                knots_y: Vec::new(),
            },
            PiecewiseLinearMap {
                knots_x: vec![0.0, f64::NAN, 1.0],
                knots_y: vec![0.0, 0.5, 1.0],
            },
            PiecewiseLinearMap {
                knots_x: vec![0.0, 1.0],
                knots_y: vec![0.0],
            },
        ]
    }

    fn direct_inverse(maps: &[PiecewiseLinearMap], probability: f64) -> f64 {
        maps.iter()
            .rev()
            .fold(probability, |value, map| map.invert(value))
    }

    fn direct_quantized_quantile(
        maps: &[PiecewiseLinearMap],
        base: &QuantizedFlowBase,
        probability: f64,
    ) -> f64 {
        let offset = (1..=base.n_bins())
            .find(|&edge| {
                let transformed = maps
                    .iter()
                    .fold(base.cdf_edge(edge).unwrap(), |value, map| map.eval(value));
                transformed >= probability
            })
            .map(|edge| edge - 1)
            .unwrap_or(base.n_bins() - 1);
        base.representative_at_offset(offset).unwrap()
    }

    #[test]
    fn validation_dispatch_scores_mixed_evidence_and_continuous_targets() {
        let base = FlowOutcomeBase::Continuous(BaseCdf::Affine { lo: 0., hi: 1. });
        let data = ValidationData::ProjectedNll(vec![
            ProjectedObservation::new(0.0, 0.5).unwrap(),
            ProjectedObservation::new(0.25, 0.25).unwrap(),
        ]);
        let mut scorer = ValidationScorer::new(&data, &base, 2, None).unwrap();
        let transport = map(1.5);
        let loss = scorer
            .update(vec![transport.clone(), transport], 1)
            .unwrap();
        approx_eq(loss, -(0.75_f64.ln() + 1.5_f64.ln()) / 2.0);
        let data = ValidationData::Mae(vec![0.5]);
        let mut scorer = ValidationScorer::new(&data, &base, 1, None).unwrap();
        approx_eq(scorer.update(vec![map(1.0)], 1).unwrap(), 0.0);
    }

    #[test]
    fn generalized_offset_uses_first_right_edge_reaching_probability() {
        let transformed_edges = [0.0, 0.2, 0.2, 0.7, 1.0];
        let offset = first_quantized_offset(4, 0.2, |edge| Ok(transformed_edges[edge])).unwrap();
        assert_eq!(offset, 0);
        let offset = first_quantized_offset(4, 0.21, |edge| Ok(transformed_edges[edge])).unwrap();
        assert_eq!(offset, 2);
    }

    #[test]
    fn binary_median_selects_the_lower_bin_at_equal_mass() {
        let base = QuantizedFlowBase::from_uniform_domain(1.0, (0, 1)).unwrap();
        for (density, median) in [(0.7, 1.0), (1.0, 0.0), (1.3, 0.0)] {
            let mut state = OnlineQuantileState::new();
            state.append(map(density)).unwrap();
            assert_eq!(
                quantized_row_loss(&state, &base, median, QuantileLossKind::Mae).unwrap(),
                0.0
            );
        }
    }

    #[test]
    fn quantized_median_uses_first_edge_on_a_rounded_plateau() {
        let half = 1_i64 << 39;
        let base = QuantizedFlowBase::from_uniform_domain(1.0, (-half, half - 1)).unwrap();
        let mut state = OnlineQuantileState::new();
        state
            .append(PiecewiseLinearMap {
                knots_x: vec![0.0, 0.25, 0.75, 1.0],
                knots_y: vec![0.0, 0.5_f64.next_down(), 0.5, 1.0],
            })
            .unwrap();
        // The halfway value rounds to 0.5, well before the knot at 0.75.
        assert_eq!(
            quantized_row_loss(&state, &base, -1.0, QuantileLossKind::Mae).unwrap(),
            0.0
        );
    }

    #[test]
    fn continuous_mae_and_crps_match_serial_quantiles_after_every_layer() {
        let base = BaseCdf::Affine { lo: -4.0, hi: 8.0 };
        let outcomes = [-1.25, 5.5];
        let left_densities = [0.55, 1.35, 0.8, 1.6, 0.7];
        let row_sequences = [
            left_densities.map(map),
            left_densities.map(|density| map(2.0 - density)),
        ];
        let mut mae = ContinuousValidationScorer::new(
            ContinuousValidationPayload::Mae {
                outcomes: &outcomes,
                base: &base,
            },
            outcomes.len(),
        )
        .unwrap();
        let mut crps = ContinuousValidationScorer::new(
            ContinuousValidationPayload::Crps {
                outcomes: &outcomes,
                base: &base,
            },
            outcomes.len(),
        )
        .unwrap();
        let levels = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95];

        for layer_index in 0..left_densities.len() {
            let layer_maps = vec![
                row_sequences[0][layer_index].clone(),
                row_sequences[1][layer_index].clone(),
            ];
            let actual_mae = mae.update(layer_maps.clone(), layer_index + 1).unwrap();
            let actual_crps = crps.update(layer_maps, layer_index + 1).unwrap();

            let mut expected_mae = 0.0;
            let mut expected_crps = 0.0;
            for row in 0..outcomes.len() {
                let maps = &row_sequences[row][..=layer_index];
                let median = base.inverse(direct_inverse(maps, 0.5));
                expected_mae += (outcomes[row] - median).abs();
                expected_crps += 0.2
                    * levels
                        .iter()
                        .map(|&tau| {
                            let quantile = base.inverse(direct_inverse(maps, tau));
                            let residual = outcomes[row] - quantile;
                            if residual >= 0.0 {
                                tau * residual
                            } else {
                                (tau - 1.0) * residual
                            }
                        })
                        .sum::<f64>();
            }
            approx_eq(actual_mae, expected_mae / outcomes.len() as f64);
            approx_eq(actual_crps, expected_crps / outcomes.len() as f64);
        }
    }

    #[test]
    fn quantized_quantiles_match_direct_edge_scans() {
        let values = [-1.0, -0.5, 0.0, 0.5, 1.0];
        let spec = QuantizedContinuousSpec::new(0.25).unwrap();
        let base = QuantizedFlowBase::fit(&values, spec, 0.0).unwrap();
        let maps = [map(0.55), map(1.35), map(0.8), map(1.6), map(0.7)];

        let mut state = OnlineQuantileState::new();
        for layer in &maps {
            state.append(layer.clone()).unwrap();
        }
        let fine = QuantizedFlowBase::from_uniform_domain(0.01, (-50, 50)).unwrap();
        for lattice in [&base, &fine] {
            let quantiles = quantized_crps_quantiles(&state, lattice).unwrap();
            for (actual, tau) in quantiles.into_iter().zip(CRPS_QUANTILE_LEVELS) {
                assert_eq!(actual, direct_quantized_quantile(&maps, lattice, tau));
            }
        }

        let tied_edge = 3usize.min(base.n_bins());
        let tied_probability = maps
            .iter()
            .fold(base.cdf_edge(tied_edge).unwrap(), |value, map| {
                map.eval(value)
            });
        let unit = state.invert(tied_probability).unwrap();
        assert_eq!(
            quantized_quantile(&state, &base, tied_probability, unit).unwrap(),
            direct_quantized_quantile(&maps, &base, tied_probability)
        );
    }

    #[test]
    fn quantized_crps_scorers_use_lattice_cdf_edges() {
        let representatives = [-0.5, 0.75];
        let spec = QuantizedContinuousSpec::new(0.25).unwrap();
        let levels = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95];
        let base = QuantizedFlowBase::fit(&[-1.0, -0.5, 0.0, 0.5, 1.0], spec, 0.0).unwrap();
        let mut scorer = ProjectedValidationScorer::new(
            QuantizedValidationPayload::Crps {
                representatives: &representatives,
                base: &base,
            },
            representatives.len(),
        )
        .unwrap();
        let layer_maps = [map(0.65), map(1.4)];
        let actual = scorer.update(layer_maps.to_vec(), 1).unwrap();
        let expected = representatives
            .iter()
            .zip(&layer_maps)
            .map(|(&observation, layer)| {
                0.2 * levels
                    .iter()
                    .map(|&tau| {
                        let quantile =
                            direct_quantized_quantile(std::slice::from_ref(layer), &base, tau);
                        let residual = observation - quantile;
                        if residual >= 0.0 {
                            tau * residual
                        } else {
                            (tau - 1.0) * residual
                        }
                    })
                    .sum::<f64>()
            })
            .sum::<f64>()
            / representatives.len() as f64;
        approx_eq(actual, expected);
    }

    #[test]
    fn quantized_mae_uses_the_exact_original_scale_median() {
        let representatives = [-0.5, 0.75];
        let spec = QuantizedContinuousSpec::new(0.25).unwrap();
        let base = QuantizedFlowBase::fit(&[-1.0, -0.5, 0.0, 0.5, 1.0], spec, 0.0).unwrap();
        let mut scorer = ProjectedValidationScorer::new(
            QuantizedValidationPayload::Mae {
                representatives: &representatives,
                base: &base,
            },
            representatives.len(),
        )
        .unwrap();
        let layer_maps = [map(0.35), map(1.7)];
        let actual = scorer.update(layer_maps.to_vec(), 1).unwrap();
        let expected = representatives
            .iter()
            .zip(&layer_maps)
            .map(|(&observation, layer)| {
                let median = direct_quantized_quantile(std::slice::from_ref(layer), &base, 0.5);
                (observation - median).abs()
            })
            .sum::<f64>()
            / representatives.len() as f64;
        approx_eq(actual, expected);
    }

    #[test]
    fn quantized_mae_and_crps_histories_match_prefix_prediction_oracles() {
        let values = [-1.0, -0.5, 0.0, 0.5, 1.0];
        let representatives = [-0.5, 0.75];
        let spec = QuantizedContinuousSpec::new(0.25).unwrap();
        let row_sequences = [
            [map(0.55), map(1.35), map(0.8), map(1.6)],
            [map(1.45), map(0.65), map(1.2), map(0.4)],
        ];
        let levels = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95];

        let base = QuantizedFlowBase::fit(&values, spec, 0.0).unwrap();
        for criterion in [QuantileLossKind::Mae, QuantileLossKind::Crps] {
            let payload = match criterion {
                QuantileLossKind::Mae => QuantizedValidationPayload::Mae {
                    representatives: &representatives,
                    base: &base,
                },
                QuantileLossKind::Crps => QuantizedValidationPayload::Crps {
                    representatives: &representatives,
                    base: &base,
                },
            };
            let mut scorer =
                ProjectedValidationScorer::new(payload, representatives.len()).unwrap();

            for layer_index in 0..row_sequences[0].len() {
                let layer_maps = vec![
                    row_sequences[0][layer_index].clone(),
                    row_sequences[1][layer_index].clone(),
                ];
                let actual = scorer.update(layer_maps, layer_index + 1).unwrap();
                let expected = representatives
                    .iter()
                    .enumerate()
                    .map(|(row, &observation)| match criterion {
                        QuantileLossKind::Mae => {
                            let median = direct_quantized_quantile(
                                &row_sequences[row][..=layer_index],
                                &base,
                                0.5,
                            );
                            (observation - median).abs()
                        }
                        QuantileLossKind::Crps => {
                            0.2 * levels
                                .iter()
                                .map(|&tau| {
                                    let quantile = direct_quantized_quantile(
                                        &row_sequences[row][..=layer_index],
                                        &base,
                                        tau,
                                    );
                                    let residual = observation - quantile;
                                    if residual >= 0.0 {
                                        tau * residual
                                    } else {
                                        (tau - 1.0) * residual
                                    }
                                })
                                .sum::<f64>()
                        }
                    })
                    .sum::<f64>()
                    / representatives.len() as f64;
                approx_eq(actual, expected);
            }
        }
    }

    #[test]
    fn scorer_constructors_reject_nonfinite_targets() {
        let base = BaseCdf::Affine { lo: 0.0, hi: 1.0 };
        assert!(matches!(
            ContinuousValidationScorer::new(
                ContinuousValidationPayload::Mae {
                    outcomes: &[f64::NAN],
                    base: &base,
                },
                1,
            ),
            Err(FitError::InvalidInput(message))
                if message == "continuous validation outcomes must be finite"
        ));

        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        let quantized = QuantizedFlowBase::fit(&[-1.0, 1.0], spec, 0.0).unwrap();
        assert!(matches!(
            ProjectedValidationScorer::new(
                QuantizedValidationPayload::Crps {
                    representatives: &[f64::INFINITY],
                    base: &quantized,
                },
                1,
            ),
            Err(FitError::InvalidInput(message))
                if message == "quantized validation representatives must be finite"
        ));
    }

    #[test]
    fn quantile_scorers_reject_map_count_mismatches_and_invalid_maps() {
        let base = BaseCdf::Affine { lo: 0.0, hi: 1.0 };
        let mut continuous = ContinuousValidationScorer::new(
            ContinuousValidationPayload::Mae {
                outcomes: &[0.5],
                base: &base,
            },
            1,
        )
        .unwrap();
        assert!(matches!(
            continuous.update(vec![], 1),
            Err(FitError::Numerical(message))
                if message == "continuous quantile validation map count mismatch"
        ));
        let invalid = PiecewiseLinearMap {
            knots_x: vec![0.0, 0.5, 1.0],
            knots_y: vec![0.0, f64::NAN, 1.0],
        };
        assert!(matches!(
            continuous.update(vec![invalid], 1),
            Err(FitError::Numerical(message))
                if message.contains("continuous quantile validation failed at layer 1")
        ));

        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        let quantized = QuantizedFlowBase::fit(&[-1.0, 1.0], spec, 0.0).unwrap();
        let mut projected = ProjectedValidationScorer::new(
            QuantizedValidationPayload::Mae {
                representatives: &[0.0],
                base: &quantized,
            },
            1,
        )
        .unwrap();
        assert!(matches!(
            projected.update(vec![], 1),
            Err(FitError::Numerical(message))
                if message == "quantized quantile validation map count mismatch"
        ));
    }

    #[test]
    fn scoring_helpers_reject_nonfinite_quantiles_losses_and_means() {
        let mut quantiles = [0.0; 10];
        quantiles[4] = f64::NAN;
        assert!(crps10_from_quantiles(0.0, &quantiles).is_err());
        assert!(pinball(0.5, f64::INFINITY).is_err());
        assert!(matches!(
            checked_mean(f64::INFINITY, 2, "test"),
            Err(FitError::Numerical(message))
                if message == "test validation mean is non-finite or negative"
        ));
    }

    #[test]
    fn continuous_nll_constructor_rejects_empty_validation() {
        assert!(matches!(
            ContinuousValidationScorer::new(ContinuousValidationPayload::Nll { initial_u: &[] }, 0,),
            Err(FitError::InvalidInput(_))
        ));
    }

    #[test]
    fn continuous_nll_update_rejects_empty_state() {
        let mut scorer = ContinuousValidationScorer::Nll {
            u: Vec::new(),
            cumulative_nll: 0.0,
        };
        assert!(matches!(
            scorer.update(vec![], 1),
            Err(FitError::Numerical(_))
        ));
    }

    #[test]
    fn projected_nll_constructor_rejects_empty_validation() {
        assert!(matches!(
            ProjectedValidationScorer::new(
                QuantizedValidationPayload::Nll {
                    source_rows: None,
                    initial: &[]
                },
                0,
            ),
            Err(FitError::InvalidInput(_))
        ));
    }

    #[test]
    fn projected_nll_update_rejects_empty_state() {
        let mut scorer = ProjectedValidationScorer::Nll {
            states: Vec::new(),
            source_rows: None,
            log_prob: Vec::new(),
        };
        assert!(matches!(
            scorer.update(vec![], 1),
            Err(FitError::Numerical(_))
        ));
    }

    #[test]
    fn continuous_nll_constructor_rejects_nonfinite_initial_values() {
        for initial in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                ContinuousValidationScorer::new(
                    ContinuousValidationPayload::Nll {
                        initial_u: &[initial],
                    },
                    1,
                ),
                Err(FitError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn projected_nll_constructor_rejects_deserialized_nonfinite_state() {
        let bytes = bincode::serialize(&(f64::NAN, 0.5)).unwrap();
        let malformed: ProjectedObservation = bincode::deserialize(&bytes).unwrap();
        assert!(malformed.left().is_nan());
        assert!(matches!(
            ProjectedValidationScorer::new(
                QuantizedValidationPayload::Nll {
                    source_rows: None,
                    initial: &[malformed],
                },
                1,
            ),
            Err(FitError::InvalidInput(_))
        ));
    }

    #[test]
    fn continuous_nll_update_returns_error_for_malformed_map_without_panicking() {
        for malformed in malformed_maps() {
            let mut scorer = ContinuousValidationScorer::new(
                ContinuousValidationPayload::Nll { initial_u: &[0.5] },
                1,
            )
            .unwrap();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                scorer.update(vec![malformed], 1)
            }));
            assert!(matches!(outcome, Ok(Err(FitError::Numerical(_)))));
        }
    }

    #[test]
    fn projected_nll_update_returns_error_for_malformed_map_without_panicking() {
        let initial = [ProjectedObservation::new(0.25, 0.75).unwrap()];
        for malformed in malformed_maps() {
            let mut scorer = ProjectedValidationScorer::new(
                QuantizedValidationPayload::Nll {
                    source_rows: None,
                    initial: &initial,
                },
                1,
            )
            .unwrap();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                scorer.update(vec![malformed], 1)
            }));
            assert!(matches!(outcome, Ok(Err(FitError::Numerical(_)))));
        }
    }

    #[test]
    fn continuous_nll_matches_two_rounds_of_hand_computed_slopes() {
        let mut scorer = ContinuousValidationScorer::new(
            ContinuousValidationPayload::Nll {
                initial_u: &[0.25, 0.75],
            },
            2,
        )
        .unwrap();
        assert!(matches!(scorer, ContinuousValidationScorer::Nll { .. }));

        let first = map(1.5);
        let second = map(0.5);
        let first_loss = scorer.update(vec![first.clone(), first], 1).unwrap();
        let mut expected_cumulative_nll = 0.0;
        expected_cumulative_nll -= 1.5_f64.ln();
        expected_cumulative_nll -= 0.5_f64.ln();
        assert_eq!(
            first_loss.to_bits(),
            (expected_cumulative_nll / 2.0).to_bits()
        );
        let second_loss = scorer.update(vec![second.clone(), second], 2).unwrap();
        expected_cumulative_nll -= 0.5_f64.ln();
        expected_cumulative_nll -= 1.5_f64.ln();
        assert_eq!(
            second_loss.to_bits(),
            (expected_cumulative_nll / 2.0).to_bits()
        );
    }

    #[test]
    fn projected_nll_accumulates_mapped_endpoint_probability_and_point_slopes() {
        let initial = [
            ProjectedObservation::new(0.0, 0.5).unwrap(),
            ProjectedObservation::new(0.25, 0.25).unwrap(),
        ];
        let mut scorer = ProjectedValidationScorer::new(
            QuantizedValidationPayload::Nll {
                source_rows: None,
                initial: &initial,
            },
            2,
        )
        .unwrap();
        assert!(matches!(scorer, ProjectedValidationScorer::Nll { .. }));

        let first = map(1.5);
        let first_loss = scorer.update(vec![first.clone(), first], 1).unwrap();
        let first_total = 0.0 + 0.75_f64.ln() + 1.5_f64.ln();
        assert_eq!(first_loss.to_bits(), (-first_total / 2.0).to_bits());
        let second = map(0.5);
        let second_loss = scorer.update(vec![second.clone(), second], 2).unwrap();
        let point_log_prob = 1.5_f64.ln() + 0.5_f64.ln();
        let second_total = 0.0 + 0.625_f64.ln() + point_log_prob;
        assert_eq!(second_loss.to_bits(), (-second_total / 2.0).to_bits());
    }

    #[test]
    fn projected_interval_nll_is_terminal_mapped_endpoint_probability() {
        let initial = [ProjectedObservation::new(0.2, 0.6).unwrap()];
        let mut scorer = ProjectedValidationScorer::new(
            QuantizedValidationPayload::Nll {
                source_rows: None,
                initial: &initial,
            },
            1,
        )
        .unwrap();

        let first_loss = scorer.update(vec![map(1.5)], 1).unwrap();
        let second_loss = scorer.update(vec![map(0.5)], 2).unwrap();

        assert_eq!(first_loss.to_bits(), (-0.5_f64.ln()).to_bits());
        assert_eq!(second_loss.to_bits(), (-0.55_f64.ln()).to_bits());
    }

    #[test]
    fn monitor_resets_patience_after_improvement() {
        let mut monitor = EarlyStoppingMonitor::new(Some(2));
        assert!(!monitor.observe(1.0, 1));
        assert!(!monitor.observe(1.1, 2));
        assert!(!monitor.observe(0.9, 3));
        assert!(!monitor.observe(1.0, 4));
        assert!(monitor.observe(1.1, 5));
        assert_eq!(monitor.best_layer_count(), 3);
    }

    #[test]
    fn monitor_treats_equal_loss_as_non_improvement() {
        let mut monitor = EarlyStoppingMonitor::new(Some(2));
        assert!(!monitor.observe(3.0, 1));
        assert!(!monitor.observe(2.0, 2));
        assert!(!monitor.observe(2.0, 3));
        assert!(monitor.observe(4.0, 4));
        assert_eq!(monitor.best_layer_count(), 2);
    }

    #[test]
    fn monitor_stops_at_exact_patience() {
        let mut monitor = EarlyStoppingMonitor::new(Some(3));
        assert!(!monitor.observe(0.5, 1));
        assert!(!monitor.observe(0.6, 2));
        assert!(!monitor.observe(0.7, 3));
        assert!(monitor.observe(0.8, 4));
        assert_eq!(monitor.best_layer_count(), 1);
    }

    #[test]
    fn monitor_without_patience_scans_all_losses() {
        let mut monitor = EarlyStoppingMonitor::new(None);
        for (layer, loss) in [0.8, 0.6, 0.7, 0.5, 0.9].into_iter().enumerate() {
            assert!(!monitor.observe(loss, layer + 1));
        }
        assert_eq!(monitor.best_layer_count(), 4);
    }
}
