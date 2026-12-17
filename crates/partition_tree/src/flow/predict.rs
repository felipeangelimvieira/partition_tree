use crate::api::PredictError;

use crate::dataset_view::DatasetView;
use crate::flow::base_cdf::BaseCdf;
use crate::flow::member::FlowMember;
use crate::flow::transport::PiecewiseLinearMap;

struct WeightedBatch<T> {
    values: Vec<T>,
    count: usize,
}

fn reduce_members<T, Leaf, Combine>(
    members: &[FlowMember],
    leaf: &Leaf,
    combine: &Combine,
) -> Result<WeightedBatch<T>, PredictError>
where
    T: Send,
    Leaf: Fn(&FlowMember) -> Result<Vec<T>, PredictError> + Sync,
    Combine:
        Fn(WeightedBatch<T>, WeightedBatch<T>) -> Result<WeightedBatch<T>, PredictError> + Sync,
{
    match members {
        [] => Err(PredictError::NotFitted),
        [member] => Ok(WeightedBatch {
            values: leaf(member)?,
            count: 1,
        }),
        _ => {
            let midpoint = members.len() / 2;
            let (left_members, right_members) = members.split_at(midpoint);
            let (left, right) = rayon::join(
                || reduce_members(left_members, leaf, combine),
                || reduce_members(right_members, leaf, combine),
            );
            let left = left?;
            let right = right?;
            combine(left, right)
        }
    }
}

fn combine_map_batches(
    left: WeightedBatch<PiecewiseLinearMap>,
    right: WeightedBatch<PiecewiseLinearMap>,
) -> Result<WeightedBatch<PiecewiseLinearMap>, PredictError> {
    if left.values.len() != right.values.len() {
        return Err(PredictError::Numerical(format!(
            "flow ensemble row mismatch: {} left maps and {} right maps",
            left.values.len(),
            right.values.len()
        )));
    }
    let left_count = left.count;
    let right_count = right.count;
    let count = left_count.checked_add(right_count).ok_or_else(|| {
        PredictError::Numerical("flow ensemble member count overflowed".to_string())
    })?;
    let values = left
        .values
        .into_iter()
        .zip(right.values)
        .map(|(left_map, right_map)| {
            PiecewiseLinearMap::weighted_average(&left_map, left_count, &right_map, right_count)
                .map_err(PredictError::Numerical)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(WeightedBatch { values, count })
}

fn combine_scalar_batches(
    left: WeightedBatch<f64>,
    right: WeightedBatch<f64>,
) -> Result<WeightedBatch<f64>, PredictError> {
    if left.values.len() != right.values.len() {
        return Err(PredictError::Numerical(format!(
            "flow ensemble row mismatch: {} left values and {} right values",
            left.values.len(),
            right.values.len()
        )));
    }
    let count = left.count.checked_add(right.count).ok_or_else(|| {
        PredictError::Numerical("flow ensemble member count overflowed".to_string())
    })?;
    let left_weight = left.count as f64 / count as f64;
    let right_weight = right.count as f64 / count as f64;
    let values = left
        .values
        .into_iter()
        .zip(right.values)
        .map(|(left, right)| left_weight.mul_add(left, right_weight * right))
        .collect();
    Ok(WeightedBatch { values, count })
}

pub(super) fn ensemble_terminal_maps(
    members: &[FlowMember],
    view: &dyn DatasetView,
) -> Result<Vec<PiecewiseLinearMap>, PredictError> {
    let serial_layer_composition = view.n_rows() <= members.len();
    reduce_members(
        members,
        &|member| member.terminal_maps_with_parallelism(view, !serial_layer_composition),
        &combine_map_batches,
    )
    .map(|batch| batch.values)
}

pub(super) fn ensemble_transport_values(
    members: &[FlowMember],
    view: &dyn DatasetView,
    initial_values: &[f64],
) -> Result<Vec<f64>, PredictError> {
    reduce_members(
        members,
        &|member| member.transport_values(view, initial_values),
        &combine_scalar_batches,
    )
    .map(|batch| batch.values)
}

pub(super) fn terminal_map_mean(base: &BaseCdf, map: &PiecewiseLinearMap) -> f64 {
    let mut knots = map.knots_x.clone();
    knots.extend(base.u_knots());
    knots.sort_by(f64::total_cmp);
    knots.dedup();

    knots
        .windows(2)
        .map(|window| {
            let (low, high) = (window[0], window[1]);
            map.interval_mass(low, high) * base.inverse(low).midpoint(base.inverse(high))
        })
        .sum()
}

pub(super) fn ensemble_means(
    members: &[FlowMember],
    view: &dyn DatasetView,
    base: &BaseCdf,
) -> Result<Vec<f64>, PredictError> {
    ensemble_map_means(members, view, |map| terminal_map_mean(base, map))
}

pub(super) fn ensemble_quantized_means(
    members: &[FlowMember],
    view: &dyn DatasetView,
    base: &super::QuantizedFlowBase,
) -> Result<Vec<f64>, PredictError> {
    base.physical_domain().map_err(PredictError::Numerical)?;
    ensemble_map_means(members, view, |map| {
        super::quantized_predict::terminal_map_mean(base, map)
    })
}

fn ensemble_map_means(
    members: &[FlowMember],
    view: &dyn DatasetView,
    mean: impl Fn(&PiecewiseLinearMap) -> f64 + Sync,
) -> Result<Vec<f64>, PredictError> {
    let parallel = view.n_rows() > members.len();
    reduce_members(
        members,
        &|member| {
            Ok(member
                .terminal_maps_with_parallelism(view, parallel)?
                .iter()
                .map(&mean)
                .collect())
        },
        &combine_scalar_batches,
    )
    .map(|batch| batch.values)
}

/// A paired continuous PDF only needs the transported point and its Jacobian.
pub(super) fn paired_continuous_density(
    base: &BaseCdf,
    members: &[FlowMember],
    view: &dyn DatasetView,
    outcomes: &[f64],
) -> Result<Vec<f64>, PredictError> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let near_corner = AtomicBool::new(false);
    let initial = outcomes
        .iter()
        .map(|&y| base.probability(y))
        .collect::<Vec<_>>();
    let jacobians = outcomes
        .iter()
        .map(|&y| base.density(y))
        .collect::<Vec<_>>();
    let batch = reduce_members(
        members,
        &|member| {
            let mut points = initial.clone();
            let mut density = jacobians.clone();
            let mut errors = vec![0.0; points.len()];
            for layer in member.fitted_layers()? {
                let maps = layer.damped_maps(view)?;
                for (row, map) in maps.iter().enumerate() {
                    super::member::validate_terminal_map(map)?;
                    if density[row] == 0.0 {
                        continue;
                    }
                    let u = points[row];
                    if map.near_corner(u, errors[row]) {
                        near_corner.store(true, Ordering::Relaxed);
                    }
                    density[row] *= map.slope(u);
                    (points[row], errors[row]) = map.eval_with_error(u, errors[row]);
                    if density[row] == 0.0
                        || !density[row].is_finite()
                        || errors[row] > super::transport::CDF_ROUNDOFF
                    {
                        near_corner.store(true, Ordering::Relaxed);
                    }
                }
            }
            Ok(density)
        },
        &combine_scalar_batches,
    )?;
    if near_corner.into_inner() {
        // At rounded kinks use the same right-hand derivative as the materialized law.
        return continuous_densities(base, &ensemble_terminal_maps(members, view)?, outcomes);
    }
    Ok(batch.values)
}

/// Push paired bin edges through each member, retaining tiny masses even when
/// both transported endpoints round to the same binary64 ordinate.
pub(super) fn paired_quantized_density(
    base: &super::QuantizedFlowBase,
    members: &[FlowMember],
    view: &dyn DatasetView,
    outcomes: &[f64],
) -> Result<Vec<f64>, PredictError> {
    use super::transport::Wide;
    let edges = outcomes
        .iter()
        .map(|&y| {
            let (lo, hi) = base.query_edges(y).map_err(PredictError::InvalidInput)?;
            Ok((Wide::from(lo), Wide::from(hi), hi - lo))
        })
        .collect::<Result<Vec<_>, PredictError>>()?;
    let batch = reduce_members(
        members,
        &|member| {
            let mut states = edges.clone();
            for layer in member.fitted_layers()? {
                for ((lo, hi, mass), map) in states.iter_mut().zip(layer.damped_maps(view)?) {
                    super::member::validate_terminal_map(&map)?;
                    if *mass == 0.0 {
                        continue;
                    }
                    let slope = map.slope(lo.rounded());
                    let crossing = map.near_corner(lo.rounded(), hi.distance(*lo));
                    *lo = lo.eval(&map);
                    *hi = hi.eval(&map);
                    *mass = if crossing {
                        hi.distance(*lo)
                    } else {
                        *mass * slope
                    };
                }
            }
            states
                .into_iter()
                .map(|(_, _, mass)| {
                    let density = mass / base.resolution();
                    if density.is_finite() && density >= 0.0 {
                        Ok(density)
                    } else {
                        Err(PredictError::Numerical(
                            "Flow produced an invalid lattice density".into(),
                        ))
                    }
                })
                .collect()
        },
        &combine_scalar_batches,
    )?;
    Ok(batch.values)
}

pub(super) fn continuous_densities(
    base: &BaseCdf,
    maps: &[PiecewiseLinearMap],
    outcomes: &[f64],
) -> Result<Vec<f64>, PredictError> {
    if maps.len() != outcomes.len() {
        return Err(PredictError::InvalidInput(format!(
            "continuous Flow density requires one outcome per query row; got {} maps and {} outcomes",
            maps.len(),
            outcomes.len()
        )));
    }
    maps.iter()
        .zip(outcomes)
        .enumerate()
        .map(|(row, (map, &outcome))| continuous_density(base, map, outcome, row))
        .collect()
}

pub(super) fn continuous_density(
    base: &BaseCdf,
    map: &PiecewiseLinearMap,
    outcome: f64,
    row: usize,
) -> Result<f64, PredictError> {
    let jacobian = base.density(outcome);
    if jacobian == 0.0 {
        return Ok(0.0);
    }
    let density = map.slope(base.probability(outcome)) * jacobian;
    if !density.is_finite() || density < 0.0 {
        return Err(PredictError::Numerical(format!(
            "flow produced invalid density {density} at row {row}"
        )));
    }
    Ok(density)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn empty_member_with_loss(loss: f64) -> FlowMember {
        FlowMember {
            layers: Vec::new(),
            validation_losses: vec![loss],
        }
    }

    #[test]
    fn fixed_member_reduction_returns_the_left_error() {
        let members = vec![
            empty_member_with_loss(10.0),
            empty_member_with_loss(20.0),
            empty_member_with_loss(30.0),
            empty_member_with_loss(40.0),
        ];
        let leaf_invocations = AtomicUsize::new(0);
        let result = reduce_members(
            &members,
            &|member| {
                leaf_invocations.fetch_add(1, Ordering::Relaxed);
                Err::<Vec<f64>, _>(PredictError::Numerical(format!(
                    "member loss {} failed",
                    member.validation_losses[0]
                )))
            },
            &combine_scalar_batches,
        );
        assert!(matches!(
            result,
            Err(PredictError::Numerical(message))
                if message == "member loss 10 failed"
        ));
        assert_eq!(leaf_invocations.load(Ordering::Relaxed), 4);
    }
}
