//! Joint draws choose one cell before drawing its coordinates.
use rand::Rng;

use crate::api::PredictError;
use crate::rule::{DynRule, DynValue};
use crate::rules::{BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval};

use rand::distr::weighted::WeightedIndex;

/// Precompute the cumulative weights once per row for all its joint draws.
pub(crate) fn sampler(
    weights: impl IntoIterator<Item = f64>,
) -> Result<WeightedIndex<f64>, PredictError> {
    WeightedIndex::new(weights)
        .map_err(|err| PredictError::Numerical(format!("invalid sampling weights: {err}")))
}

pub(crate) fn sample_rule(
    rule: &dyn DynRule,
    rng: &mut impl Rng,
) -> Result<DynValue, PredictError> {
    let invalid = || PredictError::Numerical("invalid sampling region".into());
    if let Some(r) = rule.as_any().downcast_ref::<ContinuousInterval>() {
        if !r.low.is_finite() || !r.high.is_finite() || r.low >= r.high {
            return Err(invalid());
        }
        let u = rng.random::<f64>();
        // Convex interpolation avoids overflowing a finite support span.
        let value = (1. - u) * r.low + u * r.high;
        let value = if value >= r.high {
            r.high.next_down()
        } else {
            value
        };
        let value = if value == r.low && !r.lower_closed {
            value.next_up()
        } else {
            value
        };
        if !rule.contains(Some(&DynValue::Continuous(value))) {
            return Err(invalid());
        }
        return Ok(DynValue::Continuous(value));
    }
    if let Some(r) = rule.as_any().downcast_ref::<IntegerInterval>() {
        if r.low > r.high {
            return Err(invalid());
        }
        return Ok(DynValue::Integer(rng.random_range(r.low..=r.high)));
    }
    if let Some(r) = rule.as_any().downcast_ref::<QuantizedContinuousInterval>() {
        let low = i128::from(r.low_idx) + i128::from(!r.lower_closed);
        let high = i128::from(r.high_idx) - i128::from(!r.upper_closed);
        if low > high {
            return Err(invalid());
        }
        let index = rng.random_range(low..=high) as i64;
        let value = index as f64 * r.resolution;
        if !value.is_finite() {
            return Err(invalid());
        }
        return Ok(DynValue::Continuous(value));
    }
    if let Some(r) = rule.as_any().downcast_ref::<BelongsTo>() {
        let values: Vec<_> = r.domain.iter().filter(|v| r.values.contains(v)).collect();
        if values.is_empty() {
            return Err(invalid());
        }
        return Ok(DynValue::Categorical(
            *values[rng.random_range(0..values.len())] as usize,
        ));
    }
    Err(PredictError::InvalidInput(
        "unsupported sampling region".into(),
    ))
}

pub(crate) fn draw_frame(
    columns: &[(String, crate::dataset_view::LogicalDType, Vec<String>)],
    draws: Vec<Vec<DynValue>>,
) -> Result<crate::PTFrame, PredictError> {
    use crate::dataset_view::LogicalDType;
    use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray};
    use std::sync::Arc;
    let arrays = columns
        .iter()
        .enumerate()
        .map(|(i, (name, dtype, labels))| {
            let array: ArrayRef = match dtype {
                LogicalDType::Integer => Arc::new(Int64Array::from_iter_values(draws.iter().map(
                    |row| match row[i] {
                        DynValue::Integer(v) => v,
                        _ => unreachable!(),
                    },
                ))),
                LogicalDType::Categorical => Arc::new(StringArray::from_iter_values(
                    draws.iter().map(|row| match row[i] {
                        DynValue::Categorical(v) => labels[v].as_str(),
                        _ => unreachable!(),
                    }),
                )),
                _ => Arc::new(Float64Array::from_iter_values(draws.iter().map(
                    |row| match row[i] {
                        DynValue::Continuous(v) => v,
                        _ => unreachable!(),
                    },
                ))),
            };
            (crate::conf::original_target_name(name), array)
        })
        .collect::<Vec<_>>();
    crate::PTFrame::from_columns(arrays).map_err(PredictError::InvalidInput)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::PiecewiseConstantDistribution;
    use rand::SeedableRng;
    use std::collections::HashMap;
    #[test]
    fn joint_cell_draws_keep_dependence_and_seed() {
        let law = PiecewiseConstantDistribution::from_cells(
            (0..=1)
                .map(|v| {
                    let rules: HashMap<String, Box<dyn DynRule>> = ["a", "b"]
                        .into_iter()
                        .map(|name| {
                            (
                                name.to_owned(),
                                Box::new(IntegerInterval::new(v, v, None, false))
                                    as Box<dyn DynRule>,
                            )
                        })
                        .collect();
                    super::super::conditioned_cell::ConditionedCell::new(rules, 0.5)
                })
                .collect(),
        );
        let draw = || {
            let mut rng = rand::rngs::StdRng::seed_from_u64(7);
            let cells = sampler(law.cells.iter().map(|c| c.mass)).unwrap();
            (0..100)
                .map(|_| {
                    let cell = &law.cells[rng.sample(&cells)];
                    let a = sample_rule(cell.target_rules["a"].as_ref(), &mut rng).unwrap();
                    let b = sample_rule(cell.target_rules["b"].as_ref(), &mut rng).unwrap();
                    match (a, b) {
                        (DynValue::Integer(a), DynValue::Integer(b)) => {
                            assert_eq!(a, b);
                            a
                        }
                        _ => panic!("integer draw"),
                    }
                })
                .collect::<Vec<_>>()
        };
        let values = draw();
        assert_eq!(values, draw());
        assert!(values.contains(&0) && values.contains(&1));
    }
}
