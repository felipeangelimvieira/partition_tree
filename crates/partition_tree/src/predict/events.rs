//! Conjunctions integrate within each joint cell, retaining dependence.
use crate::api::PredictError;
use crate::rule::{DynRule, DynValue};
use crate::rules::{BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval};

#[derive(Clone, Copy, Debug)]
pub enum EventOperator {
    Less,
    LessEqual,
    Equal,
    GreaterEqual,
    Greater,
}

#[derive(Clone, Debug)]
pub struct Event {
    pub field: String,
    pub operator: EventOperator,
    pub value: DynValue,
}

impl EventOperator {
    fn accepts(self, order: std::cmp::Ordering) -> bool {
        use std::cmp::Ordering::*;
        match self {
            Self::Less => order == Less,
            Self::LessEqual => order != Greater,
            Self::Equal => order == Equal,
            Self::GreaterEqual => order != Less,
            Self::Greater => order == Greater,
        }
    }
}

pub(crate) fn matches(value: &DynValue, event: &Event) -> Result<bool, PredictError> {
    let order = match (value, &event.value) {
        (DynValue::Integer(a), DynValue::Integer(b)) => Some(a.cmp(b)),
        (DynValue::Continuous(a), DynValue::Continuous(b)) => a.partial_cmp(b),
        (DynValue::Integer(a), DynValue::Continuous(b)) => compare_integer_float(*a, *b),
        (DynValue::Continuous(a), DynValue::Integer(b)) => {
            compare_integer_float(*b, *a).map(std::cmp::Ordering::reverse)
        }
        (DynValue::Categorical(a), DynValue::Categorical(b)) => {
            if !matches!(event.operator, EventOperator::Equal) {
                return Err(PredictError::InvalidInput(
                    "unordered categorical event".into(),
                ));
            }
            Some(a.cmp(b))
        }
        _ => {
            return Err(PredictError::InvalidInput(
                "event operand domain mismatch".into(),
            ));
        }
    }
    .ok_or_else(|| PredictError::InvalidInput("event operand is NaN".into()))?;
    Ok(event.operator.accepts(order))
}

pub(crate) fn rule_fraction(rule: &dyn DynRule, events: &[&Event]) -> Result<f64, PredictError> {
    if events.is_empty() {
        return Ok(1.);
    }
    if let Some(r) = rule.as_any().downcast_ref::<ContinuousInterval>() {
        let (mut low, mut high) = (r.low, r.high);
        for event in events {
            let value = match event.value {
                DynValue::Continuous(v) => v,
                DynValue::Integer(v) => v as f64,
                _ => {
                    return Err(PredictError::InvalidInput(
                        "continuous event requires numeric operand".into(),
                    ));
                }
            };
            if value.is_nan() {
                return Err(PredictError::InvalidInput("event operand is NaN".into()));
            }
            match event.operator {
                EventOperator::Equal => return Ok(0.),
                EventOperator::Less | EventOperator::LessEqual => high = high.min(value),
                EventOperator::Greater | EventOperator::GreaterEqual => low = low.max(value),
            }
        }
        return Ok(if high <= low {
            0.
        } else {
            (high - low) / (r.high - r.low)
        });
    }
    if let Some(r) = rule.as_any().downcast_ref::<BelongsTo>() {
        let mut count = 0usize;
        for &value in &r.values {
            let value = DynValue::Categorical(value);
            let mut accepted = true;
            for event in events {
                accepted &= matches(&value, event)?;
            }
            if accepted {
                count += 1;
            }
        }
        return Ok(count as f64 / r.values.len() as f64);
    }
    let (low, high, resolution) = if let Some(r) = rule.as_any().downcast_ref::<IntegerInterval>() {
        (i128::from(r.low), i128::from(r.high), None)
    } else if let Some(r) = rule.as_any().downcast_ref::<QuantizedContinuousInterval>() {
        (
            i128::from(r.low_idx) + i128::from(!r.lower_closed),
            i128::from(r.high_idx) - i128::from(!r.upper_closed),
            Some(r.resolution),
        )
    } else {
        return Err(PredictError::InvalidInput(
            "unsupported event region".into(),
        ));
    };
    let value = |index: i128| match resolution {
        Some(r) => DynValue::Continuous(index as f64 * r),
        None => DynValue::Integer(index as i64),
    };
    let (mut left, mut right) = (low, high);
    for event in events {
        for (operator, lower) in [
            (EventOperator::GreaterEqual, true),
            (EventOperator::LessEqual, false),
        ] {
            let active = match event.operator {
                EventOperator::Equal => true,
                EventOperator::Greater | EventOperator::GreaterEqual => lower,
                EventOperator::Less | EventOperator::LessEqual => !lower,
            };
            if !active {
                continue;
            }
            let mut bound = (*event).clone();
            if matches!(event.operator, EventOperator::Equal) {
                bound.operator = operator;
            }
            let (mut a, mut b) = (left, right + 1);
            while a < b {
                let m = a + (b - a) / 2;
                if matches(&value(m), &bound)? == lower {
                    b = m;
                } else {
                    a = m + 1;
                }
            }
            if lower {
                left = a;
            } else {
                right = a - 1;
            }
        }
    }
    Ok((right - left + 1).max(0) as f64 / (high - low + 1) as f64)
}

fn compare_integer_float(a: i64, b: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering::*;
    if b.is_nan() {
        return None;
    }
    if b < i64::MIN as f64 {
        return Some(Greater);
    }
    if b >= -(i64::MIN as f64) {
        return Some(Less);
    }
    let order = a.cmp(&(b as i64));
    Some(if order == Equal {
        (-(b.fract())).partial_cmp(&0.).unwrap()
    } else {
        order
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn continuous_events_use_length_and_grid_events_use_representatives() {
        let continuous = ContinuousInterval::new(0., 4., true, false, None, false);
        let grid = QuantizedContinuousInterval::new(0, 3, 1., None, false);
        let low = Event {
            field: "y".into(),
            operator: EventOperator::GreaterEqual,
            value: DynValue::Continuous(1.),
        };
        let high = Event {
            field: "y".into(),
            operator: EventOperator::Less,
            value: DynValue::Continuous(3.),
        };
        assert_eq!(rule_fraction(&continuous, &[&low, &high]).unwrap(), 0.5);
        assert_eq!(rule_fraction(&grid, &[&low, &high]).unwrap(), 0.5);
        let exact = Event {
            field: "y".into(),
            operator: EventOperator::Equal,
            value: DynValue::Continuous(1.),
        };
        assert_eq!(rule_fraction(&continuous, &[&exact]).unwrap(), 0.);
        assert_eq!(rule_fraction(&grid, &[&exact]).unwrap(), 0.25);
        let off = Event {
            value: DynValue::Continuous(1.1),
            ..exact
        };
        assert_eq!(rule_fraction(&grid, &[&off]).unwrap(), 0.);
    }
    #[test]
    fn integer_conjunction_counts_exact_large_values() {
        let low = 9_007_199_254_740_992_i64;
        let rule = IntegerInterval::new(low, low + 3, None, false);
        let event = Event {
            field: "y".into(),
            operator: EventOperator::Greater,
            value: DynValue::Integer(low + 1),
        };
        assert_eq!(rule_fraction(&rule, &[&event]).unwrap(), 0.5);
        let opposite = Event {
            field: "y".into(),
            operator: EventOperator::LessEqual,
            value: DynValue::Integer(low + 1),
        };
        assert_eq!(rule_fraction(&rule, &[&event, &opposite]).unwrap(), 0.);
    }
}
