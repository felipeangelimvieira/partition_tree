//! Axis-aligned geometry under Lebesgue, counting, and scaled lattice measures.

use rand::Rng;

use crate::predict::{AxisSpec, CompactRule};
use crate::rules::IntegerInterval;

/// An axis constraint in the fitted reference measure. Discrete bounds are
/// inclusive; reversed discrete bounds denote the empty set.
#[derive(Debug, Clone, PartialEq)]
pub enum AxisSet {
    Continuous {
        low: f64,
        high: f64,
        lower_closed: bool,
        upper_closed: bool,
    },
    Integer {
        low: i64,
        high: i64,
    },
    Lattice {
        low: i64,
        high: i64,
        resolution: f64,
    },
    /// Label identity is independent of fitted dictionary order. Store labels
    /// in strictly increasing order.
    Categories(Vec<String>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Continuous(f64),
    Integer(i64),
    /// Exact index in the axis's fitted lattice.
    Lattice(i64),
    Category(String),
}

/// Product constraints in domain order.
pub type Region = Vec<AxisSet>;
/// Ordered axis names and their reference supports.
pub type Domain = Vec<(String, AxisSet)>;

impl AxisSet {
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Continuous { low, high, .. }
                if !(low <= high) || (low == high && !low.is_finite()) =>
            {
                Err("invalid continuous interval bounds".into())
            }
            Self::Lattice { resolution, .. } if !resolution.is_finite() || *resolution <= 0.0 => {
                Err("lattice resolution must be finite and positive".into())
            }
            Self::Categories(labels) if !labels.windows(2).all(|w| w[0] < w[1]) => {
                Err("category labels must be sorted and unique".into())
            }
            _ => Ok(()),
        }
    }

    /// Extracts the rule's geometric set. Fitted null and extrapolation
    /// decisions apply to observation routing, independently of this set.
    pub fn from_rule(rule: &CompactRule, axis: &AxisSpec) -> Result<Self, String> {
        rule.validate_for_axis(axis, &axis.name)
            .map_err(|err| err.to_string())?;
        let set = match rule {
            CompactRule::Continuous {
                low,
                high,
                lower_closed,
                upper_closed,
                ..
            } => Self::Continuous {
                low: *low,
                high: *high,
                lower_closed: *lower_closed,
                upper_closed: *upper_closed,
            },
            CompactRule::Integer { low, high, .. } => Self::Integer {
                low: *low,
                high: *high,
            },
            CompactRule::QuantizedContinuous {
                low_index,
                high_index,
                lower_closed,
                upper_closed,
                resolution,
                ..
            } => {
                let low = low_index.checked_add(i64::from(!lower_closed));
                let high = high_index.checked_sub(i64::from(!upper_closed));
                let (low, high) = low.zip(high).unwrap_or((1, 0));
                Self::Lattice {
                    low,
                    high,
                    resolution: *resolution,
                }
            }
            CompactRule::Categorical { accepted, .. } => {
                let mut labels: Vec<_> = accepted
                    .iter()
                    .map(|id| axis.categories[*id as usize].clone())
                    .collect();
                labels.sort_unstable();
                Self::Categories(labels)
            }
            CompactRule::Extension(_) => return Err("unsupported geometric rule extension".into()),
        };
        set.validate()?;
        Ok(set)
    }

    /// Whether both sets use the same reference measure and coordinate type.
    pub fn compatible(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Continuous { .. }, Self::Continuous { .. })
            | (Self::Integer { .. }, Self::Integer { .. })
            | (Self::Categories(_), Self::Categories(_)) => true,
            (Self::Lattice { resolution: a, .. }, Self::Lattice { resolution: b, .. }) => a == b,
            _ => false,
        }
    }

    /// Reference mass, including resolution per lattice atom.
    pub fn measure(&self) -> f64 {
        match self {
            Self::Continuous { low, high, .. } => high - low,
            Self::Integer { low, high } => IntegerInterval::discrete_volume(*low, *high),
            Self::Lattice {
                low,
                high,
                resolution,
            } => IntegerInterval::discrete_volume(*low, *high) * resolution,
            Self::Categories(labels) => labels.len() as f64,
        }
    }

    pub fn accepts_value_type(&self, value: &Value) -> bool {
        matches!(
            (self, value),
            (Self::Continuous { .. }, Value::Continuous(_))
                | (Self::Integer { .. }, Value::Integer(_))
                | (Self::Lattice { .. }, Value::Lattice(_))
                | (Self::Categories(_), Value::Category(_))
        )
    }

    pub fn contains(&self, value: &Value) -> bool {
        match (self, value) {
            (
                Self::Continuous {
                    low,
                    high,
                    lower_closed,
                    upper_closed,
                },
                Value::Continuous(x),
            ) => {
                (*low < *x || (*lower_closed && *x == *low))
                    && (*x < *high || (*upper_closed && *x == *high))
            }
            (Self::Integer { low, high }, Value::Integer(x))
            | (Self::Lattice { low, high, .. }, Value::Lattice(x)) => low <= x && x <= high,
            (Self::Categories(labels), Value::Category(x)) => labels.binary_search(x).is_ok(),
            _ => false,
        }
    }

    fn nonempty(&self) -> bool {
        match self {
            Self::Continuous {
                low,
                high,
                lower_closed,
                upper_closed,
            } => low < high || (low == high && *lower_closed && *upper_closed),
            Self::Integer { low, high } | Self::Lattice { low, high, .. } => low <= high,
            Self::Categories(labels) => !labels.is_empty(),
        }
    }

    fn with_discrete_bounds(&self, low: i64, high: i64) -> Self {
        match self {
            Self::Lattice { resolution, .. } => Self::Lattice {
                low,
                high,
                resolution: *resolution,
            },
            Self::Integer { .. } => Self::Integer { low, high },
            _ => unreachable!("discrete bounds require a discrete interval"),
        }
    }

    pub fn intersection(&self, other: &Self) -> Option<Self> {
        let set = match (self, other) {
            (
                Self::Continuous {
                    low: a, high: b, ..
                },
                Self::Continuous {
                    low: c, high: d, ..
                },
            ) => {
                let low = a.max(*c);
                let high = b.min(*d);
                let both_contain = |x| {
                    self.contains(&Value::Continuous(x)) && other.contains(&Value::Continuous(x))
                };
                Self::Continuous {
                    low,
                    high,
                    lower_closed: both_contain(low),
                    upper_closed: both_contain(high),
                }
            }
            (Self::Integer { low: a, high: b }, Self::Integer { low: c, high: d })
            | (
                Self::Lattice {
                    low: a, high: b, ..
                },
                Self::Lattice {
                    low: c, high: d, ..
                },
            ) if self.compatible(other) => self.with_discrete_bounds(*a.max(c), *b.min(d)),
            (Self::Categories(a), Self::Categories(b)) => {
                let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
                Self::Categories(
                    small
                        .iter()
                        .filter(|x| large.binary_search(x).is_ok())
                        .cloned()
                        .collect(),
                )
            }
            _ => return None,
        };
        set.nonempty().then_some(set)
    }

    /// Disjoint pieces of this set outside the other set.
    pub fn difference(&self, other: &Self) -> Vec<Self> {
        if let (Self::Categories(a), Self::Categories(b)) = (self, other) {
            let labels: Vec<_> = a
                .iter()
                .filter(|x| b.binary_search(x).is_err())
                .cloned()
                .collect();
            return if labels.is_empty() {
                Vec::new()
            } else {
                vec![Self::Categories(labels)]
            };
        }
        let Some(overlap) = self.intersection(other) else {
            return if self.nonempty() {
                vec![self.clone()]
            } else {
                Vec::new()
            };
        };
        match (self, overlap) {
            (
                Self::Continuous {
                    low,
                    high,
                    lower_closed,
                    upper_closed,
                },
                Self::Continuous {
                    low: cut_low,
                    high: cut_high,
                    lower_closed: cut_lower_closed,
                    upper_closed: cut_upper_closed,
                },
            ) => [
                Self::Continuous {
                    low: *low,
                    high: cut_low,
                    lower_closed: *lower_closed,
                    upper_closed: !cut_lower_closed,
                },
                Self::Continuous {
                    low: cut_high,
                    high: *high,
                    lower_closed: !cut_upper_closed,
                    upper_closed: *upper_closed,
                },
            ]
            .into_iter()
            .filter(Self::nonempty)
            .collect(),
            (
                Self::Integer { low, high },
                Self::Integer {
                    low: cut_low,
                    high: cut_high,
                },
            )
            | (
                Self::Lattice { low, high, .. },
                Self::Lattice {
                    low: cut_low,
                    high: cut_high,
                    ..
                },
            ) => {
                let mut pieces = Vec::new();
                if *low < cut_low {
                    pieces.push(self.with_discrete_bounds(*low, cut_low - 1));
                }
                if cut_high < *high {
                    pieces.push(self.with_discrete_bounds(cut_high + 1, *high));
                }
                pieces
            }
            _ => unreachable!("intersection preserves axis family"),
        }
    }

    /// Draw uniformly under the reference measure. An open interval between
    /// adjacent floats has real volume and cannot produce an interior f64.
    pub fn sample(&self, rng: &mut impl Rng) -> Result<Value, String> {
        if !self.nonempty() {
            return Err("cannot sample an empty set".into());
        }
        Ok(match self {
            Self::Continuous {
                low,
                high,
                lower_closed,
                upper_closed,
            } => {
                if !low.is_finite() || !high.is_finite() {
                    return Err("cannot sample an unbounded interval uniformly".into());
                }
                let first = if *lower_closed { *low } else { low.next_up() };
                let last = if *upper_closed {
                    *high
                } else {
                    high.next_down()
                };
                if first > last {
                    return Err("interval has no representable f64 sample".into());
                }
                let u = rng.random::<f64>();
                let width = high - low;
                let x = if width.is_finite() {
                    u.mul_add(width, *low)
                } else {
                    low * (1.0 - u) + high * u
                };
                Value::Continuous(x.clamp(first, last))
            }
            Self::Integer { low, high } => Value::Integer(rng.random_range(*low..=*high)),
            Self::Lattice { low, high, .. } => Value::Lattice(rng.random_range(*low..=*high)),
            Self::Categories(labels) => {
                Value::Category(labels[rng.random_range(0..labels.len())].clone())
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset_view::LogicalDType;
    use crate::predict::AxisRole;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn interval(low: f64, high: f64, lower_closed: bool, upper_closed: bool) -> AxisSet {
        AxisSet::Continuous {
            low,
            high,
            lower_closed,
            upper_closed,
        }
    }

    #[test]
    fn intersection_and_complement_partition_every_endpoint() {
        let mut sets = Vec::new();
        for (low, high) in [(0., 2.), (1., 2.), (2., 3.), (1., 1.), (0., 3.)] {
            for lower_closed in [false, true] {
                for upper_closed in [false, true] {
                    sets.push(interval(low, high, lower_closed, upper_closed));
                }
            }
        }
        for a in &sets {
            for b in &sets {
                let intersection = a.intersection(b);
                let outside = a.difference(b);
                for x in [0., 0.5, 1., 1.5, 2., 2.5, 3.] {
                    let x = Value::Continuous(x);
                    assert_eq!(
                        intersection.as_ref().is_some_and(|s| s.contains(&x)),
                        a.contains(&x) && b.contains(&x)
                    );
                    assert_eq!(
                        outside.iter().filter(|s| s.contains(&x)).count(),
                        usize::from(a.contains(&x) && !b.contains(&x))
                    );
                }
            }
        }
    }

    #[test]
    fn extreme_indices_keep_exact_counts_and_atom_membership() {
        let mut rng = StdRng::seed_from_u64(51);
        for set in [
            AxisSet::Integer {
                low: i64::MIN,
                high: i64::MAX,
            },
            AxisSet::Lattice {
                low: i64::MIN,
                high: i64::MAX,
                resolution: 0.125,
            },
        ] {
            let atom_mass = set.with_discrete_bounds(0, 0).measure();
            assert_eq!(set.measure(), 2_f64.powi(64) * atom_mass);
            let inner = set.with_discrete_bounds(i64::MIN + 1, i64::MAX - 1);
            assert_eq!(
                set.difference(&inner),
                vec![
                    set.with_discrete_bounds(i64::MIN, i64::MIN),
                    set.with_discrete_bounds(i64::MAX, i64::MAX)
                ]
            );
            let tail = set.with_discrete_bounds(i64::MAX - 2, i64::MAX);
            assert_eq!(tail.measure(), 3. * atom_mass);
            for s in [&set, &tail] {
                for _ in 0..32 {
                    assert!(s.contains(&s.sample(&mut rng).unwrap()));
                }
            }
        }
    }

    #[test]
    fn lattice_rule_removes_open_endpoints_without_overflow() {
        let axis = AxisSpec {
            name: "temperature".into(),
            role: AxisRole::Target,
            dtype: LogicalDType::quantized_continuous(0.5).unwrap(),
            categories: Box::default(),
        };
        for (low, high, lower_closed, upper_closed, expected_mass) in [
            (i64::MAX, i64::MAX, false, true, 0.0),
            (i64::MIN, i64::MIN, true, false, 0.0),
            (i64::MAX - 3, i64::MAX, false, false, 1.0),
        ] {
            let rule = CompactRule::QuantizedContinuous {
                low_index: low,
                high_index: high,
                lower_closed,
                upper_closed,
                domain_low_index: low,
                domain_high_index: high,
                resolution: 0.5,
                accept_none: true,
            };
            let set = AxisSet::from_rule(&rule, &axis).unwrap();
            assert_eq!(set.measure(), expected_mass);
            assert_eq!(set.measure(), rule.volume().unwrap());
            assert!(!set.contains(&Value::Lattice(low)));
            assert!(!set.contains(&Value::Lattice(high)));
        }
    }

    #[test]
    fn fitted_category_identity_survives_dictionary_permutations() {
        fn from_labels(labels: &[&str], ids: &[u32]) -> AxisSet {
            let axis = AxisSpec {
                name: "color".into(),
                role: AxisRole::Target,
                dtype: LogicalDType::Categorical,
                categories: labels.iter().map(|s| s.to_string()).collect(),
            };
            let rule = CompactRule::Categorical {
                domain: (0..labels.len() as u32).collect(),
                accepted: ids.into(),
                accept_none: false,
            };
            AxisSet::from_rule(&rule, &axis).unwrap()
        }
        let a = from_labels(&["red", "blue", "green"], &[0, 1]);
        let b = from_labels(&["green", "red", "blue"], &[1, 2]);
        assert_eq!(a, b);
        let red = AxisSet::Categories(vec!["red".into()]);
        assert_eq!(a.intersection(&red), Some(red.clone()));
        assert_eq!(
            a.difference(&red),
            vec![AxisSet::Categories(vec!["blue".into()])]
        );
    }

    #[test]
    fn continuous_sampling_respects_representable_endpoints() {
        let mut rng = StdRng::seed_from_u64(1);
        let low = 1.0_f64;
        let high = low.next_up();
        for (lower_closed, upper_closed, expected) in [(true, false, low), (false, true, high)] {
            let set = interval(low, high, lower_closed, upper_closed);
            assert_eq!(set.sample(&mut rng).unwrap(), Value::Continuous(expected));
        }
        let open = interval(low, high, false, false);
        assert_eq!(open.measure(), high - low);
        assert!(open.sample(&mut rng).is_err());
    }
}
