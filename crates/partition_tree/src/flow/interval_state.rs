//! Compact projected state for scalar mixed outcomes.

use serde::{Deserialize, Serialize};

use crate::flow::transport::PiecewiseLinearMap;
use crate::rule::Rule;
use crate::rules::ContinuousInterval;

/// A point or a positive-width distributional-transform fiber `(left, right]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProjectedObservation {
    left: f64,
    right: f64,
}

impl ProjectedObservation {
    pub fn new(left: f64, right: f64) -> Result<Self, String> {
        if !left.is_finite() || !right.is_finite() || left < 0.0 || right > 1.0 || right < left {
            return Err(format!(
                "projected outcome must satisfy 0 <= left <= right <= 1; got ({left}, {right}]"
            ));
        }
        Ok(Self { left, right })
    }

    pub fn left(self) -> f64 {
        self.left
    }

    pub fn right(self) -> f64 {
        self.right
    }

    pub fn width(self) -> f64 {
        self.right - self.left
    }

    pub fn is_interval(self) -> bool {
        self.right > self.left
    }

    /// Fractional mass under uniform re-projection onto this observation.
    pub fn mass_in_bounds(self, low: f64, high: f64) -> f64 {
        if self.is_interval() {
            let overlap = (self.right.min(high) - self.left.max(low)).max(0.0);
            (overlap / self.width()).clamp(0.0, 1.0)
        } else if self.left >= low && self.left < high {
            1.0
        } else {
            0.0
        }
    }

    /// Fractional mass in a tree cell, respecting closure for point states.
    pub fn mass_in_rule(self, rule: &ContinuousInterval) -> f64 {
        if self.is_interval() {
            self.mass_in_bounds(rule.low, rule.high)
        } else if <ContinuousInterval as Rule<f64>>::_evaluate(rule, &Some(self.left)) {
            1.0
        } else {
            0.0
        }
    }

    /// Endpointwise transport for compact validation state.
    pub fn transport_endpoints_for_validation(
        self,
        map: &PiecewiseLinearMap,
    ) -> Result<Self, String> {
        Self::new(map.eval(self.left), map.eval(self.right))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::transport::PiecewiseLinearMap;
    use crate::rule::Rule;
    use crate::rules::ContinuousInterval;

    #[test]
    fn interval_overlap_is_fractional_and_additive() {
        let obs = ProjectedObservation::new(0.2, 0.8).unwrap();
        assert!((obs.mass_in_bounds(0.0, 0.5) - 0.5).abs() < 1e-12);
        assert!((obs.mass_in_bounds(0.5, 1.0) - 0.5).abs() < 1e-12);
        assert!(
            (obs.mass_in_bounds(0.0, 0.5) + obs.mass_in_bounds(0.5, 1.0)
                - obs.mass_in_bounds(0.0, 1.0))
            .abs()
                < 1e-12
        );
    }

    #[test]
    fn point_uses_tree_interval_closure_flags() {
        let point = ProjectedObservation::new(0.5, 0.5).unwrap();
        let parent = ContinuousInterval::new(0.0, 1.0, true, true, Some((0.0, 1.0)), true);
        let (left, right) = <ContinuousInterval as Rule<f64>>::split(&parent, 0.5, Some(true));
        assert_eq!(point.mass_in_rule(&left), 0.0);
        assert_eq!(point.mass_in_rule(&right), 1.0);
    }

    #[test]
    fn validation_endpoint_transport_keeps_compact_interval_state() {
        let map =
            PiecewiseLinearMap::from_density_segments(&[(0.5, 0.0, 0.4), (4.0 / 3.0, 0.4, 1.0)]);
        let obs = ProjectedObservation::new(0.2, 0.8).unwrap();
        let next = obs.transport_endpoints_for_validation(&map).unwrap();
        assert!((next.left() - map.eval(0.2)).abs() < 1e-12);
        assert!((next.right() - map.eval(0.8)).abs() < 1e-12);
        assert!(next.is_interval());
    }
}
