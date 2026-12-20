#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::interval_state::ProjectedObservation;
    use crate::flow::transport::PiecewiseLinearMap;
    use crate::rule::Rule;
    use crate::rules::ContinuousInterval;

    #[test]
    fn interval_observation_becomes_one_normalized_segment() {
        let observation = ProjectedObservation::new(0.2, 0.8).unwrap();
        let law = ProjectedLaw::from_observation(observation).unwrap();
        assert_eq!(law.support(), (0.2, 0.8));
        assert_eq!(law.segment_count(), 1);
    }

    #[test]
    fn uniform_reprojection_maps_endpoints_and_reuniformizes() {
        let map = PiecewiseLinearMap::from_density_segments(&[(0.5, 0.0, 0.5), (1.5, 0.5, 1.0)]);
        let fiber =
            ProjectedLaw::from_observation(ProjectedObservation::new(0.25, 0.75).unwrap()).unwrap();

        let reprojected = fiber.uniform_reprojection(&map).unwrap();

        assert_eq!(reprojected.support(), (0.125, 0.625));
        assert_eq!(reprojected.segment_count(), 1);
        // Half the exact mass lies below 0.25; re-uniformization spreads it evenly.
        assert!((reprojected.mass_in_bounds(0.125, 0.25).unwrap() - 0.25).abs() < 1e-12);

        let atom =
            ProjectedLaw::from_observation(ProjectedObservation::new(0.75, 0.75).unwrap()).unwrap();
        assert_eq!(
            atom.uniform_reprojection(&map).unwrap().support(),
            (0.625, 0.625)
        );
    }

    #[test]
    fn uniform_reprojection_rejects_a_map_with_an_invalid_image() {
        let law =
            ProjectedLaw::from_observation(ProjectedObservation::new(0.2, 0.8).unwrap()).unwrap();
        let map = PiecewiseLinearMap {
            knots_x: vec![0.0, 1.0],
            knots_y: vec![0.0, f64::NAN],
        };

        assert!(law.uniform_reprojection(&map).is_err());
    }

    #[test]
    fn reprojection_preserves_the_distinction_between_ranges_and_atoms() {
        let map = PiecewiseLinearMap {
            knots_x: vec![0., 0.5, 1.],
            knots_y: vec![0., 0.99, 1.],
        };
        let range = ProjectedObservation::new(0.5, 0.5_f64.next_up()).unwrap();
        let law = ProjectedLaw::from_observation(range).unwrap();
        assert!(law.uniform_reprojection(&map).is_err());
    }

    #[test]
    fn point_observation_preserves_rule_closure() {
        let law =
            ProjectedLaw::from_observation(ProjectedObservation::new(0.5, 0.5).unwrap()).unwrap();
        let parent = ContinuousInterval::new(0.0, 1.0, true, true, Some((0.0, 1.0)), true);
        let (left, right) = <ContinuousInterval as Rule<f64>>::split(&parent, 0.5, Some(true));
        assert_eq!(law.mass_in_rule(&left).unwrap(), 0.0);
        assert_eq!(law.mass_in_rule(&right).unwrap(), 1.0);
    }

    #[test]
    fn fiber_prefix_queries_are_exact_at_breaks_and_additive() {
        let law = fiber_law();

        assert_eq!(law.mass_in_bounds(0.0, 0.1).unwrap(), 0.0);
        assert!((law.mass_in_bounds(0.0, 0.3).unwrap() - 0.25).abs() < 1e-12);
        assert!((law.mass_in_bounds(0.3, 0.9).unwrap() - 0.75).abs() < 1e-12);
        assert_eq!(law.mass_in_bounds(0.1, 0.9).unwrap(), 1.0);
        assert!(
            (law.mass_in_bounds(0.1, 0.3).unwrap() + law.mass_in_bounds(0.3, 0.9).unwrap()
                - law.mass_in_bounds(0.1, 0.9).unwrap())
            .abs()
                < 1e-12
        );
        assert!((law.mass_in_bounds(0.2, 0.6).unwrap() - 0.5).abs() < 1e-12);
        assert!(law.mass_in_bounds(f64::NAN, 0.5).is_err());
        assert!(law.mass_in_bounds(0.8, 0.2).is_err());
    }

    #[test]
    fn fiber_routing_uses_all_positive_support_not_a_majority() {
        let law = fiber_law();
        let parent = ContinuousInterval::new(0.0, 1.0, true, true, Some((0.0, 1.0)), true);
        let (left_of_05, right_of_05) =
            <ContinuousInterval as Rule<f64>>::split(&parent, 0.5, Some(true));
        let (left_of_095, right_of_095) =
            <ContinuousInterval as Rule<f64>>::split(&parent, 0.95, Some(true));

        assert_eq!(
            law.child_membership(&left_of_05, &right_of_05).unwrap(),
            ChildMembership {
                left: true,
                right: true,
            }
        );
        assert_eq!(
            law.child_membership(&left_of_095, &right_of_095).unwrap(),
            ChildMembership {
                left: true,
                right: false,
            }
        );
    }

    #[test]
    fn atoms_route_with_rule_closure() {
        let law =
            ProjectedLaw::from_observation(ProjectedObservation::new(0.5, 0.5).unwrap()).unwrap();
        let parent = ContinuousInterval::new(0.0, 1.0, true, true, Some((0.0, 1.0)), true);
        let (left, right) = <ContinuousInterval as Rule<f64>>::split(&parent, 0.5, Some(true));

        assert_eq!(
            law.child_membership(&left, &right).unwrap(),
            ChildMembership {
                left: false,
                right: true,
            }
        );
    }

    #[test]
    fn candidates_and_clipped_segments_cover_the_same_fiber_mass() {
        let law = fiber_law();
        assert_eq!(law.candidate_breaks(0.0, 1.0).unwrap(), vec![0.1, 0.9]);
        assert!(law.candidate_breaks(0.15, 0.85).unwrap().is_empty());

        let mut segments = Vec::new();
        law.for_each_clipped_segment(0.2, 0.6, |low, high, density| {
            segments.push((low, high, density));
        })
        .unwrap();
        assert_eq!(segments.len(), 1);
        let (low, high, density) = segments[0];
        assert!((low - 0.2).abs() < 1e-12);
        assert!((high - 0.6).abs() < 1e-12);
        assert!((density - 1.25).abs() < 1e-12);
        assert!(((high - low) * density - law.mass_in_bounds(0.2, 0.6).unwrap()).abs() < 1e-12);
    }

    #[test]
    fn mass_in_rule_and_child_membership_reject_invalid_bounds_for_atoms_and_fibers() {
        let laws = [
            ProjectedLaw::from_observation(ProjectedObservation::new(0.5, 0.5).unwrap()).unwrap(),
            fiber_law(),
        ];
        let invalid_rules = [
            ContinuousInterval::new(f64::NAN, 0.5, true, true, Some((0.0, 1.0)), true),
            ContinuousInterval::new(0.0, f64::INFINITY, true, true, Some((0.0, 1.0)), true),
            ContinuousInterval::new(0.8, 0.2, true, true, Some((0.0, 1.0)), true),
        ];
        let valid_rule = ContinuousInterval::new(0.0, 1.0, true, true, Some((0.0, 1.0)), true);

        for law in &laws {
            for invalid_rule in &invalid_rules {
                assert!(law.mass_in_rule(invalid_rule).is_err());
                assert!(law.child_membership(invalid_rule, &valid_rule).is_err());
                assert!(law.child_membership(&valid_rule, invalid_rule).is_err());
            }
        }
    }

    #[test]
    fn clipped_segments_reject_nonfinite_derived_density_without_visiting() {
        let width = f64::from_bits(1);
        let law =
            ProjectedLaw::from_observation(ProjectedObservation::new(0.0, width).unwrap()).unwrap();
        let mut visits = 0;

        assert!(
            law.for_each_clipped_segment(0.0, width, |_, _, _| visits += 1)
                .is_err()
        );
        assert_eq!(visits, 0);
    }

    fn fiber_law() -> ProjectedLaw {
        ProjectedLaw::from_observation(ProjectedObservation::new(0.1, 0.9).unwrap()).unwrap()
    }
}
use crate::flow::interval_state::ProjectedObservation;
use crate::flow::transport::PiecewiseLinearMap;
use crate::rule::Rule;
use crate::rules::ContinuousInterval;

/// A private fit-time law for one projected training observation.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum ProjectedLaw {
    Atom { at: f64 },
    Uniform(ProjectedObservation),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ChildMembership {
    pub left: bool,
    pub right: bool,
}

impl ProjectedLaw {
    pub(super) fn from_observation(observation: ProjectedObservation) -> Result<Self, String> {
        if observation.is_interval() {
            Ok(Self::Uniform(observation))
        } else {
            Ok(Self::Atom {
                at: observation.left(),
            })
        }
    }

    /// Map the support endpoints and treat the image interval as uniform in the
    /// next round. Routing within a round stays exact on this representation.
    pub(super) fn uniform_reprojection(&self, map: &PiecewiseLinearMap) -> Result<Self, String> {
        let (low, high) = self.support();
        let image = ProjectedObservation::new(map.eval(low), map.eval(high))?;
        if low < high && !image.is_interval() {
            return Err("positive-width observation collapsed during transport".into());
        }
        Self::from_observation(image)
    }

    pub(super) fn support(&self) -> (f64, f64) {
        match self {
            Self::Atom { at } => (*at, *at),
            Self::Uniform(observation) => (observation.left(), observation.right()),
        }
    }

    #[cfg(test)]
    pub(super) fn segment_count(&self) -> usize {
        match self {
            Self::Atom { .. } => 0,
            Self::Uniform(_) => 1,
        }
    }

    #[cfg(test)]
    pub(super) fn mass_in_bounds(&self, low: f64, high: f64) -> Result<f64, String> {
        validate_bounds(low, high)?;
        match self {
            Self::Atom { at } => Ok(if *at >= low && *at < high { 1.0 } else { 0.0 }),
            Self::Uniform(observation) => Ok(observation.mass_in_bounds(low, high)),
        }
    }

    pub(super) fn mass_in_rule(&self, rule: &ContinuousInterval) -> Result<f64, String> {
        validate_rule_bounds(rule)?;
        match self {
            Self::Atom { at } => Ok(
                if <ContinuousInterval as Rule<f64>>::_evaluate(rule, &Some(*at)) {
                    1.0
                } else {
                    0.0
                },
            ),
            Self::Uniform(observation) => Ok(observation.mass_in_rule(rule)),
        }
    }

    pub(super) fn for_each_candidate_break(
        &self,
        low: f64,
        high: f64,
        mut visit: impl FnMut(f64),
    ) -> Result<(), String> {
        validate_bounds(low, high)?;
        match self {
            Self::Atom { at } => {
                if *at > low && *at < high {
                    visit(*at);
                }
            }
            Self::Uniform(observation) => {
                for breakpoint in [observation.left(), observation.right()] {
                    if breakpoint > low && breakpoint < high {
                        visit(breakpoint);
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn candidate_breaks(&self, low: f64, high: f64) -> Result<Vec<f64>, String> {
        let mut breaks = Vec::new();
        self.for_each_candidate_break(low, high, |breakpoint| breaks.push(breakpoint))?;
        Ok(breaks)
    }

    pub(super) fn for_each_clipped_segment(
        &self,
        low: f64,
        high: f64,
        mut visit: impl FnMut(f64, f64, f64),
    ) -> Result<(), String> {
        validate_bounds(low, high)?;
        match self {
            Self::Uniform(observation) => {
                let clipped_low = observation.left().max(low);
                let clipped_high = observation.right().min(high);
                if clipped_low < clipped_high {
                    let density = 1.0 / observation.width();
                    if !density.is_finite() {
                        return Err("projected-law segment density was not finite".to_string());
                    }
                    visit(clipped_low, clipped_high, density);
                }
            }
            Self::Atom { .. } => {}
        }
        Ok(())
    }

    pub(super) fn child_membership(
        &self,
        left: &ContinuousInterval,
        right: &ContinuousInterval,
    ) -> Result<ChildMembership, String> {
        validate_rule_bounds(left)?;
        validate_rule_bounds(right)?;
        match self {
            Self::Atom { at } => Ok(ChildMembership {
                left: <ContinuousInterval as Rule<f64>>::_evaluate(left, &Some(*at)),
                right: <ContinuousInterval as Rule<f64>>::_evaluate(right, &Some(*at)),
            }),
            Self::Uniform(_) => Ok(ChildMembership {
                left: supports_positive_width_overlap(self.support(), left),
                right: supports_positive_width_overlap(self.support(), right),
            }),
        }
    }
}

fn validate_bounds(low: f64, high: f64) -> Result<(), String> {
    if !low.is_finite() || !high.is_finite() || low > high {
        return Err(format!(
            "projected-law bounds must be finite and ordered; got ({low}, {high})"
        ));
    }
    Ok(())
}

fn validate_rule_bounds(rule: &ContinuousInterval) -> Result<(), String> {
    validate_bounds(rule.low, rule.high)
}

fn supports_positive_width_overlap(
    (support_low, support_high): (f64, f64),
    rule: &ContinuousInterval,
) -> bool {
    support_low < rule.high && rule.low < support_high
}
