use estimators::api::PredictError;

use crate::flow::outcome_base::QuantizedFlowBase;
use crate::flow::transport::PiecewiseLinearMap;
use crate::flow::{QuantizedMassRun, QuantizedRunDistribution};
#[cfg(test)]
use crate::predict::PiecewiseConstantDistribution;
#[cfg(test)]
use crate::predict::conditioned_cell::ConditionedCell;
#[cfg(test)]
use crate::rule::DynRule;
#[cfg(test)]
use crate::rules::QuantizedContinuousInterval;
#[cfg(test)]
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct RelativeQuantizedMassRun {
    pub(super) start_offset: usize,
    pub(super) end_offset_exclusive: usize,
    pub(super) atom_mass: f64,
}

pub(super) fn mass_runs_from_map(
    base: &QuantizedFlowBase,
    map: &PiecewiseLinearMap,
) -> Result<Vec<RelativeQuantizedMassRun>, PredictError> {
    let (domain_low, domain_high) = base.domain_indices();
    let n_bins =
        usize::try_from(i128::from(domain_high) - i128::from(domain_low) + 1).map_err(|_| {
            PredictError::Numerical(
                "quantized Flow prediction domain span is not representable".to_string(),
            )
        })?;
    let n_bins_f64 = n_bins as f64;
    let mut edges = vec![0_usize, n_bins];
    for &knot in map.interior_knots() {
        let scaled = (knot.clamp(0.0, 1.0) * n_bins_f64).clamp(0.0, n_bins_f64);
        edges.push(scaled.floor() as usize);
        edges.push(scaled.ceil() as usize);
    }
    edges.sort_unstable();
    edges.dedup();

    let mut runs = Vec::with_capacity(edges.len().saturating_sub(1));
    for edge_pair in edges.windows(2) {
        let (start, end) = (edge_pair[0], edge_pair[1]);
        if end <= start {
            continue;
        }
        let left = start as f64 / n_bins_f64;
        let right = end as f64 / n_bins_f64;
        let atom_mass = map.interval_mass(left, right) / (end - start) as f64;
        if !atom_mass.is_finite() || atom_mass < 0.0 {
            return Err(PredictError::Numerical(format!(
                "quantized Flow map produced invalid atom mass {atom_mass} at relative bin {start}"
            )));
        }
        let run_mass = atom_mass * (end - start) as f64;
        if !run_mass.is_finite() || run_mass < 0.0 {
            return Err(PredictError::Numerical(format!(
                "quantized Flow map produced invalid run mass {run_mass} on relative bins [{start}, {end})"
            )));
        }
        runs.push(RelativeQuantizedMassRun {
            start_offset: start,
            end_offset_exclusive: end,
            atom_mass,
        });
    }
    Ok(runs)
}

#[cfg(test)]
fn reference_distribution_from_map(
    base: &QuantizedFlowBase,
    map: &PiecewiseLinearMap,
    y_col: &str,
) -> Result<PiecewiseConstantDistribution, PredictError> {
    let (domain_low, _) = base.domain_indices();
    let runs = mass_runs_from_map(base, map)?;

    let mut cells = Vec::with_capacity(runs.len());
    for run in runs {
        let run_length = (run.end_offset_exclusive - run.start_offset) as f64;
        let run_mass = run.atom_mass * run_length;
        let start = i64::try_from(run.start_offset).map_err(|_| {
            PredictError::Numerical("quantized Flow prediction lower offset overflowed".to_string())
        })?;
        let end = i64::try_from(run.end_offset_exclusive).map_err(|_| {
            PredictError::Numerical("quantized Flow prediction upper offset overflowed".to_string())
        })?;
        let low_idx = domain_low.checked_add(start).ok_or_else(|| {
            PredictError::Numerical("quantized Flow prediction lower index overflowed".to_string())
        })?;
        let high_idx = domain_low.checked_add(end - 1).ok_or_else(|| {
            PredictError::Numerical("quantized Flow prediction upper index overflowed".to_string())
        })?;
        let target_rules = HashMap::from([(
            y_col.to_string(),
            Box::new(QuantizedContinuousInterval::new(
                low_idx,
                high_idx,
                base.resolution(),
                Some(base.domain_indices()),
                false,
            )) as Box<dyn DynRule>,
        )]);
        cells.push(ConditionedCell::new(target_rules, run_mass));
    }
    Ok(PiecewiseConstantDistribution::from_cells(cells))
}

pub(super) fn run_distribution_from_map(
    base: &QuantizedFlowBase,
    map: &PiecewiseLinearMap,
    y_col: &str,
) -> Result<QuantizedRunDistribution, PredictError> {
    let (domain_low, domain_high) = base.domain_indices();
    let runs = mass_runs_from_map(base, map)?
        .into_iter()
        .map(|run| {
            let start = i64::try_from(run.start_offset).map_err(|_| {
                PredictError::Numerical(
                    "quantized Flow prediction lower offset overflowed".to_string(),
                )
            })?;
            let end = i64::try_from(run.end_offset_exclusive).map_err(|_| {
                PredictError::Numerical(
                    "quantized Flow prediction upper offset overflowed".to_string(),
                )
            })?;
            let low_idx = domain_low.checked_add(start).ok_or_else(|| {
                PredictError::Numerical(
                    "quantized Flow prediction lower index overflowed".to_string(),
                )
            })?;
            let high_idx = domain_low.checked_add(end - 1).ok_or_else(|| {
                PredictError::Numerical(
                    "quantized Flow prediction upper index overflowed".to_string(),
                )
            })?;
            Ok(QuantizedMassRun::new(low_idx, high_idx, run.atom_mass))
        })
        .collect::<Result<Vec<_>, PredictError>>()?;
    QuantizedRunDistribution::new(
        y_col.to_string(),
        base.resolution(),
        (domain_low, domain_high),
        runs,
    )
}

#[cfg(test)]
mod tests {
    use crate::conf::target_name;
    use std::collections::HashMap;

    use estimators::api::PredictError;

    use crate::dataset_view::QuantizedContinuousSpec;
    use crate::flow::outcome_base::QuantizedFlowBase;
    use crate::flow::transport::PiecewiseLinearMap;
    use crate::flow::{
        QuantizedMassRun, QuantizedRunDistribution, checked_pdf_segments_from_mass_segments,
    };
    use crate::predict::PiecewiseConstantDistribution;
    use crate::predict::conditioned_cell::ConditionedCell;
    use crate::rule::DynRule;
    use crate::rules::QuantizedContinuousInterval;

    use super::{reference_distribution_from_map, run_distribution_from_map};

    fn one_knot_map() -> PiecewiseLinearMap {
        PiecewiseLinearMap::from_density_segments(&[
            (0.6, 0.0, 0.37),
            ((1.0 - 0.6 * 0.37) / 0.63, 0.37, 1.0),
        ])
    }

    #[test]
    fn compact_distribution_matches_every_bin_mass() {
        let spec = QuantizedContinuousSpec::new(0.5).unwrap();
        let base = QuantizedFlowBase::fit(&[-1.0, 1.0], spec, 0.0).unwrap();

        let map = one_knot_map();
        let dist = run_distribution_from_map(&base, &map, "y").unwrap();
        let (low, high) = base.domain_indices();

        for index in low..=high {
            let fiber = base.project(index as f64 * base.resolution()).unwrap();
            let expected = map.eval(fiber.right()) - map.eval(fiber.left());
            let actual = dist
                .quantized_mass(index as f64 * base.resolution())
                .unwrap();
            assert!((actual - expected).abs() < 1e-12);
        }
        assert!((dist.total_mass() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn compact_distribution_does_not_enumerate_a_wide_domain() {
        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        let base = QuantizedFlowBase::fit(&[-500_000.0, 500_000.0], spec, 0.0).unwrap();

        let dist = run_distribution_from_map(&base, &one_knot_map(), "y").unwrap();

        assert_eq!(base.n_bins(), 1_000_001);
        assert_eq!(dist.n_cells(), 3);
    }

    #[test]
    fn compact_distribution_rejects_negative_atom_mass() {
        let spec = QuantizedContinuousSpec::new(0.5).unwrap();
        let base = QuantizedFlowBase::fit(&[-0.5, 0.5], spec, 0.0).unwrap();

        let decreasing = PiecewiseLinearMap {
            knots_x: vec![0.0, 0.5, 1.0],
            knots_y: vec![0.0, -0.25, 1.0],
        };

        assert!(matches!(
            run_distribution_from_map(&base, &decreasing, "y"),
            Err(PredictError::Numerical(message)) if message.contains("invalid atom mass")
        ));
    }

    #[test]
    fn compact_distribution_rejects_nonfinite_atom_mass() {
        let spec = QuantizedContinuousSpec::new(0.5).unwrap();
        let base = QuantizedFlowBase::fit(&[-0.5, 0.5], spec, 0.0).unwrap();

        let nonfinite = PiecewiseLinearMap {
            knots_x: vec![0.0, 0.5, 1.0],
            knots_y: vec![0.0, f64::NAN, 1.0],
        };

        assert!(matches!(
            run_distribution_from_map(&base, &nonfinite, "y"),
            Err(PredictError::Numerical(message)) if message.contains("invalid atom mass")
        ));
    }

    #[test]
    fn packed_distribution_normalizes_atom_masses_without_losing_runs() {
        let dist = QuantizedRunDistribution::new(
            target_name("y"),
            0.5,
            (10, 13),
            vec![
                QuantizedMassRun::new(10, 11, 0.2),
                QuantizedMassRun::new(12, 13, 0.8),
            ],
        )
        .unwrap();

        assert_eq!(dist.target_column(), target_name("y"));
        assert_eq!(dist.resolution(), 0.5);
        assert_eq!(dist.domain(), (10, 13));
        assert_eq!(dist.n_cells(), 2);
        assert_eq!(dist.total_mass(), 2.0);
        assert_eq!(
            dist.quantized_mass_segments().unwrap(),
            vec![(10, 11, 0.1), (12, 13, 0.4)]
        );
    }

    #[test]
    fn packed_scalar_operations_match_a_four_atom_oracle() {
        let dist = QuantizedRunDistribution::new(
            target_name("y"),
            0.5,
            (0, 3),
            vec![
                QuantizedMassRun::new(0, 1, 0.1),
                QuantizedMassRun::new(2, 3, 0.4),
            ],
        )
        .unwrap();

        assert_eq!(dist.quantized_mass(0.0).unwrap(), 0.1);
        assert_eq!(dist.quantized_mass(1.0).unwrap(), 0.4);
        assert_eq!(dist.quantized_mass(3.0).unwrap(), 0.0);
        assert_eq!(dist.quantized_pdf(1.0).unwrap(), 0.8);
        assert_eq!(dist.quantized_cdf(0.5).unwrap(), 0.2);
        assert_eq!(dist.quantized_quantile(0.2).unwrap(), 0.5);
        assert_eq!(dist.quantized_quantile(0.20000000000000004).unwrap(), 1.0);
        assert!((dist.quantized_mean().unwrap() - 1.05).abs() < 1e-15);
        assert_eq!(dist.mean_vector()[&target_name("y")], vec![1.05]);
        assert_eq!(
            dist.checked_pdf_segments().unwrap(),
            vec![(0.2, -0.25, 0.75), (0.8, 0.75, 1.75)]
        );
        assert_eq!(
            dist.quantized_probabilities().unwrap(),
            vec![
                (0.0, 0.1, 0.2),
                (0.5, 0.1, 0.2),
                (1.0, 0.4, 0.8),
                (1.5, 0.4, 0.8),
            ]
        );
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    fn assert_segments_close(actual: &[(f64, f64, f64)], expected: &[(f64, f64, f64)]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_close(actual.0, expected.0);
            assert_close(actual.1, expected.1);
            assert_close(actual.2, expected.2);
        }
    }

    fn assert_packed_matches_reference(
        base: &crate::flow::QuantizedFlowBase,
        map: &PiecewiseLinearMap,
    ) {
        let packed = run_distribution_from_map(base, map, &target_name("y")).unwrap();
        let reference = reference_distribution_from_map(base, map, &target_name("y")).unwrap();
        assert_eq!(
            packed.quantized_mass_segments().unwrap(),
            reference.quantized_mass_segments().unwrap()
        );

        let (low, high) = packed.domain();
        let resolution = packed.resolution();
        let midpoint = ((i128::from(low) + i128::from(high)) / 2) as i64;
        for index in [
            low,
            low.saturating_add(1),
            midpoint,
            high.saturating_sub(1),
            high,
        ] {
            let y = index as f64 * resolution;
            assert_close(
                packed.quantized_mass(y).unwrap(),
                reference.quantized_mass(y).unwrap(),
            );
            assert_close(
                packed.quantized_pdf(y).unwrap(),
                reference.quantized_pdf(y).unwrap(),
            );
            assert_close(
                packed.quantized_cdf(y).unwrap(),
                reference.quantized_cdf(y).unwrap(),
            );
        }
        for alpha in [0.0, 0.1, 0.2, 0.5, 0.9, 1.0] {
            assert_close(
                packed.quantized_quantile(alpha).unwrap(),
                reference.quantized_quantile(alpha).unwrap(),
            );
        }
        assert_close(
            packed.quantized_mean().unwrap(),
            reference.quantized_mean().unwrap(),
        );

        match (
            packed.checked_pdf_segments(),
            reference.checked_pdf_segments(),
        ) {
            (Ok(actual), Ok(expected)) => assert_segments_close(&actual, &expected),
            (Err(actual), Err(expected)) => {
                assert!(actual.contains("use quantized_mass_segments()"), "{actual}");
                assert!(
                    expected.contains("use quantized_mass_segments()"),
                    "{expected}"
                );
            }
            (actual, expected) => panic!(
                "packed/reference physical segment compatibility differs: {actual:?} vs {expected:?}"
            ),
        }
    }

    #[test]
    fn packed_scalar_operations_match_cell_distributions_across_flow_domains() {
        let cases = [
            (
                vec![-1.0, 1.0],
                QuantizedContinuousSpec::new(0.5).unwrap(),
                PiecewiseLinearMap::identity(),
            ),
            (
                vec![-1.0, 1.0],
                QuantizedContinuousSpec::new(0.5).unwrap(),
                one_knot_map(),
            ),
            (
                vec![0.513_000_001, 0.513_000_005],
                QuantizedContinuousSpec::new(1e-9).unwrap(),
                one_knot_map(),
            ),
            (
                vec![-500_000.0, 500_000.0],
                QuantizedContinuousSpec::new(1.0).unwrap(),
                one_knot_map(),
            ),
        ];

        for (values, spec, map) in cases {
            let base = QuantizedFlowBase::fit(&values, spec, 0.0).unwrap();

            assert_packed_matches_reference(&base, &map);
        }
    }

    #[test]
    fn shared_physical_segment_renderer_preserves_large_index_guidance() {
        let error =
            checked_pdf_segments_from_mass_segments([(i64::MAX, i64::MAX, 1.0)], 1.0).unwrap_err();
        assert!(error.contains("use quantized_mass_segments()"), "{error}");
    }

    #[test]
    fn packed_and_cell_distributions_match_unrepresentable_large_index_error() {
        let low_idx = 9_000_000_000_000_001_i64;
        let high_idx = low_idx + 128;
        let domain = (low_idx, high_idx);
        let packed = QuantizedRunDistribution::new(
            target_name("y"),
            1.0,
            domain,
            vec![
                QuantizedMassRun::new(low_idx, high_idx - 1, 0.5 / 128.0),
                QuantizedMassRun::new(high_idx, high_idx, 0.5),
            ],
        )
        .unwrap();
        let reference = PiecewiseConstantDistribution::from_cells(vec![
            ConditionedCell::new(
                HashMap::from([(
                    target_name("y"),
                    Box::new(QuantizedContinuousInterval::new(
                        low_idx,
                        high_idx - 1,
                        1.0,
                        Some(domain),
                        false,
                    )) as Box<dyn DynRule>,
                )]),
                0.5,
            ),
            ConditionedCell::new(
                HashMap::from([(
                    target_name("y"),
                    Box::new(QuantizedContinuousInterval::new(
                        high_idx,
                        high_idx,
                        1.0,
                        Some(domain),
                        false,
                    )) as Box<dyn DynRule>,
                )]),
                0.5,
            ),
        ]);

        let packed_error = packed.checked_pdf_segments().unwrap_err();
        let reference_error = reference.checked_pdf_segments().unwrap_err();
        assert_eq!(packed_error, reference_error);
        assert!(
            packed_error.contains("use quantized_mass_segments()"),
            "{packed_error}"
        );
    }

    #[test]
    fn packed_distribution_rejects_gaps_overlap_and_invalid_mass() {
        let make = |runs| QuantizedRunDistribution::new(target_name("y"), 1.0, (0, 3), runs);

        assert!(
            make(vec![
                QuantizedMassRun::new(0, 0, 0.5),
                QuantizedMassRun::new(2, 3, 0.25),
            ])
            .unwrap_err()
            .to_string()
            .contains("expected the next run to start at 1")
        );
        assert!(
            make(vec![
                QuantizedMassRun::new(0, 2, 0.25),
                QuantizedMassRun::new(2, 3, 0.25),
            ])
            .is_err()
        );
        assert!(make(vec![QuantizedMassRun::new(0, 3, f64::NAN)]).is_err());
        assert!(make(vec![QuantizedMassRun::new(0, 3, -0.25)]).is_err());
        assert!(make(vec![]).is_err());
        assert!(make(vec![QuantizedMassRun::new(1, 3, 1.0 / 3.0)]).is_err());
        assert!(make(vec![QuantizedMassRun::new(0, 2, 1.0 / 3.0)]).is_err());
        assert!(
            QuantizedRunDistribution::new(
                target_name("y"),
                0.0,
                (0, 3),
                vec![QuantizedMassRun::new(0, 3, 0.25)],
            )
            .is_err()
        );
        assert!(
            QuantizedRunDistribution::new(
                target_name("y"),
                1.0,
                (3, 0),
                vec![QuantizedMassRun::new(0, 3, 0.25)],
            )
            .is_err()
        );
    }

    #[test]
    fn packed_distribution_preserves_zero_mass_runs() {
        let dist = QuantizedRunDistribution::new(
            target_name("y"),
            1.0,
            (0, 2),
            vec![
                QuantizedMassRun::new(0, 0, 0.5),
                QuantizedMassRun::new(1, 1, 0.0),
                QuantizedMassRun::new(2, 2, 0.5),
            ],
        )
        .unwrap();
        assert_eq!(dist.n_cells(), 3);
        assert_eq!(dist.runs()[1].atom_mass(), 0.0);
    }
}
