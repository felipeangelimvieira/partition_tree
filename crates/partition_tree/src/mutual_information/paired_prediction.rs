use crate::dataset_view::ColumnView;
use crate::mutual_information::ReferencePartitionSummary;
use crate::predict::{DensityRatioNormalization, TargetReferenceSummary};
use crate::rule::DynRule;
use crate::tree::{SplitRoute, Tree};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PairRatioContribution {
    pub(crate) matched: bool,
    pub(crate) ratio_sum: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ForestMean {
    Arithmetic,
    Geometric,
    Harmonic,
}

impl std::str::FromStr for ForestMean {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "arithmetic" => Ok(Self::Arithmetic),
            "geometric" => Ok(Self::Geometric),
            "harmonic" => Ok(Self::Harmonic),
            _ => Err(format!(
                "Invalid mean '{value}'. Supported: 'arithmetic', 'geometric', 'harmonic'."
            )),
        }
    }
}

#[derive(Clone)]
pub(crate) struct PairRatioEnsemble {
    mean: ForestMean,
    minimum: f64,
    maximum: f64,
    matched: bool,
    ratio_sum: f64,
    n_members: usize,
    observed_members: usize,
}

fn validate_reference_summary(
    reference: &ReferencePartitionSummary,
    expected_nodes: usize,
) -> Result<(), String> {
    if reference.nodes.len() != expected_nodes {
        return Err(format!(
            "target reference has {} nodes, expected {}",
            reference.nodes.len(),
            expected_nodes
        ));
    }
    Ok(())
}

fn validate_density_ratio_cell_inputs(
    conditional_mass: f64,
    reference: &TargetReferenceSummary,
    mixture_weight: f64,
) -> Result<(), String> {
    if !conditional_mass.is_finite() || conditional_mass < 0.0 {
        return Err("conditional mass must be finite and nonnegative".into());
    }
    if !reference.mass.is_finite() || reference.mass < 0.0 {
        return Err("reference mass must be finite and nonnegative".into());
    }
    if !mixture_weight.is_finite() || mixture_weight < 0.0 {
        return Err("mixture weight must be finite and nonnegative".into());
    }
    if reference
        .numeric_first_moments
        .values()
        .any(|moment| !moment.is_finite())
    {
        return Err("numeric reference first moments must be finite".into());
    }
    if reference
        .categorical_masses
        .values()
        .any(|masses| masses.iter().any(|mass| !mass.is_finite() || *mass < 0.0))
    {
        return Err("categorical reference masses must be finite and nonnegative".into());
    }
    Ok(())
}

fn validate_positive_conditional_reference(
    conditional_mass: f64,
    reference: &TargetReferenceSummary,
) -> Result<(), String> {
    if conditional_mass > 0.0 && reference.mass <= 0.0 {
        return Err("positive conditional mass requires positive reference mass".into());
    }
    Ok(())
}

impl PairRatioEnsemble {
    pub(crate) fn new(n_members: usize, mean: ForestMean) -> Result<Self, String> {
        if n_members == 0 {
            return Err("cannot aggregate an empty ensemble".into());
        }
        Ok(Self {
            mean,
            minimum: f64::INFINITY,
            maximum: 0.0,
            matched: false,
            ratio_sum: 0.0,
            n_members,
            observed_members: 0,
        })
    }

    pub(crate) fn observe(&mut self, contribution: PairRatioContribution) -> Result<(), String> {
        if self.observed_members >= self.n_members {
            return Err(format!(
                "ensemble observed more than {} members",
                self.n_members
            ));
        }
        self.matched |= contribution.matched;
        let ratio = contribution.ratio_sum;
        let n = self.n_members as f64;
        match self.mean {
            ForestMean::Arithmetic => self.ratio_sum += ratio / n,
            ForestMean::Geometric => self.ratio_sum += ratio.ln() / n,
            ForestMean::Harmonic => {
                if ratio == 0.0 {
                    self.minimum = 0.0;
                } else if self.minimum > 0.0 {
                    // Scale reciprocals by the minimum to avoid overflow for tiny ratios.
                    if ratio < self.minimum {
                        self.ratio_sum *= ratio / self.minimum;
                        self.minimum = ratio;
                    }
                    self.ratio_sum += (self.minimum / ratio) / n;
                }
            }
        }
        self.minimum = self.minimum.min(ratio);
        self.maximum = self.maximum.max(ratio);
        self.observed_members += 1;
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<f64, String> {
        if self.observed_members != self.n_members {
            return Err(format!(
                "ensemble observed {} members, expected {}",
                self.observed_members, self.n_members
            ));
        }
        if !self.matched {
            Ok(1.0)
        } else {
            let mean = match self.mean {
                ForestMean::Arithmetic => self.ratio_sum,
                ForestMean::Geometric => self.ratio_sum.exp(),
                ForestMean::Harmonic if self.minimum == 0.0 => 0.0,
                ForestMean::Harmonic => self.minimum / self.ratio_sum,
            };
            Ok(mean.clamp(self.minimum, self.maximum))
        }
    }
}

/// Joint, X-marginal and Y-marginal fitted weights of one leaf.
#[derive(Clone, Copy, Debug)]
struct LeafWeights {
    w_xy: f64,
    w_x: f64,
    w_y: f64,
}

impl LeafWeights {
    fn conditional_mass(self) -> f64 {
        if self.w_x > 0.0 {
            self.w_xy / self.w_x
        } else {
            0.0
        }
    }

    /// Both the joint mass and the product of marginals vanish, so the leaf
    /// constant `p / q` is undetermined and falls back to independence.
    fn is_undetermined(self) -> bool {
        self.w_xy == 0.0 && (self.w_x == 0.0 || self.w_y == 0.0)
    }
}

/// Density ratios of the leaves reachable from one feature row.
///
/// Undetermined leaves get ratio 1. With conditional normalization, informative
/// leaves share the remaining
/// reference mass in proportion to `w_xy / w_x`, so `sum(ratio * reference.mass)`
/// is 1. Without informative mass every reachable leaf gets ratio 1.
fn leaf_density_ratios(
    leaves: &[(LeafWeights, &TargetReferenceSummary)],
    normalization: DensityRatioNormalization,
) -> Result<Vec<f64>, String> {
    let mut undetermined_mass = 0.0;
    let mut informative_normalizer = 0.0;
    for &(weights, reference) in leaves {
        let conditional_mass = weights.conditional_mass();
        validate_density_ratio_cell_inputs(conditional_mass, reference, 1.0)?;
        validate_positive_conditional_reference(conditional_mass, reference)?;
        if weights.is_undetermined() {
            undetermined_mass += reference.mass;
        } else {
            informative_normalizer += conditional_mass;
        }
    }
    if !informative_normalizer.is_finite() {
        return Err("density-ratio normalization constant must be finite".into());
    }
    if normalization == DensityRatioNormalization::None {
        return leaves
            .iter()
            .map(|&(weights, reference)| {
                let ratio = if weights.is_undetermined() {
                    1.0
                } else if weights.conditional_mass() == 0.0 {
                    0.0
                } else {
                    weights.conditional_mass() / reference.mass
                };
                if ratio.is_finite() {
                    Ok(ratio)
                } else {
                    Err("density ratio must be finite".into())
                }
            })
            .collect();
    }
    if informative_normalizer == 0.0 {
        return Ok(vec![1.0; leaves.len()]);
    }
    let informative_mass = (1.0 - undetermined_mass).max(0.0);
    Ok(leaves
        .iter()
        .map(|&(weights, reference)| {
            let conditional_mass = weights.conditional_mass();
            if weights.is_undetermined() {
                1.0
            } else if conditional_mass == 0.0 {
                0.0
            } else {
                conditional_mass / informative_normalizer * informative_mass / reference.mass
            }
        })
        .collect())
}

/// Density ratios of `leaves`, all reachable from the same feature row.
pub(crate) fn tree_leaf_density_ratios(
    tree: &Tree,
    reference: &ReferencePartitionSummary,
    leaves: &[usize],
    normalization: DensityRatioNormalization,
) -> Result<Vec<f64>, String> {
    validate_reference_summary(reference, tree.nodes.len())?;
    let cells: Vec<_> = leaves
        .iter()
        .map(|&leaf_idx| {
            let node = &tree.nodes[leaf_idx];
            let weights = LeafWeights {
                w_xy: node.w_xy,
                w_x: node.w_x,
                w_y: node.w_y,
            };
            (weights, &reference.nodes[leaf_idx])
        })
        .collect();
    leaf_density_ratios(&cells, normalization)
}

pub(crate) fn member_pair_contribution(
    tree: &Tree,
    reference: &ReferencePartitionSummary,
    routes: &[SplitRoute<'_>],
    target_checks: &[Vec<(&dyn DynRule, &dyn ColumnView)>],
    row_idx: usize,
    normalization: DensityRatioNormalization,
) -> Result<PairRatioContribution, String> {
    let mut leaves = Vec::new();
    tree.visit_leaves_x_row(row_idx, routes, |leaf_idx| leaves.push(leaf_idx));
    let ratios = tree_leaf_density_ratios(tree, reference, &leaves, normalization)?;
    let mut contribution = PairRatioContribution::default();
    for (&leaf_idx, ratio) in leaves.iter().zip(ratios) {
        let in_target_cell = target_checks[leaf_idx].iter().all(|(rule, column)| {
            let value = column.get_dyn_value(row_idx);
            rule.contains(value.as_ref())
        });
        if in_target_cell {
            contribution.matched = true;
            contribution.ratio_sum += ratio;
        }
    }
    Ok(contribution)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::TargetReferenceSummary;

    fn reference(mass: f64) -> TargetReferenceSummary {
        TargetReferenceSummary {
            mass,
            ..TargetReferenceSummary::default()
        }
    }

    fn leaf(w_xy: f64, w_x: f64, w_y: f64) -> LeafWeights {
        LeafWeights { w_xy, w_x, w_y }
    }

    fn ratios(leaves: &[(LeafWeights, f64)]) -> Result<Vec<f64>, String> {
        let references: Vec<_> = leaves.iter().map(|&(_, mass)| reference(mass)).collect();
        let cells: Vec<_> = leaves
            .iter()
            .zip(&references)
            .map(|(&(weights, _), reference)| (weights, reference))
            .collect();
        leaf_density_ratios(&cells, DensityRatioNormalization::Conditional)
    }

    #[test]
    fn unnormalized_ratios_preserve_raw_mass_and_zero_cell_conventions() {
        let refs = [
            reference(0.2),
            reference(0.1),
            reference(0.3),
            reference(0.4),
        ];
        let cells = [
            (leaf(0.0, 0.0, 1.0), &refs[0]),
            (leaf(0.0, 1.0, 1.0), &refs[1]),
            (leaf(1.0, 2.0, 1.0), &refs[2]),
            (leaf(3.0, 4.0, 1.0), &refs[3]),
        ];
        let raw = leaf_density_ratios(&cells, DensityRatioNormalization::None).unwrap();
        assert_eq!(raw, vec![1.0, 0.0, 0.5 / 0.3, 0.75 / 0.4]);
        let mass: f64 = raw.iter().zip(&refs).map(|(r, q)| r * q.mass).sum();
        assert!((mass - 1.45).abs() < 1e-12);
        let zeros = [(leaf(0.0, 1.0, 1.0), &refs[0])];
        assert_eq!(
            leaf_density_ratios(&zeros, DensityRatioNormalization::None).unwrap(),
            vec![0.0]
        );
        let huge = [(leaf(1e100, 1.0, 1.0), &reference(1e-300))];
        assert!(leaf_density_ratios(&huge, DensityRatioNormalization::None).is_err());
    }

    #[test]
    fn empty_joint_cell_with_positive_marginals_has_zero_ratio() {
        let ratios = ratios(&[(leaf(0.0, 1.0, 1.0), 0.5), (leaf(1.0, 1.0, 1.0), 0.5)]).unwrap();
        assert_eq!(ratios, vec![0.0, 2.0]);
    }

    #[test]
    fn undetermined_cells_have_unit_ratio_and_informative_cells_share_the_rest() {
        for undetermined in [
            leaf(0.0, 0.0, 0.0),
            leaf(0.0, 0.0, 1.0),
            leaf(0.0, 1.0, 0.0),
        ] {
            let leaves = [
                (undetermined, 0.2),
                (leaf(0.0, 1.0, 1.0), 0.1),
                (leaf(1.0, 2.0, 1.0), 0.3),
                (leaf(3.0, 4.0, 1.0), 0.4),
            ];
            let ratios = ratios(&leaves).unwrap();
            assert_eq!(ratios[0], 1.0);
            assert_eq!(ratios[1], 0.0);
            assert!((ratios[2] - 0.5 / 1.25 * 0.8 / 0.3).abs() < 1e-12);
            assert!((ratios[3] - 0.75 / 1.25 * 0.8 / 0.4).abs() < 1e-12);
            let total: f64 = leaves
                .iter()
                .zip(&ratios)
                .map(|(&(_, mass), ratio)| ratio * mass)
                .sum();
            assert!((total - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn cells_without_informative_mass_all_have_unit_ratio() {
        let all_undetermined = [(leaf(0.0, 0.0, 0.0), 0.5), (leaf(0.0, 1.0, 0.0), 0.5)];
        assert_eq!(ratios(&all_undetermined).unwrap(), vec![1.0, 1.0]);
        let no_joint_mass = [(leaf(0.0, 1.0, 1.0), 0.5), (leaf(0.0, 0.0, 1.0), 0.5)];
        assert_eq!(ratios(&no_joint_mass).unwrap(), vec![1.0, 1.0]);
    }

    #[test]
    fn ensemble_means_handle_zeros_and_extreme_ratios() {
        for (values, expected) in [
            (vec![1.0, 4.0], [2.5, 2.0, 1.6]),
            (vec![0.0, 4.0], [2.0, 0.0, 0.0]),
            (vec![0.0, 0.0], [0.0, 0.0, 0.0]),
            (vec![1e-300, 1e300], [5e299, 1.0, 2e-300]),
            (vec![1e-320, 1e-320], [1e-320, 1e-320, 1e-320]),
            (vec![f64::MAX; 6], [f64::MAX; 3]),
            (vec![f64::MAX; 100], [f64::MAX; 3]),
        ] {
            for (mean, expected) in [
                ForestMean::Arithmetic,
                ForestMean::Geometric,
                ForestMean::Harmonic,
            ]
            .into_iter()
            .zip(expected)
            {
                let mut ensemble = PairRatioEnsemble::new(values.len(), mean).unwrap();
                for &ratio_sum in &values {
                    ensemble
                        .observe(PairRatioContribution {
                            matched: true,
                            ratio_sum,
                        })
                        .unwrap();
                }
                let actual = ensemble.finish().unwrap();
                if expected == 0.0 {
                    assert_eq!(actual, 0.0);
                } else {
                    assert!(
                        (actual / expected - 1.0).abs() < 1e-12,
                        "{mean:?}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn ensemble_fallback_is_used_only_when_no_member_matches() {
        let unmatched = PairRatioContribution {
            matched: false,
            ratio_sum: 0.0,
        };
        let matched = PairRatioContribution {
            matched: true,
            ratio_sum: 4.0,
        };
        assert!(PairRatioEnsemble::new(0, ForestMean::Arithmetic).is_err());
        let mut all_unmatched = PairRatioEnsemble::new(2, ForestMean::Arithmetic).unwrap();
        all_unmatched.observe(unmatched).unwrap();
        all_unmatched.observe(unmatched).unwrap();
        assert_eq!(all_unmatched.finish().unwrap(), 1.0);
        let mut partially_matched = PairRatioEnsemble::new(2, ForestMean::Arithmetic).unwrap();
        partially_matched.observe(unmatched).unwrap();
        partially_matched.observe(matched).unwrap();
        assert_eq!(partially_matched.finish().unwrap(), 2.0);
        let mut mismatched = PairRatioEnsemble::new(2, ForestMean::Arithmetic).unwrap();
        mismatched.observe(unmatched).unwrap();
        assert!(mismatched.finish().is_err());
        let mut overobserved = PairRatioEnsemble::new(2, ForestMean::Arithmetic).unwrap();
        overobserved.observe(unmatched).unwrap();
        overobserved.observe(unmatched).unwrap();
        assert!(overobserved.observe(unmatched).is_err());
    }

    #[test]
    fn ratios_reject_the_same_invalid_cell_inputs_as_distributions() {
        assert!(ratios(&[(leaf(f64::NAN, 1.0, 1.0), 0.5)]).is_err());
        assert!(ratios(&[(leaf(0.5, 1.0, 1.0), 0.0), (leaf(0.5, 1.0, 1.0), 1.0)]).is_err());
    }

    #[test]
    fn invalid_reference_summary_metadata_is_rejected_before_indexing() {
        let mut summary = ReferencePartitionSummary {
            total_weight: 0.0,
            nodes: vec![],
        };
        assert!(validate_reference_summary(&summary, 0).is_ok());
        summary.total_weight = 1.0;
        assert!(validate_reference_summary(&summary, 1).is_err());
    }

    #[test]
    fn extreme_finite_weights_give_finite_ratios() {
        let ratios = ratios(&[
            (leaf(1e100, 1.0, 1.0), 1e-300),
            (leaf(1e300, 1.0, 1.0), 1.0),
        ]);
        assert!(ratios.unwrap().iter().all(|ratio| ratio.is_finite()));
    }
}
