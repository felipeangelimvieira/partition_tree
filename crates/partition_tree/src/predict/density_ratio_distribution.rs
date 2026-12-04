//! Piecewise density-ratio distributions against an empirical target reference.
//!
//! Unlike [`super::PiecewiseConstantDistribution`], this module stores the
//! target reference mass and moments in each cell. Its coefficients therefore
//! represent a density ratio with respect to that reference measure.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::dataset_view::ColumnView;
use crate::rule::DynRule;

use super::MeanVector;

/// Normalization applied to mutual-information density-ratio predictions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DensityRatioNormalization {
    #[default]
    Conditional,
    None,
}

impl std::str::FromStr for DensityRatioNormalization {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "conditional" => Ok(Self::Conditional),
            "none" => Ok(Self::None),
            _ => Err(format!(
                "Invalid normalization '{value}'. Supported: 'conditional', 'none'."
            )),
        }
    }
}

/// Empirical target-reference statistics restricted to one target cell.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TargetReferenceSummary {
    pub mass: f64,
    pub numeric_first_moments: HashMap<String, f64>,
    pub categorical_masses: HashMap<String, Vec<f64>>,
}

/// A target cell with conditional and empirical-reference mass.
#[derive(Debug, Clone)]
pub struct DensityRatioCell {
    pub target_rules: HashMap<String, Box<dyn DynRule>>,
    pub conditional_mass: f64,
    pub reference: TargetReferenceSummary,
    pub mixture_weight: f64,
    normalized_ratio: f64,
    raw_ratio: Option<f64>,
}

impl DensityRatioCell {
    /// Create a density-ratio cell before its distribution-wide normalization.
    pub fn new(
        target_rules: HashMap<String, Box<dyn DynRule>>,
        conditional_mass: f64,
        reference: TargetReferenceSummary,
        mixture_weight: f64,
    ) -> Result<Self, String> {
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

        Ok(Self {
            target_rules,
            conditional_mass,
            reference,
            mixture_weight,
            normalized_ratio: 0.0,
            raw_ratio: None,
        })
    }

    /// Preserve the ratio on geometric regions with zero empirical reference mass.
    pub fn from_ratio(
        target_rules: HashMap<String, Box<dyn DynRule>>,
        ratio: f64,
        reference: TargetReferenceSummary,
    ) -> Result<Self, String> {
        if !ratio.is_finite() || ratio < 0.0 {
            return Err("density ratio must be finite and nonnegative".into());
        }
        let mut cell = Self::new(target_rules, ratio * reference.mass, reference, 1.0)?;
        cell.raw_ratio = Some(ratio);
        Ok(cell)
    }

    /// The coefficient after applying the requested normalization mode.
    pub fn normalized_ratio(&self) -> f64 {
        self.normalized_ratio
    }

    /// Whether a row belongs to this cell's target region.
    pub fn contains_target_row(&self, row_idx: usize, columns: &[&dyn ColumnView]) -> bool {
        for (col_name, rule) in &self.target_rules {
            let Some(column) = columns.iter().find(|column| column.name() == col_name) else {
                continue;
            };
            let value = column.get_dyn_value(row_idx);
            if !rule.contains(value.as_ref()) {
                return false;
            }
        }
        true
    }
}

/// A piecewise density-ratio distribution relative to an empirical reference.
#[derive(Debug, Clone)]
pub struct PiecewiseDensityRatioDistribution {
    cells: Vec<DensityRatioCell>,
    normalization_constant: f64,
}

impl PiecewiseDensityRatioDistribution {
    /// Construct a distribution and resolve one global density-ratio normalizer.
    pub fn try_from_cells(cells: Vec<DensityRatioCell>) -> Result<Self, String> {
        Self::with_normalization(cells, DensityRatioNormalization::Conditional)
    }

    /// Construct a ratio measure with the requested coefficient normalization.
    /// With `None`, moments and category masses need not sum to a probability law.
    pub fn with_normalization(
        mut cells: Vec<DensityRatioCell>,
        normalization: DensityRatioNormalization,
    ) -> Result<Self, String> {
        let total_mass = cells
            .iter()
            .map(|cell| cell.mixture_weight * cell.conditional_mass)
            .sum::<f64>();
        if !total_mass.is_finite() || total_mass < 0.0 {
            return Err("density-ratio total mass must be finite and nonnegative".into());
        }
        let normalization_constant = match normalization {
            DensityRatioNormalization::Conditional => total_mass,
            DensityRatioNormalization::None => 1.0,
        };
        if normalization_constant <= 0.0 {
            return Err("density-ratio normalization constant must be positive and finite".into());
        }
        for cell in &cells {
            if cell.conditional_mass > 0.0 && cell.reference.mass <= 0.0 {
                return Err("positive conditional mass requires positive reference mass".into());
            }
        }
        for cell in &mut cells {
            cell.normalized_ratio = if let Some(ratio) = cell.raw_ratio {
                cell.mixture_weight * ratio / normalization_constant
            } else if cell.conditional_mass == 0.0 {
                0.0
            } else {
                cell.mixture_weight * cell.conditional_mass
                    / (normalization_constant * cell.reference.mass)
            };
        }
        Ok(Self {
            cells,
            normalization_constant,
        })
    }

    /// The density-ratio cells after applying the requested normalization mode.
    pub fn cells(&self) -> &[DensityRatioCell] {
        &self.cells
    }

    /// Number of cells in the distribution.
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// The applied global coefficient divisor; one for unnormalized ratios.
    pub fn normalization_constant(&self) -> f64 {
        self.normalization_constant
    }

    /// Integral of the density ratio against its empirical target reference.
    pub fn reference_integral(&self) -> f64 {
        self.cells
            .iter()
            .map(|cell| cell.normalized_ratio * cell.reference.mass)
            .sum()
    }

    /// Evaluate the density ratio for each row of paired target columns.
    ///
    /// Rows that fall outside every cell are outside the fitted support, where
    /// we assume `p(x, y) = p(x) p(y)` and therefore return a ratio of 1. A row
    /// that matches cells returns the sum of their ratio coefficients, which may be 0.
    pub fn density_ratio(
        &self,
        target_columns: &[&dyn ColumnView],
        row_indices: &[usize],
    ) -> Vec<f64> {
        row_indices
            .iter()
            .map(|&row_idx| {
                let mut matched = 0_usize;
                let total: f64 = self
                    .cells
                    .iter()
                    .filter(|cell| cell.contains_target_row(row_idx, target_columns))
                    .map(|cell| {
                        matched += 1;
                        cell.normalized_ratio()
                    })
                    .sum();
                if matched == 0 { 1.0 } else { total }
            })
            .collect()
    }

    /// First moments after reweighting the empirical target reference.
    pub fn mean_vector(&self) -> MeanVector {
        let mut means = MeanVector::new();
        for cell in &self.cells {
            for (column, first_moment) in &cell.reference.numeric_first_moments {
                let contribution = cell.normalized_ratio * first_moment;
                means.entry(column.clone()).or_insert_with(|| vec![0.0])[0] += contribution;
            }
        }
        means
    }

    /// Categorical masses after reweighting the empirical target reference.
    pub fn category_probabilities(&self) -> HashMap<String, Vec<f64>> {
        let mut probabilities = HashMap::new();
        for cell in &self.cells {
            for (column, masses) in &cell.reference.categorical_masses {
                let probabilities_for_column = probabilities
                    .entry(column.clone())
                    .or_insert_with(|| vec![0.0; masses.len()]);
                if probabilities_for_column.len() < masses.len() {
                    probabilities_for_column.resize(masses.len(), 0.0);
                }
                for (index, mass) in masses.iter().enumerate() {
                    probabilities_for_column[index] += cell.normalized_ratio * mass;
                }
            }
        }
        probabilities
    }

    /// Average density-ratio distributions while retaining their cell structure.
    pub fn ensemble(distributions: &[&PiecewiseDensityRatioDistribution]) -> Result<Self, String> {
        Self::ensemble_with_normalization(distributions, DensityRatioNormalization::Conditional)
    }

    /// Average ratio measures, optionally normalizing the resulting measure.
    pub fn ensemble_with_normalization(
        distributions: &[&PiecewiseDensityRatioDistribution],
        normalization: DensityRatioNormalization,
    ) -> Result<Self, String> {
        if distributions.is_empty() {
            return Err(
                "cannot ensemble an empty collection of density-ratio distributions".into(),
            );
        }

        let n_distributions = distributions.len() as f64;
        let mut cells = Vec::new();
        for distribution in distributions {
            for cell in &distribution.cells {
                cells.push(DensityRatioCell::from_ratio(
                    cell.target_rules.clone(),
                    cell.normalized_ratio / n_distributions,
                    cell.reference.clone(),
                )?);
            }
        }
        Self::with_normalization(cells, normalization)
    }
}

#[cfg(test)]
mod normalization_tests {
    use super::*;

    #[test]
    fn raw_zero_mass_measure_has_zero_ratios_and_integral() {
        let cell = DensityRatioCell::from_ratio(
            HashMap::new(),
            0.0,
            TargetReferenceSummary {
                mass: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
        let raw = PiecewiseDensityRatioDistribution::with_normalization(
            vec![cell.clone()],
            DensityRatioNormalization::None,
        )
        .unwrap();
        assert_eq!(raw.reference_integral(), 0.0);
        assert_eq!(raw.density_ratio(&[], &[0]), vec![0.0]);
        assert_eq!(raw.normalization_constant(), 1.0);
        let average = PiecewiseDensityRatioDistribution::ensemble_with_normalization(
            &[&raw, &raw],
            DensityRatioNormalization::None,
        )
        .unwrap();
        assert_eq!(average.reference_integral(), 0.0);
        assert_eq!(average.density_ratio(&[], &[0]), vec![0.0]);
        assert!(PiecewiseDensityRatioDistribution::try_from_cells(vec![cell]).is_err());
    }
}
