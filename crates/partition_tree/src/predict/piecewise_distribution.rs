//! Piecewise-constant conditional distribution over the target space.
//!
//! A [`PiecewiseConstantDistribution`] represents $\hat{P}(Y | X = x)$ as a
//! collection of [`ConditionedCell`]s, each carrying a conditional mass and
//! target-space rules.
//!
//! ## Key operations
//!
//! - [`mean_vector`](PiecewiseConstantDistribution::mean_vector) — weighted
//!   mean across cells, returning a fixed-shape [`MeanVector`] suitable for
//!   ensemble averaging.
//! - [`ensemble`](PiecewiseConstantDistribution::ensemble) — merge multiple
//!   distributions by concatenating cells with re-weighted masses.
//! - [`pdf_segments`](PiecewiseConstantDistribution::pdf_segments) — extract
//!   `(density, low, high)` segments for continuous targets. One segment per
//!   cell, so the segments of an [`ensemble`](PiecewiseConstantDistribution::ensemble)
//!   *overlap*; see its contract note.
//! - [`category_probabilities`](PiecewiseConstantDistribution::category_probabilities)
//!   — per-category probability for categorical targets.
use std::collections::{BTreeMap, HashMap};

use crate::dataset_view::ColumnView;
use crate::flow::{
    checked_pdf_segments_from_mass_segments, quantized_cdf_for_runs, quantized_mean_for_runs,
    quantized_quantile_for_runs,
};
use crate::rules::{BelongsTo, ContinuousInterval, QuantizedContinuousInterval, Rule};

use super::conditioned_cell::ConditionedCell;

// ---------------------------------------------------------------------------
// MeanVector type alias
// ---------------------------------------------------------------------------

/// Per-target-column mean vector.
///
/// - Key: target column name (from [`target_name`](crate::conf::target_name)).
/// - Value: `Vec<f64>` whose semantics depend on dtype:
///   - **Continuous**: `[midpoint]` (length 1)
///   - **Integer**: `[midpoint]` (length 1)
///   - **Categorical**: `[p_0, p_1, …, p_{K−1}]` (probability over sorted domain)
pub type MeanVector = HashMap<String, Vec<f64>>;

// ---------------------------------------------------------------------------
// PiecewiseConstantDistribution
// ---------------------------------------------------------------------------

/// Piecewise-constant conditional distribution over the target space.
///
/// One instance per sample row — represents $\hat{P}(Y | X = x)$ as a union
/// of conditioned cells from matched tree leaves.
///
/// In a single tree each row matches exactly one leaf, so `cells.len() == 1`.
/// After ensembling, multiple cells may be present.
///
/// # Examples
///
/// ```rust,ignore
/// let dist = PiecewiseConstantDistribution::from_cells(vec![cell]);
/// let mean = dist.mean_vector();
/// ```
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct PiecewiseConstantDistribution {
    /// Conditioned cells from matched leaves.
    pub cells: Vec<ConditionedCell>,
}

impl PiecewiseConstantDistribution {
    /// Create from a vector of conditioned cells.
    pub fn from_cells(cells: Vec<ConditionedCell>) -> Self {
        Self { cells }
    }

    /// Create from a single conditioned cell.
    pub fn from_single(cell: ConditionedCell) -> Self {
        Self { cells: vec![cell] }
    }

    /// Number of cells in this distribution.
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Total mass: $\sum_c m_c$.
    pub fn total_mass(&self) -> f64 {
        self.cells.iter().map(|c| c.mass).sum()
    }

    /// Weighted mean vector across all cells.
    ///
    /// For each target column, computes:
    /// $$\text{mean}[\text{col}] = \sum_c \frac{m_c}{\sum_c m_c} \cdot \text{rule}_c[\text{col}].\text{mean}()$$
    ///
    /// Falls back to uniform weighting when total mass is zero.
    pub fn mean_vector(&self) -> MeanVector {
        if self.cells.is_empty() {
            return MeanVector::new();
        }

        if let Ok((target_col, _, _)) = self.quantized_geometry() {
            if let Ok(mean) = self.quantized_mean() {
                return HashMap::from([(target_col.to_string(), vec![mean])]);
            }
        }

        let total_mass = self.total_mass();
        let uniform = total_mass <= 0.0;
        let n = self.cells.len() as f64;

        let mut result = MeanVector::new();

        for cell in &self.cells {
            let weight = if uniform {
                1.0 / n
            } else {
                cell.mass / total_mass
            };
            let cell_means = cell.mean_map();

            for (col, mean_vec) in cell_means {
                result
                    .entry(col)
                    .and_modify(|acc: &mut Vec<f64>| {
                        for (j, v) in mean_vec.iter().enumerate() {
                            if j < acc.len() {
                                acc[j] += v * weight;
                            }
                        }
                    })
                    .or_insert_with(|| mean_vec.iter().map(|v| v * weight).collect());
            }
        }

        result
    }

    /// Evaluate the piecewise-constant pdf at target points.
    ///
    /// For each row index, finds the cell whose target rules contain the
    /// point and returns `mass / (total_mass * target_volume)`.
    /// Returns `0.0` for points that match no cell.
    pub fn pdf(&self, target_columns: &[&dyn ColumnView], row_indices: &[usize]) -> Vec<f64> {
        let total_mass = self.total_mass();
        if total_mass <= 0.0 {
            return vec![0.0; row_indices.len()];
        }

        row_indices
            .iter()
            .map(|&row_idx| self.pdf_at_row_with_mass(target_columns, row_idx, total_mass))
            .collect()
    }

    pub(crate) fn pdf_at_row(&self, columns: &[&dyn ColumnView], row: usize) -> f64 {
        let total = self.total_mass();
        if total <= 0.0 {
            return 0.0;
        }
        self.pdf_at_row_with_mass(columns, row, total)
    }

    fn pdf_at_row_with_mass(
        &self,
        target_columns: &[&dyn ColumnView],
        row_idx: usize,
        total_mass: f64,
    ) -> f64 {
        let mut pdf_val = 0.0;
        for cell in &self.cells {
            if cell.contains_target_row(row_idx, target_columns) {
                let vol = cell.target_volume();
                if vol > 0.0 {
                    pdf_val += cell.mass / (total_mass * vol);
                }
            }
        }
        pdf_val
    }

    /// Evaluate mass at target points (pdf without dividing by volume).
    ///
    /// For each row index, finds matching cells and returns
    /// `mass / total_mass`. Returns `0.0` for unmatched points.
    pub fn mass_at(&self, target_columns: &[&dyn ColumnView], row_indices: &[usize]) -> Vec<f64> {
        let total_mass = self.total_mass();
        if total_mass <= 0.0 {
            return vec![0.0; row_indices.len()];
        }

        row_indices
            .iter()
            .map(|&row_idx| {
                let mut mass_val = 0.0;
                for cell in &self.cells {
                    if cell.contains_target_row(row_idx, target_columns) {
                        mass_val += cell.mass / total_mass;
                    }
                }
                mass_val
            })
            .collect()
    }

    /// Create a merged distribution from multiple distributions (for ensembling).
    ///
    /// The result is the **uniform mixture** $\frac{1}{k}\sum_t \hat{P}_t$ of the
    /// sources: every source gets the same weight, and the merged distribution
    /// has total mass 1.
    ///
    /// Each source is normalised by its own total mass *before* mixing. That
    /// step is what makes the weights uniform: a source's cell masses are
    /// conditional masses $w_{xy}/w_x$, and the leaves one row matches within a
    /// tree can sit under different X-regions, so they are divided by different
    /// $w_x$ and need not sum to 1. Mixing the raw masses would silently weight
    /// tree $t$ by its total mass $M_t$ instead of by $1/k$ — in practice
    /// $M_t$ spans well over an order of magnitude across the trees of a
    /// forest. This matches
    /// [`PartitionForest::predict_proba_merged_segments`], which normalises per
    /// tree via [`pdf_segments`](Self::pdf_segments) before applying the
    /// $1/k$ weight.
    ///
    /// Sources with non-positive total mass carry no distribution and are left
    /// out of the mixture. If *no* source has mass, all cells are kept with
    /// their (zero) masses so that
    /// [`mean_vector`](Self::mean_vector)'s uniform-over-cells fallback still
    /// applies.
    ///
    /// # The result's cells overlap
    ///
    /// Cells are concatenated, never merged, so the mixture is *not* a
    /// partition of the target space: a point is typically covered by one cell
    /// per source. Accessors that aggregate over cells
    /// ([`mean_vector`](Self::mean_vector),
    /// [`category_probabilities`](Self::category_probabilities),
    /// [`quantized_mass_segments`](Self::quantized_mass_segments)) handle this
    /// correctly. [`pdf_segments`](Self::pdf_segments) is one-segment-per-cell
    /// and does not — see its contract note before consuming its output.
    ///
    /// [`PartitionForest::predict_proba_merged_segments`]: crate::estimators::forest::PartitionForest::predict_proba_merged_segments
    pub fn ensemble(distributions: &[&PiecewiseConstantDistribution]) -> Self {
        if distributions.is_empty() {
            return Self::from_cells(Vec::new());
        }

        let masses: Vec<f64> = distributions.iter().map(|d| d.total_mass()).collect();
        let n_contributing = masses.iter().filter(|m| **m > 0.0).count();

        let mut all_cells = Vec::new();

        if n_contributing == 0 {
            for dist in distributions {
                for cell in &dist.cells {
                    all_cells.push(ConditionedCell::new(cell.target_rules.clone(), cell.mass));
                }
            }
            return Self::from_cells(all_cells);
        }

        let k = n_contributing as f64;
        for (dist, &total) in distributions.iter().zip(&masses) {
            if total <= 0.0 {
                continue;
            }
            let scale = 1.0 / (total * k);
            for cell in &dist.cells {
                all_cells.push(ConditionedCell::new(
                    cell.target_rules.clone(),
                    cell.mass * scale,
                ));
            }
        }

        Self::from_cells(all_cells)
    }

    /// Iterator over conditioned cells.
    pub fn iter(&self) -> impl Iterator<Item = &ConditionedCell> {
        self.cells.iter()
    }

    /// For continuous targets: extract `(density, low, high)` segments.
    ///
    /// Only considers the first target-prefixed rule that is a
    /// `ContinuousInterval`. Cells without a continuous target are skipped.
    ///
    /// # Segments may overlap — sum, do not pick
    ///
    /// This emits **one segment per cell** and performs no merging. The cells
    /// of a single tree tile the target domain for a complete feature row.
    /// Omitting a split feature can reach leaves with overlapping target
    /// intervals. [`ensemble`](Self::ensemble) can also produce overlapping
    /// intervals when it combines cells from different trees.
    ///
    /// The density at `y` is therefore
    ///
    /// ```text
    /// p(y) = Σ { density : (density, low, high) covers y }
    /// ```
    ///
    /// — the sum over **all** covering segments, not the first or the largest
    /// one. Picking a single covering segment under-counts the density by
    /// roughly a factor of the number of sources and inflates the resulting
    /// NLL, silently and without any inconsistency the caller can detect: the
    /// segments still integrate to exactly 1 either way.
    ///
    /// Callers that need a partition instead should use
    /// [`PartitionForest::predict_proba_merged_segments`], which merges the
    /// per-tree segments into sorted, non-overlapping intervals.
    ///
    /// [`PartitionForest::predict_proba_merged_segments`]: crate::estimators::forest::PartitionForest::predict_proba_merged_segments
    pub fn pdf_segments(&self) -> Vec<(f64, f64, f64)> {
        let total_mass = self.total_mass();
        let uniform = total_mass <= 0.0;
        let n = self.cells.len() as f64;

        let mut segments = Vec::with_capacity(self.cells.len());

        for cell in &self.cells {
            // Find the first continuous target rule (sorted for determinism)
            let mut sorted_rules: Vec<_> = cell.target_rules.iter().collect();
            sorted_rules.sort_by_key(|(k, _)| (*k).clone());
            for (_, rule) in sorted_rules {
                if let Some(ci) = rule.as_any().downcast_ref::<ContinuousInterval>() {
                    let vol = ci.volume();
                    if vol <= 0.0 {
                        continue;
                    }
                    let density = if uniform {
                        1.0 / (vol * n)
                    } else {
                        cell.mass / (total_mass * vol)
                    };
                    segments.push((density, ci.low, ci.high));
                    break; // only first continuous target per cell
                }
            }
        }

        segments
    }

    /// Extract `(density, low, high)` for continuous or quantized targets.
    ///
    /// Continuous targets use [`pdf_segments`](Self::pdf_segments). Quantized
    /// targets are checked to ensure their physical `f64` bounds still encode
    /// the exact lattice width; otherwise this returns an error and callers
    /// should use [`quantized_mass_segments`](Self::quantized_mass_segments).
    ///
    /// # Overlap depends on the target kind
    ///
    /// The two branches do not share an overlap contract, so a caller that is
    /// generic over target kind cannot be generic over this:
    ///
    /// - **Continuous** — one segment per cell, unmerged. Intervals can
    ///   overlap for partial feature rows or after [`ensemble`](Self::ensemble); the
    ///   density at a point is the sum over all covering segments. See
    ///   [`pdf_segments`](Self::pdf_segments).
    /// - **Quantized** — [`quantized_mass_segments`](Self::quantized_mass_segments)
    ///   accumulates cell masses through a lattice sweep line, so the output
    ///   is always disjoint and already summed, ensembled or not.
    pub fn checked_pdf_segments(&self) -> Result<Vec<(f64, f64, f64)>, String> {
        let continuous_segments = self.pdf_segments();
        let has_quantized_rule = self.cells.iter().any(|cell| {
            cell.target_rules.values().any(|rule| {
                rule.as_any()
                    .downcast_ref::<QuantizedContinuousInterval>()
                    .is_some()
            })
        });
        if continuous_segments.is_empty() && has_quantized_rule {
            self.quantized_pdf_segments()
        } else {
            Ok(continuous_segments)
        }
    }

    /// For a one-dimensional quantized target: extract physically scaled
    /// `(density, low, high)` segments when those triples are coherent in
    /// `f64` arithmetic.
    ///
    /// At sufficiently large lattice offsets, adjacent half-step boundaries
    /// can round to the same or overly distant `f64` values. In that case a
    /// density paired with those bounds would not integrate to its exact atom
    /// mass, so this method returns an error. Use
    /// [`quantized_mass_segments`](Self::quantized_mass_segments) for the
    /// index-exact sparse representation.
    pub fn quantized_pdf_segments(&self) -> Result<Vec<(f64, f64, f64)>, String> {
        let (_, resolution, _) = self.quantized_geometry()?;
        checked_pdf_segments_from_mass_segments(self.quantized_mass_segments()?, resolution)
    }

    /// Lattice resolution for a one-dimensional quantized target.
    ///
    /// All cells must carry exactly one quantized rule with a common target
    /// column, resolution, and domain.
    pub fn quantized_resolution(&self) -> Result<f64, String> {
        self.quantized_geometry()
            .map(|(_, resolution, _)| resolution)
    }

    /// Mean of a one-dimensional quantized distribution.
    ///
    /// The calculation is anchored at the first lattice representative and
    /// uses normalized atom masses. This avoids cancellation from squaring or
    /// averaging large physical bin edges.
    pub fn quantized_mean(&self) -> Result<f64, String> {
        let (_, resolution, domain) = self.quantized_geometry()?;
        quantized_mean_for_runs(resolution, domain, self.quantized_mass_segments()?)
    }

    /// Materialize `(representative, mass, density)` for every lattice atom.
    ///
    /// This is the only quantized operation that deliberately allocates one
    /// entry per atom. Scalar operations sweep the sparse cell segments.
    /// Density may be positive infinity when a finite atom mass divided by a
    /// subnormal resolution exceeds the finite `f64` range.
    pub fn quantized_probabilities(&self) -> Result<Vec<(f64, f64, f64)>, String> {
        let (_, resolution, domain) = self.quantized_geometry()?;
        let segments = self.quantized_mass_segments()?;
        let n_atoms_i128 = i128::from(domain.1) - i128::from(domain.0) + 1;
        let n_atoms = usize::try_from(n_atoms_i128)
            .map_err(|_| "quantized target domain is too large to materialize".to_string())?;
        let mut probabilities = Vec::new();
        probabilities
            .try_reserve_exact(n_atoms)
            .map_err(|_| "quantized target domain is too large to materialize".to_string())?;
        for (low_idx, high_idx, atom_mass) in segments {
            let density = atom_mass / resolution;
            for idx in low_idx..=high_idx {
                probabilities.push((idx as f64 * resolution, atom_mass, density));
            }
        }
        Ok(probabilities)
    }

    /// Probability mass of the lattice bin containing raw finite value `y`.
    pub fn quantized_mass(&self, y: f64) -> Result<f64, String> {
        let (_, resolution, domain) = self.quantized_geometry()?;
        let idx = QuantizedContinuousInterval::quantize_value(y, resolution)?;
        if idx < domain.0 || idx > domain.1 {
            return Ok(0.0);
        }
        Ok(self
            .quantized_mass_segments()?
            .into_iter()
            .find(|(low_idx, high_idx, _)| idx >= *low_idx && idx <= *high_idx)
            .map_or(0.0, |(_, _, atom_mass)| atom_mass))
    }

    /// Density of the lattice bin containing raw finite value `y`.
    pub fn quantized_pdf(&self, y: f64) -> Result<f64, String> {
        let resolution = self.quantized_resolution()?;
        Ok(self.quantized_mass(y)? / resolution)
    }

    /// Discrete CDF, summing atoms whose representative is at most `y`.
    pub fn quantized_cdf(&self, y: f64) -> Result<f64, String> {
        if !y.is_finite() {
            return Err(format!("quantized CDF requires a finite value, got {y}"));
        }
        let (_, resolution, _) = self.quantized_geometry()?;
        quantized_cdf_for_runs(resolution, self.quantized_mass_segments()?, y)
    }

    /// Smallest lattice representative whose CDF reaches `alpha`.
    pub fn quantized_quantile(&self, alpha: f64) -> Result<f64, String> {
        if alpha.is_nan() {
            return Err("quantized quantile requires a non-NaN probability".to_string());
        }
        let (_, resolution, domain) = self.quantized_geometry()?;
        quantized_quantile_for_runs(resolution, domain, alpha, || self.quantized_mass_segments())
    }

    fn quantized_geometry(&self) -> Result<(&str, f64, (i64, i64)), String> {
        let first_cell = self
            .cells
            .first()
            .ok_or_else(|| "quantized operations require at least one cell".to_string())?;
        if first_cell.target_rules.len() != 1 {
            return Err(
                "quantized operations require exactly one target rule per cell".to_string(),
            );
        }
        let (target_col, first_rule) = first_cell.target_rules.iter().next().unwrap();
        let first_interval = first_rule
            .as_any()
            .downcast_ref::<QuantizedContinuousInterval>()
            .ok_or_else(|| "target rule is not quantized-continuous".to_string())?;
        let resolution = first_interval.resolution;
        let domain = first_interval.domain();
        if domain.0 > domain.1 {
            return Err("quantized target domain is empty".to_string());
        }

        for cell in &self.cells {
            if cell.target_rules.len() != 1 {
                return Err(
                    "quantized operations require exactly one target rule per cell".to_string(),
                );
            }
            let rule = cell
                .target_rules
                .get(target_col)
                .ok_or_else(|| "quantized cells do not share a common target column".to_string())?;
            let interval = rule
                .as_any()
                .downcast_ref::<QuantizedContinuousInterval>()
                .ok_or_else(|| "target rule is not quantized-continuous".to_string())?;
            if interval.resolution.to_bits() != resolution.to_bits() {
                return Err("quantized cells do not share a common resolution".to_string());
            }
            if interval.domain() != domain {
                return Err("quantized cells do not share a common domain".to_string());
            }
            let low_idx = interval.low_idx + i64::from(!interval.lower_closed);
            let high_idx = interval.high_idx - i64::from(!interval.upper_closed);
            if low_idx < domain.0 || high_idx > domain.1 || low_idx > high_idx {
                return Err("quantized cell lies outside the common domain".to_string());
            }
            if !cell.mass.is_finite() || cell.mass < 0.0 {
                return Err("quantized cell mass must be finite and non-negative".to_string());
            }
        }
        Ok((target_col.as_str(), resolution, domain))
    }

    /// Sparse, index-exact quantized representation.
    ///
    /// Each tuple is `(low_idx, high_idx, atom_mass)`, with inclusive lattice
    /// indices and a common probability mass for every atom in the segment.
    /// Unlike physical `f64` bounds, these indices retain large odd offsets.
    pub fn quantized_mass_segments(&self) -> Result<Vec<(i64, i64, f64)>, String> {
        let (target_col, _, domain) = self.quantized_geometry()?;
        let total_mass = self.total_mass();
        let uniform = total_mass <= 0.0;
        let n_cells = self.cells.len() as f64;
        let mut events: BTreeMap<i64, f64> = BTreeMap::new();
        events.entry(domain.0).or_default();

        for cell in &self.cells {
            let interval = cell.target_rules[target_col]
                .as_any()
                .downcast_ref::<QuantizedContinuousInterval>()
                .unwrap();
            let low_idx = interval.low_idx + i64::from(!interval.lower_closed);
            let high_idx = interval.high_idx - i64::from(!interval.upper_closed);
            let normalized_mass = if uniform {
                1.0 / n_cells
            } else {
                cell.mass / total_mass
            };
            let n_atoms = (i128::from(high_idx) - i128::from(low_idx) + 1) as f64;
            let atom_mass = normalized_mass / n_atoms;
            *events.entry(low_idx).or_default() += atom_mass;
            if let Some(after_high) = high_idx.checked_add(1) {
                *events.entry(after_high).or_default() -= atom_mass;
            }
        }

        let mut segments = Vec::with_capacity(events.len() + 1);
        let mut cursor = domain.0;
        let mut atom_mass = 0.0_f64;
        for (position, delta) in events {
            if position > domain.1 {
                break;
            }
            if position > cursor {
                segments.push((cursor, position - 1, atom_mass.max(0.0)));
            }
            atom_mass += delta;
            cursor = position;
        }
        if cursor <= domain.1 {
            segments.push((cursor, domain.1, atom_mass.max(0.0)));
        }
        Ok(segments)
    }

    /// For categorical targets: return per-column probability vectors.
    ///
    /// Each entry maps a target column name to a probability vector aligned
    /// with the sorted domain of that column's `BelongsTo` rule.
    ///
    /// This is equivalent to extracting the categorical components of
    /// [`mean_vector`](Self::mean_vector).
    pub fn category_probabilities(&self) -> HashMap<String, Vec<f64>> {
        let mean = self.mean_vector();
        mean.into_iter()
            .filter(|(name, _)| {
                self.cells.iter().any(|cell| {
                    cell.target_rules
                        .get(name)
                        .is_some_and(|rule| rule.as_any().is::<BelongsTo>())
                })
            })
            .collect()
    }

    /// Get domain names for a categorical target column.
    ///
    /// Extracts `domain_names` from the `BelongsTo` rule of the first cell
    /// that has this column. Returns `None` if the column is not categorical
    /// or not present.
    pub fn categorical_domain_names(&self, col_name: &str) -> Option<Vec<String>> {
        for cell in &self.cells {
            if let Some(rule) = cell.target_rules.get(col_name) {
                if let Some(bt) = rule.as_any().downcast_ref::<BelongsTo>() {
                    return Some(bt.domain_names.as_ref().clone());
                }
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conf::target_name;
    use crate::rule::DynRule;
    use crate::rules::{ContinuousInterval, QuantizedContinuousInterval};
    use arrow_array::{ArrayRef, Float64Array};
    use estimators::PTFrame;
    use std::collections::HashSet;
    use std::sync::Arc;

    #[test]
    fn singleton_categorical_distribution_returns_unit_probability() {
        let distribution =
            PiecewiseConstantDistribution::from_single(make_categorical_cell(vec![0], 1, 1.0));
        assert_eq!(
            distribution.category_probabilities()[target_name("color").as_str()],
            vec![1.0]
        );
    }

    #[test]
    fn quantized_pdf_uses_the_same_lattice_mapping_as_atom_mass() {
        use crate::dataset_view::{DatasetView, NativeDataset};

        let distribution = PiecewiseConstantDistribution::from_cells(vec![
            make_quantized_cell_in_domain(0, 0, 1.0, (0, 1), 0.25),
            make_quantized_cell_in_domain(1, 1, 1.0, (0, 1), 0.75),
        ]);
        let values = [0.5 - 1e-15, 0.5, 0.5 + 1e-15];
        let frame = PTFrame::from_columns([(
            target_name("y1"),
            Arc::new(Float64Array::from(values.to_vec())) as ArrayRef,
        )])
        .unwrap();
        let dataset = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let columns = dataset.target_columns();
        let actual = distribution.pdf(&columns, &[0, 1, 2]);
        for (value, density) in values.into_iter().zip(actual) {
            assert_eq!(density, distribution.quantized_pdf(value).unwrap());
        }
    }

    fn make_continuous_cell(low: f64, high: f64, mass: f64) -> ConditionedCell {
        let mut target_rules: HashMap<String, Box<dyn DynRule>> = HashMap::new();
        target_rules.insert(
            target_name("y1"),
            Box::new(ContinuousInterval::new(
                low,
                high,
                true,
                true,
                Some((0.0, 10.0)),
                true,
            )),
        );
        ConditionedCell::new(target_rules, mass)
    }

    fn make_categorical_cell(active: Vec<usize>, domain_size: usize, mass: f64) -> ConditionedCell {
        let domain: Vec<usize> = (0..domain_size).collect();
        let names: Vec<String> = domain.iter().map(|i| format!("cat_{i}")).collect();
        let values: HashSet<usize> = active.into_iter().collect();
        let bt = BelongsTo::new(values, Arc::new(domain), Arc::new(names), true);

        let mut target_rules: HashMap<String, Box<dyn DynRule>> = HashMap::new();
        target_rules.insert(target_name("color"), Box::new(bt));
        ConditionedCell::new(target_rules, mass)
    }

    fn make_quantized_cell(
        low_idx: i64,
        high_idx: i64,
        resolution: f64,
        mass: f64,
    ) -> ConditionedCell {
        make_quantized_cell_in_domain(low_idx, high_idx, resolution, (low_idx, high_idx), mass)
    }

    fn make_quantized_cell_in_domain(
        low_idx: i64,
        high_idx: i64,
        resolution: f64,
        domain: (i64, i64),
        mass: f64,
    ) -> ConditionedCell {
        let mut target_rules: HashMap<String, Box<dyn DynRule>> = HashMap::new();
        target_rules.insert(
            target_name("y1"),
            Box::new(QuantizedContinuousInterval::new(
                low_idx,
                high_idx,
                resolution,
                Some(domain),
                true,
            )),
        );
        ConditionedCell::new(target_rules, mass)
    }

    #[test]
    fn single_cell_mean_vector() {
        let cell = make_continuous_cell(2.0, 6.0, 1.0);
        let dist = PiecewiseConstantDistribution::from_single(cell);
        let mean = dist.mean_vector();

        let y1 = &mean[target_name("y1").as_str()];
        assert_eq!(y1.len(), 1);
        assert!((y1[0] - 4.0).abs() < 1e-10); // (2+6)/2
    }

    #[test]
    fn weighted_mean_two_cells() {
        let c1 = make_continuous_cell(0.0, 4.0, 3.0); // mean=2.0, mass=3
        let c2 = make_continuous_cell(4.0, 8.0, 1.0); // mean=6.0, mass=1
        let dist = PiecewiseConstantDistribution::from_cells(vec![c1, c2]);
        let mean = dist.mean_vector();

        // weighted mean = (3/4)*2 + (1/4)*6 = 1.5 + 1.5 = 3.0
        let y1 = &mean[target_name("y1").as_str()];
        assert!((y1[0] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn zero_mass_falls_back_to_uniform() {
        let c1 = make_continuous_cell(0.0, 4.0, 0.0); // mean=2.0
        let c2 = make_continuous_cell(4.0, 8.0, 0.0); // mean=6.0
        let dist = PiecewiseConstantDistribution::from_cells(vec![c1, c2]);
        let mean = dist.mean_vector();

        // uniform: (1/2)*2 + (1/2)*6 = 4.0
        let y1 = &mean[target_name("y1").as_str()];
        assert!((y1[0] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn total_mass_sums_cells() {
        let c1 = make_continuous_cell(0.0, 4.0, 3.0);
        let c2 = make_continuous_cell(4.0, 8.0, 1.0);
        let dist = PiecewiseConstantDistribution::from_cells(vec![c1, c2]);
        assert!((dist.total_mass() - 4.0).abs() < 1e-10);
    }

    #[test]
    fn forest_mixture_matches_member_mean_on_overlapping_intervals() {
        use crate::predict::{AxisRole, AxisSpec, ConditionalDistributions, PredictionSchema};
        use std::sync::Arc;

        let left = PiecewiseConstantDistribution::from_single(make_continuous_cell(0., 2., 1.));
        let right = PiecewiseConstantDistribution::from_single(make_continuous_cell(1., 3., 1.));
        let mixture = Arc::new(PiecewiseConstantDistribution::ensemble(&[&left, &right]));
        let axis = AxisSpec {
            name: target_name("y1").as_str().into(),
            role: AxisRole::Target,
            dtype: crate::LogicalDType::Continuous,
            categories: Box::default(),
        };
        let schema = PredictionSchema::try_from_axes(vec![axis], &Default::default()).unwrap();
        let laws =
            ConditionalDistributions::new(Arc::new(schema), vec![mixture; 3], Default::default());
        let y = PTFrame::from_columns([(
            target_name("y1"),
            Arc::new(Float64Array::from(vec![0.5, 1.5, 2.5])) as ArrayRef,
        )])
        .unwrap();
        assert_eq!(laws.density(&y).unwrap(), [0.25, 0.5, 0.25]);
        assert_eq!(laws.cdf(&y).unwrap(), [0.125, 0.5, 0.875]);
        let median = laws.quantile(&[0.5; 3]).unwrap();
        assert_eq!(
            median
                .batch()
                .column(0)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .values()
                .as_ref(),
            [1.5; 3]
        );
    }

    #[test]
    fn ensemble_divides_mass() {
        let c1 = make_continuous_cell(0.0, 4.0, 1.0);
        let c2 = make_continuous_cell(4.0, 8.0, 1.0);
        let d1 = PiecewiseConstantDistribution::from_single(c1);
        let d2 = PiecewiseConstantDistribution::from_single(c2);
        let ens = PiecewiseConstantDistribution::ensemble(&[&d1, &d2]);

        assert_eq!(ens.n_cells(), 2);
        // Each cell's mass is divided by 2
        assert!((ens.cells[0].mass - 0.5).abs() < 1e-10);
        assert!((ens.cells[1].mass - 0.5).abs() < 1e-10);
    }

    #[test]
    fn ensemble_mean_averages_trees() {
        // Tree 1 predicts mean=2.0, Tree 2 predicts mean=6.0
        let c1 = make_continuous_cell(0.0, 4.0, 1.0);
        let c2 = make_continuous_cell(4.0, 8.0, 1.0);
        let d1 = PiecewiseConstantDistribution::from_single(c1);
        let d2 = PiecewiseConstantDistribution::from_single(c2);
        let ens = PiecewiseConstantDistribution::ensemble(&[&d1, &d2]);

        let mean = ens.mean_vector();
        let y1 = &mean[target_name("y1").as_str()];
        // (0.5/1.0)*2 + (0.5/1.0)*6 = 4.0
        assert!((y1[0] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn ensemble_weights_sources_equally() {
        // Source distributions carry *conditional* mass w_xy/w_x, which need
        // not sum to 1: leaves matched for one row can sit under different
        // X-regions and so be normalised by different w_x. Tree 1 below
        // totals 4.0 and tree 2 totals 1.0, but each is one vote.
        let d1 = PiecewiseConstantDistribution::from_cells(vec![make_continuous_cell(
            0.0, 4.0, 4.0, // mean = 2.0
        )]);
        let d2 = PiecewiseConstantDistribution::from_cells(vec![make_continuous_cell(
            4.0, 8.0, 1.0, // mean = 6.0
        )]);
        let ens = PiecewiseConstantDistribution::ensemble(&[&d1, &d2]);

        // Uniform mixture of the two normalised trees: (2 + 6) / 2 = 4.0.
        // Weighting by raw mass would give (4*2 + 1*6) / 5 = 2.8.
        let y1 = &ens.mean_vector()[target_name("y1").as_str()];
        assert!(
            (y1[0] - 4.0).abs() < 1e-10,
            "sources are not equally weighted: mean = {}",
            y1[0]
        );
    }

    #[test]
    fn ensemble_total_mass_is_one() {
        let d1 = PiecewiseConstantDistribution::from_cells(vec![
            make_continuous_cell(0.0, 4.0, 0.3),
            make_continuous_cell(4.0, 8.0, 0.2),
        ]);
        let d2 =
            PiecewiseConstantDistribution::from_cells(vec![make_continuous_cell(0.0, 8.0, 2.5)]);
        let ens = PiecewiseConstantDistribution::ensemble(&[&d1, &d2]);
        assert!(
            (ens.total_mass() - 1.0).abs() < 1e-10,
            "ensembled mass = {}",
            ens.total_mass()
        );
    }

    #[test]
    fn ensemble_ignores_sources_without_mass() {
        // A tree whose matched leaves all have w_x = 0 carries no
        // distribution; it must not dilute the trees that do.
        let d1 = PiecewiseConstantDistribution::from_cells(vec![make_continuous_cell(
            0.0, 4.0, 1.0, // mean = 2.0
        )]);
        let empty = PiecewiseConstantDistribution::from_cells(vec![make_continuous_cell(
            4.0, 8.0, 0.0, // mean = 6.0, but no mass
        )]);
        let ens = PiecewiseConstantDistribution::ensemble(&[&d1, &empty]);

        let y1 = &ens.mean_vector()[target_name("y1").as_str()];
        assert!((y1[0] - 2.0).abs() < 1e-10, "mean = {}", y1[0]);
        assert!((ens.total_mass() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn ensemble_of_massless_sources_falls_back_to_uniform_cells() {
        let d1 = PiecewiseConstantDistribution::from_cells(vec![make_continuous_cell(
            0.0, 4.0, 0.0, // mean = 2.0
        )]);
        let d2 = PiecewiseConstantDistribution::from_cells(vec![make_continuous_cell(
            4.0, 8.0, 0.0, // mean = 6.0
        )]);
        let ens = PiecewiseConstantDistribution::ensemble(&[&d1, &d2]);

        // No mass anywhere -> mean_vector's uniform-over-cells fallback.
        assert_eq!(ens.n_cells(), 2);
        let y1 = &ens.mean_vector()[target_name("y1").as_str()];
        assert!((y1[0] - 4.0).abs() < 1e-10, "mean = {}", y1[0]);
    }

    #[test]
    fn pdf_segments_continuous() {
        let c1 = make_continuous_cell(0.0, 4.0, 3.0);
        let c2 = make_continuous_cell(4.0, 8.0, 1.0);
        let dist = PiecewiseConstantDistribution::from_cells(vec![c1, c2]);
        let segs = dist.pdf_segments();

        assert_eq!(segs.len(), 2);
        // total_mass=4, seg0: density = 3/(4*4) = 0.1875, seg1: density = 1/(4*4) = 0.0625
        assert!((segs[0].0 - 0.1875).abs() < 1e-10);
        assert!((segs[0].1 - 0.0).abs() < 1e-10);
        assert!((segs[0].2 - 4.0).abs() < 1e-10);
        assert!((segs[1].0 - 0.0625).abs() < 1e-10);
        assert_eq!(dist.checked_pdf_segments().unwrap(), segs);
    }

    #[test]
    fn checked_pdf_segments_preserve_continuous_precedence_in_mixed_distribution() {
        let mut cell = make_continuous_cell(0.0, 4.0, 1.0);
        cell.target_rules.insert(
            target_name("quantized"),
            Box::new(QuantizedContinuousInterval::new(
                2,
                6,
                0.5,
                Some((2, 6)),
                true,
            )),
        );
        let dist = PiecewiseConstantDistribution::from_single(cell);

        assert_eq!(dist.checked_pdf_segments().unwrap(), dist.pdf_segments());
    }

    #[test]
    fn pdf_segments_quantized_are_coherent_with_density_and_volume() {
        let cell = make_quantized_cell(2, 6, 0.5, 1.0);
        let dist = PiecewiseConstantDistribution::from_single(cell);
        let segs = dist.quantized_pdf_segments().unwrap();

        assert_eq!(segs.len(), 1);
        let (density, low, high) = segs[0];
        let volume = high - low;

        assert!((low - 0.75).abs() < 1e-10);
        assert!((high - 3.25).abs() < 1e-10);
        assert!((volume - 2.5).abs() < 1e-10);
        assert!((density * volume - 1.0).abs() < 1e-10);
        assert!(((low / 0.5) - (low / 0.5).round()).abs() > 1e-10);
        assert!(((high / 0.5) - (high / 0.5).round()).abs() > 1e-10);
    }

    #[test]
    fn quantized_pdf_segments_accept_narrow_segments_at_large_lattice_offsets() {
        // Regression: an ensembled distribution subdivides the domain into
        // segments far narrower than their own lattice offset. The physical
        // bounds `(idx - 0.5) * resolution` then carry a rounding error scaled
        // to the *offset*, not to the segment width, so a width-scaled
        // tolerance rejects segments whose masses are exactly right.
        let resolution = 1e-9;
        let domain = (513_000_000_i64, 514_000_000_i64);
        let left = make_quantized_cell_in_domain(513_458_040, 513_661_169, resolution, domain, 0.4);
        let right =
            make_quantized_cell_in_domain(513_661_170, 514_000_000, resolution, domain, 0.6);
        let dist = PiecewiseConstantDistribution::from_cells(vec![left, right]);

        let exact_mass: f64 = dist
            .quantized_mass_segments()
            .unwrap()
            .iter()
            .map(|(low_idx, high_idx, atom_mass)| {
                ((i128::from(*high_idx) - i128::from(*low_idx) + 1) as f64) * atom_mass
            })
            .sum();
        assert!(
            (exact_mass - 1.0).abs() < 1e-12,
            "index-exact masses must already sum to 1, got {exact_mass}"
        );

        let segments = dist
            .quantized_pdf_segments()
            .expect("coherent narrow segments at a large lattice offset must be accepted");
        let integrated: f64 = segments
            .iter()
            .map(|(density, low, high)| density * (high - low))
            .sum();
        assert!(
            (integrated - 1.0).abs() < 1e-9,
            "physical segments must integrate to 1, got {integrated}"
        );
    }

    #[test]
    fn quantized_pdf_segments_reject_unrepresentable_large_offset_bounds() {
        let low_idx = 9_000_000_000_000_001_i64;
        let high_idx = low_idx + 128;
        let domain = (low_idx, high_idx);
        let left = make_quantized_cell_in_domain(low_idx, high_idx - 1, 1.0, domain, 0.5);
        let right = make_quantized_cell_in_domain(high_idx, high_idx, 1.0, domain, 0.5);
        let dist = PiecewiseConstantDistribution::from_cells(vec![left, right]);

        assert_eq!(
            dist.quantized_mass_segments().unwrap(),
            vec![
                (low_idx, high_idx - 1, 0.5 / 128.0),
                (high_idx, high_idx, 0.5)
            ]
        );
        let err = dist.quantized_pdf_segments().unwrap_err();
        assert!(err.contains("quantized_mass_segments"), "{err}");
    }

    #[test]
    fn quantized_scalar_operations_use_lattice_atoms() -> Result<(), String> {
        let c1 = make_quantized_cell_in_domain(-1, 0, 0.5, (-1, 2), 0.3);
        let c2 = make_quantized_cell_in_domain(1, 2, 0.5, (-1, 2), 0.7);
        let dist = PiecewiseConstantDistribution::from_cells(vec![c1, c2]);

        assert_eq!(dist.quantized_resolution()?, 0.5);
        let probabilities = dist.quantized_probabilities()?;
        assert_eq!(
            probabilities,
            vec![
                (-0.5, 0.15, 0.3),
                (0.0, 0.15, 0.3),
                (0.5, 0.35, 0.7),
                (1.0, 0.35, 0.7),
            ]
        );
        assert!((probabilities.iter().map(|(_, mass, _)| mass).sum::<f64>() - 1.0).abs() < 1e-10);
        assert_eq!(dist.quantized_quantile(0.0)?, -0.5);
        assert_eq!(dist.quantized_quantile(1.0)?, 1.0);
        assert_eq!(dist.quantized_quantile(0.16)?, 0.0);
        assert!(dist.quantized_cdf(-0.5)? <= dist.quantized_cdf(0.0)?);
        assert!((dist.quantized_cdf(0.24)? - 0.3).abs() < 1e-12);
        assert!((dist.quantized_mass(0.02)? - dist.quantized_mass(0.24)?).abs() < 1e-12);
        assert!((dist.quantized_pdf(0.02)? - dist.quantized_pdf(0.24)?).abs() < 1e-12);
        assert!((dist.quantized_mass(0.02)? - dist.quantized_pdf(0.02)? * 0.5).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn quantized_cdf_includes_non_binary_representative_exactly() -> Result<(), String> {
        let dist = PiecewiseConstantDistribution::from_single(make_quantized_cell_in_domain(
            -3,
            -2,
            0.1,
            (-3, -2),
            1.0,
        ));
        let first_representative = -3.0 * 0.1;

        assert!((dist.quantized_cdf(first_representative)? - 0.5).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn quantized_quantile_respects_non_binary_cumulative_boundary() -> Result<(), String> {
        let dist = PiecewiseConstantDistribution::from_single(make_quantized_cell_in_domain(
            0,
            9,
            0.1,
            (0, 9),
            1.0,
        ));
        let third_atom_cdf = 3.0 * 0.1;

        assert_eq!(dist.quantized_quantile(third_atom_cdf)?, 2.0 * 0.1);
        Ok(())
    }

    #[test]
    fn quantized_operations_reject_inconsistent_cell_geometry() {
        let mismatched_resolution = PiecewiseConstantDistribution::from_cells(vec![
            make_quantized_cell_in_domain(-1, 0, 0.5, (-1, 2), 0.5),
            make_quantized_cell_in_domain(1, 2, 0.25, (-1, 2), 0.5),
        ]);
        assert!(mismatched_resolution.quantized_resolution().is_err());

        let continuous =
            PiecewiseConstantDistribution::from_single(make_continuous_cell(0.0, 1.0, 1.0));
        assert!(continuous.quantized_probabilities().is_err());
    }

    #[test]
    fn categorical_mean_vector_is_probability() {
        // Domain: [0, 1, 2] → ["cat_0", "cat_1", "cat_2"]
        // Cell 1: active={0, 1} mass=3  → mean=[1, 1, 0]
        // Cell 2: active={2}    mass=1  → mean=[0, 0, 1]
        let c1 = make_categorical_cell(vec![0, 1], 3, 3.0);
        let c2 = make_categorical_cell(vec![2], 3, 1.0);
        let dist = PiecewiseConstantDistribution::from_cells(vec![c1, c2]);
        let mean = dist.mean_vector();

        let probs = &mean[target_name("color").as_str()];
        assert_eq!(probs.len(), 3);
        // With indicator/volume: cell1 mean=[0.5,0.5,0], cell2 mean=[0,0,1]
        // weighted: (3/4)*[0.5,0.5,0] + (1/4)*[0,0,1] = [0.375, 0.375, 0.25]
        assert!((probs[0] - 0.375).abs() < 1e-10);
        assert!((probs[1] - 0.375).abs() < 1e-10);
        assert!((probs[2] - 0.25).abs() < 1e-10);
    }

    #[test]
    fn category_probabilities_filters_categorical() {
        let c1 = make_categorical_cell(vec![0, 1], 3, 1.0);
        let dist = PiecewiseConstantDistribution::from_single(c1);
        let cat_probs = dist.category_probabilities();

        assert!(cat_probs.contains_key(target_name("color").as_str()));
        assert_eq!(cat_probs.len(), 1);
    }

    #[test]
    fn categorical_domain_names_extraction() {
        let c1 = make_categorical_cell(vec![0, 1], 3, 1.0);
        let dist = PiecewiseConstantDistribution::from_single(c1);
        let names = dist
            .categorical_domain_names(target_name("color").as_str())
            .unwrap();
        assert_eq!(names, vec!["cat_0", "cat_1", "cat_2"]);
    }

    #[test]
    fn empty_distribution() {
        let dist = PiecewiseConstantDistribution::from_cells(Vec::new());
        assert_eq!(dist.n_cells(), 0);
        assert!((dist.total_mass() - 0.0).abs() < 1e-10);
        assert!(dist.mean_vector().is_empty());
    }
}
