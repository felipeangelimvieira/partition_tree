use std::cmp::Ordering;
use std::collections::HashMap;

use crate::api::PredictError;

use crate::dataset_view::QuantizedContinuousSpec;
use crate::rules::QuantizedContinuousInterval;

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct QuantizedMassRun {
    low_idx: i64,
    high_idx: i64,
    atom_mass: f64,
}

impl QuantizedMassRun {
    pub fn new(low_idx: i64, high_idx: i64, atom_mass: f64) -> Self {
        Self {
            low_idx,
            high_idx,
            atom_mass,
        }
    }

    pub fn low_idx(&self) -> i64 {
        self.low_idx
    }

    pub fn high_idx(&self) -> i64 {
        self.high_idx
    }

    pub fn atom_mass(&self) -> f64 {
        self.atom_mass
    }

    pub fn atom_count(&self) -> f64 {
        (i128::from(self.high_idx) - i128::from(self.low_idx) + 1) as f64
    }
}

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct QuantizedRunDistribution {
    target_column: String,
    resolution: f64,
    domain: (i64, i64),
    runs: Vec<QuantizedMassRun>,
    total_mass: f64,
}

#[derive(Debug, Clone)]
pub struct QuantizedRunBatch {
    resolution: f64,
    domain: (i64, i64),
    row_offsets: Vec<usize>,
    low_indices: Vec<i64>,
    high_indices: Vec<i64>,
    atom_masses: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct QuantizedRunBatchView<'a> {
    resolution: f64,
    domain: (i64, i64),
    row_offsets: &'a [usize],
    low_indices: &'a [i64],
    high_indices: &'a [i64],
    atom_masses: &'a [f64],
}

#[derive(Clone, Copy)]
enum RunSlice<'a> {
    Distribution(&'a [QuantizedMassRun]),
    Packed {
        low_indices: &'a [i64],
        high_indices: &'a [i64],
        atom_masses: &'a [f64],
    },
}

impl<'a> RunSlice<'a> {
    fn len(self) -> usize {
        match self {
            Self::Distribution(runs) => runs.len(),
            Self::Packed { low_indices, .. } => low_indices.len(),
        }
    }

    fn iter(self) -> impl Iterator<Item = (i64, i64, f64)> + 'a {
        (0..self.len()).map(move |index| self.run(index))
    }

    fn run(self, index: usize) -> (i64, i64, f64) {
        match self {
            Self::Distribution(runs) => {
                let run = runs[index];
                (run.low_idx, run.high_idx, run.atom_mass)
            }
            Self::Packed {
                low_indices,
                high_indices,
                atom_masses,
            } => (low_indices[index], high_indices[index], atom_masses[index]),
        }
    }
}

impl QuantizedRunDistribution {
    pub fn new(
        target_column: String,
        resolution: f64,
        domain: (i64, i64),
        raw_runs: Vec<QuantizedMassRun>,
    ) -> Result<Self, PredictError> {
        if !resolution.is_finite() || resolution <= 0.0 {
            return Err(PredictError::InvalidInput(format!(
                "quantized run distribution resolution must be positive and finite, got {resolution}"
            )));
        }
        if domain.0 > domain.1 {
            return Err(PredictError::InvalidInput(format!(
                "quantized run distribution domain [{}, {}] is reversed",
                domain.0, domain.1
            )));
        }
        if raw_runs.is_empty() {
            return Err(PredictError::InvalidInput(
                "quantized run distribution has no runs".to_string(),
            ));
        }

        let mut expected_low = i128::from(domain.0);
        let domain_high = i128::from(domain.1);
        let mut total_mass = 0.0;
        let mut run_masses = Vec::with_capacity(raw_runs.len());

        for run in &raw_runs {
            if run.high_idx < run.low_idx {
                return Err(PredictError::InvalidInput(format!(
                    "quantized run [{}, {}] has a reversed range",
                    run.low_idx, run.high_idx
                )));
            }
            if i128::from(run.low_idx) != expected_low {
                return Err(PredictError::InvalidInput(format!(
                    "quantized run distribution must tile [{}, {}] without gaps or overlaps; expected the next run to start at {expected_low}, got {}",
                    domain.0, domain.1, run.low_idx
                )));
            }
            if i128::from(run.high_idx) > domain_high {
                return Err(PredictError::InvalidInput(format!(
                    "quantized run [{}, {}] escapes domain [{}, {}]",
                    run.low_idx, run.high_idx, domain.0, domain.1
                )));
            }
            if !run.atom_mass.is_finite() || run.atom_mass < 0.0 {
                return Err(PredictError::InvalidInput(format!(
                    "quantized run atom mass must be finite and nonnegative, got {}",
                    run.atom_mass
                )));
            }

            let count = i128::from(run.high_idx) - i128::from(run.low_idx) + 1;
            let run_mass = run.atom_mass * count as f64;
            if !run_mass.is_finite() {
                return Err(PredictError::InvalidInput(format!(
                    "quantized run mass is not finite for [{}, {}]",
                    run.low_idx, run.high_idx
                )));
            }
            total_mass += run_mass;
            if !total_mass.is_finite() {
                return Err(PredictError::InvalidInput(
                    "quantized run distribution total mass is not finite".to_string(),
                ));
            }
            run_masses.push(run_mass);
            expected_low = i128::from(run.high_idx) + 1;
        }

        if expected_low != domain_high + 1 {
            return Err(PredictError::InvalidInput(format!(
                "quantized run distribution must tile [{}, {}] without gaps or overlaps; the last run ends at {}",
                domain.0,
                domain.1,
                expected_low - 1
            )));
        }
        if total_mass <= 0.0 {
            return Err(PredictError::InvalidInput(
                "quantized run distribution has no positive mass".to_string(),
            ));
        }

        let runs = raw_runs
            .into_iter()
            .zip(run_masses)
            .map(|(run, run_mass)| {
                let normalized_atom_mass = (run_mass / total_mass) / run.atom_count();
                QuantizedMassRun::new(run.low_idx, run.high_idx, normalized_atom_mass)
            })
            .collect();

        Ok(Self {
            target_column,
            resolution,
            domain,
            runs,
            total_mass,
        })
    }

    pub fn target_column(&self) -> &str {
        &self.target_column
    }

    pub fn resolution(&self) -> f64 {
        self.resolution
    }

    pub fn domain(&self) -> (i64, i64) {
        self.domain
    }

    pub fn runs(&self) -> &[QuantizedMassRun] {
        &self.runs
    }

    pub fn n_cells(&self) -> usize {
        self.runs.len()
    }

    pub fn total_mass(&self) -> f64 {
        self.total_mass
    }

    pub fn quantized_mass_segments(&self) -> Result<Vec<(i64, i64, f64)>, String> {
        Ok(self
            .runs
            .iter()
            .map(|run| (run.low_idx, run.high_idx, run.atom_mass))
            .collect())
    }

    /// Materialize `(representative, mass, density)` for every lattice atom.
    pub fn quantized_probabilities(&self) -> Result<Vec<(f64, f64, f64)>, String> {
        let n_atoms_i128 = i128::from(self.domain.1) - i128::from(self.domain.0) + 1;
        let n_atoms = usize::try_from(n_atoms_i128)
            .map_err(|_| "quantized target domain is too large to materialize".to_string())?;
        let mut probabilities = Vec::new();
        probabilities
            .try_reserve_exact(n_atoms)
            .map_err(|_| "quantized target domain is too large to materialize".to_string())?;
        for run in &self.runs {
            let density = run.atom_mass / self.resolution;
            for idx in run.low_idx..=run.high_idx {
                probabilities.push((idx as f64 * self.resolution, run.atom_mass, density));
            }
        }
        Ok(probabilities)
    }

    /// Probability mass of the lattice bin containing raw finite value `y`.
    pub fn quantized_mass(&self, y: f64) -> Result<f64, String> {
        quantized_mass_for_runs(
            self.resolution,
            self.domain,
            RunSlice::Distribution(&self.runs),
            y,
        )
    }

    /// Density of the lattice bin containing raw finite value `y`.
    pub fn quantized_pdf(&self, y: f64) -> Result<f64, String> {
        quantized_pdf_for_runs(
            self.resolution,
            self.domain,
            RunSlice::Distribution(&self.runs),
            y,
        )
    }

    /// Discrete CDF, summing atoms whose representative is at most `y`.
    pub fn quantized_cdf(&self, y: f64) -> Result<f64, String> {
        quantized_cdf_for_runs(
            self.resolution,
            RunSlice::Distribution(&self.runs).iter(),
            y,
        )
    }

    /// Smallest lattice representative whose CDF reaches `alpha`.
    pub fn quantized_quantile(&self, alpha: f64) -> Result<f64, String> {
        quantized_quantile_for_runs(self.resolution, self.domain, alpha, || {
            Ok(RunSlice::Distribution(&self.runs).iter())
        })
    }

    /// Mean of this one-dimensional quantized distribution.
    pub fn quantized_mean(&self) -> Result<f64, String> {
        quantized_mean_for_runs(
            self.resolution,
            self.domain,
            RunSlice::Distribution(&self.runs).iter(),
        )
    }

    /// Extract physically scaled `(density, low, high)` segments when their
    /// `f64` bounds still encode the exact lattice width.
    pub fn checked_pdf_segments(&self) -> Result<Vec<(f64, f64, f64)>, String> {
        checked_pdf_segments_from_mass_segments(
            self.runs
                .iter()
                .map(|run| (run.low_idx, run.high_idx, run.atom_mass)),
            self.resolution,
        )
    }

    /// Weighted mean vector for this one-dimensional target.
    pub fn mean_vector(&self) -> HashMap<String, Vec<f64>> {
        self.quantized_mean()
            .map(|mean| HashMap::from([(self.target_column.clone(), vec![mean])]))
            .unwrap_or_default()
    }
}

fn atom_count(low_idx: i64, high_idx: i64) -> f64 {
    (i128::from(high_idx) - i128::from(low_idx) + 1) as f64
}

fn run_index_for_lattice_index(runs: RunSlice<'_>, idx: i64) -> Option<usize> {
    let mut low = 0;
    let mut high = runs.len();
    while low < high {
        let midpoint = low + (high - low) / 2;
        let (run_low, run_high, _) = runs.run(midpoint);
        match if idx < run_low {
            Ordering::Greater
        } else if idx > run_high {
            Ordering::Less
        } else {
            Ordering::Equal
        } {
            Ordering::Greater => high = midpoint,
            Ordering::Less => low = midpoint + 1,
            Ordering::Equal => return Some(midpoint),
        }
    }
    None
}

fn quantized_mass_for_runs(
    resolution: f64,
    domain: (i64, i64),
    runs: RunSlice<'_>,
    y: f64,
) -> Result<f64, String> {
    let idx = match QuantizedContinuousSpec::new(resolution)?.quantize_value(y) {
        Ok(index) => index,
        Err(_) if y.is_finite() => return Ok(0.0),
        Err(error) => return Err(error),
    };
    if idx < domain.0 || idx > domain.1 {
        return Ok(0.0);
    }
    Ok(run_index_for_lattice_index(runs, idx).map_or(0.0, |index| runs.run(index).2))
}

pub(crate) fn quantized_mean_for_runs(
    resolution: f64,
    domain: (i64, i64),
    runs: impl IntoIterator<Item = (i64, i64, f64)>,
) -> Result<f64, String> {
    let anchor = domain.0 as f64 * resolution;
    let mut total_mass = 0.0;
    let mut offset_moment = 0.0;
    for (low_idx, high_idx, mass) in runs {
        let segment_mass = atom_count(low_idx, high_idx) * mass;
        let low_offset = (i128::from(low_idx) - i128::from(domain.0)) as f64;
        let high_offset = (i128::from(high_idx) - i128::from(domain.0)) as f64;
        let mean_offset = (low_offset + 0.5 * (high_offset - low_offset)) * resolution;
        total_mass += segment_mass;
        offset_moment += segment_mass * mean_offset;
    }
    if !(total_mass > 0.0 && total_mass.is_finite()) {
        return Err("quantized distribution has no positive finite mass".to_string());
    }
    let support_high = domain.1 as f64 * resolution;
    Ok((anchor + offset_moment / total_mass).clamp(anchor, support_high))
}

fn quantized_pdf_for_runs(
    resolution: f64,
    domain: (i64, i64),
    runs: RunSlice<'_>,
    y: f64,
) -> Result<f64, String> {
    Ok(quantized_mass_for_runs(resolution, domain, runs, y)? / resolution)
}

pub(crate) fn quantized_cdf_for_runs(
    resolution: f64,
    runs: impl IntoIterator<Item = (i64, i64, f64)>,
    y: f64,
) -> Result<f64, String> {
    if !y.is_finite() {
        return Err(format!("quantized CDF requires a finite value, got {y}"));
    }

    let mut cumulative = 0.0;
    for (low_idx, high_idx, atom_mass) in runs {
        let low_rep = low_idx as f64 * resolution;
        if y < low_rep {
            break;
        }
        let high_rep = high_idx as f64 * resolution;
        let included = if y >= high_rep {
            i128::from(high_idx) - i128::from(low_idx) + 1
        } else {
            let mut search_low = i128::from(low_idx);
            let mut search_high = i128::from(high_idx);
            let mut last_included = None;
            while search_low <= search_high {
                let midpoint = search_low + (search_high - search_low) / 2;
                let representative = midpoint as f64 * resolution;
                if representative <= y {
                    last_included = Some(midpoint);
                    search_low = midpoint + 1;
                } else {
                    search_high = midpoint - 1;
                }
            }
            last_included.map_or(0, |last_idx| last_idx - i128::from(low_idx) + 1)
        };
        if included > 0 {
            cumulative += included as f64 * atom_mass;
        }
    }
    Ok(cumulative.clamp(0.0, 1.0))
}

pub(crate) fn quantized_quantile_for_runs<I>(
    resolution: f64,
    domain: (i64, i64),
    alpha: f64,
    load_runs: impl FnOnce() -> Result<I, String>,
) -> Result<f64, String>
where
    I: IntoIterator<Item = (i64, i64, f64)>,
{
    if alpha.is_nan() {
        return Err("quantized quantile requires a non-NaN probability".to_string());
    }
    let alpha = alpha.clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return Ok(domain.0 as f64 * resolution);
    }
    if alpha >= 1.0 {
        return Ok(domain.1 as f64 * resolution);
    }

    let mut cumulative = 0.0;
    for (low_idx, high_idx, atom_mass) in load_runs()? {
        if !(atom_mass > 0.0) {
            continue;
        }
        let n_atoms = atom_count(low_idx, high_idx);
        let segment_mass = n_atoms * atom_mass;
        if cumulative + segment_mass >= alpha {
            let mut search_low = 1_i128;
            let mut search_high = i128::from(high_idx) - i128::from(low_idx) + 1;
            while search_low < search_high {
                let midpoint = search_low + (search_high - search_low) / 2;
                if cumulative + midpoint as f64 * atom_mass >= alpha {
                    search_high = midpoint;
                } else {
                    search_low = midpoint + 1;
                }
            }
            let quantile_idx = i128::from(low_idx) + search_low - 1;
            return Ok(quantile_idx as f64 * resolution);
        }
        cumulative += segment_mass;
    }
    Ok(domain.1 as f64 * resolution)
}

fn validate_metadata(resolution: f64, domain: (i64, i64)) -> Result<(), PredictError> {
    if !resolution.is_finite() || resolution <= 0.0 {
        return Err(PredictError::InvalidInput(format!(
            "quantized run batch resolution must be positive and finite, got {resolution}"
        )));
    }
    if domain.0 > domain.1 {
        return Err(PredictError::InvalidInput(format!(
            "quantized run batch domain [{}, {}] is reversed",
            domain.0, domain.1
        )));
    }
    Ok(())
}

fn validate_batch_shape(
    row_offsets: &[usize],
    low_indices: &[i64],
    high_indices: &[i64],
    atom_masses: &[f64],
) -> Result<(), PredictError> {
    if low_indices.len() != high_indices.len() || low_indices.len() != atom_masses.len() {
        return Err(PredictError::InvalidInput(format!(
            "quantized run batch run-array lengths differ: low={}, high={}, mass={}",
            low_indices.len(),
            high_indices.len(),
            atom_masses.len()
        )));
    }
    let Some((&first, offsets)) = row_offsets.split_first() else {
        return Err(PredictError::InvalidInput(
            "quantized run batch row_offsets must contain an initial zero".to_string(),
        ));
    };
    if first != 0 {
        return Err(PredictError::InvalidInput(format!(
            "quantized run batch row_offsets must start at zero, got {first}"
        )));
    }
    let mut previous = first;
    for &offset in offsets {
        if offset < previous {
            return Err(PredictError::InvalidInput(
                "quantized run batch row_offsets must be monotone".to_string(),
            ));
        }
        if offset > low_indices.len() {
            return Err(PredictError::InvalidInput(format!(
                "quantized run batch row offset {offset} exceeds run-array length {}",
                low_indices.len()
            )));
        }
        previous = offset;
    }
    if previous != low_indices.len() {
        return Err(PredictError::InvalidInput(format!(
            "quantized run batch final row offset {previous} does not equal run-array length {}",
            low_indices.len()
        )));
    }
    for (row, offsets) in row_offsets.windows(2).enumerate() {
        if offsets[0] == offsets[1] {
            return Err(PredictError::InvalidInput(format!(
                "quantized run batch row {row} has no runs"
            )));
        }
    }
    Ok(())
}

fn validate_row_coverage(
    domain: (i64, i64),
    low_indices: &[i64],
    high_indices: &[i64],
    atom_masses: &[f64],
    row: usize,
) -> Result<f64, PredictError> {
    let mut expected_low = i128::from(domain.0);
    let domain_high = i128::from(domain.1);
    let mut total_mass = 0.0;
    for (run, (&low_idx, (&high_idx, &atom_mass))) in low_indices
        .iter()
        .zip(high_indices.iter().zip(atom_masses))
        .enumerate()
    {
        if high_idx < low_idx {
            return Err(PredictError::InvalidInput(format!(
                "quantized run batch row {row} run {run} has a reversed range [{low_idx}, {high_idx}]"
            )));
        }
        if i128::from(low_idx) != expected_low {
            return Err(PredictError::InvalidInput(format!(
                "quantized run batch row {row} must tile [{}, {}] without gaps or overlaps; expected the next run to start at {expected_low}, got {low_idx}",
                domain.0, domain.1
            )));
        }
        if i128::from(high_idx) > domain_high {
            return Err(PredictError::InvalidInput(format!(
                "quantized run batch row {row} run {run} [{low_idx}, {high_idx}] escapes domain [{}, {}]",
                domain.0, domain.1
            )));
        }
        if !atom_mass.is_finite() || atom_mass < 0.0 {
            return Err(PredictError::InvalidInput(format!(
                "quantized run batch row {row} run {run} atom mass must be finite and nonnegative, got {atom_mass}"
            )));
        }
        let run_mass = atom_mass * atom_count(low_idx, high_idx);
        if !run_mass.is_finite() {
            return Err(PredictError::InvalidInput(format!(
                "quantized run batch row {row} run {run} mass is not finite"
            )));
        }
        total_mass += run_mass;
        if !total_mass.is_finite() {
            return Err(PredictError::InvalidInput(format!(
                "quantized run batch row {row} total mass is not finite"
            )));
        }
        expected_low = i128::from(high_idx) + 1;
    }
    if expected_low != domain_high + 1 {
        return Err(PredictError::InvalidInput(format!(
            "quantized run batch row {row} must tile [{}, {}] without gaps or overlaps; the last run ends at {}",
            domain.0,
            domain.1,
            expected_low - 1
        )));
    }
    if total_mass <= 0.0 {
        return Err(PredictError::InvalidInput(format!(
            "quantized run batch row {row} has no positive mass"
        )));
    }
    Ok(total_mass)
}

fn validate_canonical_row(
    domain: (i64, i64),
    low_indices: &[i64],
    high_indices: &[i64],
    atom_masses: &[f64],
    row: usize,
) -> Result<(), PredictError> {
    let total_mass = validate_row_coverage(domain, low_indices, high_indices, atom_masses, row)?;
    if (total_mass - 1.0).abs() > 1e-12 {
        return Err(PredictError::InvalidInput(format!(
            "quantized run batch row {row} must have canonical normalized atom mass, got total mass {total_mass}"
        )));
    }
    Ok(())
}

impl QuantizedRunBatch {
    pub fn from_rows(
        resolution: f64,
        domain: (i64, i64),
        rows: Vec<QuantizedRunDistribution>,
    ) -> Result<Self, PredictError> {
        validate_metadata(resolution, domain)?;
        let mut run_count = 0_usize;
        for (row, distribution) in rows.iter().enumerate() {
            if distribution.resolution.to_bits() != resolution.to_bits()
                || distribution.domain != domain
            {
                return Err(PredictError::InvalidInput(format!(
                    "quantized run batch row {row} metadata does not match the batch resolution/domain"
                )));
            }
            run_count = run_count
                .checked_add(distribution.runs.len())
                .ok_or_else(|| {
                    PredictError::Numerical(
                        "quantized run batch run count overflowed usize".to_string(),
                    )
                })?;
        }
        let mut row_offsets = Vec::with_capacity(rows.len() + 1);
        let mut low_indices = Vec::with_capacity(run_count);
        let mut high_indices = Vec::with_capacity(run_count);
        let mut atom_masses = Vec::with_capacity(run_count);
        row_offsets.push(0);
        for distribution in rows {
            for run in distribution.runs {
                low_indices.push(run.low_idx);
                high_indices.push(run.high_idx);
                atom_masses.push(run.atom_mass);
            }
            row_offsets.push(low_indices.len());
        }
        let view = QuantizedRunBatchView::from_parts(
            resolution,
            domain,
            &row_offsets,
            &low_indices,
            &high_indices,
            &atom_masses,
        )?;
        Ok(Self {
            resolution: view.resolution,
            domain: view.domain,
            row_offsets,
            low_indices,
            high_indices,
            atom_masses,
        })
    }

    pub fn from_parts(
        resolution: f64,
        domain: (i64, i64),
        row_offsets: Vec<usize>,
        low_indices: Vec<i64>,
        high_indices: Vec<i64>,
        mut atom_masses: Vec<f64>,
    ) -> Result<Self, PredictError> {
        validate_metadata(resolution, domain)?;
        validate_batch_shape(&row_offsets, &low_indices, &high_indices, &atom_masses)?;
        for row in 0..row_offsets.len() - 1 {
            let start = row_offsets[row];
            let end = row_offsets[row + 1];
            if start == end {
                continue;
            }
            let total_mass = validate_row_coverage(
                domain,
                &low_indices[start..end],
                &high_indices[start..end],
                &atom_masses[start..end],
                row,
            )?;
            for index in start..end {
                let count = atom_count(low_indices[index], high_indices[index]);
                let run_mass = atom_masses[index] * count;
                atom_masses[index] = (run_mass / total_mass) / count;
            }
        }
        Ok(Self {
            resolution,
            domain,
            row_offsets,
            low_indices,
            high_indices,
            atom_masses,
        })
    }

    pub fn from_canonical_parts(
        resolution: f64,
        domain: (i64, i64),
        row_offsets: Vec<usize>,
        low_indices: Vec<i64>,
        high_indices: Vec<i64>,
        atom_masses: Vec<f64>,
    ) -> Result<Self, PredictError> {
        QuantizedRunBatchView::from_parts(
            resolution,
            domain,
            &row_offsets,
            &low_indices,
            &high_indices,
            &atom_masses,
        )?;
        Ok(Self {
            resolution,
            domain,
            row_offsets,
            low_indices,
            high_indices,
            atom_masses,
        })
    }

    pub fn n_rows(&self) -> usize {
        self.row_offsets.len() - 1
    }

    pub fn resolution(&self) -> f64 {
        self.resolution
    }

    pub fn domain(&self) -> (i64, i64) {
        self.domain
    }

    pub fn row_offsets(&self) -> &[usize] {
        &self.row_offsets
    }

    pub fn low_indices(&self) -> &[i64] {
        &self.low_indices
    }

    pub fn high_indices(&self) -> &[i64] {
        &self.high_indices
    }

    pub fn atom_masses(&self) -> &[f64] {
        &self.atom_masses
    }

    pub fn as_view(&self) -> QuantizedRunBatchView<'_> {
        QuantizedRunBatchView {
            resolution: self.resolution,
            domain: self.domain,
            row_offsets: &self.row_offsets,
            low_indices: &self.low_indices,
            high_indices: &self.high_indices,
            atom_masses: &self.atom_masses,
        }
    }

    pub fn take(&self, rows: &[usize]) -> Result<Self, PredictError> {
        self.as_view().take(rows)
    }

    pub fn quantized_mass(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.as_view().quantized_mass(values)
    }

    pub fn quantized_pdf(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.as_view().quantized_pdf(values)
    }

    pub(super) fn means(&self) -> Result<Vec<f64>, PredictError> {
        let view = self.as_view();
        (0..view.n_rows())
            .map(|row| {
                quantized_mean_for_runs(view.resolution, view.domain, view.row_runs(row).iter())
                    .map_err(PredictError::InvalidInput)
            })
            .collect()
    }

    pub fn quantized_cdf(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.as_view().quantized_cdf(values)
    }

    pub fn quantized_quantile(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.as_view().quantized_quantile(values)
    }

    #[allow(clippy::type_complexity)]
    pub fn into_parts(self) -> (f64, (i64, i64), Vec<usize>, Vec<i64>, Vec<i64>, Vec<f64>) {
        (
            self.resolution,
            self.domain,
            self.row_offsets,
            self.low_indices,
            self.high_indices,
            self.atom_masses,
        )
    }
}

impl<'a> QuantizedRunBatchView<'a> {
    pub fn from_parts(
        resolution: f64,
        domain: (i64, i64),
        row_offsets: &'a [usize],
        low_indices: &'a [i64],
        high_indices: &'a [i64],
        atom_masses: &'a [f64],
    ) -> Result<Self, PredictError> {
        validate_metadata(resolution, domain)?;
        validate_batch_shape(row_offsets, low_indices, high_indices, atom_masses)?;
        for row in 0..row_offsets.len() - 1 {
            let start = row_offsets[row];
            let end = row_offsets[row + 1];
            if start != end {
                validate_canonical_row(
                    domain,
                    &low_indices[start..end],
                    &high_indices[start..end],
                    &atom_masses[start..end],
                    row,
                )?;
            }
        }
        Ok(Self {
            resolution,
            domain,
            row_offsets,
            low_indices,
            high_indices,
            atom_masses,
        })
    }

    pub fn n_rows(&self) -> usize {
        self.row_offsets.len() - 1
    }

    fn row_runs(&self, row: usize) -> RunSlice<'a> {
        let start = self.row_offsets[row];
        let end = self.row_offsets[row + 1];
        RunSlice::Packed {
            low_indices: &self.low_indices[start..end],
            high_indices: &self.high_indices[start..end],
            atom_masses: &self.atom_masses[start..end],
        }
    }

    fn paired_values(&self, values: &[f64], operation: &str) -> Result<(), PredictError> {
        if values.len() != self.n_rows() {
            return Err(PredictError::InvalidInput(format!(
                "quantized run batch {operation} requires one value per row: got {}, expected {}",
                values.len(),
                self.n_rows()
            )));
        }
        Ok(())
    }

    pub fn take(&self, rows: &[usize]) -> Result<QuantizedRunBatch, PredictError> {
        let mut run_count = 0_usize;
        for &row in rows {
            if row >= self.n_rows() {
                return Err(PredictError::InvalidInput(format!(
                    "quantized run batch row position {row} is out of bounds for {} rows",
                    self.n_rows()
                )));
            }
            run_count = run_count
                .checked_add(self.row_offsets[row + 1] - self.row_offsets[row])
                .ok_or_else(|| {
                    PredictError::Numerical(
                        "quantized run batch selected run count overflowed usize".to_string(),
                    )
                })?;
        }
        let mut row_offsets = Vec::with_capacity(rows.len() + 1);
        let mut low_indices = Vec::with_capacity(run_count);
        let mut high_indices = Vec::with_capacity(run_count);
        let mut atom_masses = Vec::with_capacity(run_count);
        row_offsets.push(0);
        for &row in rows {
            let start = self.row_offsets[row];
            let end = self.row_offsets[row + 1];
            low_indices.extend_from_slice(&self.low_indices[start..end]);
            high_indices.extend_from_slice(&self.high_indices[start..end]);
            atom_masses.extend_from_slice(&self.atom_masses[start..end]);
            row_offsets.push(low_indices.len());
        }
        QuantizedRunBatch::from_canonical_parts(
            self.resolution,
            self.domain,
            row_offsets,
            low_indices,
            high_indices,
            atom_masses,
        )
    }

    pub fn quantized_mass(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.paired_values(values, "mass")?;
        values
            .iter()
            .enumerate()
            .map(|(row, &value)| {
                quantized_mass_for_runs(self.resolution, self.domain, self.row_runs(row), value)
                    .map_err(PredictError::InvalidInput)
            })
            .collect()
    }

    pub fn quantized_pdf(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.paired_values(values, "PDF")?;
        values
            .iter()
            .enumerate()
            .map(|(row, &value)| {
                quantized_pdf_for_runs(self.resolution, self.domain, self.row_runs(row), value)
                    .map_err(PredictError::InvalidInput)
            })
            .collect()
    }

    pub fn quantized_cdf(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.paired_values(values, "CDF")?;
        values
            .iter()
            .enumerate()
            .map(|(row, &value)| {
                quantized_cdf_for_runs(self.resolution, self.row_runs(row).iter(), value)
                    .map_err(PredictError::InvalidInput)
            })
            .collect()
    }

    pub(super) fn row_quantile(&self, row: usize, value: f64) -> Result<f64, PredictError> {
        quantized_quantile_for_runs(self.resolution, self.domain, value, || {
            Ok(self.row_runs(row).iter())
        })
        .map_err(PredictError::InvalidInput)
    }

    pub fn quantized_quantile(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.paired_values(values, "quantile")?;
        values
            .iter()
            .enumerate()
            .map(|(row, &p)| self.row_quantile(row, p))
            .collect()
    }
}

pub(crate) fn checked_pdf_segments_from_mass_segments(
    runs: impl IntoIterator<Item = (i64, i64, f64)>,
    resolution: f64,
) -> Result<Vec<(f64, f64, f64)>, String> {
    let mut physical_segments = Vec::new();
    for (low_idx, high_idx, atom_mass) in runs {
        let high_exclusive = high_idx.checked_add(1).ok_or_else(|| {
            "quantized PDF segment exceeds the i64 lattice boundary range; use quantized_mass_segments() for index-exact sparse output"
                .to_string()
        })?;
        let low = QuantizedContinuousInterval::split_boundary_from_index(low_idx, resolution);
        let high =
            QuantizedContinuousInterval::split_boundary_from_index(high_exclusive, resolution);
        let atom_count = (i128::from(high_idx) - i128::from(low_idx) + 1) as f64;
        let exact_width = atom_count * resolution;
        let represented_width = high - low;
        let density = atom_mass / resolution;
        let exact_mass = atom_count * atom_mass;
        let represented_mass = density * represented_width;
        const MAX_RELATIVE_SLOP: f64 = 1e-9;
        let boundary_scale = exact_width
            .abs()
            .max(low.abs())
            .max(high.abs())
            .max(resolution.abs())
            .max(f64::MIN_POSITIVE);
        let width_tolerance =
            (16.0 * f64::EPSILON * boundary_scale).min(MAX_RELATIVE_SLOP * exact_width.abs());
        let mass_scale = exact_mass
            .abs()
            .max((density * low).abs())
            .max((density * high).abs())
            .max(f64::MIN_POSITIVE);
        let mass_tolerance =
            (32.0 * f64::EPSILON * mass_scale).min(MAX_RELATIVE_SLOP * exact_mass.abs());
        let coherent = low.is_finite()
            && high.is_finite()
            && density.is_finite()
            && exact_width.is_finite()
            && represented_width.is_finite()
            && represented_width > 0.0
            && (represented_width - exact_width).abs() <= width_tolerance
            && represented_mass.is_finite()
            && (represented_mass - exact_mass).abs() <= mass_tolerance;
        if !coherent {
            return Err(
                "quantized PDF segment bounds or density are not coherently representable in f64 at this lattice offset; use quantized_mass_segments() for index-exact sparse output"
                    .to_string(),
            );
        }
        physical_segments.push((density, low, high));
    }
    Ok(physical_segments)
}
