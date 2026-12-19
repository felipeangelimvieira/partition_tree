//! Reference-weighted mixtures of fitted, full-input conditional laws.

use std::sync::Arc;

use crate::PTFrame;
use crate::api::PredictError;
use arrow_array::{Array, ArrayRef, Float64Array, Int64Array};
use arrow_schema::DataType;

use super::conditional::ConditionalBatch;
use super::marginal_reference::normalize_positive_weights;
use super::{ConditionalDistributions, MarginalReference};

/// Predict full-input laws at matching reference rows, then average their probabilities.
pub trait MarginalPredict {
    fn predict_marginal_with_reference(
        &self,
        x: &PTFrame,
        over: &[String],
        reference: &PTFrame,
        weights: Option<&[f64]>,
    ) -> Result<ConditionalDistributions, PredictError>;
}

impl<T: super::PredictDistribution + ?Sized> MarginalPredict for T {
    fn predict_marginal_with_reference(
        &self,
        x: &PTFrame,
        over: &[String],
        reference: &PTFrame,
        weights: Option<&[f64]>,
    ) -> Result<ConditionalDistributions, PredictError> {
        let plan = MarginalReference::new(x, over, reference, weights)?;
        let laws = self.predict_distribution(&plan.features)?;
        Ok(laws.from_normalized_groups(plan.groups, plan.query_groups))
    }
}

struct Mixtures {
    components: Arc<ConditionalDistributions>,
    groups: Arc<Vec<Vec<(usize, f64)>>>,
    rows: Vec<usize>,
}

impl ConditionalDistributions {
    /// Combine rows of this batch into mixtures and select a mixture for each output row.
    /// Each group supplies (component row, nonnegative weight) pairs.
    pub fn weighted_mixture(
        self,
        mut groups: Vec<Vec<(usize, f64)>>,
        rows: Vec<usize>,
    ) -> Result<Self, PredictError> {
        if rows.iter().any(|&row| row >= groups.len()) {
            return Err(PredictError::InvalidInput(
                "mixture group index out of bounds".into(),
            ));
        }
        for group in &mut groups {
            if group
                .iter()
                .any(|&(i, w)| i >= self.len() || !w.is_finite() || w < 0.)
            {
                return Err(PredictError::InvalidInput(
                    "invalid mixture component index or weight".into(),
                ));
            }
            group.retain(|&(_, w)| w > 0.);
            if group.is_empty() {
                return Err(PredictError::InvalidInput(
                    "mixture group requires positive weight".into(),
                ));
            }
            normalize_positive_weights(group);
        }
        Ok(self.from_normalized_groups(groups, rows))
    }

    fn from_normalized_groups(self, groups: Vec<Vec<(usize, f64)>>, rows: Vec<usize>) -> Self {
        Self::from_batch(Mixtures {
            components: Arc::new(self),
            groups: Arc::new(groups),
            rows,
        })
    }
}

impl Mixtures {
    fn group_rows(&self) -> impl Iterator<Item = &[(usize, f64)]> {
        self.rows.iter().map(|&g| self.groups[g].as_slice())
    }

    // Duplicate queries can share a large reference group. Bound the temporary
    // (outcome, component) pairs without splitting any single mixture.
    fn batches(&self) -> impl Iterator<Item = (usize, Self)> + '_ {
        let mut start = 0;
        std::iter::from_fn(move || {
            if start == self.len() {
                return None;
            }
            let mut end = start + 1;
            let mut pairs = self.groups[self.rows[start]].len();
            while end < self.len() {
                let next = self.groups[self.rows[end]].len();
                if pairs.saturating_add(next) > 8192 {
                    break;
                }
                pairs += next;
                end += 1;
            }
            let offset = start;
            start = end;
            Some((offset, self.select(self.rows[offset..end].to_vec())))
        })
    }

    fn select(&self, rows: Vec<usize>) -> Self {
        Self {
            components: self.components.clone(),
            groups: self.groups.clone(),
            rows,
        }
    }

    /// Pair each requested outcome with every component of its row's mixture.
    fn expanded(&self) -> Result<(ConditionalDistributions, Vec<usize>), PredictError> {
        let mut components = Vec::new();
        let mut rows = Vec::new();
        for (row, group) in self.group_rows().enumerate() {
            for &(i, _) in group {
                components.push(i);
                rows.push(row);
            }
        }
        Ok((self.components.take(&components)?, rows))
    }

    fn evaluate(
        &self,
        y: &PTFrame,
        evaluate: fn(&ConditionalDistributions, &PTFrame) -> Result<Vec<f64>, PredictError>,
    ) -> Result<Vec<f64>, PredictError> {
        if y.height() != self.len() {
            return Err(PredictError::InvalidInput(format!(
                "expected {} target rows",
                self.len()
            )));
        }
        if self.len() == 0 {
            return evaluate(&self.components.take(&[])?, y);
        }
        let mut values = Vec::with_capacity(self.len());
        for (start, batch) in self.batches() {
            let (components, rows) = batch.expanded()?;
            let rows = rows.into_iter().map(|row| row + start).collect::<Vec<_>>();
            let y = y
                .take(&rows)
                .map_err(|e| PredictError::InvalidInput(e.to_string()))?;
            values.extend(batch.average(&evaluate(&components, &y)?));
        }
        Ok(values)
    }

    fn average(&self, mut paired: &[f64]) -> Vec<f64> {
        self.group_rows()
            .map(|group| {
                let (values, rest) = paired.split_at(group.len());
                paired = rest;
                weighted_average(group, values.iter().copied())
            })
            .collect()
    }
}

pub(crate) fn weighted_average(group: &[(usize, f64)], values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.;
    let mut total = 0.;
    for (&(_, weight), value) in group.iter().zip(values) {
        sum += weight * value;
        total += weight;
    }
    sum / total
}

// Ordered keys let a single lower-bound search invert either i64 or f64 CDFs
// without rounding large integers, skipping atoms, or evaluating infinite midpoints.
const SIGN: u64 = 1 << 63;

fn float_key(value: f64) -> u64 {
    let bits = value.to_bits();
    if bits & SIGN == 0 { bits ^ SIGN } else { !bits }
}

fn key_float(key: u64) -> f64 {
    f64::from_bits(if key & SIGN != 0 { key ^ SIGN } else { !key })
}

impl ConditionalBatch for Mixtures {
    fn sample(&self, n: usize, rng: &mut rand::rngs::StdRng) -> Result<PTFrame, PredictError> {
        use rand::Rng;
        let mut indices = Vec::with_capacity(self.len() * n);
        for group in self.group_rows() {
            let components = super::sampling::sampler(group.iter().map(|(_, weight)| *weight))?;
            indices.extend((0..n).map(|_| group[rng.sample(&components)].0));
        }
        self.components.take(&indices)?.0.sample(1, rng)
    }

    fn category_code(&self, field: &str, label: &str) -> Result<Option<usize>, PredictError> {
        self.components.category_code(field, label)
    }
    fn probability(&self, events: &[super::events::Event]) -> Result<Vec<f64>, PredictError> {
        let probabilities = self.components.probability(events)?;
        Ok(self
            .group_rows()
            .map(|group| weighted_average(group, group.iter().map(|&(i, _)| probabilities[i])))
            .collect())
    }

    fn output_names(&self) -> Vec<&str> {
        self.components.0.output_names()
    }

    fn project(&self, indices: &[usize]) -> Result<ConditionalDistributions, PredictError> {
        Ok(ConditionalDistributions::from_batch(Self {
            components: Arc::new(self.components.0.project(indices)?),
            groups: self.groups.clone(),
            rows: self.rows.clone(),
        }))
    }

    fn len(&self) -> usize {
        self.rows.len()
    }

    fn take(&self, indices: &[usize]) -> Result<ConditionalDistributions, PredictError> {
        Ok(ConditionalDistributions::from_batch(
            self.select(indices.iter().map(|&i| self.rows[i]).collect()),
        ))
    }

    fn means(&self) -> Result<Vec<Vec<f64>>, PredictError> {
        Ok(self
            .components
            .means()?
            .into_iter()
            .map(|means| {
                let grouped: Vec<f64> = self
                    .groups
                    .iter()
                    .map(|group| weighted_average(group, group.iter().map(|&(i, _)| means[i])))
                    .collect();
                self.rows.iter().map(|&g| grouped[g]).collect()
            })
            .collect())
    }

    fn density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, ConditionalDistributions::density)
    }

    fn point_density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, ConditionalDistributions::point_density)
    }

    fn probability_mass(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, ConditionalDistributions::probability_mass)
    }

    fn cdf(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        Ok(self
            .evaluate(y, ConditionalDistributions::cdf)?
            .into_iter()
            .map(|p| p.clamp(0., 1.))
            .collect())
    }

    fn quantile(&self, p: &[f64]) -> Result<PTFrame, PredictError> {
        if p.len() != self.len() || p.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(PredictError::InvalidInput(
                "expected one probability in [0, 1] per row".into(),
            ));
        }
        let batches = self
            .batches()
            .map(|(start, batch)| batch.quantile_batch(&p[start..start + batch.len()]))
            .collect::<Result<Vec<_>, _>>()?;
        let Some(first) = batches.first() else {
            return self.components.take(&[])?.quantile(&[]);
        };
        if batches.len() == 1 {
            return Ok(first.clone());
        }
        let arrays = batches
            .iter()
            .map(|batch| batch.batch().column(0).as_ref())
            .collect::<Vec<_>>();
        let array = arrow_select::concat::concat(&arrays)
            .map_err(|error| PredictError::Numerical(error.to_string()))?;
        PTFrame::from_columns([(first.batch().schema_ref().field(0).name(), array)])
            .map_err(PredictError::InvalidInput)
    }
}

impl Mixtures {
    fn quantile_batch(&self, p: &[f64]) -> Result<PTFrame, PredictError> {
        let (components, rows) = self.expanded()?;
        let expanded_p: Vec<f64> = rows.iter().map(|&i| p[i]).collect();
        let component_q = components.quantile(&expanded_p)?;
        let field = component_q.batch().schema_ref().field(0);
        let integer = field.data_type() == &DataType::Int64;
        let keys = |q: &PTFrame| -> Result<Vec<u64>, PredictError> {
            let array = q.batch().column(0);
            let invalid =
                || PredictError::Numerical("expected finite-domain numeric quantile column".into());
            if array.null_count() != 0 {
                return Err(invalid());
            }
            if integer {
                Ok(array
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(invalid)?
                    .values()
                    .iter()
                    .map(|&v| v as u64 ^ SIGN)
                    .collect())
            } else {
                Ok(array
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(invalid)?
                    .values()
                    .iter()
                    .copied()
                    .map(float_key)
                    .collect())
            }
        };
        let quantiles = keys(&component_q)?;
        let minima = keys(&components.quantile(&vec![0.; rows.len()])?)?;
        let maxima = keys(&components.quantile(&vec![1.; rows.len()])?)?;
        let as_frame = |values: &[u64]| {
            let array: ArrayRef = if integer {
                Arc::new(Int64Array::from_iter_values(
                    values.iter().map(|v| (v ^ SIGN) as i64),
                ))
            } else {
                Arc::new(Float64Array::from_iter_values(
                    values.iter().copied().map(key_float),
                ))
            };
            PTFrame::from_columns([(field.name(), array)]).map_err(PredictError::InvalidInput)
        };

        // The component support bounds bracket the inverse, including when a
        // continuous base CDF's inverse is approximate.
        let mut start = 0;
        let mut bounds: Vec<(u64, u64)> = self
            .group_rows()
            .zip(p)
            .map(|(group, &p)| {
                let end = start + group.len();
                let range = start..end;
                start = end;
                let lo = *minima[range.clone()].iter().min().unwrap();
                let hi = *maxima[range.clone()].iter().max().unwrap();
                match p {
                    0. => (lo, lo),
                    1. => (hi, hi),
                    _ => {
                        let q = &quantiles[range];
                        (
                            lo.min(*q.iter().min().unwrap()),
                            hi.max(*q.iter().max().unwrap()),
                        )
                    }
                }
            })
            .collect();
        while bounds.iter().any(|&(lo, hi)| lo < hi) {
            let mid: Vec<_> = bounds
                .iter()
                .map(|&(lo, hi)| if lo == hi { SIGN } else { lo + (hi - lo) / 2 })
                .collect();
            let y = as_frame(&mid)?
                .take(&rows)
                .map_err(|e| PredictError::InvalidInput(e.to_string()))?;
            let cdf = self.average(&components.cdf(&y)?);
            for (((bounds, mid), cdf), p) in bounds.iter_mut().zip(mid).zip(cdf).zip(p) {
                if bounds.0 < bounds.1 {
                    if cdf >= *p {
                        bounds.1 = mid;
                    } else {
                        bounds.0 = mid + 1;
                    }
                }
            }
        }
        as_frame(&bounds.iter().map(|&(lo, _)| lo).collect::<Vec<_>>())
    }
}
