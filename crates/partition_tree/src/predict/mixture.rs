//! Reference-weighted mixtures of fitted, full-input conditional laws.

use std::sync::Arc;

use estimators::api::PredictError;
use polars::prelude::*;

use super::conditional::ConditionalBatch;
use super::marginal_reference::normalize_positive_weights;
use super::{ConditionalDistributions, MarginalReference};

/// Predict full-input laws at matching reference rows, then average their probabilities.
pub trait MarginalPredict {
    fn predict_marginal_with_reference(
        &self,
        x: &DataFrame,
        over: &[String],
        reference: &DataFrame,
        weights: Option<&[f64]>,
    ) -> Result<ConditionalDistributions, PredictError>;
}

macro_rules! marginal_predict {
    ($($model:ty),+) => {$(
        impl MarginalPredict for $model {
            fn predict_marginal_with_reference(
                &self, x: &DataFrame, over: &[String], reference: &DataFrame, weights: Option<&[f64]>,
            ) -> Result<ConditionalDistributions, PredictError> {
                let plan = MarginalReference::new(x, over, reference, weights)?;
                let laws = self.predict_distribution(&plan.features)?;
                Ok(laws.from_normalized_groups(plan.groups, plan.query_groups))
            }
        }
    )+};
}

marginal_predict!(
    crate::PartitionTree,
    crate::PartitionForest,
    crate::BalancingPartitionTree,
    crate::BalancingPartitionForest,
    crate::FlowPartitionTree
);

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
    fn expanded(&self) -> Result<(ConditionalDistributions, IdxCa), PredictError> {
        let mut components = Vec::new();
        let mut rows = Vec::new();
        for (row, group) in self.group_rows().enumerate() {
            let row = IdxSize::try_from(row)
                .map_err(|_| PredictError::InvalidInput("too many mixture rows".into()))?;
            for &(i, _) in group {
                components.push(i);
                rows.push(row);
            }
        }
        Ok((
            self.components.take(&components)?,
            IdxCa::from_vec("".into(), rows),
        ))
    }

    fn evaluate(
        &self,
        y: &DataFrame,
        evaluate: fn(&ConditionalDistributions, &DataFrame) -> Result<Vec<f64>, PredictError>,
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
            let y = y
                .slice(start as i64, batch.len())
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
    fn len(&self) -> usize {
        self.rows.len()
    }

    fn take(&self, indices: &[usize]) -> Result<ConditionalDistributions, PredictError> {
        Ok(ConditionalDistributions::from_batch(
            self.select(indices.iter().map(|&i| self.rows[i]).collect()),
        ))
    }

    fn mean(&self) -> Result<Vec<f64>, PredictError> {
        let means = self.components.mean()?;
        let grouped: Vec<f64> = self
            .groups
            .iter()
            .map(|group| weighted_average(group, group.iter().map(|&(i, _)| means[i])))
            .collect();
        Ok(self.rows.iter().map(|&g| grouped[g]).collect())
    }

    fn density(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, ConditionalDistributions::density)
    }

    fn probability_mass(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        self.evaluate(y, ConditionalDistributions::probability_mass)
    }

    fn cdf(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        Ok(self
            .evaluate(y, ConditionalDistributions::cdf)?
            .into_iter()
            .map(|p| p.clamp(0., 1.))
            .collect())
    }

    fn quantile(&self, p: &[f64]) -> Result<DataFrame, PredictError> {
        if p.len() != self.len() || p.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(PredictError::InvalidInput(
                "expected one probability in [0, 1] per row".into(),
            ));
        }
        let mut batches = self
            .batches()
            .map(|(start, batch)| batch.quantile_batch(&p[start..start + batch.len()]));
        let Some(first) = batches.next() else {
            return self.components.take(&[])?.quantile(&[]);
        };
        let mut result = first?;
        for frame in batches {
            result
                .vstack_mut(&frame?)
                .map_err(|e| PredictError::InvalidInput(e.to_string()))?;
        }
        Ok(result)
    }
}

impl Mixtures {
    fn quantile_batch(&self, p: &[f64]) -> Result<DataFrame, PredictError> {
        let (components, rows) = self.expanded()?;
        let expanded_p: Vec<f64> = rows.into_no_null_iter().map(|i| p[i as usize]).collect();
        let component_q = components.quantile(&expanded_p)?;
        let column = &component_q.get_columns()[0];
        let integer = column.dtype() == &DataType::Int64;
        let keys = |q: &DataFrame| -> Result<Vec<u64>, PredictError> {
            let c = &q.get_columns()[0];
            if integer {
                Ok(c.i64()
                    .map_err(|e| PredictError::Numerical(e.to_string()))?
                    .into_no_null_iter()
                    .map(|v| v as u64 ^ SIGN)
                    .collect())
            } else {
                Ok(c.f64()
                    .map_err(|e| PredictError::Numerical(e.to_string()))?
                    .into_no_null_iter()
                    .map(float_key)
                    .collect())
            }
        };
        let quantiles = keys(&component_q)?;
        let minima = keys(&components.quantile(&vec![0.; rows.len()])?)?;
        let maxima = keys(&components.quantile(&vec![1.; rows.len()])?)?;
        let as_frame = |values: &[u64]| {
            let column = if integer {
                Column::new(
                    column.name().clone(),
                    values.iter().map(|v| (v ^ SIGN) as i64).collect::<Vec<_>>(),
                )
            } else {
                Column::new(
                    column.name().clone(),
                    values.iter().copied().map(key_float).collect::<Vec<_>>(),
                )
            };
            DataFrame::new(vec![column]).map_err(|e| PredictError::InvalidInput(e.to_string()))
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
