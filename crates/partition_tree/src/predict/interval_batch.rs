//! Sorted disjoint scalar PDF segments used by the skpro interval distribution.
use std::sync::Arc;

use super::PiecewiseConstantDistribution;
use estimators::api::PredictError;

type Segment = (f64, f64, f64); // density, low, high

struct Row {
    segments: Vec<Segment>,
    total_mass: f64,
}

/// A batch of physical intervals. The endpoint convention is part of the PDF,
/// while the CDF and quantile depend solely on the interval masses.
pub struct IntervalBatch {
    rows: Vec<Arc<Row>>,
    right_at_cut: bool,
}

impl Row {
    fn new(
        mut segments: Vec<Segment>,
        sum_overlapping_cells: bool,
    ) -> Result<Arc<Self>, PredictError> {
        segments.sort_by(|a, b| a.1.total_cmp(&b.1));
        if segments.windows(2).any(|pair| pair[0].2 > pair[1].1) {
            if !sum_overlapping_cells {
                return Err(PredictError::InvalidInput(
                    "scalar PDF intervals overlap".into(),
                ));
            }
            // Omitting a split feature can project distinct leaves onto the same target interval.
            segments = crate::PartitionForest::merge_segments_for_sample_with_tolerance(
                &segments, 1.0, 0.0,
            );
        }
        let total_mass = segments.iter().map(|(h, a, b)| h * (b - a)).sum();
        Ok(Arc::new(Self {
            segments,
            total_mass,
        }))
    }

    fn density(&self, x: f64, right_at_cut: bool) -> f64 {
        let n = self.segments.len();
        self.segments
            .iter()
            .enumerate()
            .find(|(i, (_, a, b))| {
                x >= *a && (x < *b || (x == *b && (!right_at_cut || *i + 1 == n)))
            })
            .filter(|_| self.total_mass > 0.)
            .map_or(0., |(_, seg)| seg.0 / self.total_mass)
    }

    fn cdf(&self, x: f64) -> f64 {
        if self.total_mass <= 0. {
            return 0.;
        }
        self.segments
            .iter()
            .map(|(h, a, b)| {
                let width = if x <= *a {
                    0.
                } else if x >= *b {
                    b - a
                } else {
                    x - a
                };
                h * width
            })
            .sum::<f64>()
            / self.total_mass
    }

    fn quantile(&self, p: f64) -> f64 {
        if self.segments.is_empty() || self.total_mass <= 0. {
            return f64::NAN;
        }
        if p <= 0. {
            return self.segments[0].1;
        }
        if p < 1. {
            let mut cumulative = 0.;
            for &(height, low, high) in &self.segments {
                let mass = height * (high - low) / self.total_mass;
                if mass > 0.0 && cumulative + mass >= p {
                    let offset = (p - cumulative) * self.total_mass / height;
                    return (low + offset).clamp(low, high);
                }
                cumulative += mass;
            }
        }
        self.segments.last().unwrap().2
    }
}

impl IntervalBatch {
    pub fn from_distributions(
        laws: Vec<PiecewiseConstantDistribution>,
        right_at_cut: bool,
    ) -> Result<Self, PredictError> {
        let rows = laws
            .into_iter()
            .map(|law| {
                Row::new(
                    law.checked_pdf_segments()
                        .map_err(PredictError::InvalidInput)?,
                    true,
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { rows, right_at_cut })
    }

    /// Reuse the ordinary forest's physical, disjoint mixture intervals.
    pub fn from_merged(
        (heights, lows, highs, offsets): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>),
    ) -> Result<Self, PredictError> {
        if heights.len() != lows.len()
            || lows.len() != highs.len()
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&heights.len())
            || offsets.windows(2).any(|p| p[0] > p[1])
        {
            return Err(PredictError::InvalidInput(
                "invalid merged interval bounds".into(),
            ));
        }
        let rows = offsets
            .windows(2)
            .map(|p| {
                Row::new(
                    (p[0]..p[1])
                        .map(|i| (heights[i], lows[i], highs[i]))
                        .collect(),
                    false,
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            rows,
            right_at_cut: false,
        })
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    pub fn right_at_cut(&self) -> bool {
        self.right_at_cut
    }
    pub fn segments(&self) -> Vec<Vec<Segment>> {
        self.rows.iter().map(|r| r.segments.clone()).collect()
    }
    pub fn take(&self, indices: &[usize]) -> Result<Self, PredictError> {
        let rows = indices
            .iter()
            .map(|&i| {
                self.rows.get(i).cloned().ok_or_else(|| {
                    PredictError::InvalidInput("interval row index out of range".into())
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            rows,
            right_at_cut: self.right_at_cut,
        })
    }
    fn evaluate(
        &self,
        values: &[f64],
        eval: impl Fn(&Row, f64) -> f64,
    ) -> Result<Vec<f64>, PredictError> {
        if values.len() != self.len() {
            return Err(PredictError::InvalidInput(
                "expected one value per interval distribution".into(),
            ));
        }
        Ok(self
            .rows
            .iter()
            .zip(values)
            .map(|(r, &v)| eval(r, v))
            .collect())
    }
    pub fn density(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.evaluate(values, |r, x| r.density(x, self.right_at_cut))
    }
    pub fn cdf(&self, values: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.evaluate(values, Row::cdf)
    }
    pub fn quantile(&self, probs: &[f64]) -> Result<Vec<f64>, PredictError> {
        self.evaluate(probs, Row::quantile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conf::target_name;
    use crate::{predict::ConditionedCell, rule::DynRule, rules::ContinuousInterval};
    use std::collections::HashMap;

    #[test]
    fn intervals_sum_overlapping_reachable_target_cells() {
        let cell = |low, high| {
            let rule: Box<dyn DynRule> = Box::new(ContinuousInterval::new(
                low,
                high,
                true,
                true,
                Some((0., 3.)),
                true,
            ));
            ConditionedCell::new(
                HashMap::from([(target_name("y").as_str().into(), rule)]),
                1.,
            )
        };
        let law = PiecewiseConstantDistribution::from_cells(vec![cell(0., 2.), cell(1., 3.)]);
        let batch = IntervalBatch::from_distributions(vec![law], false).unwrap();
        assert_eq!(batch.density(&[1.5]).unwrap(), [0.5]);
        assert_eq!(batch.cdf(&[2.]).unwrap(), [0.75]);
        assert_eq!(batch.quantile(&[0.5]).unwrap(), [1.5]);
    }

    #[test]
    fn quantile_crosses_a_gap_immediately_after_its_left_mass() {
        let row = Row::new(vec![(0.5, 0.0, 1.0), (0.5, 3.0, 4.0)], false).unwrap();
        assert_eq!(row.quantile(0.5), 1.0);
        assert_eq!(row.quantile(f64::from_bits(0.5_f64.to_bits() + 1)), 3.0);
    }
}
