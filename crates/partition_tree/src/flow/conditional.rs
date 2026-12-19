//! Row-aligned queries against a fitted Flow law on its original outcome scale.
use std::sync::Arc;

use crate::PTFrame;
use crate::api::PredictError;
use arrow_array::{ArrayRef, Float64Array};

use super::base_cdf::BaseCdf;
use super::predict::{continuous_density, terminal_map_mean};
use super::{PiecewiseLinearMap, QuantizedRunBatch};
use crate::conf::original_target_name;
use crate::dataset_view::LogicalDType;
use crate::predict::conditional::{ConditionalBatch, is_grid_point, query_outcomes};

pub(super) struct FlowConditionalBatch {
    pub target: String,
    pub dtype: LogicalDType,
    pub laws: FlowLaws,
}

pub(super) enum FlowLaws {
    Continuous(Arc<BaseCdf>, Vec<Arc<PiecewiseLinearMap>>),
    Quantized(QuantizedRunBatch),
}

impl ConditionalBatch for FlowConditionalBatch {
    fn sample(&self, n: usize, rng: &mut rand::rngs::StdRng) -> Result<PTFrame, PredictError> {
        use rand::Rng;
        let mut values = Vec::with_capacity(self.len() * n);
        for row in 0..self.len() {
            for _ in 0..n {
                let p = rng.random::<f64>();
                values.push(match &self.laws {
                    FlowLaws::Continuous(base, maps) => base.inverse(maps[row].invert(p)),
                    FlowLaws::Quantized(batch) => batch.as_view().row_quantile(row, p)?,
                });
            }
        }
        PTFrame::from_columns([(
            original_target_name(&self.target),
            Arc::new(Float64Array::from(values)) as ArrayRef,
        )])
        .map_err(PredictError::InvalidInput)
    }

    fn category_code(&self, field: &str, _label: &str) -> Result<Option<usize>, PredictError> {
        if field == self.target || field == original_target_name(&self.target) {
            Ok(None)
        } else {
            Err(PredictError::InvalidInput(format!(
                "unknown output '{field}'"
            )))
        }
    }
    fn probability(
        &self,
        events: &[crate::predict::events::Event],
    ) -> Result<Vec<f64>, PredictError> {
        use crate::predict::events::EventOperator;
        let mut low = f64::NEG_INFINITY;
        let mut high = f64::INFINITY;
        let mut empty = false;
        for event in events {
            if event.field != self.target && event.field != original_target_name(&self.target) {
                return Err(PredictError::InvalidInput(format!(
                    "unknown output '{}'",
                    event.field
                )));
            }
            let value = match event.value {
                crate::rule::DynValue::Continuous(v) => v,
                crate::rule::DynValue::Integer(v) => v as f64,
                _ => {
                    return Err(PredictError::InvalidInput(
                        "Flow event requires numeric operands".into(),
                    ));
                }
            };
            if value.is_nan() {
                return Err(PredictError::InvalidInput("event operand is NaN".into()));
            }
            match event.operator {
                EventOperator::Equal => empty = true,
                EventOperator::Less | EventOperator::LessEqual => high = high.min(value),
                EventOperator::Greater | EventOperator::GreaterEqual => low = low.max(value),
            }
        }
        match &self.laws {
            FlowLaws::Continuous(base, maps) => Ok(maps
                .iter()
                .map(|map| {
                    if empty || low >= high {
                        0.
                    } else {
                        map.interval_mass(base.probability(low), base.probability(high))
                    }
                })
                .collect()),
            FlowLaws::Quantized(batch) => (0..batch.n_rows())
                .map(|row| {
                    let mut sum = 0.;
                    let mut total = 0.;
                    let constraints: Vec<_> = events.iter().collect();
                    for i in batch.row_offsets()[row]..batch.row_offsets()[row + 1] {
                        let rule = crate::rules::QuantizedContinuousInterval::new(
                            batch.low_indices()[i],
                            batch.high_indices()[i],
                            batch.resolution(),
                            None,
                            false,
                        );
                        let mass = batch.atom_masses()[i]
                            * (i128::from(batch.high_indices()[i])
                                - i128::from(batch.low_indices()[i])
                                + 1) as f64;
                        sum += mass * crate::predict::events::rule_fraction(&rule, &constraints)?;
                        total += mass;
                    }
                    Ok(sum / total)
                })
                .collect(),
        }
    }

    fn output_names(&self) -> Vec<&str> {
        vec![original_target_name(&self.target)]
    }

    fn project(&self, _indices: &[usize]) -> Result<crate::ConditionalDistributions, PredictError> {
        self.take(&(0..self.len()).collect::<Vec<_>>())
    }

    fn len(&self) -> usize {
        match &self.laws {
            FlowLaws::Continuous(_, maps) => maps.len(),
            FlowLaws::Quantized(batch) => batch.n_rows(),
        }
    }

    fn means(&self) -> Result<Vec<Vec<f64>>, PredictError> {
        let values = match &self.laws {
            FlowLaws::Continuous(base, maps) => maps
                .iter()
                .map(|map| terminal_map_mean(base, map))
                .collect(),
            FlowLaws::Quantized(batch) => batch.means()?,
        };
        Ok(vec![values])
    }

    fn take(&self, indices: &[usize]) -> Result<crate::ConditionalDistributions, PredictError> {
        let laws = match &self.laws {
            FlowLaws::Continuous(base, maps) => FlowLaws::Continuous(
                Arc::clone(base),
                indices.iter().map(|&i| Arc::clone(&maps[i])).collect(),
            ),
            FlowLaws::Quantized(batch) => FlowLaws::Quantized(batch.take(indices)?),
        };
        Ok(crate::ConditionalDistributions::from_batch(Self {
            target: self.target.clone(),
            dtype: self.dtype,
            laws,
        }))
    }

    fn density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        query_outcomes(
            &self.target,
            self.dtype,
            y,
            self.len(),
            true,
            |values| match &self.laws {
                FlowLaws::Continuous(base, maps) => maps
                    .iter()
                    .zip(values)
                    .enumerate()
                    .map(|(row, (map, &y))| continuous_density(base, map, y, row))
                    .collect(),
                FlowLaws::Quantized(batch) => batch.quantized_pdf(values),
            },
        )
    }

    fn point_density(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        let FlowLaws::Quantized(batch) = &self.laws else {
            return self.density(y);
        };
        let LogicalDType::QuantizedContinuous(spec) = self.dtype else {
            unreachable!()
        };
        query_outcomes(&self.target, self.dtype, y, self.len(), true, |values| {
            let mut masses = batch.quantized_mass(values)?;
            for (&value, mass) in values.iter().zip(&mut masses) {
                if !is_grid_point(spec, value) {
                    *mass = 0.;
                }
            }
            Ok(masses)
        })
    }

    fn probability_mass(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        query_outcomes(
            &self.target,
            self.dtype,
            y,
            self.len(),
            true,
            |values| match &self.laws {
                FlowLaws::Continuous(_, _) => Err(PredictError::InvalidInput(
                    "probability_mass requires atomic targets".into(),
                )),
                FlowLaws::Quantized(batch) => batch.quantized_mass(values),
            },
        )
    }

    fn cdf(&self, y: &PTFrame) -> Result<Vec<f64>, PredictError> {
        query_outcomes(
            &self.target,
            self.dtype,
            y,
            self.len(),
            false,
            |values| match &self.laws {
                FlowLaws::Continuous(base, maps) => Ok(maps
                    .iter()
                    .zip(values)
                    .map(|(map, &y)| map.eval(base.probability(y)))
                    .collect()),
                FlowLaws::Quantized(batch) => batch.quantized_cdf(values),
            },
        )
    }

    fn quantile(&self, probabilities: &[f64]) -> Result<PTFrame, PredictError> {
        if probabilities.len() != self.len()
            || probabilities.iter().any(|p| !(0.0..=1.0).contains(p))
        {
            return Err(PredictError::InvalidInput(
                "expected one probability in [0, 1] per row".into(),
            ));
        }
        let values = match &self.laws {
            FlowLaws::Continuous(base, maps) => maps
                .iter()
                .zip(probabilities)
                .map(|(map, &p)| base.inverse(map.invert(p)))
                .collect(),
            FlowLaws::Quantized(batch) => batch.quantized_quantile(probabilities)?,
        };
        PTFrame::from_columns([(
            original_target_name(&self.target),
            Arc::new(Float64Array::from(values)) as ArrayRef,
        )])
        .map_err(|e| PredictError::InvalidInput(e.to_string()))
    }
}

#[cfg(test)]
mod target_names {
    use crate::PredictDistribution;
    use crate::flow::test_frame::floats;
    use arrow_array::cast::AsArray;

    use super::*;
    use crate::conf::target_name;
    use crate::flow::FlowPartitionTree;

    #[test]
    fn predictions_preserve_public_target_labels() {
        for (target, expected) in [
            (target_name("target"), "target"),
            ("target_price".into(), "target_price"),
        ] {
            let x = PTFrame::from_columns([("score", floats([0.0, 1.0]))]).unwrap();
            let y = PTFrame::from_columns([(target, floats([0.0, 2.0]))]).unwrap();
            let mut model = FlowPartitionTree {
                n_rounds: 1,
                n_members: 1,
                n_exhaustive_members: 1,
                max_leaves: 1,
                boundaries_expansion_factor: 0.0,
                validation_fraction: None,
                early_stopping_rounds: None,
                ..Default::default()
            };
            model.fit_frames(&x, &y).unwrap();
            let mean = model.predict(&x).unwrap();
            let quantile = model
                .predict_distribution(&x)
                .unwrap()
                .quantile(&[0.5, 0.5])
                .unwrap();
            for output in [mean, quantile] {
                assert_eq!(
                    output
                        .batch()
                        .column_by_name(expected)
                        .unwrap()
                        .as_primitive::<arrow_array::types::Float64Type>()
                        .value(0),
                    1.0
                );
            }
        }
    }
}
