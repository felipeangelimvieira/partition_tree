//! Row-aligned queries against a fitted Flow law on its original outcome scale.
use std::sync::Arc;

use estimators::api::PredictError;
use polars::prelude::*;

use super::base_cdf::BaseCdf;
use super::predict::{continuous_density, terminal_map_mean};
use super::{PiecewiseLinearMap, QuantizedRunBatch};
use crate::conf::original_target_name;
use crate::predict::conditional::{ConditionalBatch, query_outcomes};

pub(super) struct FlowConditionalBatch {
    pub target: String,
    pub laws: FlowLaws,
}

pub(super) enum FlowLaws {
    Continuous(Arc<BaseCdf>, Vec<Arc<PiecewiseLinearMap>>),
    Quantized(QuantizedRunBatch),
}

impl ConditionalBatch for FlowConditionalBatch {
    fn len(&self) -> usize {
        match &self.laws {
            FlowLaws::Continuous(_, maps) => maps.len(),
            FlowLaws::Quantized(batch) => batch.n_rows(),
        }
    }

    fn mean(&self) -> Result<Vec<f64>, PredictError> {
        match &self.laws {
            FlowLaws::Continuous(base, maps) => Ok(maps
                .iter()
                .map(|map| terminal_map_mean(base, map))
                .collect()),
            FlowLaws::Quantized(batch) => batch.means(),
        }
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
            laws,
        }))
    }

    fn density(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        query_outcomes(&self.target, y, self.len(), true, |values| {
            match &self.laws {
                FlowLaws::Continuous(base, maps) => maps
                    .iter()
                    .zip(values)
                    .enumerate()
                    .map(|(row, (map, &y))| continuous_density(base, map, y, row))
                    .collect(),
                FlowLaws::Quantized(batch) => batch.quantized_pdf(values),
            }
        })
    }

    fn probability_mass(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        query_outcomes(&self.target, y, self.len(), true, |values| {
            match &self.laws {
                FlowLaws::Continuous(_, _) => Err(PredictError::InvalidInput(
                    "probability_mass requires atomic targets".into(),
                )),
                FlowLaws::Quantized(batch) => batch.quantized_mass(values),
            }
        })
    }

    fn cdf(&self, y: &DataFrame) -> Result<Vec<f64>, PredictError> {
        query_outcomes(&self.target, y, self.len(), false, |values| {
            match &self.laws {
                FlowLaws::Continuous(base, maps) => Ok(maps
                    .iter()
                    .zip(values)
                    .map(|(map, &y)| map.eval(base.probability(y)))
                    .collect()),
                FlowLaws::Quantized(batch) => batch.quantized_cdf(values),
            }
        })
    }

    fn quantile(&self, probabilities: &[f64]) -> Result<DataFrame, PredictError> {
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
        DataFrame::new(vec![Column::new(
            original_target_name(&self.target).into(),
            values,
        )])
        .map_err(|e| PredictError::InvalidInput(e.to_string()))
    }
}

#[cfg(test)]
mod target_names {
    use super::*;
    use crate::conf::target_name;
    use crate::flow::FlowPartitionTree;
    use estimators::api::Estimator;

    #[test]
    fn predictions_preserve_public_target_labels() {
        for (target, expected) in [
            (target_name("target"), "target"),
            ("target_price".into(), "target_price"),
        ] {
            let x = df!("score" => [0.0, 1.0]).unwrap();
            let y = DataFrame::new(vec![Column::new(target.into(), [0.0, 2.0])]).unwrap();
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
                    output.column(expected).unwrap().f64().unwrap().get(0),
                    Some(1.0)
                );
            }
        }
    }
}
