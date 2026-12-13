use serde::{Deserialize, Serialize};

use crate::dataset_view::{LogicalDType, QuantizedContinuousSpec};
use crate::dtype_plugin::quantized_continuous::{
    MAX_EXACT_QUANTIZED_DOMAIN_SPAN, expand_quantized_target_bounds,
};
use crate::flow::base_cdf::BaseCdf;
use crate::flow::interval_state::ProjectedObservation;
use crate::rules::QuantizedContinuousInterval;

pub(super) const QUANTIZED_FLOW_OUTSIDE_FITTED_DOMAIN_ERROR: &str =
    "quantized Flow target value lies outside fitted domain";

/// The initial outcome transform for a Flow partition tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FlowOutcomeBase {
    Continuous(BaseCdf),
    Quantized(QuantizedFlowBase),
}

impl FlowOutcomeBase {
    pub(super) fn logical_dtype(&self) -> LogicalDType {
        match self {
            Self::Continuous(_) => LogicalDType::Continuous,
            Self::Quantized(base) => LogicalDType::QuantizedContinuous(base.spec),
        }
    }
}

/// A uniform CDF over every lattice bin in a fitted quantized target domain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuantizedFlowBase {
    spec: QuantizedContinuousSpec,
    domain_idx: (i64, i64),
}

impl QuantizedFlowBase {
    pub(super) fn from_uniform_domain(
        resolution: f64,
        domain_idx: (i64, i64),
    ) -> Result<Self, String> {
        let spec = QuantizedContinuousSpec::new(resolution)?;
        physical_domain(spec, domain_idx)?;
        Ok(Self { spec, domain_idx })
    }

    pub(super) fn fit(
        values: &[f64],
        spec: QuantizedContinuousSpec,
        expansion: f64,
    ) -> Result<Self, String> {
        let (&first, rest) = values
            .split_first()
            .ok_or_else(|| "cannot fit quantized Flow base without observations".to_string())?;
        let first = spec.quantize_value(first)?;
        let (mut observed_min, mut observed_max) = (first, first);
        for &value in rest {
            let index = spec.quantize_value(value)?;
            observed_min = observed_min.min(index);
            observed_max = observed_max.max(index);
        }
        let domain_idx = expand_quantized_target_bounds(
            observed_min,
            observed_max,
            spec.resolution(),
            expansion,
        );
        physical_domain(spec, domain_idx)?;
        Ok(Self { spec, domain_idx })
    }

    pub(super) fn project(&self, value: f64) -> Result<ProjectedObservation, String> {
        let index = self.spec.quantize_value(value)?;
        let (low, high) = self.domain_idx;
        if index < low || index > high {
            return Err(QUANTIZED_FLOW_OUTSIDE_FITTED_DOMAIN_ERROR.to_string());
        }
        let count = checked_domain_span(self.domain_idx)? as f64;
        let offset = (i128::from(index) - i128::from(low)) as f64;
        ProjectedObservation::new(offset / count, (offset + 1.0) / count)
    }

    pub(super) fn query_edges(&self, value: f64) -> Result<(f64, f64), String> {
        let Ok(index) = self.spec.quantize_value(value) else {
            return Ok((0.0, 0.0));
        };
        let (low, high) = self.domain_indices();
        if index < low || index > high {
            return Ok((0.0, 0.0));
        }
        let offset = (i128::from(index) - i128::from(low)) as usize;
        Ok((self.cdf_edge(offset)?, self.cdf_edge(offset + 1)?))
    }

    pub(super) fn n_bins(&self) -> usize {
        checked_domain_span(self.domain_indices())
            .expect("fitted quantized Flow base must have a bounded domain")
    }

    pub(super) fn cdf_edge(&self, offset: usize) -> Result<f64, String> {
        let n_bins = self.n_bins();
        if offset > n_bins {
            return Err(format!(
                "quantized Flow CDF edge offset {offset} exceeds {n_bins} bins"
            ));
        }
        Ok(offset as f64 / n_bins as f64)
    }

    pub(super) fn representative_at_offset(&self, offset: usize) -> Result<f64, String> {
        let n_bins = self.n_bins();
        if offset >= n_bins {
            return Err(format!(
                "quantized Flow representative offset {offset} exceeds {} bins",
                n_bins.saturating_sub(1)
            ));
        }
        let index = i128::from(self.domain_idx.0) + offset as i128;
        let value = index as f64 * self.resolution();
        if value.is_finite() {
            Ok(value)
        } else {
            Err(format!(
                "quantized Flow representative is non-finite at offset {offset}"
            ))
        }
    }

    pub(super) fn resolution(&self) -> f64 {
        self.spec.resolution()
    }

    pub(super) fn domain_indices(&self) -> (i64, i64) {
        self.domain_idx
    }

    pub(super) fn physical_domain(&self) -> Result<(f64, f64), String> {
        physical_domain(self.spec, self.domain_idx)
    }
}

fn checked_domain_span(domain_idx: (i64, i64)) -> Result<usize, String> {
    let high_exclusive = domain_idx
        .1
        .checked_add(1)
        .ok_or_else(|| "unbounded quantized Flow target domain".to_string())?;
    let span = i128::from(high_exclusive) - i128::from(domain_idx.0);
    if span <= 0 {
        return Err("quantized Flow target domain is empty".to_string());
    }
    if span > MAX_EXACT_QUANTIZED_DOMAIN_SPAN {
        return Err(
            "quantized Flow target domain spans too many lattice bins for distinct unit-space boundaries"
                .to_string(),
        );
    }
    usize::try_from(span)
        .map_err(|_| "quantized Flow target domain span is not representable".to_string())
}

fn physical_domain(
    spec: QuantizedContinuousSpec,
    domain_idx: (i64, i64),
) -> Result<(f64, f64), String> {
    checked_domain_span(domain_idx)?;
    let high_exclusive = domain_idx
        .1
        .checked_add(1)
        .ok_or_else(|| "unbounded quantized Flow target domain".to_string())?;
    let low =
        QuantizedContinuousInterval::split_boundary_from_index(domain_idx.0, spec.resolution());
    let high =
        QuantizedContinuousInterval::split_boundary_from_index(high_exclusive, spec.resolution());
    let width = high - low;
    if !low.is_finite() || !high.is_finite() || !width.is_finite() || width <= 0.0 {
        return Err(
            "quantized Flow target domain is not representable as a finite non-empty physical interval with finite positive width"
                .to_string(),
        );
    }
    Ok((low, high))
}

#[cfg(test)]
mod tests {
    use super::{QuantizedContinuousSpec, QuantizedFlowBase, expand_quantized_target_bounds};

    #[test]
    fn quantized_base_embeds_every_domain_bin_with_equal_width() {
        let spec = QuantizedContinuousSpec::new(0.5).unwrap();
        let base = QuantizedFlowBase::fit(&[-0.5, 0.5], spec, 0.0).unwrap();
        assert_eq!(base.domain_indices(), (-1, 1));
        assert_eq!(base.n_bins(), 3);

        let unseen = base.project(0.0).unwrap();
        assert!((unseen.left() - 1.0 / 3.0).abs() < 1e-12);
        assert!((unseen.right() - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn quantized_base_expansion_matches_target_domain_expansion() {
        let spec = QuantizedContinuousSpec::new(0.5).unwrap();
        let expansion = 2.0;
        let base = QuantizedFlowBase::fit(&[-0.5, 0.5], spec, expansion).unwrap();

        assert_eq!(
            base.domain_indices(),
            expand_quantized_target_bounds(-1, 1, 0.5, expansion)
        );
    }

    #[test]
    fn quantized_base_rejects_values_outside_fitted_domain() {
        let spec = QuantizedContinuousSpec::new(0.5).unwrap();
        let base = QuantizedFlowBase::fit(&[-0.5, 0.5], spec, 0.0).unwrap();

        assert!(base.project(-1.0).is_err());
        assert!(base.project(1.0).is_err());
    }

    #[test]
    fn quantized_base_rejects_high_index_without_exclusive_boundary() {
        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        let base = QuantizedFlowBase {
            spec,
            domain_idx: (i64::MAX, i64::MAX),
        };

        assert_eq!(
            base.physical_domain(),
            Err("unbounded quantized Flow target domain".to_string())
        );
    }

    #[test]
    fn quantized_base_rejects_nonrepresentable_physical_edges() {
        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        let base = QuantizedFlowBase {
            spec,
            domain_idx: (i64::MAX - 1, i64::MAX - 1),
        };

        assert!(
            base.physical_domain()
                .unwrap_err()
                .contains("not representable")
        );
    }

    #[test]
    fn quantized_base_rejects_domains_wider_than_exact_unit_boundaries() {
        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        let error =
            QuantizedFlowBase::fit(&[-((1_i64 << 52) as f64), (1_i64 << 52) as f64], spec, 0.0)
                .unwrap_err();

        assert_eq!(
            error,
            "quantized Flow target domain spans too many lattice bins for distinct unit-space boundaries"
        );
    }

    #[test]
    fn quantized_uniform_base_exposes_bounded_edges_and_representatives() {
        let spec = QuantizedContinuousSpec::new(0.5).unwrap();
        let base = QuantizedFlowBase::fit(&[-0.5, 0.5], spec, 0.0).unwrap();
        let n_bins = base.n_bins();

        assert_eq!(base.cdf_edge(0).unwrap(), 0.0);
        assert_eq!(base.cdf_edge(n_bins).unwrap(), 1.0);
        assert_eq!(
            base.representative_at_offset(0).unwrap(),
            base.domain_indices().0 as f64 * base.resolution()
        );
        assert_eq!(
            base.representative_at_offset(n_bins - 1).unwrap(),
            base.domain_indices().1 as f64 * base.resolution()
        );
        assert!(base.cdf_edge(n_bins + 1).is_err());
        assert!(base.representative_at_offset(n_bins).is_err());

        let edges = (0..=n_bins)
            .map(|offset| base.cdf_edge(offset).unwrap())
            .collect::<Vec<_>>();
        assert!(
            edges
                .iter()
                .all(|edge| edge.is_finite() && (0.0..=1.0).contains(edge))
        );
        assert!(edges.windows(2).all(|window| window[0] <= window[1]));
    }
}
