//! Validation criteria for conditional distributions.
//!
//! Both families select a retained prefix by minimizing a mean validation
//! loss. `Nll` is in transformed-space log-loss units; `Mae` and `Crps` are in
//! original target units.

use serde::{Deserialize, Serialize};

/// Resolve the fractional holdout for a fit, after accounting for explicit data.
pub(crate) fn holdout_fraction(
    fraction: Option<f64>,
    patience: Option<usize>,
    explicit: bool,
    upper_bound: f64,
) -> Result<f64, String> {
    if patience == Some(0) {
        return Err("early_stopping_rounds must be positive".into());
    }
    if explicit {
        return Ok(0.0);
    }
    let fraction = fraction.unwrap_or(if patience.is_some() { 0.15 } else { 0.0 });
    if !(0.0..upper_bound).contains(&fraction) {
        return Err(format!(
            "validation_fraction must be finite and lie in [0, {upper_bound})"
        ));
    }
    if fraction == 0.0 && patience.is_some() {
        return Err(
            "early_stopping_rounds requires validation data or a positive validation_fraction"
                .into(),
        );
    }
    Ok(fraction)
}

/// Criterion used to select a retained prefix during early stopping.
///
/// The variant order is a bincode discriminant in serialized Flow payloads.
/// Do not reorder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValidationCriterion {
    /// Cumulative mean negative log likelihood in the transformed unit space.
    #[default]
    Nll,
    /// Ten-midpoint quantile approximation to mean CRPS in target units.
    Crps,
    /// Exact mean absolute error of the predictive median in target units.
    Mae,
}

impl ValidationCriterion {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nll => "nll",
            Self::Crps => "crps",
            Self::Mae => "mae",
        }
    }

    /// Parse a public criterion string. Shared by every binding so the
    /// accepted set and the error text cannot drift between estimators.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "nll" => Ok(Self::Nll),
            "mae" => Ok(Self::Mae),
            "crps" => Ok(Self::Crps),
            other => Err(format!(
                "validation_criterion must be 'nll', 'mae', or 'crps', got '{other}'"
            )),
        }
    }

    /// True for the criteria scored from predictive quantiles in target units.
    pub fn is_quantile_scored(self) -> bool {
        matches!(self, Self::Mae | Self::Crps)
    }
}

/// Fixed midpoint levels `tau_j = (j - 1/2) / 10`.
///
/// The grid uses interior quantiles for both bounded and unbounded laws.
pub const CRPS_QUANTILE_LEVELS: [f64; 10] =
    [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95];

pub(crate) fn pinball(tau: f64, residual: f64) -> Result<f64, String> {
    if !tau.is_finite() || !(0.0..=1.0).contains(&tau) || !residual.is_finite() {
        return Err("pinball inputs must be finite and probability-valid".to_string());
    }
    let value = if residual >= 0.0 {
        tau * residual
    } else {
        (tau - 1.0) * residual
    };
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err("pinball loss is non-finite or negative".to_string())
    }
}

/// Midpoint-rule approximation to CRPS from the ten fixed-level quantiles.
///
/// This is an approximation, not exact CRPS.
pub(crate) fn crps10_from_quantiles(
    observation: f64,
    quantiles: &[f64; 10],
) -> Result<f64, String> {
    let sum =
        CRPS_QUANTILE_LEVELS
            .iter()
            .zip(quantiles)
            .try_fold(0.0, |sum, (&tau, &quantile)| {
                let residual = observation - quantile;
                let term = pinball(tau, residual)?;
                let next = sum + term;
                next.is_finite()
                    .then_some(next)
                    .ok_or_else(|| "CRPS10 pinball sum is non-finite".to_string())
            })?;
    Ok(0.2 * sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn criterion_strings_round_trip() {
        for (text, criterion) in [
            ("nll", ValidationCriterion::Nll),
            ("crps", ValidationCriterion::Crps),
            ("mae", ValidationCriterion::Mae),
        ] {
            assert_eq!(ValidationCriterion::parse(text).unwrap(), criterion);
            assert_eq!(criterion.as_str(), text);
        }
        let message = ValidationCriterion::parse("bogus").unwrap_err();
        assert!(message.contains("'nll'"), "{message}");
        assert!(message.contains("'mae'"), "{message}");
        assert!(message.contains("'crps'"), "{message}");
    }

    #[test]
    fn criterion_bincode_discriminants_are_pinned() {
        // Flow payloads already on disk encode these positions. Reordering the
        // variants silently reinterprets a stored criterion.
        for (criterion, expected_first_byte) in [
            (ValidationCriterion::Nll, 0u8),
            (ValidationCriterion::Crps, 1u8),
            (ValidationCriterion::Mae, 2u8),
        ] {
            let bytes = bincode::serialize(&criterion).unwrap();
            assert_eq!(bytes[0], expected_first_byte, "{criterion:?}");
        }
    }

    #[test]
    fn crps_levels_and_pinball_factor_are_fixed() {
        assert_eq!(
            CRPS_QUANTILE_LEVELS,
            [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        );
        // y = 4, every quantile = 2, so every residual is +2 and the pinball
        // term is tau * 2. Sum of taus is 5, so the sum is 10 and CRPS10 is 2.
        let expected = 0.2
            * CRPS_QUANTILE_LEVELS
                .iter()
                .map(|&tau| tau * 2.0)
                .sum::<f64>();
        assert_eq!(crps10_from_quantiles(4.0, &[2.0; 10]).unwrap(), expected);
        assert!((expected - 2.0).abs() < 1e-15);
    }

    #[test]
    fn pinball_rejects_non_finite_inputs() {
        assert!(pinball(0.5, f64::NAN).is_err());
        assert!(pinball(f64::INFINITY, 1.0).is_err());
        assert!(pinball(1.5, 1.0).is_err());
        assert!(crps10_from_quantiles(f64::NAN, &[0.0; 10]).is_err());
    }
}
