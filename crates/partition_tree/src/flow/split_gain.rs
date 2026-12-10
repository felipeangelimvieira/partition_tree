use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::loss::{CellStats, LossFunc, SplitObjective, realized_cell_score, regularized_ratio};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FlowSplitGainMode {
    #[default]
    Unconstrained,
    SmoothingAware,
    LearningRateAware,
    Realized,
}

impl FlowSplitGainMode {
    fn includes_smoothing(self) -> bool {
        matches!(self, Self::SmoothingAware | Self::Realized)
    }

    fn includes_learning_rate(self) -> bool {
        matches!(self, Self::LearningRateAware | Self::Realized)
    }

    pub(crate) fn is_active(self, lambda: f64, eta: f64) -> bool {
        (self.includes_smoothing() && lambda > 0.0) || (self.includes_learning_rate() && eta != 1.0)
    }
}

impl FromStr for FlowSplitGainMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "unconstrained" => Ok(Self::Unconstrained),
            "smoothing_aware" => Ok(Self::SmoothingAware),
            "learning_rate_aware" => Ok(Self::LearningRateAware),
            "realized" => Ok(Self::Realized),
            other => Err(format!(
                "split_gain_mode must be 'unconstrained', 'smoothing_aware', \
                 'learning_rate_aware', or 'realized'; got '{other}'"
            )),
        }
    }
}

fn raw_ratio(m: f64, q: f64) -> f64 {
    if !q.is_finite() || q <= 0.0 {
        return 1.0;
    }
    let ratio = m.max(0.0) / q;
    if ratio.is_finite() { ratio } else { 1.0 }
}

fn effective_ratio(mode: FlowSplitGainMode, m: f64, q: f64, lambda: f64, eta: f64) -> f64 {
    let base = if mode.includes_smoothing() && lambda > 0.0 {
        regularized_ratio(m, q, lambda, 0.0, 0.0)
    } else {
        raw_ratio(m, q)
    };
    if mode.includes_learning_rate() && eta != 1.0 {
        eta.mul_add(base, 1.0 - eta)
    } else {
        base
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FlowAwareSplitObjective {
    objective: SplitObjective,
    mode: FlowSplitGainMode,
    lambda: f64,
    eta: f64,
}

impl FlowAwareSplitObjective {
    pub(crate) fn new(
        objective: SplitObjective,
        mode: FlowSplitGainMode,
        lambda: f64,
        eta: f64,
    ) -> Self {
        Self {
            objective,
            mode,
            lambda,
            eta,
        }
    }
}

#[typetag::serde]
impl LossFunc for FlowAwareSplitObjective {
    fn cell_loss(&self, stats: &CellStats, context: crate::loss::ScoreContext) -> f64 {
        let m = stats.w_xy;
        let q = context.reference_count(stats);
        let c = effective_ratio(self.mode, m, q, self.lambda, self.eta);
        -realized_cell_score(self.objective, m, q, c) / context.normalization_mass
    }

    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loss::{CellStats, LossFunc, SplitObjective, realized_cell_score};

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn public_names_parse_and_roundtrip_through_json() {
        let cases = [
            ("unconstrained", FlowSplitGainMode::Unconstrained),
            ("smoothing_aware", FlowSplitGainMode::SmoothingAware),
            ("learning_rate_aware", FlowSplitGainMode::LearningRateAware),
            ("realized", FlowSplitGainMode::Realized),
        ];
        for (name, mode) in cases {
            assert_eq!(name.parse::<FlowSplitGainMode>().unwrap(), mode);
            assert_eq!(serde_json::to_string(&mode).unwrap(), format!("\"{name}\""));
            assert_eq!(
                serde_json::from_str::<FlowSplitGainMode>(&format!("\"{name}\"")).unwrap(),
                mode
            );
        }
    }

    #[test]
    fn activation_rules_match_the_public_contract() {
        assert!(!FlowSplitGainMode::Unconstrained.is_active(2.0, 0.3));
        assert!(!FlowSplitGainMode::SmoothingAware.is_active(0.0, 0.3));
        assert!(FlowSplitGainMode::SmoothingAware.is_active(2.0, 1.0));
        assert!(!FlowSplitGainMode::LearningRateAware.is_active(2.0, 1.0));
        assert!(FlowSplitGainMode::LearningRateAware.is_active(0.0, 0.3));
        assert!(!FlowSplitGainMode::Realized.is_active(0.0, 1.0));
        assert!(FlowSplitGainMode::Realized.is_active(2.0, 1.0));
        assert!(FlowSplitGainMode::Realized.is_active(0.0, 0.3));
    }

    #[test]
    fn effective_ratios_cover_all_four_modes() {
        let (m, q, lambda, eta) = (3.0, 12.0, 2.0, 0.25);
        let raw = m / q;
        let smoothed = (m + lambda) / (q + lambda);
        assert_close(
            effective_ratio(FlowSplitGainMode::Unconstrained, m, q, lambda, eta),
            raw,
        );
        assert_close(
            effective_ratio(FlowSplitGainMode::SmoothingAware, m, q, lambda, eta),
            smoothed,
        );
        assert_close(
            effective_ratio(FlowSplitGainMode::LearningRateAware, m, q, lambda, eta),
            0.75 + 0.25 * raw,
        );
        assert_close(
            effective_ratio(FlowSplitGainMode::Realized, m, q, lambda, eta),
            0.75 + 0.25 * smoothed,
        );
    }

    #[test]
    fn adapter_matches_realized_cell_score_for_nll_and_mise() {
        let stats = CellStats::new(3.0, 12.0, 3.0, 1.0);
        for objective in [SplitObjective::Nll, SplitObjective::Mise] {
            let loss =
                FlowAwareSplitObjective::new(objective, FlowSplitGainMode::Realized, 2.0, 0.25);
            let smoothed = 5.0 / 14.0;
            let c = 0.75 + 0.25 * smoothed;
            let expected = -realized_cell_score(objective, 3.0, 12.0, c) / 15.0;
            assert_close(
                loss.cell_loss(&stats, crate::ReferenceMeasure::Geometric.context(15.0)),
                expected,
            );
        }
    }

    #[test]
    fn learning_rate_makes_an_empty_raw_cell_positive() {
        assert_close(
            effective_ratio(FlowSplitGainMode::LearningRateAware, 0.0, 4.0, 0.0, 0.25),
            0.75,
        );
    }

    #[test]
    fn mass_neutral_realized_split_never_earns_positive_gain() {
        let loss = FlowAwareSplitObjective::new(
            SplitObjective::Nll,
            FlowSplitGainMode::Realized,
            2.0,
            0.3,
        );
        let parent = CellStats::new(10.0, 10.0, 10.0, 1.0);
        let left = CellStats::new(4.0, 4.0, 10.0, 1.0);
        let right = CellStats::new(6.0, 6.0, 10.0, 1.0);
        assert!(
            loss.gain(
                &parent,
                &left,
                &right,
                crate::ReferenceMeasure::Geometric.context(10.0)
            ) <= 0.0
        );
    }

    #[test]
    fn learning_rate_aware_gain_approaches_zero_with_eta() {
        let parent = CellStats::new(15.0, 15.0, 15.0, 1.0);
        let left = CellStats::new(1.0, 15.0, 1.0, 0.25);
        let right = CellStats::new(14.0, 15.0, 14.0, 0.75);
        let gain = |eta| {
            FlowAwareSplitObjective::new(
                SplitObjective::Nll,
                FlowSplitGainMode::LearningRateAware,
                0.0,
                eta,
            )
            .gain(
                &parent,
                &left,
                &right,
                crate::ReferenceMeasure::Geometric.context(15.0),
            )
        };
        assert!(gain(1e-9).abs() < gain(0.1).abs());
        assert!(gain(1e-9).abs() < 1e-8);
    }

    #[test]
    fn unknown_mode_error_lists_every_public_value() {
        let error = "unknown".parse::<FlowSplitGainMode>().unwrap_err();
        for name in [
            "unconstrained",
            "smoothing_aware",
            "learning_rate_aware",
            "realized",
        ] {
            assert!(error.contains(name), "{error}");
        }
    }
}
