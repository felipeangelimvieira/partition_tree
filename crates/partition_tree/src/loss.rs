//! Loss functions for partition tree split evaluation.
//!
//! A [`LossFunc`] computes the loss contribution of a single cell and the
//! information gain of a proposed split. The score context supplies the
//! target reference measure and the joint normalization mass.
//!
//! ## Gain formula
//!
//! For joint mass `p`, reference mass `q` and convex generator `φ`, the
//! optimized cell score is `q φ(p/q)`. Gain is the sum of child scores
//! minus the parent score. A Y split shares the parent's X mass between
//! the two cell descriptions and partitions its outcome measure. Inverse
//! balancing exchanges the observed and reference masses in the score.
//!
//! # Implementing a custom loss
//!
//! ```rust,ignore
//! use partition_tree::loss::{LossFunc, CellStats, ScoreContext};
//!
//! struct MyLoss;
//!
//! impl LossFunc for MyLoss {
//!     fn cell_loss(&self, stats: &CellStats, context: ScoreContext) -> f64 { /* … */ }
//!     // Optionally override `gain` for non-standard formulas.
//! }
//! ```

use std::any::Any;

/// Aggregated statistics for a single cell in the partition tree.
///
/// Passed to [`LossFunc::cell_loss`] and [`LossFunc::gain`] to evaluate
/// split quality without holding references to the full node.
#[derive(Debug, Clone, Copy)]
pub struct CellStats {
    /// Weight of samples in the joint (X × Y) measure
    pub w_xy: f64,
    /// Weight of samples in the X measure
    pub w_x: f64,
    /// Weight of samples in the Y measure
    pub w_y: f64,
    /// Volume of the cell
    pub volume: f64,
}

impl CellStats {
    /// Create a new `CellStats` from raw weights and cell volume.
    pub fn new(w_xy: f64, w_x: f64, w_y: f64, volume: f64) -> Self {
        Self {
            w_xy,
            w_x,
            w_y,
            volume,
        }
    }
}

/// Target measure relative to which a forward density is estimated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ReferenceMeasure {
    #[default]
    Geometric,
    Empirical,
}

/// Common measure and joint normalization for every candidate in one search.
#[derive(Debug, Clone, Copy)]
pub struct ScoreContext {
    pub reference: ReferenceMeasure,
    pub normalization_mass: f64,
}

impl ReferenceMeasure {
    pub(crate) fn validate_loss(self, loss: Option<&dyn LossFunc>) -> Result<(), String> {
        if self == Self::Geometric
            && loss.is_some_and(|loss| {
                loss.type_id() == std::any::TypeId::of::<InverseWeightSquaredError>()
            })
        {
            return Err("inverse weight squared error requires an empirical reference".into());
        }
        Ok(())
    }

    pub fn context(self, normalization_mass: f64) -> ScoreContext {
        ScoreContext {
            reference: self,
            normalization_mass,
        }
    }
}

impl ScoreContext {
    /// Count-scale reference mass for scoring a cell.
    pub fn reference_count(self, stats: &CellStats) -> f64 {
        stats.w_x
            * match self.reference {
                ReferenceMeasure::Geometric => stats.volume,
                ReferenceMeasure::Empirical => stats.w_y / self.normalization_mass,
            }
    }
}

/// Contract for computing the loss of a cell and the information gain of a split.
///
/// # Convention
///
/// Loss is the quantity to **minimize**. The default gain is
/// `parent_loss − (left_loss + right_loss)`, but implementations may
/// override [`LossFunc::gain`] for objectives with a different split criterion.
///
/// # Thread Safety
///
/// Implementations must be `Send + Sync` because column-level split
/// search is parallelized with `rayon`. Implementations must also be `'static`
/// (through [`Any`]), matching the requirement for registered typetag trait
/// objects and allowing safe concrete-type identity checks.
#[typetag::serde(tag = "type")]
pub trait LossFunc: Any + Send + Sync {
    /// Loss contribution of a single cell.
    ///
    /// Each implementation defines its behavior for zero mass or volume.
    fn cell_loss(&self, stats: &CellStats, context: ScoreContext) -> f64;

    /// Parent loss minus the sum of child losses, unless overridden.
    fn gain(
        &self,
        parent: &CellStats,
        left: &CellStats,
        right: &CellStats,
        context: ScoreContext,
    ) -> f64 {
        self.cell_loss(parent, context)
            - (self.cell_loss(left, context) + self.cell_loss(right, context))
    }

    /// Returns the built-in split objective represented by this loss, when
    /// this trait object is itself a [`SplitObjective`].
    ///
    /// Custom loss implementations inherit `None`; the hook is object-safe
    /// and permits read-only introspection without downcasting or relying on
    /// typetag serialization names.
    fn split_objective(&self) -> Option<SplitObjective> {
        None
    }

    /// Return a heap-allocated clone of this loss function.
    fn clone_box(&self) -> Box<dyn LossFunc>;
}

// ---------------------------------------------------------------------------
// Split Objectives
// ---------------------------------------------------------------------------

/// Shared mass-scoring objective for tree and correction split evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum SplitObjective {
    #[default]
    Nll,
    Mise,
    SkewKl {
        weight: f64,
    },
    JensenShannon,
    Hellinger,
}

fn positive_log_ratio(p: f64, q: f64) -> f64 {
    let ratio = p / q;
    if ratio.is_normal() {
        ratio.ln()
    } else {
        p.ln() - q.ln()
    }
}

#[derive(Clone, Copy)]
enum MassScore {
    Entropy,
    Quadratic,
}

#[derive(Clone, Copy)]
enum CellRatio {
    Geometric,
    Empirical,
    InverseEmpirical,
}

impl MassScore {
    /// The perspective q φ(p/q) is the observed mass times log(p/q) or p/q.
    /// A separate weight also permits the factored empirical quadratic score.
    #[inline]
    fn weighted_score(self, weight: f64, ratio: f64) -> f64 {
        match self {
            Self::Entropy => weight * ratio.ln(),
            Self::Quadratic => weight * ratio,
        }
    }

    fn mass_score(self, p: f64, q: f64) -> f64 {
        if p <= 0.0 || q <= 0.0 {
            return 0.0;
        }
        if let Self::Quadratic = self {
            let square = p * p;
            if square.is_normal() {
                return square / q;
            }
        }
        let ratio = p / q;
        if ratio.is_normal() {
            self.weighted_score(p, ratio)
        } else {
            self.score_from_logs(p, p.ln(), positive_log_ratio(p, q))
        }
    }

    /// Keep the normalized weight and the ratio factored if either exceeds f64's range.
    #[cold]
    fn score_from_logs(self, weight: f64, log_weight: f64, log_ratio: f64) -> f64 {
        match self {
            Self::Entropy if weight.is_normal() => weight * log_ratio,
            Self::Entropy => (log_weight + log_ratio.abs().ln())
                .exp()
                .copysign(log_ratio),
            Self::Quadratic => (log_weight + log_ratio).exp(),
        }
    }

    #[inline(always)]
    fn cell_loss(self, cell: &CellStats, total: f64, ratio: CellRatio) -> f64 {
        let y = match ratio {
            CellRatio::Geometric => cell.volume,
            CellRatio::Empirical | CellRatio::InverseEmpirical => cell.w_y,
        };
        if cell.w_x <= 0.0 || y <= 0.0 {
            return 0.0;
        }
        let inverse = matches!(ratio, CellRatio::InverseEmpirical);
        if cell.w_xy <= 0.0 {
            return if inverse { f64::INFINITY } else { 0.0 };
        }

        let geometric = matches!(ratio, CellRatio::Geometric);
        let p = cell.w_xy / total;
        let x = cell.w_x / total;
        let y_mass = if geometric { y } else { y / total };
        let q = x * y_mass;
        match self {
            Self::Entropy => {
                // Count-scale entropy preserves split ordering when theoretical gains tie.
                let (m, reference) = if geometric {
                    (cell.w_xy, cell.w_x * y)
                } else {
                    (p, q)
                };
                let density = m / reference;
                let smallest = m.min(reference).min(density);
                let smallest = if geometric {
                    smallest
                } else {
                    smallest.min(x).min(y_mass)
                };
                if smallest >= f64::MIN_POSITIVE {
                    let score = self.weighted_score(cell.w_xy, density);
                    if score.is_normal() || density == 1.0 {
                        return -score / total;
                    }
                }
            }
            Self::Quadratic
                if p.is_normal() && q.is_normal() && x.is_normal() && y_mass.is_normal() =>
            {
                if !inverse {
                    return -self.mass_score(p, q);
                }
                let weight = q / p;
                if weight.is_normal() {
                    return -self.weighted_score(q, weight);
                }
            }
            Self::Quadratic => {}
        }

        self.cell_loss_from_logs(cell, total, ratio, p, q)
    }

    // A normalized mass or its factors can underflow even when the score is representable.
    #[cold]
    fn cell_loss_from_logs(
        self,
        cell: &CellStats,
        total: f64,
        ratio: CellRatio,
        p: f64,
        q: f64,
    ) -> f64 {
        let log_p = positive_log_ratio(cell.w_xy, total);
        let log_y = if matches!(ratio, CellRatio::Geometric) {
            cell.volume.ln()
        } else {
            positive_log_ratio(cell.w_y, total)
        };
        let log_q = positive_log_ratio(cell.w_x, total) + log_y;
        if matches!(ratio, CellRatio::InverseEmpirical) {
            -self.score_from_logs(q, log_q, log_q - log_p)
        } else {
            -self.score_from_logs(p, log_p, log_p - log_q)
        }
    }
}

impl SplitObjective {
    pub fn validate(&self) -> Result<(), String> {
        if let Self::SkewKl { weight } = *self {
            if !weight.is_finite() || !(0.0..1.0).contains(&weight) {
                return Err(format!(
                    "skew-KL weight must be finite and lie in [0, 1); got {weight}"
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn cell_score(self, p: f64, q: f64) -> f64 {
        match self {
            Self::Nll => MassScore::Entropy.mass_score(p, q),
            Self::Mise => MassScore::Quadratic.mass_score(p, q),
            Self::SkewKl { weight } => {
                let denominator = weight * p + (1.0 - weight) * q;
                if p <= 0.0 || denominator <= 0.0 {
                    0.0
                } else {
                    p * (p / denominator).ln()
                }
            }
            Self::JensenShannon => {
                if p <= 0.0 && q <= 0.0 {
                    return 0.0;
                }
                let total = p.max(0.0) + q.max(0.0);
                let p_term = if p > 0.0 {
                    p * (2.0 * p / total).ln()
                } else {
                    0.0
                };
                let q_term = if q > 0.0 {
                    q * (2.0 * q / total).ln()
                } else {
                    0.0
                };
                0.5 * (p_term + q_term)
            }
            Self::Hellinger => {
                if p <= 0.0 || q <= 0.0 {
                    0.0
                } else {
                    -2.0 * (p * q).sqrt()
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_gain(
        self,
        p_parent: f64,
        q_parent: f64,
        p_left: f64,
        q_left: f64,
        p_right: f64,
        q_right: f64,
        dataset_size: f64,
    ) -> f64 {
        debug_assert!(dataset_size > 0.0);
        let score = self.cell_score(p_left, q_left) + self.cell_score(p_right, q_right)
            - self.cell_score(p_parent, q_parent);
        if score.is_finite() && !dataset_size.is_subnormal() {
            return score / dataset_size;
        }
        let generator = match self {
            Self::Nll => MassScore::Entropy,
            Self::Mise => MassScore::Quadratic,
            _ => return score / dataset_size,
        };
        // Normalize before combining count-scale scores that overflowed.
        let contribution = |p: f64, q: f64| {
            if p <= 0.0 || q <= 0.0 {
                0.0
            } else {
                generator.score_from_logs(
                    p / dataset_size,
                    positive_log_ratio(p, dataset_size),
                    positive_log_ratio(p, q),
                )
            }
        };
        contribution(p_left, q_left) + contribution(p_right, q_right)
            - contribution(p_parent, q_parent)
    }
}

/// Bayesian-smoothed ratio `(m + λ)/(q + λ)` (paper: leaf smoothing with
/// bounded log-corrections). `λ` pseudo-counts pull the correction toward 1
/// and guarantee `λ/(N+λ) ≤ c ≤ (N+λ)/λ` for count masses in `[0, N]`.
/// `q` is clamped at 0 against float error.
pub(crate) fn regularized_ratio(m: f64, q: f64, lambda: f64, tau: f64, q_eps: f64) -> f64 {
    if lambda > 0.0 {
        let q_pos = q.max(0.0);
        return (m.max(0.0) + lambda + tau * q_pos) / (q_pos + lambda + tau * q_pos);
    }
    if !q.is_finite() || q <= q_eps {
        return 1.0;
    }
    if tau > 0.0 {
        return (m.max(0.0) + tau * q) / (q + tau * q);
    }
    safe_ratio(m, q, q_eps)
}

fn safe_ratio(m: f64, q: f64, q_eps: f64) -> f64 {
    if q <= q_eps {
        return 1.0;
    }
    if m <= 0.0 {
        return 0.0;
    }
    let ratio = m / q;
    if ratio.is_finite() && ratio > 0.0 {
        ratio
    } else {
        1.0
    }
}

/// Score a cell at a supplied realized correction, including the realized
/// model mass adjustment.
pub(crate) fn realized_cell_score(
    objective: SplitObjective,
    m: f64,
    q: f64,
    realized_ratio: f64,
) -> f64 {
    let c = realized_ratio;
    if !c.is_finite() || c <= 0.0 {
        // Full fallback to the unsmoothed score, not a partial one: `c` is
        // unusable here, so there is no sound way to apply just the mass term
        // without the density term it is meant to offset.
        return objective.cell_score(m, q);
    }
    // Clamp model mass at zero against floating-point error. The objective is
    // evaluated at the realized density, minus the model mass the realized
    // correction adds beyond the raw `q`.
    //
    // The mass term applies even when `m <= 0`: an empty cell still carries
    // model mass `q`, and the realized correction still charges for shrinking
    // that mass toward the leaf's regularized value. Omitting it would make
    // informative empty-child splits score negative and be rejected.
    let q_pos = q.max(0.0);
    let mass_term = c * q_pos - q_pos;
    let density_score = if m <= 0.0 {
        objective.cell_score(m, q)
    } else {
        let q_tilde = m / c;
        if !q_tilde.is_finite() {
            // Full fallback, same reasoning as the invalid-correction branch:
            // `q_tilde` overflowed, so there is no sound realized density to
            // pair with the mass term.
            return objective.cell_score(m, q);
        }
        objective.cell_score(m, q_tilde)
    };
    density_score - mass_term
}

#[typetag::serde]
impl LossFunc for SplitObjective {
    fn cell_loss(&self, stats: &CellStats, context: ScoreContext) -> f64 {
        match *self {
            Self::Nll => MassScore::Entropy.cell_loss(
                stats,
                context.normalization_mass,
                match context.reference {
                    ReferenceMeasure::Geometric => CellRatio::Geometric,
                    ReferenceMeasure::Empirical => CellRatio::Empirical,
                },
            ),
            Self::Mise if context.reference == ReferenceMeasure::Empirical => {
                empirical_quadratic_loss(stats)
            }
            Self::Mise => MassScore::Quadratic.cell_loss(
                stats,
                context.normalization_mass,
                CellRatio::Geometric,
            ),
            objective => {
                let q = context.reference_count(stats);
                -objective.cell_score(stats.w_xy, q) / context.normalization_mass
            }
        }
    }

    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(*self)
    }

    fn split_objective(&self) -> Option<SplitObjective> {
        Some(*self)
    }
}

// ---------------------------------------------------------------------------
// Conditional Log Loss
// ---------------------------------------------------------------------------

/// Conditional negative log likelihood under the configured target reference.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ConditionalLogLoss;

#[typetag::serde]
impl LossFunc for ConditionalLogLoss {
    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(self.clone())
    }

    fn cell_loss(&self, stats: &CellStats, context: ScoreContext) -> f64 {
        SplitObjective::Nll.cell_loss(stats, context)
    }
}

// ---------------------------------------------------------------------------
// Mean Integrated Squared Error (MISE)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct MeanIntegratedSquaredError;

#[typetag::serde]
impl LossFunc for MeanIntegratedSquaredError {
    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(self.clone())
    }

    fn cell_loss(&self, stats: &CellStats, context: ScoreContext) -> f64 {
        SplitObjective::Mise.cell_loss(stats, context)
    }
}

/// Squared-error density-ratio loss under the configured target reference.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct DensityRatioSquaredError;

#[typetag::serde]
impl LossFunc for DensityRatioSquaredError {
    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(self.clone())
    }

    fn cell_loss(&self, stats: &CellStats, context: ScoreContext) -> f64 {
        SplitObjective::Mise.cell_loss(stats, context)
    }
}

fn empirical_quadratic_loss(stats: &CellStats) -> f64 {
    if stats.w_xy == 0.0 {
        return 0.0;
    }
    // p²/q factors into the two conditional fractions even if q underflows.
    let x = stats.w_xy / stats.w_x;
    let y = stats.w_xy / stats.w_y;
    if x.is_normal() && y.is_normal() {
        -MassScore::Quadratic.weighted_score(x, y)
    } else if stats.w_x == 0.0 || stats.w_y == 0.0 {
        f64::NEG_INFINITY
    } else {
        -MassScore::Quadratic.score_from_logs(
            x,
            positive_log_ratio(stats.w_xy, stats.w_x),
            positive_log_ratio(stats.w_xy, stats.w_y),
        )
    }
}

// ---------------------------------------------------------------------------
// Inverse Weight Squared Error
// ---------------------------------------------------------------------------

/// Least-squares loss for raw inverse weights on a partition cell.
///
/// With `p = w_xy / D` and `q = (w_x / D) * (w_y / D)`, minimizing
/// `p * w^2 - 2 * q * w` gives `w = q / p` and cell loss `-q^2 / p`.
/// The reference is the empirical product of marginals, independent of volume.
/// A cell with positive reference mass and zero joint mass is inadmissible
/// and receives infinite loss.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct InverseWeightSquaredError;

#[typetag::serde]
impl LossFunc for InverseWeightSquaredError {
    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(self.clone())
    }

    fn cell_loss(&self, stats: &CellStats, context: ScoreContext) -> f64 {
        MassScore::Quadratic.cell_loss(
            stats,
            context.normalization_mass,
            CellRatio::InverseEmpirical,
        )
    }
}

// ---------------------------------------------------------------------------
// Balanced Log Loss
// ---------------------------------------------------------------------------

/// Log-loss used with empirical reference by the balancing estimators.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct BalancedLogLoss;

#[typetag::serde]
impl LossFunc for BalancedLogLoss {
    fn clone_box(&self) -> Box<dyn LossFunc> {
        Box::new(self.clone())
    }

    fn cell_loss(&self, stats: &CellStats, context: ScoreContext) -> f64 {
        SplitObjective::Nll.cell_loss(stats, context)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "expected {b}, got {a}");
    }

    #[test]
    fn bregman_scores_with_small_geometric_and_empirical_references() {
        let p = 2_f64.powi(-600);
        let cell = CellStats::new(p, p, p, 2_f64.powi(-800));
        for loss in [&ConditionalLogLoss as &dyn LossFunc, &SplitObjective::Nll] {
            assert_close(
                -loss.cell_loss(&cell, ReferenceMeasure::Geometric.context(1.0)) / p,
                800.0 * 2_f64.ln(),
                1e-12,
            );
        }
        for loss in [
            &MeanIntegratedSquaredError as &dyn LossFunc,
            &SplitObjective::Mise,
        ] {
            assert_close(
                -loss.cell_loss(&cell, ReferenceMeasure::Geometric.context(1.0)) / 2_f64.powi(200),
                1.0,
                1e-12,
            );
        }
        assert_close(
            -BalancedLogLoss.cell_loss(&cell, ReferenceMeasure::Empirical.context(1.0)) / p,
            600.0 * 2_f64.ln(),
            1e-12,
        );
        assert_eq!(
            DensityRatioSquaredError.cell_loss(&cell, ReferenceMeasure::Empirical.context(1.0)),
            -1.0
        );
    }

    #[test]
    fn inverse_quadratic_risk_with_tiny_positive_joint_probability() {
        let cell = CellStats::new(2_f64.powi(-600), 2_f64.powi(100), 2_f64.powi(100), 1.0);
        let loss = InverseWeightSquaredError
            .cell_loss(&cell, ReferenceMeasure::Empirical.context(2_f64.powi(600)));
        assert_close(-loss / 2_f64.powi(-800), 1.0, 1e-12);
    }

    #[test]
    fn empirical_quadratic_score_retains_the_joint_fraction_in_both_marginals() {
        let mass = f64::MIN_POSITIVE;
        let cell = CellStats::new(3.0 * mass, 4.0 * mass, 4.0 * mass, 1.0);
        let risk = DensityRatioSquaredError
            .cell_loss(&cell, ReferenceMeasure::Empirical.context(2_f64.powi(54)));
        assert_close(risk, -9.0 / 16.0, 1e-12);
    }

    #[test]
    fn empirical_quadratic_score_handles_marginals_on_opposite_scales() {
        // With independent weights, neither conditional fraction is bounded by one.
        for (x, y) in [(1e-308, 1.6e308), (1.6e308, 1e-308)] {
            let cell = CellStats::new(2.0, x, y, 1.0);
            assert_close(
                DensityRatioSquaredError.cell_loss(&cell, ReferenceMeasure::Empirical.context(2.0)),
                -2.5,
                1e-12,
            );
        }
    }

    #[test]
    fn empirical_entropy_preserves_a_subnormal_independent_marginal() {
        let cell = CellStats::new(4.0, 3.0 * f64::from_bits(1), 2_f64.powi(1023), 1.0);
        // p = 1, q = (3 × 2^-1074) × 2^1023 / 16 = 3 × 2^-55.
        assert_close(
            BalancedLogLoss.cell_loss(&cell, ReferenceMeasure::Empirical.context(4.0)),
            3_f64.ln() - 55.0 * 2_f64.ln(),
            1e-12,
        );
    }

    #[test]
    fn empirical_quadratic_risk_with_independently_weighted_empty_marginals() {
        for (x, y) in [(0.0, 1.0), (1.0, 0.0)] {
            let cell = CellStats::new(1.0, x, y, 1.0);
            assert_eq!(
                DensityRatioSquaredError.cell_loss(&cell, ReferenceMeasure::Empirical.context(1.0)),
                f64::NEG_INFINITY
            );
            assert_eq!(
                InverseWeightSquaredError
                    .cell_loss(&cell, ReferenceMeasure::Empirical.context(1.0)),
                0.0
            );
        }
    }

    #[test]
    fn quadratic_mass_score_scales_linearly_with_counts() {
        for p in [1e-180, 1.0, 1e180] {
            assert_close(SplitObjective::Mise.cell_score(p, 2.0 * p) / p, 0.5, 1e-14);
        }
    }

    #[test]
    fn quadratic_mass_gain_is_finite_when_count_scores_overflow() {
        let gain = SplitObjective::Mise.split_gain(1e308, 1e308, 9e307, 3e307, 1e307, 7e307, 1e308);
        assert_close(gain, 12.0 / 7.0, 1e-12);
    }

    #[test]
    fn normalized_split_gain_preserves_subnormal_count_differences() {
        let unit = f64::from_bits(1);
        for (objective, expected) in [
            (SplitObjective::Nll, 0.13081203594113697),
            (SplitObjective::Mise, 0.25),
        ] {
            let gain = objective.split_gain(
                4.0 * unit,
                4.0 * unit,
                3.0 * unit,
                2.0 * unit,
                unit,
                2.0 * unit,
                4.0 * unit,
            );
            assert_close(gain, expected, 1e-14);
        }
    }

    #[test]
    fn bregman_split_gain_matches_a_two_bin_partition() {
        // Joint masses 4/8, 3/8, 1/8. Reference masses 4/8, 2/8, 2/8.
        let parent = CellStats::new(4.0, 8.0, 4.0, 0.5);
        let left = CellStats::new(3.0, 4.0, 4.0, 0.5);
        let right = CellStats::new(1.0, 4.0, 4.0, 0.5);
        let entropy = 0.375 * 1.5_f64.ln() + 0.125 * 0.5_f64.ln();
        for (loss, expected) in [
            (&ConditionalLogLoss as &dyn LossFunc, entropy),
            (&BalancedLogLoss, entropy),
            (&SplitObjective::Nll, entropy),
            (&MeanIntegratedSquaredError, 0.125),
            (&DensityRatioSquaredError, 0.125),
            (&SplitObjective::Mise, 0.125),
            (&InverseWeightSquaredError, 1.0 / 6.0),
        ] {
            assert_close(
                loss.gain(
                    &parent,
                    &left,
                    &right,
                    ReferenceMeasure::Empirical.context(8.0),
                ),
                expected,
                1e-14,
            );
        }
    }

    #[test]
    fn geometric_quadratic_leaves_a_uniform_feature_split_neutral() {
        let cell = |rows| CellStats::new(rows, rows, 90.0, 3.0);
        for loss in [
            &MeanIntegratedSquaredError as &dyn LossFunc,
            &SplitObjective::Mise,
        ] {
            assert_eq!(
                loss.gain(
                    &cell(5.0),
                    &cell(1.0),
                    &cell(4.0),
                    ReferenceMeasure::Geometric.context(90.0)
                ),
                0.0
            );
        }
    }

    #[test]
    fn nll_cell_score_handles_extreme_positive_ratios() {
        assert_close(
            SplitObjective::Nll.cell_score(1.0, 2.0 * (-720.0_f64).exp()),
            719.3068528194401,
            2e-11,
        );
        let score = SplitObjective::Nll.cell_score(1e-300, 1e300);
        assert_close(score / 1e-300, -1381.5510557964274, 2e-11);
    }

    #[test]
    fn nll_split_gain_handles_extreme_count_scales() {
        assert_close(
            SplitObjective::Nll.split_gain(1e308, 1e308, 9e307, 1e307, 1e307, 9e307, 1e308),
            1.7577796618689758,
            1e-12,
        );
        // Each cell score is finite here; their sum overflows before subtraction.
        assert_close(
            SplitObjective::Nll.split_gain(1e308, 3e307, 5e307, 2e306, 5e307, 2.8e307, 1e308),
            0.6953743557346352,
            1e-12,
        );
    }

    #[test]
    fn balancing_quadratic_directions_rank_cuts() {
        for scale in [1.0, 1e-180, 1e180] {
            let cell = |xy, x| CellStats::new(xy * scale, x * scale, 8.0 * scale, f64::INFINITY);
            let gain = |loss: &dyn LossFunc, xy, x| {
                loss.gain(
                    &cell(8.0, 21.0),
                    &cell(xy, x),
                    &cell(8.0 - xy, 21.0 - x),
                    ReferenceMeasure::Empirical.context(21.0 * scale),
                )
            };
            let forward = DensityRatioSquaredError;
            let inverse = InverseWeightSquaredError;
            assert!(gain(&forward, 1.0, 6.0) < gain(&forward, 6.0, 12.0));
            assert!(gain(&inverse, 1.0, 6.0) > gain(&inverse, 6.0, 12.0));
            assert_eq!(
                forward.cell_loss(
                    &cell(0.0, 6.0),
                    ReferenceMeasure::Empirical.context(21.0 * scale)
                ),
                0.0
            );
            assert_close(
                forward.cell_loss(
                    &cell(6.0, 12.0),
                    ReferenceMeasure::Empirical.context(21.0 * scale),
                ),
                -0.375,
                1e-14,
            );
        }
    }

    #[test]
    fn inverse_weight_loss_matches_least_squares_partition_risk() {
        let loss = InverseWeightSquaredError;
        for scale in [1.0, 0.01, 1e-100] {
            let n = 100.0 * scale;
            let cell = |xy, x, y| CellStats::new(xy * scale, x * scale, y * scale, f64::INFINITY);
            for (parent, left, right) in [
                (
                    cell(50.0, 100.0, 50.0),
                    cell(10.0, 60.0, 50.0),
                    cell(40.0, 40.0, 50.0),
                ),
                (
                    cell(50.0, 50.0, 100.0),
                    cell(10.0, 50.0, 60.0),
                    cell(40.0, 50.0, 40.0),
                ),
            ] {
                assert_close(
                    loss.cell_loss(&parent, ReferenceMeasure::Empirical.context(n)),
                    -0.5,
                    1e-12,
                );
                assert_close(
                    loss.cell_loss(&left, ReferenceMeasure::Empirical.context(n)),
                    -0.9,
                    1e-12,
                );
                assert_close(
                    loss.cell_loss(&right, ReferenceMeasure::Empirical.context(n)),
                    -0.1,
                    1e-12,
                );
                assert_close(
                    loss.gain(
                        &parent,
                        &left,
                        &right,
                        ReferenceMeasure::Empirical.context(n),
                    ),
                    0.5,
                    1e-12,
                );
            }
            let root = cell(100.0, 100.0, 100.0);
            let left = cell(40.0, 40.0, 100.0);
            let right = cell(60.0, 60.0, 100.0);
            assert_close(
                loss.gain(&root, &left, &right, ReferenceMeasure::Empirical.context(n)),
                0.0,
                1e-12,
            );
            assert_eq!(
                loss.cell_loss(
                    &cell(0.0, 0.0, 50.0),
                    ReferenceMeasure::Empirical.context(n)
                ),
                0.0
            );
            assert_eq!(
                loss.cell_loss(
                    &cell(0.0, 50.0, 50.0),
                    ReferenceMeasure::Empirical.context(n)
                ),
                f64::INFINITY
            );
        }
    }

    #[test]
    fn regularized_ratio_flow_specialization_is_bayesian_pseudocount() {
        let ratio = regularized_ratio(3.0, 12.0, 2.0, 0.0, 0.0);
        assert!((ratio - 5.0 / 14.0).abs() < 1e-12);
    }

    #[test]
    fn unsmoothed_empty_cell_has_zero_correction_when_model_mass_is_supported() {
        assert_eq!(regularized_ratio(0.0, 4.0, 0.0, 0.0, 1e-12), 0.0);
    }

    #[test]
    fn realized_cell_score_uses_the_supplied_ratio() {
        let (m, q, c): (f64, f64, f64) = (3.0, 12.0, 0.5);
        let expected = m * c.ln() - (c * q - q);
        let actual = realized_cell_score(SplitObjective::Nll, m, q, c);
        assert_close(actual, expected, 1e-12);
    }

    #[test]
    fn realized_empty_cell_keeps_the_model_mass_adjustment() {
        let actual = realized_cell_score(SplitObjective::Nll, 0.0, 4.0, 0.25);
        assert_close(actual, 3.0, 1e-12);
    }

    #[test]
    fn split_objective_skew_zero_recovers_nll_and_caps_positive_weight() {
        let nll = SplitObjective::Nll;
        let p = 7.0;
        let q = 0.25;
        assert_close(
            SplitObjective::SkewKl { weight: 0.0 }.cell_score(p, q),
            nll.cell_score(p, q),
            1e-12,
        );

        let w = 0.2;
        let score = SplitObjective::SkewKl { weight: w }.cell_score(p, 0.0);
        assert_close(score, p * (1.0 / w).ln(), 1e-12);
        assert!(score <= p * (1.0 / w).ln() + 1e-12);
    }

    #[test]
    fn split_objective_jensen_shannon_is_symmetric_but_not_forward_half_skew() {
        let js = SplitObjective::JensenShannon;
        let forward = SplitObjective::SkewKl { weight: 0.5 };
        assert_close(js.cell_score(8.0, 2.0), js.cell_score(2.0, 8.0), 1e-12);
        assert!((js.cell_score(8.0, 2.0) - forward.cell_score(8.0, 2.0)).abs() > 1e-6);
        assert!(js.cell_score(8.0, 2.0) <= 0.5 * 10.0 * 2.0_f64.ln() + 1e-12);
    }

    #[test]
    fn split_objective_hellinger_matches_affinity_gain() {
        let objective = SplitObjective::Hellinger;
        let gain = objective.split_gain(10.0, 12.0, 4.0, 3.0, 6.0, 9.0, 10.0);
        let expected = 2.0 * ((120.0_f64).sqrt() - (12.0_f64).sqrt() - (54.0_f64).sqrt()) / 10.0;
        assert_close(gain, expected, 1e-12);
    }

    #[test]
    fn split_objectives_are_refinement_monotone_on_conserved_masses() {
        let objectives = [
            SplitObjective::Nll,
            SplitObjective::Mise,
            SplitObjective::SkewKl { weight: 0.1 },
            SplitObjective::JensenShannon,
            SplitObjective::Hellinger,
        ];
        for objective in objectives {
            let gain = objective.split_gain(10.0, 20.0, 3.0, 4.0, 7.0, 16.0, 100.0);
            assert!(gain >= -1e-12, "{objective:?} produced gain {gain}");
            let neutral = objective.split_gain(10.0, 20.0, 4.0, 8.0, 6.0, 12.0, 100.0);
            assert!(neutral.abs() <= 1e-12, "{objective:?} produced {neutral}");
        }
    }

    #[test]
    fn split_objective_rejects_invalid_skew_weights() {
        for weight in [-1.0, 1.0, 1.1, f64::NAN, f64::INFINITY] {
            assert!(SplitObjective::SkewKl { weight }.validate().is_err());
        }
        for weight in [0.0, 0.1, 0.999] {
            assert!(SplitObjective::SkewKl { weight }.validate().is_ok());
        }
    }

    #[test]
    fn split_objective_nll_and_mise_match_existing_flow_losses() {
        let parent = CellStats::new(10.0, 20.0, 10.0, 1.0);
        let left = CellStats::new(3.0, 8.0, 3.0, 0.4);
        let right = CellStats::new(7.0, 12.0, 7.0, 0.6);
        let n = 10.0;

        assert_eq!(
            SplitObjective::Nll.cell_loss(&parent, ReferenceMeasure::Geometric.context(n)),
            ConditionalLogLoss.cell_loss(&parent, ReferenceMeasure::Geometric.context(n)),
        );
        assert_close(
            SplitObjective::Mise.gain(
                &parent,
                &left,
                &right,
                ReferenceMeasure::Geometric.context(n),
            ),
            MeanIntegratedSquaredError.gain(
                &parent,
                &left,
                &right,
                ReferenceMeasure::Geometric.context(n),
            ),
            1e-12,
        );
    }

    #[test]
    fn conditional_log_loss_zero_weights() {
        let loss = ConditionalLogLoss;
        let stats = CellStats::new(0.0, 10.0, 5.0, 1.0);
        assert_eq!(
            loss.cell_loss(&stats, ReferenceMeasure::Geometric.context(100.0)),
            0.0
        );
    }

    #[test]
    fn conditional_log_loss_basic() {
        let loss = ConditionalLogLoss;
        // density = 50 / (100 * 2.0) = 0.25
        // cell_loss = -50 * ln(0.25) / 100 = -0.5 * ln(0.25)
        let stats = CellStats::new(50.0, 100.0, 50.0, 2.0);
        let result = loss.cell_loss(&stats, ReferenceMeasure::Geometric.context(100.0));
        let expected = -50.0 * (0.25_f64).ln() / 100.0;
        assert!(
            approx_eq(result, expected, 1e-10),
            "got {result}, expected {expected}"
        );
    }

    #[test]
    fn balanced_log_loss_basic() {
        let loss = BalancedLogLoss;
        // With dataset_size=100:
        // ratio = (w_xy/D) / ((w_x/D) * (w_y/D)) = (50/100) / ((100/100)*(50/100)) = 1.0
        // cell_loss = -w_xy * ln(ratio) / D = -50 * ln(1.0) / 100 = 0.0
        let stats = CellStats::new(50.0, 100.0, 50.0, 2.0);
        let result = loss.cell_loss(&stats, ReferenceMeasure::Empirical.context(100.0));
        let expected = 0.0_f64;
        assert!(
            approx_eq(result, expected, 1e-10),
            "got {result}, expected {expected}"
        );
    }

    #[test]
    fn gain_feature_split_matches_parent_minus_children() {
        // For feature splits, w_x_left + w_x_right == parent.w_x,
        // so the v1-compatible gain formula equals cell_loss(parent) - sum(cell_loss(children)).
        let loss = ConditionalLogLoss;
        let d = 100.0;
        let parent = CellStats::new(100.0, 200.0, 100.0, 4.0);
        let left = CellStats::new(60.0, 100.0, 60.0, 2.0);
        let right = CellStats::new(40.0, 100.0, 40.0, 2.0);

        let gain = loss.gain(
            &parent,
            &left,
            &right,
            ReferenceMeasure::Geometric.context(d),
        );
        let expected = loss.cell_loss(&parent, ReferenceMeasure::Geometric.context(d))
            - (loss.cell_loss(&left, ReferenceMeasure::Geometric.context(d))
                + loss.cell_loss(&right, ReferenceMeasure::Geometric.context(d)));
        assert!(
            approx_eq(gain, expected, 1e-10),
            "got {gain}, expected {expected}"
        );
    }

    #[test]
    fn gain_target_split_matches_v1() {
        // For a target split on 200 samples with 50/50 categorical target:
        // Both children carry the full X-measure.
        // v1 gain = ln(2) ≈ 0.693147
        let loss = ConditionalLogLoss;
        let parent = CellStats::new(200.0, 200.0, 200.0, 2.0);
        let left = CellStats::new(100.0, 200.0, 100.0, 1.0);
        let right = CellStats::new(100.0, 200.0, 100.0, 1.0);

        let gain = loss.gain(
            &parent,
            &left,
            &right,
            ReferenceMeasure::Geometric.context(200.0),
        );
        // For a target split both children have the same w_x as parent,
        // so cell_loss(parent) == cell_loss(left) + cell_loss(right) and gain is 0.
        let expected = 0.0;
        assert!(
            approx_eq(gain, expected, 1e-6),
            "got {gain}, expected {expected}"
        );
    }

    #[test]
    fn forward_objectives_use_the_configured_reference_and_normalization() {
        let cell = CellStats::new(3.0, 4.0, 5.0, 0.25);
        for (reference, q) in [
            (ReferenceMeasure::Geometric, 1.0),
            (ReferenceMeasure::Empirical, 2.0),
        ] {
            let context = ScoreContext {
                reference,
                normalization_mass: 10.0,
            };
            for objective in [SplitObjective::Nll, SplitObjective::Mise] {
                assert_close(
                    objective.cell_loss(&cell, context),
                    -objective.cell_score(3.0, q) / 10.0,
                    1e-14,
                );
                assert_eq!(
                    objective.cell_loss(&CellStats { w_xy: 0.0, ..cell }, context),
                    0.0
                );
            }
        }
    }
}
