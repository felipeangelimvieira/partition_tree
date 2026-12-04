//! Base CDF `F: 𝒴 → [0,1]` with density `ρ = F'`.
//!
//! `Marginal` fits a piecewise-linear empirical CDF over quantile knots (so the
//! initial state is ~uniform); `Affine` is a simple affine map on `(L, U]`.

use serde::{Deserialize, Serialize};

/// Smallest permissible `forward` output (the interval is `(0,1]`, open at 0).
pub const U_FLOOR: f64 = 1e-12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BaseCdfKind {
    Marginal,
    Affine,
    MarginalExpanded,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BaseCdf {
    /// Piecewise-linear empirical CDF: `knots_y` strictly increasing in y-space,
    /// `knots_u` the matching strictly increasing values in `[0, 1]`.
    Marginal {
        knots_y: Vec<f64>,
        knots_u: Vec<f64>,
    },
    /// Affine map of `(lo, hi]` onto `(0,1]`.
    Affine { lo: f64, hi: f64 },
}

impl BaseCdf {
    pub fn fit(y: &[f64], kind: BaseCdfKind, n_knots: usize, expansion: f64) -> Self {
        assert!(!y.is_empty(), "need at least one y value");
        let (observed_lo, observed_hi) = y
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });

        // Pad the support so F is strictly increasing and covers slightly beyond
        // the observed range.
        let span = observed_hi - observed_lo;
        let pad = if span.is_infinite() {
            (expansion * (observed_hi * 0.5 - observed_lo * 0.5)) * 2.0
        } else {
            expansion * span.max(1e-12)
        };
        let lo = observed_lo - pad;
        let mut hi = observed_hi + pad;
        // Guarantee a strictly positive, magnitude-aware span so the CDF is always
        // an invertible map on (0,1] (spec: strictly-increasing knots at fit time).
        if !(hi > lo) {
            let floor = lo.abs().max(1.0) * 1e-6;
            hi = lo + floor;
        }

        match kind {
            BaseCdfKind::Affine => BaseCdf::Affine { lo, hi },
            BaseCdfKind::Marginal => {
                let mut lo = observed_lo;
                let mut hi = observed_hi;
                if !(hi > lo) {
                    let floor = lo.abs().max(1.0) * 1e-6;
                    lo -= 0.5 * floor;
                    hi += 0.5 * floor;
                }
                let mut sorted: Vec<f64> = y.to_vec();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let k = n_knots.max(2);
                // Quantile knots in y-space (deduplicated), endpoints forced to lo/hi.
                let mut knots_y: Vec<f64> = Vec::with_capacity(k + 2);
                knots_y.push(lo);
                for j in 1..k {
                    let q = j as f64 / k as f64;
                    let idx =
                        ((q * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
                    let v = sorted[idx];
                    if v > *knots_y.last().unwrap() {
                        knots_y.push(v);
                    }
                }
                if hi > *knots_y.last().unwrap() {
                    knots_y.push(hi);
                }
                if knots_y.len() < 2 {
                    knots_y = vec![lo, hi];
                }
                // Space the probability knots evenly over the CDF range.
                let m = knots_y.len();
                let knots_u = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
                BaseCdf::Marginal { knots_y, knots_u }
            }
            BaseCdfKind::MarginalExpanded => {
                let mut sorted = y.to_vec();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                fit_marginal_expanded(&sorted, n_knots, lo, hi)
            }
        }
    }

    pub fn forward(&self, y: f64) -> f64 {
        self.probability(y).max(U_FLOOR)
    }

    /// Closed-support CDF for law queries; training uses open coordinates.
    pub(super) fn probability(&self, y: f64) -> f64 {
        match self {
            Self::Affine { lo, hi } => unit_position(*lo, *hi, y),
            Self::Marginal { knots_y, .. } if y < knots_y[0] => 0.0,
            Self::Marginal { knots_y, knots_u } => interp(knots_y, knots_u, y),
        }
    }

    pub fn inverse(&self, u: f64) -> f64 {
        match self {
            BaseCdf::Affine { lo, hi } => lerp(*lo, *hi, u.clamp(0.0, 1.0)),
            BaseCdf::Marginal { knots_y, knots_u } => interp(knots_u, knots_y, u),
        }
    }

    /// u-space breakpoints of the base density ρ (empty for Affine, whose ρ is constant).
    pub fn u_knots(&self) -> &[f64] {
        match self {
            BaseCdf::Marginal { knots_u, .. } => knots_u,
            BaseCdf::Affine { .. } => &[],
        }
    }

    pub fn density(&self, y: f64) -> f64 {
        let (lo, hi, mass) = match self {
            BaseCdf::Affine { lo, hi } => {
                if y < *lo || y > *hi {
                    return 0.0;
                }
                (*lo, *hi, 1.0)
            }
            BaseCdf::Marginal { knots_y, knots_u } => {
                if y < knots_y[0] || y > knots_y[knots_y.len() - 1] {
                    return 0.0;
                }
                let i = locate(knots_y, y);
                (knots_y[i], knots_y[i + 1], knots_u[i + 1] - knots_u[i])
            }
        };
        let width = hi - lo;
        if width.is_infinite() {
            (mass * 0.5) / (hi * 0.5 - lo * 0.5)
        } else if width > 0.0 {
            mass / width
        } else {
            0.0
        }
    }
}

fn fit_marginal_expanded(sorted: &[f64], n_knots: usize, lo: f64, hi: f64) -> BaseCdf {
    let k = n_knots.max(2);
    let mut knots_y = Vec::with_capacity(k + 1);
    let mut knots_u = Vec::with_capacity(k + 1);
    knots_y.push(lo);
    knots_u.push(0.0);

    for j in 1..k {
        let q = j as f64 / k as f64;
        let idx = ((q * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
        let value = sorted[idx];
        if value > *knots_y.last().unwrap() {
            knots_y.push(value);
            knots_u.push(q);
        }
    }

    if hi > *knots_y.last().unwrap() {
        knots_y.push(hi);
        knots_u.push(1.0);
    } else {
        *knots_u.last_mut().unwrap() = 1.0;
    }

    BaseCdf::Marginal { knots_y, knots_u }
}

fn locate(breaks: &[f64], v: f64) -> usize {
    let v = v.clamp(breaks[0], breaks[breaks.len() - 1]);
    match breaks.binary_search_by(|b| b.partial_cmp(&v).unwrap()) {
        Ok(i) => i.min(breaks.len() - 2),
        Err(i) => i.saturating_sub(1).min(breaks.len() - 2),
    }
}

/// Piecewise-linear interpolation of `ys` against strictly increasing `xs`.
fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let i = locate(xs, x);
    let fraction = unit_position(xs[i], xs[i + 1], x);
    lerp(ys[i], ys[i + 1], fraction)
}

fn unit_position(lo: f64, hi: f64, value: f64) -> f64 {
    let value = value.clamp(lo, hi);
    let width = hi - lo;
    // Opposite-signed finite endpoints can have an unrepresentable difference.
    if width.is_infinite() {
        (value * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5)
    } else if width > 0.0 {
        (value - lo) / width
    } else {
        0.0
    }
}

fn lerp(lo: f64, hi: f64, fraction: f64) -> f64 {
    if fraction == 0.0 {
        return lo;
    }
    if fraction == 1.0 {
        return hi;
    }
    let width = hi - lo;
    if width.is_infinite() {
        lo * (1.0 - fraction) + hi * fraction
    } else {
        lo + fraction * width
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() < tol, "{a} != {b}");
    }

    #[test]
    fn affine_round_trips_and_bounds() {
        let f = BaseCdf::fit(&[0.0, 10.0], BaseCdfKind::Affine, 0, 0.0);
        assert_eq!(f.forward(0.0), U_FLOOR);
        approx(f.forward(10.0), 1.0, 1e-9);
        approx(f.forward(5.0), 0.5, 1e-9);
        approx(f.inverse(f.forward(3.3)), 3.3, 1e-9);
        approx(f.density(5.0), 0.1, 1e-9); // 1/(hi-lo)
    }

    #[test]
    fn marginal_is_increasing_and_invertible() {
        let mut y: Vec<f64> = (0..100).map(|i| i as f64).collect();
        y.reverse();
        let f = BaseCdf::fit(&y, BaseCdfKind::Marginal, 16, 0.05);
        // Outputs in (0,1].
        for &yi in &[0.0, 25.0, 50.0, 99.0] {
            let u = f.forward(yi);
            assert!(u > 0.0 && u <= 1.0, "u={u} out of (0,1]");
        }
        // Strictly increasing.
        assert!(f.forward(10.0) < f.forward(80.0));
        // Round-trips within a knot-spacing tolerance.
        approx(f.inverse(f.forward(37.0)), 37.0, 2.0);
        // Density is positive.
        assert!(f.density(50.0) > 0.0);
    }

    #[test]
    fn marginal_base_cdf_ignores_expansion_padding() {
        let y = vec![0.0, 1.0, 2.0, 5.0];
        let f = BaseCdf::fit(&y, BaseCdfKind::Marginal, 8, 0.25);

        match f {
            BaseCdf::Marginal { knots_y, knots_u } => {
                assert_eq!(knots_y.first().copied(), Some(0.0));
                assert_eq!(knots_y.last().copied(), Some(5.0));
                assert_eq!(knots_u.first().copied(), Some(0.0));
                assert_eq!(knots_u.last().copied(), Some(1.0));
            }
            other => panic!("expected marginal base CDF, got {other:?}"),
        }
    }

    #[test]
    fn marginal_expanded_uses_expanded_quantile_anchors() {
        let y = vec![0.0, 1.0, 2.0, 5.0];
        let f = BaseCdf::fit(&y, BaseCdfKind::MarginalExpanded, 4, 0.25);

        match f {
            BaseCdf::Marginal { knots_y, knots_u } => {
                assert_eq!(knots_y, vec![-1.25, 1.0, 2.0, 6.25]);
                assert_eq!(knots_u, vec![0.0, 0.25, 0.5, 1.0]);
            }
            other => panic!("expected marginal base CDF, got {other:?}"),
        }
    }

    #[test]
    fn marginal_expanded_keeps_first_probability_for_duplicate_quantiles() {
        let y = vec![0.0, 0.0, 1.0, 1.0, 2.0];
        let f = BaseCdf::fit(&y, BaseCdfKind::MarginalExpanded, 4, 0.25);

        match f {
            BaseCdf::Marginal { knots_y, knots_u } => {
                assert_eq!(knots_y, vec![-0.5, 0.0, 1.0, 2.5]);
                assert_eq!(knots_u, vec![0.0, 0.25, 0.5, 1.0]);
            }
            other => panic!("expected marginal base CDF, got {other:?}"),
        }
    }

    #[test]
    fn marginal_expanded_with_zero_expansion_uses_observed_support() {
        let f = BaseCdf::fit(&[0.0, 5.0], BaseCdfKind::MarginalExpanded, 2, 0.0);

        match f {
            BaseCdf::Marginal { knots_y, knots_u } => {
                assert_eq!(knots_y, vec![0.0, 5.0]);
                assert_eq!(knots_u, vec![0.0, 1.0]);
            }
            other => panic!("expected marginal base CDF, got {other:?}"),
        }
    }

    #[test]
    fn constant_y_does_not_panic_and_is_invertible() {
        let y = vec![7.5_f64; 50];
        for kind in [
            BaseCdfKind::Marginal,
            BaseCdfKind::Affine,
            BaseCdfKind::MarginalExpanded,
        ] {
            let f = BaseCdf::fit(&y, kind, 16, 0.05);
            let u = f.forward(7.5);
            assert!(u > 0.0 && u <= 1.0, "u={u}");
            let _ = f.inverse(u);
            assert!(f.density(7.5).is_finite());
        }
        // Large-magnitude constant target (would collapse lo==hi without the span floor).
        let big = vec![1e12_f64; 50];
        let f = BaseCdf::fit(&big, BaseCdfKind::Marginal, 16, 0.05);
        let u = f.forward(1e12);
        assert!(u > 0.0 && u <= 1.0);
        let _ = f.inverse(u);
    }

    #[test]
    fn serialized_kind_discriminants() {
        assert_eq!(
            bincode::serialize(&BaseCdfKind::Marginal).unwrap(),
            0_u32.to_le_bytes()
        );
        assert_eq!(
            bincode::serialize(&BaseCdfKind::Affine).unwrap(),
            1_u32.to_le_bytes()
        );
        assert_eq!(
            bincode::serialize(&BaseCdfKind::MarginalExpanded).unwrap(),
            2_u32.to_le_bytes()
        );
    }

    #[test]
    fn marginal_expanded_density_is_positive_only_inside_expanded_support() {
        let f = BaseCdf::fit(&[0.0, 2.0], BaseCdfKind::MarginalExpanded, 4, 0.25);

        assert!(f.density(-0.25) > 0.0);
        assert!(f.density(2.25) > 0.0);
        assert_eq!(f.density(-0.500_001), 0.0);
        assert_eq!(f.density(2.500_001), 0.0);
    }

    #[test]
    fn affine_density_is_zero_outside_support() {
        let f = BaseCdf::fit(&[0.0, 2.0], BaseCdfKind::Affine, 0, 0.25);

        assert!(f.density(-0.25) > 0.0);
        assert!(f.density(2.25) > 0.0);
        assert_eq!(f.density(-0.500_001), 0.0);
        assert_eq!(f.density(2.500_001), 0.0);
    }
}
