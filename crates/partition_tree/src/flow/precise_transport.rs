//! Evaluation of steep transport paths with an unevaluated two-float sum.
use super::{CDF_ROUNDOFF, PiecewiseLinearMap};

#[derive(Clone, Copy)]
pub(crate) struct Wide {
    hi: f64,
    lo: f64,
}

impl From<f64> for Wide {
    fn from(hi: f64) -> Self {
        Self { hi, lo: 0.0 }
    }
}

impl Wide {
    pub(crate) fn rounded(self) -> f64 {
        self.hi
    }

    pub(crate) fn distance(self, lower: Self) -> f64 {
        self.sub(lower).rounded()
    }

    // Error-free sum, including cancellation between opposite signs.
    fn sum(a: f64, b: f64) -> Self {
        let hi = a + b;
        let delta = hi - a;
        let lo = (a - (hi - delta)) + (b - delta);
        Self { hi, lo }
    }

    fn add(self, other: Self) -> Self {
        let sum = Self::sum(self.hi, other.hi);
        Self::sum(sum.hi, sum.lo + self.lo + other.lo)
    }

    fn sub(self, other: Self) -> Self {
        self.add(Self {
            hi: -other.hi,
            lo: -other.lo,
        })
    }

    fn mul(self, other: Self) -> Self {
        let hi = self.hi * other.hi;
        let lo = self.hi.mul_add(other.hi, -hi) + self.hi * other.lo + self.lo * other.hi;
        Self::sum(hi, lo)
    }

    fn div(self, other: Self) -> Self {
        let hi = self.hi / other.hi;
        let remainder = self.sub(other.mul(hi.into()));
        Self::sum(hi, remainder.hi / other.hi)
    }

    fn interpolate(self, xs: &[f64], ys: &[f64]) -> Self {
        let i = xs
            .partition_point(|&x| x < self.hi || (x == self.hi && self.lo >= 0.0))
            .saturating_sub(1)
            .min(xs.len() - 2);
        if self.lo == 0.0 {
            if self.hi == xs[i] {
                return ys[i].into();
            }
            if self.hi == xs[i + 1] {
                return ys[i + 1].into();
            }
        }
        let dx = Self::sum(xs[i + 1], -xs[i]);
        let dy = Self::sum(ys[i + 1], -ys[i]);
        self.sub(xs[i].into()).div(dx).mul(dy).add(ys[i].into())
    }

    pub(crate) fn eval(self, map: &PiecewiseLinearMap) -> Self {
        self.interpolate(&map.knots_x, &map.knots_y)
    }
}

pub(super) fn compose(maps: &[&PiecewiseLinearMap]) -> PiecewiseLinearMap {
    let eval = |x: f64| {
        maps.iter()
            .fold(Wide::from(x), |v, map| v.eval(map))
            .rounded()
    };
    let mut xs = vec![0.0, 1.0];
    let mut neighbors = Vec::new();
    for (i, map) in maps.iter().enumerate() {
        for &knot in map.interior_knots() {
            let x = maps[..i].iter().rev().fold(Wide::from(knot), |v, earlier| {
                v.interpolate(&earlier.knots_y, &earlier.knots_x)
            });
            xs.push(x.hi);
            // The kink may lie strictly between adjacent f64 inputs. Sampling
            // both sides keeps its mass local while preserving all representable queries.
            if x.lo < 0.0 && x.hi > 0.0 {
                neighbors.push(x.hi.next_down());
            } else if x.lo > 0.0 && x.hi < 1.0 {
                neighbors.push(x.hi.next_up());
            }
        }
    }
    xs.sort_unstable_by(f64::total_cmp);
    xs.dedup();
    let mut map = PiecewiseLinearMap {
        knots_y: xs.iter().copied().map(eval).collect(),
        knots_x: xs,
    };
    // Keep a neighboring input only if rounding the corner distorts the CDF
    // there. Extra one-ulp segments in gently sloping regions lose density precision.
    neighbors.sort_unstable_by(f64::total_cmp);
    neighbors.dedup();
    let mut points = Vec::new();
    for x in neighbors {
        let y = eval(x);
        if (map.eval(x) - y).abs() > CDF_ROUNDOFF {
            points.push((x, y));
        }
    }
    if !points.is_empty() {
        points.extend(map.knots_x.into_iter().zip(map.knots_y));
        points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        (map.knots_x, map.knots_y) = points.into_iter().unzip();
    }
    PiecewiseLinearMap::repair_ordinates_to_strict(&mut map.knots_y);
    map
}
