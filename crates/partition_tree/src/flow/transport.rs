//! Scalar piecewise-linear monotone maps on `[0,1] → [0,1]`.
//!
//! Used to represent a layer's conditional CDF `Φ_t(·|x)`, its damped form
//! `Ψ_t`, and composed maps.

#[path = "precise_transport.rs"]
mod precise;

pub(crate) use precise::Wide;

/// Absolute CDF roundoff allowance on the unit interval, about 2.3e-13.
pub(crate) const CDF_ROUNDOFF: f64 = 1024.0 * f64::EPSILON;

/// A strictly increasing piecewise-linear bijection of `[0,1]` onto `[0,1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PiecewiseLinearMap {
    /// Input breakpoints, strictly increasing, `knots_x[0] == 0.0`,
    /// `*knots_x.last() == 1.0`.
    pub knots_x: Vec<f64>,
    /// Output values at the breakpoints, strictly increasing,
    /// `knots_y[0] == 0.0`, `*knots_y.last() == 1.0`.
    pub knots_y: Vec<f64>,
}

impl PiecewiseLinearMap {
    fn has_strict_ordinates(knots_y: &[f64]) -> bool {
        knots_y.windows(2).all(|window| window[0] < window[1])
    }

    fn next_up_nonnegative(value: f64) -> f64 {
        debug_assert!(value.is_finite() && value >= 0.0);
        f64::from_bits(value.to_bits() + 1)
    }

    fn next_down_positive(value: f64) -> f64 {
        debug_assert!(value.is_finite() && value > 0.0);
        f64::from_bits(value.to_bits() - 1)
    }

    pub(crate) fn repair_ordinates_to_strict(knots_y: &mut [f64]) {
        // Exact composition is strictly increasing, but a positive interval mass
        // can round away after the prefix sum reaches a large ordinate. Project
        // only such invalid ordinates to the nearest representable value that
        // leaves strict room on each side. Valid prefix sums remain bit-for-bit
        // unchanged.
        for index in 1..knots_y.len() - 1 {
            if knots_y[index] <= knots_y[index - 1] {
                knots_y[index] = Self::next_up_nonnegative(knots_y[index - 1]);
            }
        }
        for index in (1..knots_y.len() - 1).rev() {
            if knots_y[index] >= knots_y[index + 1] {
                knots_y[index] = Self::next_down_positive(knots_y[index + 1]);
            }
        }
    }

    pub fn identity() -> Self {
        Self {
            knots_x: vec![0.0, 1.0],
            knots_y: vec![0.0, 1.0],
        }
    }

    /// Build the CDF of a piecewise-constant density given `(density, low, high)`
    /// slices that tile `[0,1]` in increasing order. Slices are sorted by `low`;
    /// the running integral becomes `knots_y`. Densities need not sum to exactly
    /// 1 — the result is rescaled so `knots_y` ends at 1.
    pub fn from_density_segments(segments: &[(f64, f64, f64)]) -> Self {
        let mut segs = segments.to_vec();
        segs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        Self::from_sorted_density_segments(&segs)
    }

    pub(super) fn from_sorted_density_segments(segs: &[(f64, f64, f64)]) -> Self {
        assert!(!segs.is_empty(), "need at least one segment");
        let mut knots_x = Vec::with_capacity(segs.len() + 1);
        let mut knots_y = Vec::with_capacity(segs.len() + 1);
        knots_x.push(0.0);
        knots_y.push(0.0);

        let mut acc = 0.0;
        for &(d, lo, hi) in segs {
            let width = hi - lo;
            debug_assert!(width > 0.0, "segment must have positive width");
            acc += d.max(0.0) * width;
            knots_x.push(hi);
            knots_y.push(acc);
        }
        // Force endpoints and rescale to [0,1].
        let total = *knots_y.last().unwrap();
        assert!(total > 0.0, "total density mass must be positive");
        for y in knots_y.iter_mut() {
            *y /= total;
        }
        let n = knots_x.len();
        knots_x[0] = 0.0;
        knots_x[n - 1] = 1.0;
        knots_y[0] = 0.0;
        knots_y[n - 1] = 1.0;
        if !Self::has_strict_ordinates(&knots_y)
            && segs.iter().all(|(density, _, _)| *density > 0.0)
        {
            Self::repair_ordinates_to_strict(&mut knots_y);
        }
        Self { knots_x, knots_y }
    }

    fn convex_combination_impl(maps: &[&Self], weights: &[f64]) -> Result<Self, String> {
        if maps.is_empty() {
            return Err("convex combination requires at least one map".to_owned());
        }
        if maps.len() != weights.len() {
            return Err(format!(
                "convex combination needs one weight per map; got {} maps and {} weights",
                maps.len(),
                weights.len()
            ));
        }
        if weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        {
            return Err("convex combination weights must be finite and non-negative".to_owned());
        }

        let total_weight: f64 = weights.iter().sum();
        if !total_weight.is_finite() || total_weight <= 0.0 {
            return Err("convex combination weights must have a positive finite total".to_owned());
        }
        let normalized_weights: Vec<f64> =
            weights.iter().map(|weight| weight / total_weight).collect();

        let mut knots_x = maps
            .iter()
            .flat_map(|map| map.knots_x.iter().copied())
            .collect::<Vec<_>>();
        knots_x.sort_by(f64::total_cmp);
        knots_x.dedup();
        knots_x[0] = 0.0;
        *knots_x.last_mut().unwrap() = 1.0;

        let mut cursors = vec![0; maps.len()];
        let mut knots_y = Vec::with_capacity(knots_x.len());
        knots_y.push(0.0);
        for window in knots_x.windows(2) {
            let (low, high) = (window[0], window[1]);
            let interval_width = high - low;
            let mut interval_mass = 0.0;
            let mut compensation = 0.0;

            for ((map, &weight), cursor) in
                maps.iter().zip(&normalized_weights).zip(cursors.iter_mut())
            {
                while *cursor + 1 < map.knots_x.len() - 1 && map.knots_x[*cursor + 1] <= low {
                    *cursor += 1;
                }
                let map_width = map.knots_x[*cursor + 1] - map.knots_x[*cursor];
                let map_mass = map.knots_y[*cursor + 1] - map.knots_y[*cursor];
                // The union interval is contained in the selected map interval,
                // so this ratio is in (0, 1]. Multiplying mass by that ratio
                // avoids the overflowing `map_mass / map_width` intermediate
                // that can occur when composition creates a subnormal-width
                // interval.
                let term = weight * map_mass * (interval_width / map_width);
                let adjusted = term - compensation;
                let updated = interval_mass + adjusted;
                compensation = (updated - interval_mass) - adjusted;
                interval_mass = updated;
            }

            if !interval_mass.is_finite() || interval_mass < 0.0 {
                return Err(format!(
                    "convex combination produced a negative or non-finite mass on ({low}, {high}]"
                ));
            }
            let previous = *knots_y.last().unwrap();
            knots_y.push(previous + interval_mass);
        }

        if !knots_y.iter().all(|ordinate| ordinate.is_finite()) {
            return Err("convex combination produced non-finite raw ordinates".to_owned());
        }
        *knots_y.last_mut().unwrap() = 1.0;
        if !Self::has_strict_ordinates(&knots_y) {
            Self::repair_ordinates_to_strict(&mut knots_y);
        }
        if knots_y.first() != Some(&0.0)
            || knots_y.last() != Some(&1.0)
            || !knots_y.iter().all(|ordinate| ordinate.is_finite())
            || !Self::has_strict_ordinates(&knots_y)
        {
            return Err("convex combination could not preserve strict finite ordinates".to_owned());
        }

        Ok(Self { knots_x, knots_y })
    }

    pub(crate) fn weighted_average(
        left: &Self,
        left_count: usize,
        right: &Self,
        right_count: usize,
    ) -> Result<Self, String> {
        if left_count == 0 || right_count == 0 {
            return Err("weighted map average requires positive member counts".to_string());
        }
        Self::convex_combination_impl(&[left, right], &[left_count as f64, right_count as f64])
    }

    /// Return the pointwise convex combination of terminal transport maps.
    ///
    /// The result retains every exactly distinct input knot, so adjacent knots
    /// from distinct member splits remain separate intervals in the averaged map.
    #[cfg(test)]
    pub(crate) fn convex_combination(maps: &[&Self], weights: &[f64]) -> Result<Self, String> {
        Self::convex_combination_impl(maps, weights)
    }

    fn locate(breaks: &[f64], v: f64) -> usize {
        // Return piece index i such that breaks[i] <= v <= breaks[i+1].
        let v = v.clamp(breaks[0], breaks[breaks.len() - 1]);
        match breaks.binary_search_by(|b| b.partial_cmp(&v).unwrap()) {
            Ok(i) => i.min(breaks.len() - 2),
            Err(i) => (i - 1).min(breaks.len() - 2),
        }
    }

    /// Result of interpolating inside one segment: the upper input endpoint maps
    /// exactly to `out1`, and a finite result is bounded above by `out1`.
    /// Only the upper bound needs a check: the fraction and the segment's output
    /// width are non-negative, so rounding can only overshoot upward. A non-finite
    /// result (including NaN and +inf), or a segment whose outputs are not ordered,
    /// is returned unchanged for the caller to reject.
    #[inline]
    fn bounded(query: f64, in1: f64, out0: f64, out1: f64, result: f64) -> f64 {
        if query == in1 {
            out1
        } else if result > out1 {
            Self::overshoot(out0, out1, result)
        } else {
            result
        }
    }

    #[cold]
    #[inline(never)]
    fn overshoot(out0: f64, out1: f64, result: f64) -> f64 {
        if result.is_finite() && out0 <= out1 {
            out1
        } else {
            result
        }
    }

    fn eval_with_cursor(&self, value: f64, cursor: &mut usize) -> f64 {
        while *cursor + 1 < self.knots_x.len() - 1 && self.knots_x[*cursor + 1] <= value {
            *cursor += 1;
        }
        let (x0, x1) = (self.knots_x[*cursor], self.knots_x[*cursor + 1]);
        let (y0, y1) = (self.knots_y[*cursor], self.knots_y[*cursor + 1]);
        let fraction = (value.clamp(x0, x1) - x0) / (x1 - x0);
        Self::bounded(value, x1, y0, y1, fraction.mul_add(y1 - y0, y0))
    }

    fn eval_segment(&self, i: usize, x: f64) -> (f64, f64) {
        let (x0, x1) = (self.knots_x[i], self.knots_x[i + 1]);
        let (y0, y1) = (self.knots_y[i], self.knots_y[i + 1]);
        let t = if x1 > x0 {
            (x.clamp(x0, x1) - x0) / (x1 - x0)
        } else {
            0.0
        };
        let slope = if x1 > x0 { (y1 - y0) / (x1 - x0) } else { 0.0 };
        (Self::bounded(x, x1, y0, y1, y0 + t * (y1 - y0)), slope)
    }

    pub fn eval_with_slope(&self, x: f64) -> (f64, f64) {
        self.eval_segment(Self::locate(&self.knots_x, x), x)
    }

    pub(crate) fn eval_with_error(&self, x: f64, input_error: f64) -> (f64, f64) {
        let i = Self::locate(&self.knots_x, x);
        let (value, slope) = self.eval_segment(i, x);
        let propagated = if input_error == 0.0 {
            0.0
        } else if x - self.knots_x[i] >= input_error && self.knots_x[i + 1] - x >= input_error {
            input_error * slope
        } else {
            // The uncertainty can cross a knot with a different slope.
            let low = self.eval((x - input_error).next_down().max(0.0));
            let high = self.eval((x + input_error).next_up().min(1.0));
            (value - low).max(high - value)
        };
        (value, propagated + 4.0 * f64::EPSILON * value)
    }

    pub fn eval(&self, x: f64) -> f64 {
        self.eval_with_slope(x).0
    }

    pub(crate) fn near_corner(&self, x: f64, error: f64) -> bool {
        let i = Self::locate(&self.knots_x, x);
        (i > 0 && x - self.knots_x[i] <= error)
            || (i + 1 < self.knots_x.len() - 1 && self.knots_x[i + 1] - x <= error)
    }

    /// Integrate a unit-space interval without subtracting nearly equal CDF values.
    pub(crate) fn interval_mass(&self, low: f64, high: f64) -> f64 {
        let mut i = Self::locate(&self.knots_x, low);
        let mut left = low;
        let mut mass = 0.0;
        while left < high {
            let right = self.knots_x[i + 1].min(high);
            let fraction = (right - left) / (self.knots_x[i + 1] - self.knots_x[i]);
            mass += fraction * (self.knots_y[i + 1] - self.knots_y[i]);
            left = right;
            i += 1;
        }
        mass
    }

    pub fn slope(&self, x: f64) -> f64 {
        self.eval_with_slope(x).1
    }

    pub fn invert(&self, y: f64) -> f64 {
        let i = Self::locate(&self.knots_y, y);
        let (x0, x1) = (self.knots_x[i], self.knots_x[i + 1]);
        let (y0, y1) = (self.knots_y[i], self.knots_y[i + 1]);
        let t = if y1 > y0 {
            (y.clamp(y0, y1) - y0) / (y1 - y0)
        } else {
            0.0
        };
        Self::bounded(y, y1, x0, x1, x0 + t * (x1 - x0))
    }

    #[cfg(test)]
    fn compose_sort_reference(&self, inner: &Self) -> Self {
        let outer_preimages = self
            .knots_x
            .iter()
            .map(|&knot| inner.invert(knot))
            .collect::<Vec<_>>();
        let mut knots_x = Vec::with_capacity(inner.knots_x.len() + self.knots_x.len());
        knots_x.extend_from_slice(&inner.knots_x);
        knots_x.extend_from_slice(&outer_preimages);
        knots_x.sort_by(f64::total_cmp);
        knots_x.dedup();
        knots_x[0] = 0.0;
        *knots_x.last_mut().unwrap() = 1.0;

        let mut inner_cursor = 0;
        let mut outer_cursor = 0;
        let mut knots_y = knots_x
            .iter()
            .map(|&x| {
                let inner_value = inner.eval_with_cursor(x, &mut inner_cursor);
                self.eval_with_cursor(inner_value, &mut outer_cursor)
            })
            .collect::<Vec<_>>();
        assert!(
            knots_y.iter().all(|value| value.is_finite()),
            "composition produced non-finite raw ordinates: {knots_y:?}"
        );
        knots_y[0] = 0.0;
        *knots_y.last_mut().unwrap() = 1.0;
        if !Self::has_strict_ordinates(&knots_y) {
            Self::repair_ordinates_to_strict(&mut knots_y);
        }
        assert!(
            knots_y.first() == Some(&0.0)
                && knots_y.last() == Some(&1.0)
                && knots_y.iter().all(|value| value.is_finite())
                && Self::has_strict_ordinates(&knots_y),
            "composed map ordinates must be finite and strictly increasing: {knots_y:?}"
        );
        Self { knots_x, knots_y }
    }

    pub(super) fn invert_with_cursor(&self, value: f64, cursor: &mut usize) -> f64 {
        let value = value.clamp(self.knots_y[0], self.knots_y[self.knots_y.len() - 1]);
        while *cursor + 1 < self.knots_y.len() - 1 && self.knots_y[*cursor + 1] <= value {
            *cursor += 1;
        }
        let (x0, x1) = (self.knots_x[*cursor], self.knots_x[*cursor + 1]);
        let (y0, y1) = (self.knots_y[*cursor], self.knots_y[*cursor + 1]);
        let fraction = (value.clamp(y0, y1) - y0) / (y1 - y0);
        Self::bounded(value, y1, x0, x1, x0 + fraction * (x1 - x0))
    }

    fn merge_sorted_unique(left: &[f64], right: &[f64]) -> Vec<f64> {
        let mut merged = Vec::with_capacity(left.len() + right.len());
        let (mut left_index, mut right_index) = (0, 0);
        while left_index < left.len() || right_index < right.len() {
            let next = if right_index == right.len()
                || (left_index < left.len()
                    && left[left_index].total_cmp(&right[right_index]).is_le())
            {
                let value = left[left_index];
                left_index += 1;
                value
            } else {
                let value = right[right_index];
                right_index += 1;
                value
            };
            if merged.last().copied() != Some(next) {
                merged.push(next);
            }
        }
        merged
    }

    fn compose_linear(&self, inner: &Self) -> Self {
        let mut inverse_cursor = 0;
        let outer_preimages = self
            .knots_x
            .iter()
            .map(|&knot| inner.invert_with_cursor(knot, &mut inverse_cursor))
            .collect::<Vec<_>>();
        let mut knots_x = Self::merge_sorted_unique(&inner.knots_x, &outer_preimages);
        knots_x[0] = 0.0;
        *knots_x.last_mut().unwrap() = 1.0;

        let mut inner_cursor = 0;
        let mut outer_cursor = 0;
        let mut knots_y = knots_x
            .iter()
            .map(|&x| {
                let inner_value = inner.eval_with_cursor(x, &mut inner_cursor);
                self.eval_with_cursor(inner_value, &mut outer_cursor)
            })
            .collect::<Vec<_>>();
        assert!(
            knots_y.iter().all(|value| value.is_finite()),
            "composition produced non-finite raw ordinates: {knots_y:?}"
        );
        knots_y[0] = 0.0;
        *knots_y.last_mut().unwrap() = 1.0;
        if !Self::has_strict_ordinates(&knots_y) {
            Self::repair_ordinates_to_strict(&mut knots_y);
        }
        assert!(
            knots_y.first() == Some(&0.0)
                && knots_y.last() == Some(&1.0)
                && knots_y.iter().all(|value| value.is_finite())
                && Self::has_strict_ordinates(&knots_y),
            "composed map ordinates must be finite and strictly increasing: {knots_y:?}"
        );
        Self { knots_x, knots_y }
    }

    pub fn compose(&self, inner: &Self) -> Self {
        self.try_compose(inner)
            .unwrap_or_else(|| precise::compose(&[inner, self]))
    }

    /// A steep intermediate needs its original layer coordinates, before any rounding.
    pub(crate) fn try_compose(&self, inner: &Self) -> Option<Self> {
        if self.is_steep() || inner.is_steep() {
            return None;
        }
        let composed = self.compose_linear(inner);
        (!composed.is_steep()).then_some(composed)
    }

    /// A one-ulp perturbation of the input can exceed the CDF roundoff allowance.
    fn is_steep(&self) -> bool {
        self.knots_x
            .windows(2)
            .zip(self.knots_y.windows(2))
            .any(|(x, y)| (y[1] - y[0]) * x[1] > (CDF_ROUNDOFF / f64::EPSILON) * (x[1] - x[0]))
    }

    pub(crate) fn compose_precisely(maps: &[&Self]) -> Self {
        precise::compose(maps)
    }

    pub fn compose_sequence<'a>(maps: impl IntoIterator<Item = &'a Self>) -> Self {
        let maps = maps.into_iter().collect::<Vec<_>>();
        let mut level = maps.iter().map(|&map| map.clone()).collect::<Vec<_>>();
        if level.is_empty() {
            return Self::identity();
        }
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            for pair in level.chunks(2) {
                next.push(if pair.len() == 2 {
                    let Some(composed) = pair[1].try_compose(&pair[0]) else {
                        return Self::compose_precisely(&maps);
                    };
                    composed
                } else {
                    pair[0].clone()
                });
            }
            level = next;
        }
        level.pop().unwrap()
    }

    /// `(1-eta)·id + eta·self`. Mixes the map with the identity, giving slopes
    /// bounded below by `1-eta` (invertibility floor). Knots (in x) are unchanged.
    pub fn damp(&self, eta: f64) -> Self {
        self.clone().into_damped(eta)
    }

    pub(super) fn into_damped(mut self, eta: f64) -> Self {
        for (&x, y) in self.knots_x.iter().zip(&mut self.knots_y) {
            *y = (1.0 - eta) * x + eta * *y;
        }
        if eta < 1.0 && !Self::has_strict_ordinates(&self.knots_y) {
            Self::repair_ordinates_to_strict(&mut self.knots_y);
        }
        self
    }

    pub fn interior_knots(&self) -> &[f64] {
        &self.knots_x[1..self.knots_x.len() - 1]
    }
}

/// Maps captured from a fitted layer stack where an outer knot falls within a few
/// ulps of an inner ordinate. Returns `(inner, outer)`.
#[cfg(test)]
pub(crate) fn near_boundary_composition_maps() -> (PiecewiseLinearMap, PiecewiseLinearMap) {
    let inner = PiecewiseLinearMap {
        knots_x: vec![
            0.0,
            0.11550208211515305,
            0.11754902195800787,
            0.11779783696683752,
            0.23287619449660085,
            0.7606723017921792,
            0.7608424635978611,
            0.8781325622065684,
            0.878339142463897,
            0.8821431831221553,
            0.8822202336164207,
            1.0,
        ],
        knots_y: vec![
            0.0,
            0.11719782089715361,
            0.11930584481024142,
            0.1195627737908402,
            0.23618677895272538,
            0.7642921151817275,
            0.7644628532373835,
            0.8825057072555911,
            0.8827125570972366,
            0.8865022670575978,
            0.886576691807543,
            1.0,
        ],
    };
    let outer = PiecewiseLinearMap {
        knots_x: vec![
            0.0,
            0.11767766955205429,
            0.11841744361884468,
            0.7642921151817273,
            0.7642921151817275,
            0.8817482149930015,
            0.8820890577513116,
            1.0,
        ],
        knots_y: vec![
            0.0,
            0.11720080111877092,
            0.11793974316609465,
            0.7645221022307852,
            0.7645221022307854,
            0.8826266591913594,
            0.8829673527887895,
            1.0,
        ],
    };
    (inner, outer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }

    #[test]
    fn uniform_density_is_identity_cdf() {
        // One slice of density 1 over [0,1] → identity CDF.
        let m = PiecewiseLinearMap::from_density_segments(&[(1.0, 0.0, 1.0)]);
        approx(m.eval(0.0), 0.0);
        approx(m.eval(0.5), 0.5);
        approx(m.eval(1.0), 1.0);
        approx(m.slope(0.3), 1.0);
    }

    #[test]
    fn two_slice_cdf_is_piecewise_linear() {
        // Density 1.5 on [0,0.5], 0.5 on [0.5,1] → integrates to 1.
        let m = PiecewiseLinearMap::from_density_segments(&[(1.5, 0.0, 0.5), (0.5, 0.5, 1.0)]);
        approx(m.eval(0.0), 0.0);
        approx(m.eval(0.5), 0.75);
        approx(m.eval(1.0), 1.0);
        approx(m.slope(0.25), 1.5);
        approx(m.slope(0.75), 0.5);
    }

    #[test]
    fn invert_is_inverse_of_eval() {
        let m = PiecewiseLinearMap::from_density_segments(&[(1.5, 0.0, 0.5), (0.5, 0.5, 1.0)]);
        for &x in &[0.0, 0.1, 0.5, 0.73, 1.0] {
            approx(m.invert(m.eval(x)), x);
        }
    }

    #[test]
    fn damp_floors_slope_at_one_minus_eta() {
        // A degenerate slice with zero density somewhere → damped slope ≥ 1-eta.
        let m = PiecewiseLinearMap::from_density_segments(&[(2.0, 0.0, 0.5), (0.0, 0.5, 1.0)]);
        let d = m.damp(0.3);
        approx(d.eval(0.0), 0.0);
        approx(d.eval(1.0), 1.0);
        // On [0.5,1] density is 0 ⇒ Φ slope 0 ⇒ damped slope = 1-eta = 0.7.
        approx(d.slope(0.75), 0.7);
        // Still invertible.
        for &x in &[0.0, 0.25, 0.5, 0.9, 1.0] {
            approx(d.invert(d.eval(x)), x);
        }
    }

    #[test]
    fn composition_matches_sequential_eval_invert_and_slope() {
        let inner =
            PiecewiseLinearMap::from_density_segments(&[(1.5, 0.0, 0.4), (2.0 / 3.0, 0.4, 1.0)])
                .damp(0.4);
        let outer = PiecewiseLinearMap::from_density_segments(&[(0.5, 0.0, 0.6), (1.75, 0.6, 1.0)])
            .damp(0.3);
        let composed = outer.compose(&inner);

        for step in 0..=1000 {
            let u = step as f64 / 1000.0;
            approx(composed.eval(u), outer.eval(inner.eval(u)));
            approx(composed.invert(outer.eval(inner.eval(u))), u);
        }
        for window in composed.knots_x.windows(2) {
            let mid = 0.5 * (window[0] + window[1]);
            approx(
                composed.slope(mid),
                outer.slope(inner.eval(mid)) * inner.slope(mid),
            );
        }
    }

    #[test]
    fn linear_compose_matches_sort_reference_bit_for_bit() {
        let close = 0.5 + 5e-13;
        let maps = vec![
            PiecewiseLinearMap::identity(),
            PiecewiseLinearMap::from_density_segments(&[(1.5, 0.0, 0.4), (2.0 / 3.0, 0.4, 1.0)]),
            PiecewiseLinearMap::from_density_segments(&[(0.5, 0.0, 0.75), (2.5, 0.75, 1.0)]),
            PiecewiseLinearMap {
                knots_x: vec![0.0, 0.5, close, 1.0],
                knots_y: vec![0.0, 0.25, 0.75, 1.0],
            },
        ];
        for outer in &maps {
            for inner in &maps {
                let expected = outer.compose_sort_reference(inner);
                let actual = outer.compose_linear(inner);
                assert_eq!(actual.knots_x, expected.knots_x);
                assert_eq!(
                    actual
                        .knots_y
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .knots_y
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                );
            }
        }
    }

    #[test]
    fn composition_preserves_finite_strict_ordinates_under_rounding_pressure() {
        let almost_one = f64::from_bits(1.0_f64.to_bits() - 1);
        let map = PiecewiseLinearMap {
            knots_x: vec![0.0, 0.5, 1.0],
            knots_y: vec![0.0, almost_one, 1.0],
        };

        let composed = map.compose(&map);

        assert!(
            composed.knots_y.iter().all(|value| value.is_finite()),
            "non-finite composed ordinates: {:?}",
            composed.knots_y
        );
        assert_eq!(composed.knots_y.first(), Some(&0.0));
        assert_eq!(composed.knots_y.last(), Some(&1.0));
        assert!(
            composed
                .knots_y
                .windows(2)
                .all(|window| window[0] < window[1]),
            "composed ordinates are not strictly increasing: {:?}",
            composed.knots_y
        );
    }

    #[test]
    fn composition_with_identity_preserves_exact_distinct_close_knots_and_mass() {
        let low = 0.5;
        let high = low + 5e-13;
        let map = PiecewiseLinearMap {
            knots_x: vec![0.0, low, high, 1.0],
            knots_y: vec![0.0, 0.25, 0.75, 1.0],
        };
        let identity = PiecewiseLinearMap::identity();

        for composed in [identity.compose(&map), map.compose(&identity)] {
            assert_eq!(composed.knots_x, map.knots_x);
            for &x in &map.knots_x {
                assert_eq!(composed.eval(x).to_bits(), map.eval(x).to_bits());
            }
        }
    }

    #[test]
    fn two_layer_fold_matches_direct_evaluation_across_a_close_knot_interval() {
        let low = 0.5;
        let high = low + 5e-13;
        let first = PiecewiseLinearMap {
            knots_x: vec![0.0, low, high, 1.0],
            knots_y: vec![0.0, 0.25, 0.75, 1.0],
        };
        let second =
            PiecewiseLinearMap::from_density_segments(&[(0.5, 0.0, 0.75), (2.5, 0.75, 1.0)]);

        let folded = PiecewiseLinearMap::compose_sequence([&first, &second]);

        assert!(folded.knots_x.contains(&low));
        assert!(folded.knots_x.contains(&high));
        for x in [low, 0.5 * (low + high), high] {
            approx(folded.eval(x), second.eval(first.eval(x)));
        }
    }

    #[test]
    #[should_panic(expected = "composition produced non-finite raw ordinates")]
    fn composition_rejects_nonfinite_raw_ordinates() {
        let nonfinite = PiecewiseLinearMap {
            knots_x: vec![0.0, 0.5, 1.0],
            knots_y: vec![0.0, f64::NAN, 1.0],
        };

        nonfinite.compose(&PiecewiseLinearMap::identity());
    }

    #[test]
    fn composition_sequence_matches_ordered_stack() {
        let maps: Vec<PiecewiseLinearMap> = (0..7)
            .map(|index| {
                let cut = 0.2 + 0.08 * index as f64;
                let left_density = 0.6 + 0.05 * index as f64;
                let right_density = (1.0 - left_density * cut) / (1.0 - cut);
                PiecewiseLinearMap::from_density_segments(&[
                    (left_density, 0.0, cut),
                    (right_density, cut, 1.0),
                ])
                .damp(0.25)
            })
            .collect();
        let composed = PiecewiseLinearMap::compose_sequence(maps.iter());

        for step in 0..=1000 {
            let u = step as f64 / 1000.0;
            let expected = maps.iter().fold(u, |value, map| map.eval(value));
            approx(composed.eval(u), expected);
            let recovered = maps
                .iter()
                .rev()
                .fold(expected, |value, map| map.invert(value));
            approx(composed.invert(expected), recovered);
        }
    }

    #[test]
    fn composition_sequence_of_no_maps_is_identity() {
        let composed =
            PiecewiseLinearMap::compose_sequence(std::iter::empty::<&PiecewiseLinearMap>());
        assert_eq!(composed, PiecewiseLinearMap::identity());
    }

    #[test]
    fn convex_combination_matches_weighted_pointwise_cdf() {
        let first =
            PiecewiseLinearMap::from_density_segments(&[(1.5, 0.0, 0.4), (2.0 / 3.0, 0.4, 1.0)]);
        let second =
            PiecewiseLinearMap::from_density_segments(&[(0.5, 0.0, 0.7), (13.0 / 6.0, 0.7, 1.0)]);
        let mixed =
            PiecewiseLinearMap::convex_combination(&[&first, &second], &[0.25, 0.75]).unwrap();

        for x in [0.0, 0.1, 0.4, 0.55, 0.7, 0.95, 1.0] {
            approx(mixed.eval(x), 0.25 * first.eval(x) + 0.75 * second.eval(x));
        }
        assert_eq!(mixed.knots_x, vec![0.0, 0.4, 0.7, 1.0]);
    }

    #[test]
    fn convex_combination_normalizes_uniform_weights() {
        let first = PiecewiseLinearMap::from_density_segments(&[(1.5, 0.0, 0.5), (0.5, 0.5, 1.0)]);
        let second = PiecewiseLinearMap::from_density_segments(&[(0.5, 0.0, 0.5), (1.5, 0.5, 1.0)]);
        let mixed =
            PiecewiseLinearMap::convex_combination(&[&first, &second], &[3.0, 3.0]).unwrap();

        // At x=0.25 the maps have CDFs 0.375 and 0.125, so their equal mixture is 0.25.
        approx(mixed.eval(0.25), 0.25);
        // At x=0.75 the maps have CDFs 0.875 and 0.625, so their equal mixture is 0.75.
        approx(mixed.eval(0.75), 0.75);
    }

    #[test]
    fn convex_combination_rejects_invalid_inputs() {
        let map = PiecewiseLinearMap::identity();

        assert!(PiecewiseLinearMap::convex_combination(&[], &[]).is_err());
        assert!(PiecewiseLinearMap::convex_combination(&[&map], &[]).is_err());
        assert!(PiecewiseLinearMap::convex_combination(&[&map], &[-1.0]).is_err());
        assert!(PiecewiseLinearMap::convex_combination(&[&map], &[f64::NAN]).is_err());
        assert!(PiecewiseLinearMap::convex_combination(&[&map], &[f64::INFINITY]).is_err());
        assert!(PiecewiseLinearMap::convex_combination(&[&map], &[0.0]).is_err());
        assert!(
            PiecewiseLinearMap::convex_combination(&[&map, &map], &[f64::MAX, f64::MAX]).is_err()
        );
    }

    #[test]
    fn convex_combination_uses_lower_interval_boundary_for_one_ulp_knot() {
        let low = f64::from_bits(1.0_f64.to_bits() - 3);
        let high = f64::from_bits(1.0_f64.to_bits() - 2);
        let first = PiecewiseLinearMap {
            knots_x: vec![0.0, low, 1.0],
            knots_y: vec![0.0, low, 1.0],
        };
        let second = PiecewiseLinearMap {
            knots_x: vec![0.0, high, 1.0],
            knots_y: vec![0.0, 1.0 / 3.0, 1.0],
        };

        let mixed =
            PiecewiseLinearMap::convex_combination(&[&first, &second], &[1.0, 1.0]).unwrap();

        // At high, the identity map is high and the second map is exactly 1/3.
        approx(mixed.eval(high), 0.5 * high + 1.0 / 6.0);
    }

    #[test]
    fn convex_combination_retains_exact_distinct_member_knots_and_invariants() {
        let low = 0.5_f64;
        let high = f64::from_bits(low.to_bits() + 1);
        let first = PiecewiseLinearMap {
            knots_x: vec![0.0, low, 1.0],
            knots_y: vec![0.0, 0.999_999, 1.0],
        };
        let second = PiecewiseLinearMap {
            knots_x: vec![0.0, high, 1.0],
            knots_y: vec![0.0, 0.000_001, 1.0],
        };
        let mixed =
            PiecewiseLinearMap::convex_combination(&[&first, &second], &[1.0, 1.0]).unwrap();

        assert_eq!(mixed.knots_x, vec![0.0, low, high, 1.0]);
        assert_eq!(mixed.knots_y.first(), Some(&0.0));
        assert_eq!(mixed.knots_y.last(), Some(&1.0));
        assert!(
            mixed.knots_y.windows(2).all(|window| window[0].is_finite()
                && window[1].is_finite()
                && window[0] < window[1])
        );
        for window in mixed.knots_x.windows(2) {
            let midpoint = 0.5 * (window[0] + window[1]);
            assert!(mixed.slope(midpoint).is_finite() && mixed.slope(midpoint) > 0.0);
        }
        let integrated_terminal_mass: f64 = mixed
            .knots_x
            .windows(2)
            .map(|window| {
                let midpoint = 0.5 * (window[0] + window[1]);
                mixed.slope(midpoint) * (window[1] - window[0])
            })
            .sum();
        approx(integrated_terminal_mass, 1.0);
        for x in [0.0, 0.25, low, high, 0.75, 1.0] {
            approx(mixed.invert(mixed.eval(x)), x);
        }
    }

    #[test]
    fn convex_combination_averages_mass_without_subnormal_slope_overflow() {
        let smallest_positive = f64::from_bits(1);
        let concentrated = PiecewiseLinearMap {
            knots_x: vec![0.0, smallest_positive, 1.0],
            knots_y: vec![0.0, 0.5, 1.0],
        };
        let identity = PiecewiseLinearMap::identity();

        let mixed =
            PiecewiseLinearMap::convex_combination(&[&concentrated, &identity], &[1.0, 1.0])
                .unwrap();

        assert_eq!(mixed.knots_x, concentrated.knots_x);
        assert_eq!(mixed.knots_y.first(), Some(&0.0));
        assert_eq!(mixed.knots_y.last(), Some(&1.0));
        assert_eq!(mixed.knots_y[1], 0.25);
        assert!(mixed.knots_y.windows(2).all(|window| window[0] < window[1]));
    }

    #[test]
    fn weighted_average_matches_all_map_oracle_with_unequal_counts() {
        let left = PiecewiseLinearMap::from_density_segments(&[(1.6, 0.0, 0.5), (0.4, 0.5, 1.0)]);
        let right =
            PiecewiseLinearMap::from_density_segments(&[(0.5, 0.0, 0.4), (4.0 / 3.0, 0.4, 1.0)]);
        let expected =
            PiecewiseLinearMap::convex_combination(&[&left, &right], &[3.0, 5.0]).unwrap();
        let actual = PiecewiseLinearMap::weighted_average(&left, 3, &right, 5).unwrap();

        assert_eq!(actual.knots_x, expected.knots_x);
        for &knot in &actual.knots_x {
            approx(actual.eval(knot), expected.eval(knot));
        }
    }

    #[test]
    fn weighted_average_retains_one_ulp_knots_and_subnormal_mass() {
        let smallest_positive = f64::from_bits(1);
        let low = 0.5_f64;
        let high = f64::from_bits(low.to_bits() + 1);
        let left = PiecewiseLinearMap {
            knots_x: vec![0.0, smallest_positive, low, 1.0],
            knots_y: vec![0.0, 0.25, 0.75, 1.0],
        };
        let right = PiecewiseLinearMap {
            knots_x: vec![0.0, high, 1.0],
            knots_y: vec![0.0, 0.2, 1.0],
        };

        let mixed = PiecewiseLinearMap::weighted_average(&left, 1, &right, 2).unwrap();

        assert_eq!(mixed.knots_x, vec![0.0, smallest_positive, low, high, 1.0]);
        assert_eq!(mixed.knots_y.first(), Some(&0.0));
        assert_eq!(mixed.knots_y.last(), Some(&1.0));
        assert!(mixed.knots_y.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn weighted_average_rejects_zero_counts() {
        let map = PiecewiseLinearMap::identity();
        assert!(PiecewiseLinearMap::weighted_average(&map, 0, &map, 1).is_err());
        assert!(PiecewiseLinearMap::weighted_average(&map, 1, &map, 0).is_err());
    }

    #[test]
    fn evaluation_methods_agree_on_linear_map() {
        let map = PiecewiseLinearMap {
            knots_x: vec![0.0, 0.25, 0.75, 1.0],
            knots_y: vec![0.0, 0.125, 0.375, 0.5],
        };
        for x in [-1.0_f64, 0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0, 2.0] {
            let expected = 0.5 * x.clamp(0.0, 1.0);
            let (value, slope) = map.eval_with_slope(x);
            assert_eq!(value, expected);
            assert_eq!(map.eval(x), expected);
            assert_eq!(slope, 0.5);
            assert_eq!(map.slope(x), 0.5);
        }
    }

    #[test]
    fn inverse_interpolation_stays_within_its_segment() {
        let x0 = 0.23287619449660085;
        let x1 = 0.7606723017921792;
        let y0 = 0.23618677895272538;
        let y1 = 0.7642921151817275;
        let map = PiecewiseLinearMap {
            knots_x: vec![0.0, x0, x1, 1.0],
            knots_y: vec![0.0, y0, y1, 1.0],
        };
        let queries = [0.7642921151817273, y1];

        let ordinary = queries.map(|q| map.invert(q));
        let mut cursor = 0;
        let scanned = queries.map(|q| map.invert_with_cursor(q, &mut cursor));

        for values in [ordinary, scanned] {
            assert!(values.iter().all(|v| v.is_finite()));
            assert!(values.iter().all(|&v| x0 <= v && v <= x1));
            assert!(values[0] <= values[1]);
            assert_eq!(values[1], x1);
        }
    }

    #[test]
    fn forward_interpolation_stays_within_its_segment() {
        let x0 = 0.23618677895272538;
        let x1 = 0.7642921151817275;
        let y0 = 0.23287619449660085;
        let y1 = 0.7606723017921792;
        let map = PiecewiseLinearMap {
            knots_x: vec![0.0, x0, x1, 1.0],
            knots_y: vec![0.0, y0, y1, 1.0],
        };
        let queries = [0.7642921151817273, x1];

        let ordinary = queries.map(|q| map.eval_with_slope(q).0);
        let mut cursor = 0;
        let scanned = queries.map(|q| map.eval_with_cursor(q, &mut cursor));

        for values in [ordinary, scanned] {
            assert!(values.iter().all(|v| v.is_finite()));
            assert!(values.iter().all(|&v| y0 <= v && v <= y1));
            assert!(values[0] <= values[1]);
            assert_eq!(values[1], y1);
        }
    }

    #[test]
    fn interpolation_is_bounded_and_exact_at_every_knot_and_neighbor() {
        let map = PiecewiseLinearMap {
            knots_x: vec![0.0, 0.1, 0.35, 0.9, 1.0],
            knots_y: vec![0.0, 0.2, 0.3, 0.8, 1.0],
        };
        let n = map.knots_x.len();
        let up = |v: f64| f64::from_bits(v.to_bits() + 1);
        let down = |v: f64| f64::from_bits(v.to_bits() - 1);

        for k in 0..n {
            for (queries_are_x, knots_in, knots_out) in [
                (true, &map.knots_x, &map.knots_y),
                (false, &map.knots_y, &map.knots_x),
            ] {
                let knot = knots_in[k];
                let mut probes = vec![knot];
                if k > 0 {
                    probes.push(down(knot));
                }
                if k + 1 < n {
                    probes.push(up(knot));
                }
                for q in probes {
                    // Output interval of every segment whose input interval contains q.
                    let lo = (0..n - 1)
                        .filter(|&i| knots_in[i] <= q && q <= knots_in[i + 1])
                        .map(|i| knots_out[i])
                        .fold(f64::INFINITY, f64::min);
                    let hi = (0..n - 1)
                        .filter(|&i| knots_in[i] <= q && q <= knots_in[i + 1])
                        .map(|i| knots_out[i + 1])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let mut cursor = 0;
                    let values = if queries_are_x {
                        [
                            map.eval_with_slope(q).0,
                            map.eval_with_cursor(q, &mut cursor),
                        ]
                    } else {
                        [map.invert(q), map.invert_with_cursor(q, &mut cursor)]
                    };
                    for v in values {
                        assert!(
                            lo <= v && v <= hi,
                            "q={q:?} v={v:?} not in [{lo:?}, {hi:?}]"
                        );
                        if q == knot {
                            assert_eq!(v, knots_out[k], "knot {k} not exact");
                        }
                    }
                }
            }
        }
    }

    // Generated by compose_reference.py.
    const COMPOSITION_PROBES: [f64; 62] = [
        0.0,
        5e-324,
        0.05775104105757652,
        0.11550208211515303,
        0.11550208211515305,
        0.11550208211515306,
        0.11573505417115258,
        0.1159680262271521,
        0.11596802622715212,
        0.11596802622715213,
        0.11632719506831718,
        0.11668636390948223,
        0.11668636390948224,
        0.11668636390948225,
        0.11711769293374505,
        0.11754902195800786,
        0.11754902195800787,
        0.11754902195800788,
        0.1176734294624227,
        0.1177978369668375,
        0.11779783696683752,
        0.11779783696683753,
        0.17533701573171917,
        0.23287619449660082,
        0.23287619449660085,
        0.23287619449660088,
        0.49677424814439,
        0.7606723017921789,
        0.760672301792179,
        0.7606723017921792,
        0.7606723017921793,
        0.7607573826950201,
        0.760842463597861,
        0.7608424635978611,
        0.7608424635978612,
        0.8191111820225803,
        0.8773799004472994,
        0.8773799004472995,
        0.8773799004472996,
        0.8775492350549078,
        0.8777185696625159,
        0.877718569662516,
        0.8777185696625162,
        0.8779255659345422,
        0.8781325622065683,
        0.8781325622065684,
        0.8781325622065685,
        0.8782358523352327,
        0.8783391424638969,
        0.878339142463897,
        0.8783391424638971,
        0.8802411627930262,
        0.8821431831221552,
        0.8821431831221553,
        0.8821431831221554,
        0.882181708369288,
        0.8822202336164205,
        0.8822202336164207,
        0.8822202336164208,
        0.9411101168082103,
        0.9999999999999999,
        1.0,
    ];
    const COMPOSITION_GOLDEN: [f64; 62] = [
        0.0,
        5e-324,
        0.05836144848383791,
        0.11672289696767581,
        0.11672289696767582,
        0.11672289696767583,
        0.11696184904322338,
        0.1172008011187709,
        0.11720080111877092,
        0.11720080111877094,
        0.11757027214243279,
        0.11793974316609464,
        0.11793974316609465,
        0.11793974316609467,
        0.1183844304741905,
        0.11882911778228634,
        0.11882911778228636,
        0.11882911778228637,
        0.11895772303164973,
        0.11908632828101307,
        0.11908632828101308,
        0.11908632828101309,
        0.17746222356010416,
        0.23583811883919523,
        0.23583811883919525,
        0.23583811883919528,
        0.5001801105349902,
        0.7645221022307851,
        0.7645221022307852,
        0.7645221022307854,
        0.7645221022307855,
        0.7646079425679495,
        0.7646937829051136,
        0.7646937829051137,
        0.7646937829051138,
        0.8236602210482364,
        0.8826266591913593,
        0.8826266591913594,
        0.8826266591913595,
        0.8827970059900745,
        0.8829673527887894,
        0.8829673527887895,
        0.8829673527887896,
        0.8831741257714962,
        0.883380898754203,
        0.8833808987542031,
        0.8833808987542032,
        0.8834835532834661,
        0.883586207812729,
        0.8835862078127291,
        0.8835862078127292,
        0.8854669483969589,
        0.8873476889811885,
        0.8873476889811887,
        0.8873476889811888,
        0.8873846241686191,
        0.8874215593560495,
        0.8874215593560496,
        0.8874215593560496,
        0.9437107796780247,
        0.9999999999999999,
        1.0,
    ];

    #[test]
    fn near_boundary_composition_satisfies_map_contract_and_is_monotone() {
        let (inner, outer) = near_boundary_composition_maps();
        let composed = outer.compose(&inner);

        assert_eq!(composed.knots_x.len(), composed.knots_y.len());
        assert!(composed.knots_x.len() >= 2);
        assert!(
            composed
                .knots_x
                .iter()
                .chain(&composed.knots_y)
                .all(|v| v.is_finite())
        );
        assert_eq!((composed.knots_x[0], composed.knots_y[0]), (0.0, 0.0));
        assert_eq!(
            (
                *composed.knots_x.last().unwrap(),
                *composed.knots_y.last().unwrap()
            ),
            (1.0, 1.0)
        );
        assert!(composed.knots_x.windows(2).all(|w| w[0] < w[1]));
        assert!(composed.knots_y.windows(2).all(|w| w[0] < w[1]));

        let values = COMPOSITION_PROBES.map(|x| composed.eval(x));
        assert!(values.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn near_boundary_composition_matches_exact_rational_reference() {
        let (inner, outer) = near_boundary_composition_maps();
        let composed = outer.compose(&inner);

        for (&x, &golden) in COMPOSITION_PROBES.iter().zip(&COMPOSITION_GOLDEN) {
            let error = (composed.eval(x) - golden).abs();
            assert!(
                error <= 16.0 * f64::EPSILON,
                "x={x:?}: composed {:?} vs exact {golden:?}",
                composed.eval(x)
            );
        }
    }

    #[test]
    fn composition_resolves_sub_ulp_input_to_steep_outer_segment() {
        let inner = PiecewiseLinearMap {
            knots_x: vec![0.0, 0.5, 1.0],
            knots_y: vec![0.0, 0.125, 1.0],
        };
        let cut = 0.5625_f64.next_up();
        let outer = PiecewiseLinearMap {
            knots_x: vec![0.0, cut, cut.next_up(), 1.0],
            knots_y: vec![0.0, 0.25, 0.75, 1.0],
        };
        // The inner slope 7/4 maps this query exactly three quarters of the way between the two cuts.
        let x = 0.75_f64.next_up();
        assert_eq!(outer.compose(&inner).eval(x), 0.625);
        assert_eq!(Wide::from(x).eval(&inner).eval(&outer).rounded(), 0.625);
        assert_eq!(
            PiecewiseLinearMap::compose_sequence([&inner, &outer]).eval(x),
            0.625
        );
    }

    #[test]
    fn composition_localizes_mass_between_coincident_rounded_preimages() {
        let inner = PiecewiseLinearMap {
            knots_x: vec![0.0, 0.75, 1.0],
            knots_y: vec![0.0, 0.375, 1.0],
        };
        let cut = 0.6875_f64;
        let outer = PiecewiseLinearMap {
            knots_x: vec![0.0, cut, cut.next_up(), 1.0],
            knots_y: vec![0.0, 0.25, 0.75, 1.0],
        };
        // The inner slope is 5/2. Both preimages round to 7/8, and the
        // next representable input already lies beyond the half-mass interval.
        let composed = outer.compose(&inner);
        let x = 0.875_f64;
        assert_eq!(composed.eval(x), 0.25);
        assert!((composed.eval(x.next_up()) - 0.75).abs() <= f64::EPSILON);
        assert!((composed.eval(0.9375) - 0.875).abs() <= f64::EPSILON);
    }

    #[test]
    fn composition_with_identity_retains_one_ulp_interval_and_its_mass() {
        let low = 0.5_f64;
        let high = f64::from_bits(low.to_bits() + 1);
        let map = PiecewiseLinearMap {
            knots_x: vec![0.0, low, high, 1.0],
            knots_y: vec![0.0, 0.25, 0.75, 1.0],
        };
        let identity = PiecewiseLinearMap::identity();

        for composed in [identity.compose(&map), map.compose(&identity)] {
            assert_eq!(composed.knots_x, map.knots_x);
            assert_eq!(composed.eval(high) - composed.eval(low), 0.5);
        }
    }
}
