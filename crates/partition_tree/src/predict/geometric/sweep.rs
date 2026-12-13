use super::{AxisSet, Region};

#[derive(Debug)]
pub(super) enum SweepError {
    Unsupported,
    Invalid(String),
}

impl std::fmt::Display for SweepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported => {
                f.write_str("positive upstream mass has no downstream conditional law")
            }
            Self::Invalid(message) => f.write_str(message),
        }
    }
}

// Keep products and ratios in log space: a finite coefficient can contain U/D > f64::MAX.
const ZERO: f64 = f64::NEG_INFINITY;

fn add(a: f64, b: f64) -> f64 {
    if a == ZERO {
        return b;
    }
    if b == ZERO {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

// Recompute ancestors on removal so a surviving small term regains its full precision.
struct SumTree {
    base: usize,
    nodes: Vec<f64>,
}

impl SumTree {
    fn new(len: usize) -> Self {
        let base = len.next_power_of_two();
        Self {
            base,
            nodes: vec![ZERO; 2 * base],
        }
    }

    fn set(&mut self, index: usize, value: f64) {
        let mut node = self.base + index;
        self.nodes[node] = value;
        while node > 1 {
            node /= 2;
            self.nodes[node] = add(self.nodes[2 * node], self.nodes[2 * node + 1]);
        }
    }

    fn total(&self) -> f64 {
        self.nodes[1]
    }

    fn range(&self, start: usize, end: usize) -> f64 {
        let (mut left, mut right) = (self.base + start, self.base + end);
        let mut sum = ZERO;
        while left < right {
            if left % 2 == 1 {
                sum = add(sum, self.nodes[left]);
                left += 1;
            }
            if right % 2 == 1 {
                right -= 1;
                sum = add(sum, self.nodes[right]);
            }
            left /= 2;
            right /= 2;
        }
        sum
    }
}

struct Term<'a> {
    region: &'a Region,
    log_weight: f64, // density for upstream terms, raw leaf weight for downstream terms
    output: Option<usize>,
}

#[derive(Copy, Clone)]
enum Boundary<'a> {
    Real(f64),
    Index(i128),
    Label(&'a str, bool),
}

impl Boundary<'_> {
    fn cmp(self, other: Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Real(a), Self::Real(b)) => a.total_cmp(&b),
            (Self::Index(a), Self::Index(b)) => a.cmp(&b),
            (Self::Label(a, after_a), Self::Label(b, after_b)) => (a, after_a).cmp(&(b, after_b)),
            _ => unreachable!("wired axes have compatible measures"),
        }
    }

    fn distance(self, other: Self) -> f64 {
        match (self, other) {
            (Self::Real(a), Self::Real(b)) => b - a,
            (Self::Index(a), Self::Index(b)) => (b - a) as f64,
            (Self::Label(a, false), Self::Label(b, true)) if a == b => 1.,
            (Self::Label(..), Self::Label(..)) => 0.,
            _ => unreachable!("wired axes have compatible measures"),
        }
    }
}

struct Endpoint<'a> {
    point: Boundary<'a>,
    term: usize,
    entering: bool,
}

fn endpoints<'a>(terms: &[&Term<'a>], axis: usize) -> Vec<Endpoint<'a>> {
    let mut result = Vec::with_capacity(2 * terms.len());
    for (index, term) in terms.iter().enumerate() {
        let mut interval = |start, end| {
            result.push(Endpoint {
                point: start,
                term: index,
                entering: true,
            });
            result.push(Endpoint {
                point: end,
                term: index,
                entering: false,
            });
        };
        match term.region.get(axis) {
            Some(AxisSet::Continuous { low, high, .. }) => {
                // Singleton endpoints have zero Lebesgue mass.
                if low < high {
                    interval(Boundary::Real(*low), Boundary::Real(*high));
                }
            }
            Some(AxisSet::Integer { low, high } | AxisSet::Lattice { low, high, .. }) => {
                if low <= high {
                    interval(
                        Boundary::Index(i128::from(*low)),
                        Boundary::Index(i128::from(*high) + 1),
                    );
                }
            }
            Some(AxisSet::Categories(labels)) => {
                for label in labels {
                    interval(Boundary::Label(label, false), Boundary::Label(label, true));
                }
            }
            None => interval(Boundary::Index(0), Boundary::Index(1)), // empty product
        }
    }
    result.sort_unstable_by(|a, b| a.point.cmp(b.point));
    result
}

fn sweep(
    terms: &[&Term<'_>],
    axis: usize,
    log_prefix: f64,
    event: Option<&[f64]>,
    result: &mut [f64],
) -> Result<(), SweepError> {
    let endpoints = endpoints(terms, axis);
    let log_unit = match terms[0].region.get(axis) {
        Some(AxisSet::Lattice { resolution, .. }) => resolution.ln(),
        _ => 0.,
    };
    let groups = endpoints.chunk_by(|a, b| a.point.cmp(b.point).is_eq());
    let mut groups = groups.peekable();
    if axis + 1 < terms[0].region.len() {
        let mut active = std::collections::BTreeSet::new();
        let mut n_upstream = 0;
        while let Some(group) = groups.next() {
            for e in group {
                if e.entering {
                    active.insert(e.term);
                    n_upstream += usize::from(terms[e.term].output.is_none());
                } else {
                    active.remove(&e.term);
                    n_upstream -= usize::from(terms[e.term].output.is_none());
                }
            }
            let Some(next) = groups.peek() else { break };
            let width = group[0].point.distance(next[0].point);
            if n_upstream > 0 && width > 0. {
                let subset: Vec<_> = active.iter().map(|&i| terms[i]).collect();
                sweep(
                    &subset,
                    axis + 1,
                    log_prefix + width.ln() + log_unit,
                    event,
                    result,
                )?;
            }
        }
        return Ok(());
    }

    let mut upstream = SumTree::new(terms.len());
    let mut denominator = SumTree::new(terms.len());
    let mut numerator = event.map(|_| SumTree::new(terms.len()));
    let mut slabs = event.is_none().then(|| SumTree::new(endpoints.len()));
    let mut starts = vec![0; if slabs.is_some() { terms.len() } else { 0 }];
    let mut index = 0;
    while let Some(group) = groups.next() {
        for e in group {
            let term = terms[e.term];
            let weight = if e.entering { term.log_weight } else { ZERO };
            if let Some(output) = term.output {
                denominator.set(e.term, weight);
                if let (Some(probs), Some(num)) = (event, &mut numerator) {
                    num.set(e.term, weight + probs[output].ln());
                }
                if let Some(slabs) = &slabs {
                    if e.entering {
                        starts[e.term] = index;
                    } else {
                        let mass = slabs.range(starts[e.term], index) + term.log_weight;
                        result[output] = add(result[output], mass);
                    }
                }
            } else {
                upstream.set(e.term, weight);
            }
        }
        let Some(next) = groups.peek() else { break };
        let width = group[0].point.distance(next[0].point);
        if width > 0. && upstream.total() != ZERO {
            if denominator.total() == ZERO {
                return Err(SweepError::Unsupported);
            }
            let mass = log_prefix + width.ln() + log_unit + upstream.total() - denominator.total();
            if let Some(slabs) = &mut slabs {
                slabs.set(index, mass);
            }
            if let Some(num) = &numerator {
                result[0] = add(result[0], mass + num.total());
            }
        }
        index += 1;
    }
    Ok(())
}

pub(super) fn integrate(
    upstream: &[(Region, f64)],
    downstream: &[(Region, f64)],
    event: Option<&[f64]>,
) -> Result<Vec<f64>, SweepError> {
    if let Some(probs) = event
        && (probs.len() != downstream.len() || probs.iter().any(|p| !p.is_finite() || *p < 0.))
    {
        return Err(SweepError::Invalid(
            "invalid downstream event probabilities".into(),
        ));
    }
    let mut terms = Vec::with_capacity(upstream.len() + downstream.len());
    for (region, mass) in upstream.iter().filter(|(_, w)| *w > 0.) {
        let log_volume: f64 = region.iter().map(|set| set.measure().ln()).sum();
        if !log_volume.is_finite() {
            return Err(SweepError::Invalid(
                "upstream component needs finite positive volume".into(),
            ));
        }
        terms.push(Term {
            region,
            log_weight: mass.ln() - log_volume,
            output: None,
        });
    }
    let mut result = vec![ZERO; event.map_or(downstream.len(), |_| 1)];
    if !terms.is_empty() {
        for (index, (region, weight)) in downstream.iter().enumerate().filter(|(_, (_, w))| *w > 0.)
        {
            terms.push(Term {
                region,
                log_weight: weight.ln(),
                output: Some(index),
            });
        }
        let refs: Vec<_> = terms.iter().collect();
        sweep(&refs, 0, 0., event, &mut result)?;
    }
    for x in &mut result {
        *x = x.exp();
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn continuous(low: f64, high: f64) -> AxisSet {
        AxisSet::Continuous {
            low,
            high,
            lower_closed: false,
            upper_closed: true,
        }
    }

    #[test]
    fn positive_mass_requires_joint_downstream_support() {
        let up = [(vec![continuous(0., 1.), continuous(0., 1.)], 1.)];
        let down = [
            (vec![continuous(0., 0.5), continuous(0., 0.5)], 1.),
            (vec![continuous(0.5, 1.), continuous(0.5, 1.)], 1.),
        ];
        assert!(matches!(
            integrate(&up, &down, Some(&[0., 0.])),
            Err(SweepError::Unsupported)
        ));
    }

    #[test]
    fn removing_a_dominant_weight_reveals_the_subnormal_survivor() {
        let up = [
            (vec![continuous(0., 1.)], 1.),
            (vec![continuous(1., 2.)], 1e-20),
        ];
        let down = [
            (vec![continuous(0., 1.)], 1.),
            (vec![continuous(0., 2.)], 1e-310),
        ];
        let coeff = integrate(&up, &down, None).unwrap();
        assert!((coeff[1] / 1e-20 - 1.).abs() < 1e-12);
        let event = integrate(&up, &down, Some(&[0., 1.])).unwrap();
        assert!((event[0] / 1e-20 - 1.).abs() < 1e-12);
    }

    #[test]
    fn short_interval_retains_its_local_mass_after_a_large_slab() {
        let up = [
            (vec![continuous(0., 1.)], 1.),
            (vec![continuous(1., 2.)], 1e-20),
        ];
        let down = [
            (vec![continuous(0., 1.)], 1.),
            (vec![continuous(1., 2.)], 1.),
        ];
        let coefficients = integrate(&up, &down, None).unwrap();
        assert!((coefficients[1] / 1e-20 - 1.).abs() < 1e-14);
    }

    #[test]
    fn empty_discrete_sets_do_not_cover_upstream_atoms() {
        let up = [(vec![AxisSet::Integer { low: 3, high: 3 }], 1.)];
        let down = [(vec![AxisSet::Integer { low: 2, high: 0 }], 1.)];
        assert!(matches!(
            integrate(&up, &down, None),
            Err(SweepError::Unsupported)
        ));
    }

    #[test]
    fn empty_tuple_uses_the_unconditional_weighted_law() {
        let up = [(vec![], 1.)];
        let down = [(vec![], 6.), (vec![], 2.)];
        let coefficient = integrate(&up, &down, None).unwrap();
        assert!((coefficient[0] - 0.75).abs() < 1e-14);
        let event = integrate(&up, &down, Some(&[0.5, 1.])).unwrap();
        assert!((event[0] - 0.625).abs() < 1e-14);
    }

    #[test]
    fn mixed_axis_sweep_matches_exhaustive_cell_masses() {
        // Each mask selects among three elementary cells. The oracle knows only
        // these masks and their masses; it never inspects the sweep's regions.
        let cuts = [-1., -0.75, 0., 2.];
        let labels = ["a", "m", "z"];
        let shapes = [1u8, 2, 3, 4, 6, 7];
        let mut seed = 977u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as usize
        };
        let mut boxes = vec![[7; 4]; 24];
        for b in &mut boxes[1..] {
            *b = [
                shapes[draw() % 6],
                shapes[draw() % 6],
                shapes[draw() % 6],
                (1 + draw() % 7) as u8,
            ];
        }
        let n_up = 10;
        boxes[n_up] = [7; 4];
        let weights: Vec<f64> = (0..boxes.len()).map(|_| (1 + draw() % 16) as f64).collect();
        let event: Vec<f64> = (n_up..boxes.len())
            .map(|_| (draw() % 8) as f64 / 7.)
            .collect();
        let total: f64 = weights[..n_up].iter().sum();
        let mut expected = vec![0.; boxes.len() - n_up];
        for c in 0..81 {
            let cells = [c % 3, c / 3 % 3, c / 9 % 3, c / 27];
            let covers = |b: &[u8; 4]| (0..4).all(|i| b[i] & (1 << cells[i]) != 0);
            let mut mass = 0.;
            for (i, b) in boxes[..n_up].iter().enumerate().filter(|(_, b)| covers(b)) {
                let width: f64 = (0..3)
                    .filter(|j| b[0] & (1 << j) != 0)
                    .map(|j| cuts[j + 1] - cuts[j])
                    .sum();
                let atoms = b[1..].iter().map(|m| m.count_ones()).product::<u32>() as f64;
                mass += weights[i] / total * (cuts[cells[0] + 1] - cuts[cells[0]]) / width / atoms;
            }
            let active: Vec<_> = (n_up..boxes.len()).filter(|&i| covers(&boxes[i])).collect();
            let denominator = active.iter().map(|&i| weights[i]).sum::<f64>();
            for i in active {
                expected[i - n_up] += mass * weights[i] / denominator;
            }
        }
        for rotation in 0..4 {
            let make_region = |b: &[u8; 4]| {
                let bounds = |i: usize| {
                    (
                        b[i].trailing_zeros() as i64,
                        (7 - b[i].leading_zeros()) as i64,
                    )
                };
                let (lo, hi) = bounds(0);
                let mut r = vec![
                    continuous(cuts[lo as usize], cuts[hi as usize + 1]),
                    AxisSet::Integer {
                        low: i64::MAX - 2 + bounds(1).0,
                        high: i64::MAX - 2 + bounds(1).1,
                    },
                    AxisSet::Lattice {
                        low: i64::MIN + bounds(2).0,
                        high: i64::MIN + bounds(2).1,
                        resolution: 0.125,
                    },
                    AxisSet::Categories(
                        (0..3)
                            .filter(|j| b[3] & (1 << j) != 0)
                            .map(|j| labels[j].to_owned())
                            .collect(),
                    ),
                ];
                r.rotate_left(rotation);
                r
            };
            let up: Vec<_> = (0..n_up)
                .map(|i| (make_region(&boxes[i]), weights[i] / total))
                .collect();
            let down: Vec<_> = (n_up..boxes.len())
                .map(|i| (make_region(&boxes[i]), weights[i]))
                .collect();
            let coefficients = integrate(&up, &down, None).unwrap();
            for (got, want) in coefficients.iter().zip(&expected) {
                assert!(
                    (got - want).abs() < 1e-13,
                    "rotation {rotation}: {got} != {want}"
                );
            }
            let scalar = integrate(&up, &down, Some(&event)).unwrap()[0];
            let wanted: f64 = expected.iter().zip(&event).map(|(w, p)| w * p).sum();
            assert!((scalar - wanted).abs() < 1e-13);
        }
    }

    #[test]
    #[ignore = "release composition timing"]
    fn composition_scaling() {
        use std::{hint::black_box, time::Instant};

        for (shape, sizes) in [
            ("1d", &[64, 256, 1024, 4096, 16384][..]),
            ("sparse", &[16, 64, 256, 1024][..]),
            ("crossing", &[16, 64, 256][..]),
        ] {
            for &n in sizes {
                let mut up = Vec::new();
                let mut down = Vec::new();
                for i in 0..n {
                    let strip = continuous(i as f64, (i + 1) as f64);
                    let full = continuous(0., n as f64);
                    let (u, d) = match shape {
                        "1d" => (vec![strip], vec![continuous(0., (i + 1) as f64)]),
                        "sparse" => (
                            vec![strip.clone(), strip.clone()],
                            vec![strip.clone(), strip],
                        ),
                        _ => (vec![strip.clone(), full.clone()], vec![full, strip]),
                    };
                    up.push((u, 1. / n as f64));
                    down.push((d, 1.));
                }
                let event: Vec<_> = (0..n).map(|i| (i % 2) as f64).collect();
                for probs in [None, Some(&event[..])] {
                    let mut times = [0.; 7];
                    for elapsed in &mut times {
                        let start = Instant::now();
                        black_box(integrate(black_box(&up), black_box(&down), probs).unwrap());
                        *elapsed = start.elapsed().as_secs_f64() * 1000.;
                    }
                    times.sort_by(f64::total_cmp);
                    let median = times[3];
                    let mut dev = times.map(|x| (x - median).abs());
                    dev.sort_by(f64::total_cmp);
                    println!(
                        "{shape}, n={n}, {}, {median:.3} ± {:.3} ms",
                        if probs.is_some() { "event" } else { "law" },
                        dev[3]
                    );
                }
            }
        }
    }
}
