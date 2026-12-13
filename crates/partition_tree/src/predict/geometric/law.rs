//! Finite mixtures of uniform boxes and products of independent geometric laws.

use std::collections::HashSet;
use std::sync::OnceLock;

use rand::Rng;

use super::{AxisSet, Domain, Region, Value};

pub(super) fn validate_domain(domain: &Domain) -> Result<(), String> {
    let mut names = HashSet::new();
    for (name, axis) in domain {
        if !names.insert(name) {
            return Err(format!("duplicate axis {name:?}"));
        }
        axis.validate()?;
    }
    Ok(())
}

pub(super) fn validate_region(domain: &Domain, region: &[AxisSet]) -> Result<(), String> {
    if region.len() != domain.len() {
        return Err("region has the wrong number of axes".into());
    }
    for ((name, axis), set) in domain.iter().zip(region) {
        set.validate()?;
        if !axis.compatible(set) {
            return Err(format!("incompatible reference on axis {name:?}"));
        }
    }
    Ok(())
}

fn intersection(a: &[AxisSet], b: &[AxisSet]) -> Option<Region> {
    a.iter().zip(b).map(|(a, b)| a.intersection(b)).collect()
}

pub(super) fn box_probability(support: &[AxisSet], event: &[AxisSet]) -> f64 {
    scaled_box_probability(1.0, support, event)
}

fn scaled_box_probability(scale: f64, support: &[AxisSet], event: &[AxisSet]) -> f64 {
    support.iter().zip(event).fold(scale, |w, (axis, set)| {
        axis.intersection(set)
            .map_or(0.0, |overlap| scale_fraction(w, &overlap, axis))
    })
}

fn scale_fraction(weight: f64, subset: &AxisSet, full: &AxisSet) -> f64 {
    let (part, total) = (subset.measure(), full.measure());
    let fraction = part / total;
    // A tiny fraction may underflow before multiplication by a large likelihood.
    if part > 0.0 && fraction < f64::MIN_POSITIVE && weight.abs() > 1.0 {
        if total >= 1.0 {
            (weight / total) * part
        } else {
            (weight * part) / total
        }
    } else {
        weight * fraction
    }
}

pub(super) fn volume(region: &[AxisSet]) -> f64 {
    let mut size = 1.0;
    for axis in region {
        size *= axis.measure();
        if !size.is_normal() {
            return region
                .iter()
                .map(AxisSet::measure)
                .try_fold(Sum::default(), |sum, width| {
                    if width > 0.0 && width.is_finite() {
                        Ok(sum.add(width.ln()))
                    } else {
                        Err(width)
                    }
                })
                .map_or_else(|width| width, |sum| sum.total().exp());
        }
    }
    size
}

// Log weights allow intermediate factors to have densities outside f64 range.
fn log_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

fn scale_log_weights<T>(items: &mut [(T, f64)]) -> Option<f64> {
    let largest = items
        .iter()
        .map(|(_, p)| *p)
        .fold(f64::NEG_INFINITY, f64::max);
    if largest == f64::NEG_INFINITY {
        return None;
    }
    let mut total = 0.0;
    for (_, weight) in items {
        *weight = (*weight - largest).exp();
        total += *weight;
    }
    Some(largest + total.ln())
}

fn positive(value: f64) -> Result<f64, String> {
    if value > 0.0 && value.is_finite() {
        Ok(value)
    } else {
        Err("normalizer must be positive and finite".into())
    }
}

fn normalized_weights(weights: &mut [f64]) -> Result<(), String> {
    if weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err("weights must be finite and nonnegative".into());
    }
    let largest = positive(weights.iter().copied().fold(0.0, f64::max))?;
    let sum: f64 = weights.iter().map(|&w| w / largest).sum();
    for w in weights {
        *w = (*w / largest) / sum;
    }
    Ok(())
}

fn indices(domain: &Domain, names: &[&str]) -> Result<Vec<usize>, String> {
    let mut seen = HashSet::new();
    names
        .iter()
        .map(|&name| {
            if !seen.insert(name) {
                return Err(format!("duplicate axis {name:?}"));
            }
            domain
                .iter()
                .position(|(n, _)| n == name)
                .ok_or_else(|| format!("unknown axis {name:?}"))
        })
        .collect()
}

fn project<T: Clone>(values: &[T], indices: &[usize]) -> Vec<T> {
    indices.iter().map(|&i| values[i].clone()).collect()
}

// A coefficient can be much smaller than two cancelling indicator terms.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    fn add(mut self, term: f64) -> Self {
        let sum = self.value + term;
        self.correction += if self.value.abs() >= term.abs() {
            (self.value - sum) + term
        } else {
            (term - sum) + self.value
        };
        self.value = sum;
        self
    }

    fn total(self) -> f64 {
        self.value + self.correction
    }
}

fn checked_scalar(value: f64) -> Result<f64, String> {
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| "nonfinite scalar value".into())
}

/// A constant plus a sum of signed box indicators on the declared axes.
/// Terms can overlap. The constant applies everywhere in the domain.
#[derive(Clone, Debug)]
pub struct PiecewiseFunction {
    domain: Domain,
    constant: f64,
    terms: Vec<(Region, f64)>,
}

impl PiecewiseFunction {
    pub fn new(domain: Domain, constant: f64, terms: Vec<(Region, f64)>) -> Result<Self, String> {
        validate_domain(&domain)?;
        checked_scalar(constant)?;
        for (region, coefficient) in &terms {
            validate_region(&domain, region)?;
            checked_scalar(*coefficient)?;
        }
        Ok(Self {
            domain,
            constant,
            terms,
        })
    }

    /// Evaluate at a point in the declared domain, including all overlapping terms.
    pub fn value(&self, point: &[Value]) -> Result<f64, String> {
        if point.len() != self.domain.len()
            || !self
                .domain
                .iter()
                .zip(point)
                .all(|((_, a), x)| a.contains(x))
        {
            return Err("point outside piecewise function domain".into());
        }
        let value = self
            .terms
            .iter()
            .filter(|(region, _)| region.iter().zip(point).all(|(a, x)| a.contains(x)))
            .fold(Sum::default().add(self.constant), |sum, (_, c)| sum.add(*c));
        checked_scalar(value.total())
    }

    fn pieces(&self, support: Region) -> Vec<(Region, Sum)> {
        let mut pieces = vec![(support, Sum::default().add(self.constant))];
        for (region, c) in &self.terms {
            let mut refined = Vec::new();
            for (r, value) in pieces {
                if let Some(inside) = intersection(&r, region) {
                    // Coordinate i covers the first axis on which a point misses the intersection.
                    let mut prefix = r;
                    for (i, cut) in inside.iter().enumerate() {
                        for outside in prefix[i].difference(cut) {
                            let mut piece = prefix.clone();
                            piece[i] = outside;
                            refined.push((piece, value));
                        }
                        prefix[i] = cut.clone();
                    }
                    refined.push((inside, value.add(*c)));
                } else {
                    refined.push((r, value));
                }
            }
            pieces = refined;
        }
        pieces
    }

    /// Pointwise sum on common ordered axes.
    pub fn add(&self, other: &Self) -> Result<Self, String> {
        check_domains(&self.domain, &other.domain)?;
        Self::new(
            self.domain.clone(),
            self.constant + other.constant,
            self.terms.iter().chain(&other.terms).cloned().collect(),
        )
    }

    /// Pointwise product. Each pair of indicators contributes on its intersection.
    pub fn multiply(&self, other: &Self) -> Result<Self, String> {
        check_domains(&self.domain, &other.domain)?;
        let mut terms = Vec::new();
        for (function, factor) in [(self, other.constant), (other, self.constant)] {
            if factor != 0.0 {
                terms.extend(function.terms.iter().map(|(r, c)| (r.clone(), c * factor)));
            }
        }
        for (a, x) in &self.terms {
            for (b, y) in &other.terms {
                if let Some(region) = intersection(a, b) {
                    terms.push((region, x * y));
                }
            }
        }
        Self::new(self.domain.clone(), self.constant * other.constant, terms)
    }
}

fn check_domains(left: &Domain, right: &Domain) -> Result<(), String> {
    if left == right {
        Ok(())
    } else {
        Err("operations require the same ordered domain".into())
    }
}

type Components = Vec<(Region, f64)>;

#[derive(Debug, Clone)]
enum Representation {
    Boxes(Components),
    Mixture {
        members: Vec<(Distribution, f64)>,
        boxes: OnceLock<Components>,
    },
    Product {
        left: Box<Distribution>,
        right: Box<Distribution>,
        boxes: OnceLock<Components>,
    },
}

/// A normalized law relative to the product of the declared axis measures.
#[derive(Debug, Clone)]
pub struct Distribution {
    domain: Domain,
    repr: Representation,
}

impl Distribution {
    /// Construct a normalized mixture. Each positive-weight box must have
    /// positive finite reference volume and be contained in the domain.
    pub fn new(domain: Domain, components: Vec<(Region, f64)>) -> Result<Self, String> {
        validate_domain(&domain)?;
        let mut weights = components.iter().map(|(_, w)| *w).collect::<Vec<_>>();
        normalized_weights(&mut weights)?;
        let mut boxes = Vec::new();
        for ((region, raw_weight), mass) in components.into_iter().zip(weights) {
            validate_region(&domain, &region)?;
            if raw_weight > 0.0 {
                if region.iter().any(|axis| {
                    let measure = axis.measure();
                    !measure.is_finite() || measure <= 0.0
                }) {
                    return Err(
                        "positive-mass component requires positive finite reference volume".into(),
                    );
                }
                if region
                    .iter()
                    .zip(&domain)
                    .any(|(axis, (_, full))| !axis.difference(full).is_empty())
                {
                    return Err("component extends outside the declared domain".into());
                }
                if mass > 0.0 {
                    boxes.push((region, mass));
                }
            }
        }
        Ok(Self {
            domain,
            repr: Representation::Boxes(boxes),
        })
    }

    pub fn domain(&self) -> &Domain {
        &self.domain
    }

    /// Uniform boxes with normalized masses. Explicit enumeration of a
    /// product materializes the Cartesian product of its component lists.
    pub fn components(&self) -> &[(Region, f64)] {
        match &self.repr {
            Representation::Boxes(boxes) => boxes,
            Representation::Mixture { members, boxes } => boxes.get_or_init(|| {
                members
                    .iter()
                    .flat_map(|(law, weight)| {
                        law.components().iter().filter_map(move |(r, p)| {
                            let mass = weight * p;
                            (mass > 0.0).then(|| (r.clone(), mass))
                        })
                    })
                    .collect()
            }),
            Representation::Product { left, right, boxes } => boxes.get_or_init(|| {
                left.components()
                    .iter()
                    .flat_map(|(a, u)| {
                        right.components().iter().filter_map(move |(b, v)| {
                            let mass = u * v;
                            (mass > 0.0).then(|| (a.iter().chain(b).cloned().collect(), mass))
                        })
                    })
                    .collect()
            }),
        }
    }

    pub fn probability(&self, event: &[AxisSet]) -> Result<f64, String> {
        validate_region(&self.domain, event)?;
        Ok(self.scaled_event_mass(1.0, event))
    }

    fn scaled_event_mass(&self, scale: f64, event: &[AxisSet]) -> f64 {
        match &self.repr {
            Representation::Mixture { members, .. } => members
                .iter()
                .map(|(law, p)| law.scaled_event_mass(scale * p, event))
                .sum(),
            Representation::Product { left, right, .. } => {
                let (a, b) = event.split_at(left.domain.len());
                right.scaled_event_mass(left.scaled_event_mass(scale, a), b)
            }
            Representation::Boxes(boxes) => boxes
                .iter()
                .map(|(support, mass)| scaled_box_probability(scale * mass, support, event))
                .sum(),
        }
    }

    /// Density relative to axis measures. For a lattice point, multiply
    /// by the resolution to obtain its atom probability.
    pub fn density(&self, point: &[Value]) -> Result<f64, String> {
        if point.len() != self.domain.len() {
            return Err("point has the wrong number of axes".into());
        }
        if self
            .domain
            .iter()
            .zip(point)
            .any(|((_, axis), x)| !axis.accepts_value_type(x))
        {
            return Err("point coordinate type differs from its axis".into());
        }
        Ok(self.log_density(point).exp())
    }

    fn log_density(&self, point: &[Value]) -> f64 {
        match &self.repr {
            Representation::Product { left, right, .. } => {
                let (a, b) = point.split_at(left.domain.len());
                left.log_density(a) + right.log_density(b)
            }
            Representation::Mixture { members, .. } => members
                .iter()
                .map(|(law, p)| p.ln() + law.log_density(point))
                .fold(f64::NEG_INFINITY, log_add),
            Representation::Boxes(boxes) => boxes
                .iter()
                .filter(|(axes, _)| axes.iter().zip(point).all(|(a, x)| a.contains(x)))
                .map(|(axes, p)| {
                    let size = volume(axes);
                    if size.is_normal() {
                        p.ln() - size.ln()
                    } else {
                        axes.iter()
                            .fold(Sum::default().add(p.ln()), |sum, a| {
                                sum.add(-a.measure().ln())
                            })
                            .total()
                    }
                })
                .fold(f64::NEG_INFINITY, log_add),
        }
    }

    /// Retain named axes in the requested order, including their dependence.
    pub fn marginal(&self, names: &[&str]) -> Result<Self, String> {
        let keep = indices(&self.domain, names)?;
        if let Representation::Mixture { members, .. } = &self.repr {
            return Self::mixture(
                members
                    .iter()
                    .map(|(law, p)| Ok((law.marginal(names)?, *p)))
                    .collect::<Result<_, String>>()?,
            );
        }
        if let Representation::Product { left, right, .. } = &self.repr {
            let (a, b): (Vec<_>, Vec<_>) = names
                .iter()
                .copied()
                .zip(&keep)
                .partition(|(_, i)| **i < left.domain.len());
            let a: Vec<_> = a.iter().map(|(name, _)| *name).collect();
            let b: Vec<_> = b.iter().map(|(name, _)| *name).collect();
            if b.is_empty() {
                return left.marginal(&a);
            }
            if a.is_empty() {
                return right.marginal(&b);
            }
            let product = left
                .marginal(&a)?
                .independent_product(right.marginal(&b)?)?;
            if names.starts_with(&a) {
                return Ok(product);
            }
            return product.project_boxes(&indices(&product.domain, names)?);
        }
        self.project_boxes(&keep)
    }

    fn project_boxes(&self, keep: &[usize]) -> Result<Self, String> {
        Self::new(
            project(&self.domain, keep),
            self.components()
                .iter()
                .map(|(r, w)| (project(r, keep), *w))
                .collect(),
        )
    }

    /// Restrict every component to the event and return its original probability.
    pub fn condition_event(&self, event: &[AxisSet]) -> Result<(Self, f64), String> {
        validate_region(&self.domain, event)?;
        self.event_slice(event, 1.0)?
            .ok_or_else(|| "event has zero probability".into())
    }

    // Carry the likelihood scale through the factors before rounding a tiny event probability.
    fn event_slice(&self, event: &[AxisSet], scale: f64) -> Result<Option<(Self, f64)>, String> {
        match &self.repr {
            Representation::Product { left, right, .. } => {
                let (a, b) = event.split_at(left.domain.len());
                let Some((left, p)) = left.event_slice(a, scale)? else {
                    return Ok(None);
                };
                let Some((right, z)) = right.event_slice(b, p)? else {
                    return Ok(None);
                };
                Ok(Some((left.independent_product(right)?, z)))
            }
            Representation::Mixture { members, .. } => {
                let mut pieces = Vec::new();
                for (law, w) in members {
                    if let Some(piece) = law.event_slice(event, scale * w)? {
                        pieces.push(piece);
                    }
                }
                Self::normalized_mixture(pieces)
            }
            Representation::Boxes(components) => {
                let boxes: Components = components
                    .iter()
                    .filter_map(|(support, p)| {
                        let part = intersection(support, event)?;
                        let mass = restricted_mass(scale * p, &part, support);
                        (mass > 0.0).then_some((part, mass))
                    })
                    .collect();
                if boxes.is_empty() {
                    return Ok(None);
                }
                let z = positive(boxes.iter().map(|(_, p)| p).sum())?;
                Ok(Some((Self::new(self.domain.clone(), boxes)?, z)))
            }
        }
    }

    fn touches(&self, event: &[AxisSet]) -> bool {
        match &self.repr {
            Representation::Product { left, right, .. } => {
                let (a, b) = event.split_at(left.domain.len());
                left.touches(a) && right.touches(b)
            }
            Representation::Mixture { members, .. } => {
                members.iter().any(|(law, _)| law.touches(event))
            }
            Representation::Boxes(boxes) => boxes.iter().any(|(r, _)| {
                r.iter()
                    .zip(event)
                    .all(|(a, b)| a.intersection(b).is_some())
            }),
        }
    }

    /// Fix named coordinates, weight by their marginal density, and project
    /// onto the remaining coordinates in their original order.
    pub fn condition_point(&self, values: &[(&str, Value)]) -> Result<Self, String> {
        let (law, log_z) = self
            .point_slice(values)?
            .ok_or("point has zero marginal density")?;
        positive(log_z.exp())?;
        Ok(law)
    }

    fn point_slice(&self, values: &[(&str, Value)]) -> Result<Option<(Self, f64)>, String> {
        if values.is_empty() {
            return Ok(Some((self.clone(), 0.0)));
        }
        let names: Vec<_> = values.iter().map(|(n, _)| *n).collect();
        let fixed = indices(&self.domain, &names)?;
        for (i, (_, value)) in fixed.iter().zip(values) {
            let (name, axis) = &self.domain[*i];
            if !axis.accepts_value_type(value) {
                return Err(format!(
                    "point has incompatible coordinate on axis {name:?}"
                ));
            }
        }
        match &self.repr {
            Representation::Mixture { members, .. } => {
                let mut slices = Vec::new();
                for (law, weight) in members {
                    if let Some((slice, log_z)) = law.point_slice(values)? {
                        slices.push((slice, log_z + weight.ln()));
                    }
                }
                let Some(log_z) = scale_log_weights(&mut slices) else {
                    return Ok(None);
                };
                Ok(Some((Self::mixture(slices)?, log_z)))
            }
            Representation::Product { left, right, .. } => {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for (item, i) in values.iter().zip(fixed) {
                    if i < left.domain.len() {
                        a.push(item.clone());
                    } else {
                        b.push(item.clone());
                    }
                }
                let Some((left, p)) = left.point_slice(&a)? else {
                    return Ok(None);
                };
                let Some((right, q)) = right.point_slice(&b)? else {
                    return Ok(None);
                };
                Ok(Some((left.independent_product(right)?, p + q)))
            }
            Representation::Boxes(components) => {
                let free: Vec<_> = (0..self.domain.len())
                    .filter(|i| !fixed.contains(i))
                    .collect();
                let mut boxes: Components = components
                    .iter()
                    .filter_map(|(r, mass)| {
                        let mut log_weight = Sum::default().add(mass.ln());
                        for (&i, (_, x)) in fixed.iter().zip(values) {
                            if !r[i].contains(x) {
                                return None;
                            }
                            log_weight = log_weight.add(-r[i].measure().ln());
                        }
                        Some((project(r, &free), log_weight.total()))
                    })
                    .collect();
                let Some(log_z) = scale_log_weights(&mut boxes) else {
                    return Ok(None);
                };
                Ok(Some((
                    Self::new(project(&self.domain, &free), boxes)?,
                    log_z,
                )))
            }
        }
    }

    pub fn sample(&self, rng: &mut impl Rng) -> Result<Vec<Value>, String> {
        match &self.repr {
            Representation::Mixture { members, .. } => choose(members, rng).sample(rng),
            Representation::Product { left, right, .. } => {
                let mut point = left.sample(rng)?;
                point.extend(right.sample(rng)?);
                Ok(point)
            }
            Representation::Boxes(boxes) => {
                let axes = choose(boxes, rng);
                axes.iter().map(|axis| axis.sample(rng)).collect()
            }
        }
    }

    /// Concatenate axes of independent factors. Rectangle queries, sampling
    /// and integration use the separate factors directly.
    pub fn independent_product(self, other: Self) -> Result<Self, String> {
        let domain = self.domain.iter().chain(&other.domain).cloned().collect();
        validate_domain(&domain)?;
        Ok(Self {
            domain,
            repr: Representation::Product {
                left: Box::new(self),
                right: Box::new(other),
                boxes: OnceLock::new(),
            },
        })
    }

    pub fn mixture(members: Vec<(Self, f64)>) -> Result<Self, String> {
        let mut weights: Vec<_> = members.iter().map(|(_, w)| *w).collect();
        normalized_weights(&mut weights)?;
        let domain = members[0].0.domain.clone();
        let mut weighted = Vec::new();
        for ((member, _), w) in members.into_iter().zip(weights) {
            check_domains(&domain, &member.domain)?;
            if w > 0.0 {
                weighted.push((member, w));
            }
        }
        if weighted.len() == 1 {
            return Ok(weighted.pop().unwrap().0);
        }
        Ok(Self {
            domain,
            repr: Representation::Mixture {
                members: weighted,
                boxes: OnceLock::new(),
            },
        })
    }

    pub fn integrate(&self, f: &PiecewiseFunction) -> Result<f64, String> {
        check_domains(&self.domain, &f.domain)?;
        let positive = f.constant > 0.0 || f.terms.iter().any(|(_, c)| *c > 0.0);
        let negative = f.constant < 0.0 || f.terms.iter().any(|(_, c)| *c < 0.0);
        if positive && negative {
            // Integrate disjoint values locally: 1 - P(B) can lose a small complement entirely.
            let full = self.domain.iter().map(|(_, set)| set.clone()).collect();
            let mut sum = Sum::default();
            for (r, value) in f.pieces(full) {
                let coefficient = checked_scalar(value.total())?;
                sum = sum.add(self.scaled_event_mass(coefficient, &r));
            }
            return checked_scalar(sum.total());
        }
        let integral = f
            .terms
            .iter()
            .fold(Sum::default().add(f.constant), |sum, (r, c)| {
                sum.add(self.scaled_event_mass(*c, r))
            });
        checked_scalar(integral.total())
    }

    /// Return the law proportional to f dP, and its normalizer. Signed
    /// indicators are allowed when their sum is nonnegative on the support.
    pub fn reweight(&self, f: &PiecewiseFunction) -> Result<(Self, f64), String> {
        check_domains(&self.domain, &f.domain)?;
        if f.terms.is_empty() {
            return Ok((self.clone(), positive(f.constant)?));
        }
        let mut members = Vec::new();
        if f.constant >= 0.0 && f.terms.iter().all(|(_, c)| *c >= 0.0) {
            // Linearity preserves overlapping indicators without common refinement.
            if f.constant > 0.0 {
                members.push((self.clone(), f.constant));
            }
            for (region, coefficient) in &f.terms {
                if let Some(member) = self.event_slice(region, *coefficient)? {
                    members.push(member);
                }
            }
        } else {
            let full = self.domain.iter().map(|(_, set)| set.clone()).collect();
            for (region, value) in f.pieces(full) {
                let weight = checked_scalar(value.total())?;
                if weight < 0.0 && self.touches(&region) {
                    return Err("reweighting function is negative on the support".into());
                }
                if weight > 0.0 {
                    if let Some(member) = self.event_slice(&region, weight)? {
                        members.push(member);
                    }
                }
            }
        }
        Self::normalized_mixture(members)?
            .ok_or_else(|| "reweighting function has zero integral".into())
    }

    fn normalized_mixture(members: Vec<(Self, f64)>) -> Result<Option<(Self, f64)>, String> {
        if members.is_empty() {
            return Ok(None);
        }
        let z = positive(members.iter().map(|(_, p)| p).sum())?;
        Ok(Some((Self::mixture(members)?, z)))
    }
}

fn choose<'a, T>(items: &'a [(T, f64)], rng: &mut impl Rng) -> &'a T {
    let mut u = rng.random::<f64>();
    let (item, _) = items
        .iter()
        .find(|(_, p)| {
            u -= p;
            u < 0.0
        })
        .unwrap_or_else(|| items.last().expect("positive total mass"));
    item
}

fn restricted_mass(weight: f64, subset: &[AxisSet], support: &[AxisSet]) -> f64 {
    subset
        .iter()
        .zip(support)
        .fold(weight, |w, (part, axis)| scale_fraction(w, part, axis))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    fn int(low: i64, high: i64) -> AxisSet {
        AxisSet::Integer { low, high }
    }
    fn labels(items: &[&str]) -> AxisSet {
        AxisSet::Categories(items.iter().map(|s| (*s).to_string()).collect())
    }
    fn interval(low: f64, high: f64) -> AxisSet {
        AxisSet::Continuous {
            low,
            high,
            lower_closed: true,
            upper_closed: false,
        }
    }
    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-13, "{a} != {b}");
    }

    #[test]
    fn mixed_joint_law_agrees_with_its_marginals_and_conditionals() {
        let both = labels(&["a", "b"]);
        let a = labels(&["a"]);
        let b = labels(&["b"]);
        let domain = vec![
            ("x".into(), interval(0., 4.)),
            ("label".into(), both.clone()),
        ];
        let law = Distribution::new(
            domain.clone(),
            vec![
                (vec![interval(0., 4.), a.clone()], 1.0),
                (vec![interval(0., 2.), b.clone()], 3.0),
            ],
        )
        .unwrap();
        let event = vec![interval(0., 1.), both.clone()];
        let joint = vec![interval(0., 1.), a.clone()];
        let prob = law.probability(&event).unwrap();
        near(prob, 7. / 16.);
        near(
            law.probability(&[interval(0., 4.), both.clone()]).unwrap(),
            1.,
        );
        near(
            prob + law.probability(&[interval(1., 4.), both]).unwrap(),
            1.,
        );
        near(
            law.marginal(&["x"])
                .unwrap()
                .probability(&event[..1])
                .unwrap(),
            prob,
        );
        let (conditional, z) = law.condition_event(&event).unwrap();
        near(z, prob);
        near(
            z * conditional.probability(&joint).unwrap(),
            law.probability(&joint).unwrap(),
        );
        let point = law
            .condition_point(&[("x", Value::Continuous(1.))])
            .unwrap();
        near(point.probability(&[a]).unwrap(), 1. / 7.);
        assert!(
            law.condition_point(&[("x", Value::Continuous(4.))])
                .is_err()
        );
        assert!(law.condition_event(&[interval(4., 5.), b]).is_err());
        let indicator = PiecewiseFunction::new(domain, 0., vec![(event, 1.)]).unwrap();
        near(law.integrate(&indicator).unwrap(), prob);
        let mut rng = StdRng::seed_from_u64(123);
        for _ in 0..128 {
            let draw = law.sample(&mut rng).unwrap();
            assert!(law.density(&draw).unwrap() > 0.);
        }
    }

    #[test]
    fn overlapping_indicator_algebra_and_likelihood_normalization() {
        let domain = vec![("x".into(), int(0, 4))];
        let law = Distribution::new(domain.clone(), vec![(vec![int(0, 3)], 1.)]).unwrap();
        let make = |c, terms| PiecewiseFunction::new(domain.clone(), c, terms).unwrap();
        let one = make(1., vec![]);
        let (unchanged, z) = law.reweight(&one).unwrap();
        near(z, 1.);
        near(unchanged.probability(&[int(1, 2)]).unwrap(), 0.5);
        // Identity at x=0,1,2,3: [1, 3, 2, 0]. A negative value at x=4 is outside support.
        let plus = make(1., vec![(vec![int(1, 2)], 2.)]);
        let minus = make(0., vec![(vec![int(2, 4)], -1.), (vec![int(4, 4)], -8.)]);
        let f = plus.add(&minus).unwrap();
        let (updated, z) = law.reweight(&f).unwrap();
        near(z, 1.5);
        near(z, law.integrate(&f).unwrap());
        for (i, w) in [1., 3., 2., 0.].iter().enumerate() {
            near(f.value(&[Value::Integer(i as i64)]).unwrap(), *w);
            let r = vec![int(i as i64, i as i64)];
            let indicator = make(0., vec![(r.clone(), 1.)]);
            near(updated.probability(&r).unwrap(), w / 6.);
            near(
                z * updated.probability(&r).unwrap(),
                law.integrate(&f.multiply(&indicator).unwrap()).unwrap(),
            );
        }
        assert!(law.reweight(&minus).is_err());
        assert!(law.reweight(&make(0., vec![])).is_err());
    }

    #[test]
    fn signed_reweighting_agrees_at_each_atom_of_crossing_boxes() {
        let full = vec![int(-1, 1), int(-1, 1)];
        let domain = vec![("x".into(), full[0].clone()), ("y".into(), full[1].clone())];
        let law = Distribution::new(
            domain.clone(),
            vec![(full, 1.), (vec![int(0, 1), int(-1, 0)], 1.)],
        )
        .unwrap();
        let function = PiecewiseFunction::new(
            domain,
            3.,
            vec![
                (vec![int(0, 1), int(-1, 0)], -2.),
                (vec![int(-1, 0), int(0, 1)], -1.),
            ],
        )
        .unwrap();
        let (updated, z) = law.reweight(&function).unwrap();
        near(z, law.integrate(&function).unwrap());
        for x in -1..=1 {
            for y in -1..=1 {
                let first = x >= 0 && y <= 0;
                let second = x <= 0 && y >= 0;
                let mass = 1. / 18. + if first { 1. / 8. } else { 0. };
                let value = 3. - if first { 2. } else { 0. } - if second { 1. } else { 0. };
                near(
                    updated.probability(&[int(x, x), int(y, y)]).unwrap() * z,
                    mass * value,
                );
            }
        }
    }

    #[test]
    fn independent_rectangles_and_mixtures_preserve_their_factor_probabilities() {
        let x_domain = vec![("x".into(), int(0, 2))];
        let x = Distribution::new(x_domain.clone(), vec![(vec![int(0, 2)], 1.)]).unwrap();
        let end = Distribution::new(x_domain, vec![(vec![int(2, 2)], 1.)]).unwrap();
        let x = Distribution::mixture(vec![(x, 3.), (end, 1.)]).unwrap();
        near(x.probability(&[int(0, 1)]).unwrap(), 0.5);
        let grid = |low, high| AxisSet::Lattice {
            low,
            high,
            resolution: 0.125,
        };
        let y = Distribution::new(
            vec![("y".into(), grid(-1, 1))],
            vec![(vec![grid(-1, 1)], 1.)],
        )
        .unwrap();
        near(
            y.density(&[Value::Lattice(0)]).unwrap() * 0.125,
            y.probability(&[grid(0, 0)]).unwrap(),
        );
        assert!(x.clone().independent_product(x.clone()).is_err());
        let prod = x.independent_product(y).unwrap();
        near(prod.probability(&[int(0, 1), grid(0, 0)]).unwrap(), 1. / 6.);
        near(
            prod.marginal(&["x"])
                .unwrap()
                .probability(&[int(0, 1)])
                .unwrap(),
            0.5,
        );
        near(
            prod.marginal(&["y", "x"])
                .unwrap()
                .probability(&[grid(0, 0), int(0, 1)])
                .unwrap(),
            1. / 6.,
        );
        near(prod.components().iter().map(|(_, w)| w).sum(), 1.);
    }

    #[test]
    fn likelihood_can_recover_a_representable_weight_from_a_tiny_region() {
        let full = interval(0., 1e300);
        let tiny = interval(0., 1e-300);
        let domain = vec![("x".into(), full.clone())];
        let law = Distribution::new(domain.clone(), vec![(vec![full], 1.)]).unwrap();
        let likelihood =
            PiecewiseFunction::new(domain, 0., vec![(vec![tiny.clone()], 1e300)]).unwrap();
        let (updated, z) = law.reweight(&likelihood).unwrap();
        near(z / 1e-300, 1.);
        near(law.integrate(&likelihood).unwrap() / z, 1.);
        near(updated.probability(&[tiny]).unwrap(), 1.);
    }

    #[test]
    fn mixed_scale_widths_are_independent_of_conditioning_order() {
        let widths = [1e200, 1e200, 1e-200];
        let support: Region = widths.iter().map(|&w| interval(0., w)).collect();
        let domain: Domain = ["a", "b", "c"]
            .iter()
            .zip(&support)
            .map(|(&n, set)| (n.to_string(), set.clone()))
            .collect();
        near(volume(&support) / 1e200, 1.);
        let single = Distribution::new(domain, vec![(support, 1.)]).unwrap();
        let origin = Value::Continuous(0.);
        near(
            single
                .density(&[origin.clone(), origin.clone(), origin.clone()])
                .unwrap()
                / 1e-200,
            1.,
        );
        for fixed in [["a", "b", "c"], ["c", "a", "b"]] {
            let values = fixed.map(|name| (name, origin.clone()));
            near(
                single
                    .condition_point(&values)
                    .unwrap()
                    .probability(&[])
                    .unwrap(),
                1.,
            );
        }
        // A marginal may have more reference volume than an f64 can represent.
        let wide = single.condition_point(&[("c", origin)]).unwrap();
        near(
            wide.probability(&[interval(0., 5e199), interval(0., 1e200)])
                .unwrap(),
            0.5,
        );
    }

    #[test]
    fn product_point_queries_combine_extreme_densities_before_rounding() {
        let axis = |name: &str, width| {
            let r = interval(0., width);
            Distribution::new(vec![(name.into(), r.clone())], vec![(vec![r], 1.)]).unwrap()
        };
        let law = axis("a", 1e-200)
            .independent_product(axis("b", 1e-200))
            .unwrap()
            .independent_product(axis("c", 1e200))
            .unwrap();
        let x = Value::Continuous(0.);
        let inside = vec![x.clone(); 3];
        assert!((law.density(&inside).unwrap() / 1e200 - 1.).abs() < 2e-13);
        let outside = [x.clone(), x.clone(), Value::Continuous(-1.)];
        assert_eq!(law.density(&outside).unwrap(), 0.);
        let values = [("c", x.clone()), ("a", x.clone()), ("b", x)];
        near(
            law.condition_point(&values)
                .unwrap()
                .probability(&[])
                .unwrap(),
            1.,
        );
    }

    #[test]
    fn mixtures_integrate_high_dimensional_independent_factors() {
        let product = |p: f64| {
            (0..40)
                .map(|i| {
                    Distribution::new(
                        vec![(i.to_string(), int(0, 1))],
                        vec![(vec![int(0, 0)], 1. - p), (vec![int(1, 1)], p)],
                    )
                    .unwrap()
                })
                .reduce(|a, b| a.independent_product(b).unwrap())
                .unwrap()
        };
        let mixture =
            Distribution::mixture(vec![(product(0.25), 1.), (product(0.75), 1.)]).unwrap();
        let mut event = vec![int(0, 1); 40];
        event[0] = int(1, 1);
        event[39] = int(1, 1);
        let indicator =
            PiecewiseFunction::new(mixture.domain().clone(), 0., vec![(event.clone(), 1.)])
                .unwrap();
        let expected = (0.25_f64.powi(2) + 0.75_f64.powi(2)) / 2.;
        near(mixture.probability(&event).unwrap(), expected);
        near(mixture.integrate(&indicator).unwrap(), expected);
        let (restricted, p) = mixture.reweight(&indicator).unwrap();
        near(p, expected);
        near(restricted.probability(&event).unwrap(), 1.);
        let given = mixture
            .condition_point(&[("0", Value::Integer(1))])
            .unwrap();
        near(
            given
                .marginal(&["39"])
                .unwrap()
                .probability(&[int(1, 1)])
                .unwrap(),
            2. * expected,
        );
    }

    #[test]
    fn integration_and_reweighting_recover_a_tiny_indicator_complement() {
        let full = interval(0., 1.);
        let domain = vec![("x".into(), full.clone())];
        let law = Distribution::new(domain.clone(), vec![(vec![full], 1.)]).unwrap();
        let only_left =
            PiecewiseFunction::new(domain, 1., vec![(vec![interval(1e-20, 1.)], -1.)]).unwrap();
        let (updated, z) = law.reweight(&only_left).unwrap();
        near(law.integrate(&only_left).unwrap() / 1e-20, 1.);
        near(z / 1e-20, 1.);
        near(updated.probability(&[interval(0., 1e-20)]).unwrap(), 1.);
    }

    #[test]
    fn component_weights_and_support_are_checked_at_construction() {
        let domain = vec![("a".into(), int(1, 2))];
        for w in [0., -1., f64::INFINITY, f64::NAN] {
            assert!(Distribution::new(domain.clone(), vec![(vec![int(1, 2)], w)]).is_err());
        }
        assert!(Distribution::new(domain.clone(), vec![(vec![int(0, 2)], 1.)]).is_err());
        assert!(Distribution::new(domain.clone(), vec![(vec![int(2, 1)], 1.)]).is_err());
        let extreme = Distribution::new(
            domain,
            vec![(vec![int(1, 1)], f64::MAX), (vec![int(2, 2)], f64::MAX)],
        )
        .unwrap();
        near(extreme.probability(&[int(1, 1)]).unwrap(), 0.5);
    }
}
