//! Named-axis substitution and integration of conditional laws.
use crate::conf::original_target_name;
use crate::rule::DynValue;
use std::{borrow::Cow, collections::HashMap, sync::Arc};

use estimators::api::PredictError;

use super::law::{box_probability, validate_region};
use super::{AxisSet, Distribution, Domain, Region, Value, sweep};
use crate::estimators::PartitionTreePredictor;
use crate::predict::{AxisRole, CompactNode, CompactRule};

/// A geometric conditional law. Clones share the fitted geometry and factors.
#[derive(Clone)]
pub struct Kernel(Arc<Factor>);

struct Factor {
    inputs: Domain,
    outputs: Domain,
    kind: Kind,
}

enum Kind {
    Tree {
        nodes: Vec<Node>,
        category_codes: Vec<HashMap<String, usize>>,
    },
    Constant(Distribution),
    Restricted {
        base: Kernel,
        fixed: Vec<Option<Option<Value>>>,
    },
    Composition {
        upstream: Kernel,
        downstream: Kernel,
        downstream_inputs: Vec<Source>,
    },
}

#[derive(Copy, Clone)]
enum Source {
    External(usize),
    Shared(usize),
}

enum Node {
    Output {
        left: usize,
        right: usize,
    },
    Input {
        axis: usize,
        set: AxisSet,
        observed_rule: CompactRule,
        left: usize,
        right: usize,
    },
    Leaf {
        outcome: Region,
        weight: f64,
    },
}

#[derive(Clone, Copy)]
enum Input<'a> {
    Point(Option<&'a Value>),
    // A region supplied by an enclosing evaluation. A split request goes back
    // to its owner so all factors see the same restriction of a shared draw.
    Slab {
        owner: usize,
        axis: usize,
        set: &'a AxisSet,
    },
    Integrated(usize),
}

struct Term<'a> {
    active: Region,
    outcome: Cow<'a, [AxisSet]>,
    weight: f64,
}

enum Answer {
    Law(Distribution),
    Probability(f64),
}

enum Failure {
    Split {
        owner: usize,
        axis: usize,
        cut: AxisSet,
    },
    Undefined,
    Invalid(String),
}

impl From<String> for Failure {
    fn from(value: String) -> Self {
        Self::Invalid(value)
    }
}

impl Failure {
    fn prediction_error(self) -> PredictError {
        PredictError::InvalidInput(match self {
            Self::Undefined => sweep::SweepError::Unsupported.to_string(),
            Self::Invalid(message) => message,
            Self::Split { .. } => "incomplete external kernel inputs".into(),
        })
    }
}

impl PartitionTreePredictor {
    /// Compile the fitted partition into a kernel with indexed inputs and label-aligned geometry.
    pub fn kernel(&self) -> Result<Kernel, PredictError> {
        let mut inputs = Domain::new();
        let mut outputs = Domain::new();
        let mut category_codes = Vec::new();
        let mut positions = vec![0; self.schema().axes().len()];
        for (id, rule) in self.root_rules() {
            let axis = &self.schema().axes()[*id as usize];
            let domain = AxisSet::from_rule(rule, axis).map_err(PredictError::InvalidInput)?;
            let (axes, name) = match axis.role {
                AxisRole::Feature => {
                    category_codes.push(
                        axis.categories
                            .iter()
                            .cloned()
                            .enumerate()
                            .map(|(i, label)| (label, i))
                            .collect(),
                    );
                    (&mut inputs, axis.name.as_str())
                }
                AxisRole::Target => (&mut outputs, original_target_name(&axis.name)),
            };
            positions[*id as usize] = axes.len();
            axes.push((name.to_owned(), domain));
        }
        let nodes = self
            .tree()
            .nodes()
            .iter()
            .map(|node| {
                Ok(match node {
                    CompactNode::Leaf { payload } => {
                        let leaf = &self.tree().leaf_payloads()[*payload as usize];
                        let outcome = leaf
                            .outcome
                            .rules()
                            .iter()
                            .map(|(id, r)| {
                                AxisSet::from_rule(r, &self.schema().axes()[*id as usize])
                            })
                            .collect::<Result<Region, _>>()?;
                        if leaf.conditional_mass() > 0.0 {
                            if outcome
                                .iter()
                                .map(AxisSet::measure)
                                .any(|v| v <= 0. || !v.is_finite())
                            {
                                return Err(
                                    "positive-mass leaf requires positive finite outcome volume"
                                        .to_string(),
                                );
                            }
                        }
                        Node::Leaf {
                            outcome,
                            weight: leaf.conditional_mass(),
                        }
                    }
                    CompactNode::Split {
                        axis,
                        rule,
                        left,
                        right,
                    } => {
                        let spec = &self.schema().axes()[*axis as usize];
                        let (left, right) = (*left as usize, *right as usize);
                        match spec.role {
                            AxisRole::Target => Node::Output { left, right },
                            AxisRole::Feature => Node::Input {
                                axis: positions[*axis as usize],
                                set: AxisSet::from_rule(rule, spec)?,
                                observed_rule: rule.clone(),
                                left,
                                right,
                            },
                        }
                    }
                })
            })
            .collect::<Result<_, String>>()
            .map_err(PredictError::InvalidInput)?;
        Ok(Kernel(Arc::new(Factor {
            inputs,
            outputs,
            kind: Kind::Tree {
                nodes,
                category_codes,
            },
        })))
    }
}

impl From<Distribution> for Kernel {
    fn from(law: Distribution) -> Self {
        Self(Arc::new(Factor {
            inputs: vec![],
            outputs: law.domain().clone(),
            kind: Kind::Constant(law),
        }))
    }
}

impl Distribution {
    /// Integrate this distribution through a conditional kernel. Supply any remaining external inputs.
    pub fn through(
        self,
        receiver: Kernel,
        wiring: &[(&str, &str)],
        inputs: &[(&str, Option<Value>)],
    ) -> Result<Self, PredictError> {
        Kernel::from(self).then(receiver, wiring)?.at(inputs)
    }
}

impl Kernel {
    pub fn inputs(&self) -> &Domain {
        &self.0.inputs
    }
    pub fn outputs(&self) -> &Domain {
        &self.0.outputs
    }

    /// Wire every output of this factor into a distinct named input of the receiver.
    pub fn then(self, receiver: Kernel, wiring: &[(&str, &str)]) -> Result<Self, PredictError> {
        let invalid = PredictError::InvalidInput;
        if wiring.len() != self.outputs().len() {
            return Err(invalid("wire every upstream output exactly once".into()));
        }
        let mut sources = vec![None; receiver.inputs().len()];
        let mut used = vec![false; self.outputs().len()];
        for &(from, to) in wiring {
            let i = axis_index(self.outputs(), from)?;
            let j = axis_index(receiver.inputs(), to)?;
            if used[i]
                || sources[j].is_some()
                || !self.outputs()[i].1.compatible(&receiver.inputs()[j].1)
            {
                return Err(invalid(format!(
                    "incompatible or duplicate kernel wiring {from} to {to}"
                )));
            }
            sources[j] = Some(Source::Shared(i));
            used[i] = true;
        }
        let mut inputs = self.inputs().clone();
        let mut downstream_inputs = Vec::with_capacity(sources.len());
        for (source, (name, domain)) in sources.into_iter().zip(receiver.inputs()) {
            downstream_inputs.push(if let Some(s) = source {
                s
            } else {
                let pos = if let Some(i) = inputs.iter().position(|(n, _)| n == name) {
                    if !inputs[i].1.compatible(domain) {
                        return Err(invalid(format!("incompatible external domain for {name}")));
                    }
                    let common = inputs[i]
                        .1
                        .intersection(domain)
                        .unwrap_or_else(|| match domain {
                            AxisSet::Integer { .. } => AxisSet::Integer { low: 1, high: 0 },
                            AxisSet::Lattice { resolution, .. } => AxisSet::Lattice {
                                low: 1,
                                high: 0,
                                resolution: *resolution,
                            },
                            AxisSet::Continuous { .. } => AxisSet::Continuous {
                                low: 0.,
                                high: 0.,
                                lower_closed: false,
                                upper_closed: false,
                            },
                            AxisSet::Categories(_) => AxisSet::Categories(vec![]),
                        });
                    inputs[i].1 = common;
                    i
                } else {
                    inputs.push((name.clone(), domain.clone()));
                    inputs.len() - 1
                };
                Source::External(pos)
            });
        }
        Ok(Self(Arc::new(Factor {
            inputs,
            outputs: receiver.outputs().clone(),
            kind: Kind::Composition {
                upstream: self,
                downstream: receiver,
                downstream_inputs,
            },
        })))
    }

    /// Fix a subset of the external inputs. The result is a kernel over the remaining axes.
    pub fn restrict(&self, values: &[(&str, Option<Value>)]) -> Result<Self, PredictError> {
        let assigned = self.assign(values)?;
        let inputs = self
            .inputs()
            .iter()
            .zip(&assigned)
            .filter(|(_, value)| value.is_none())
            .map(|(axis, _)| axis.clone())
            .collect();
        Ok(Self(Arc::new(Factor {
            inputs,
            outputs: self.outputs().clone(),
            kind: Kind::Restricted {
                base: self.clone(),
                fixed: assigned
                    .into_iter()
                    .map(|v| v.map(|x| x.cloned()))
                    .collect(),
            },
        })))
    }

    /// Bind every input by name. An explicit None is a fitted missing value.
    pub fn at(&self, inputs: &[(&str, Option<Value>)]) -> Result<Distribution, PredictError> {
        let bindings = self.bind(inputs)?;
        match self
            .evaluate(&bindings, None, 0)
            .map_err(Failure::prediction_error)?
        {
            Answer::Law(law) => Ok(law),
            _ => unreachable!(),
        }
    }

    /// Integrate an outcome event directly, including in a composed predictor.
    pub fn probability(
        &self,
        inputs: &[(&str, Option<Value>)],
        event: &[AxisSet],
    ) -> Result<f64, PredictError> {
        validate_region(self.outputs(), event).map_err(PredictError::InvalidInput)?;
        match self
            .evaluate(&self.bind(inputs)?, Some(event), 0)
            .map_err(Failure::prediction_error)?
        {
            Answer::Probability(p) => Ok(p),
            _ => unreachable!(),
        }
    }

    fn bind<'a>(
        &self,
        inputs: &'a [(&str, Option<Value>)],
    ) -> Result<Vec<Input<'a>>, PredictError> {
        if self.inputs().len() != inputs.len() {
            return Err(PredictError::InvalidInput(
                "expected one value per external input".into(),
            ));
        }
        Ok(self
            .assign(inputs)?
            .into_iter()
            .flatten()
            .map(Input::Point)
            .collect())
    }

    fn assign<'a>(
        &self,
        inputs: &'a [(&str, Option<Value>)],
    ) -> Result<Vec<Option<Option<&'a Value>>>, PredictError> {
        let mut bound = vec![None; self.inputs().len()];
        for (name, value) in inputs {
            let i = axis_index(self.inputs(), name)?;
            if bound[i].is_some() {
                return Err(PredictError::InvalidInput(format!(
                    "duplicate input {name}"
                )));
            }
            if let Some(value) = value {
                let ok = self.inputs()[i].1.accepts_value_type(value);
                if !ok {
                    return Err(PredictError::InvalidInput(format!(
                        "invalid value for {name}"
                    )));
                }
            }
            bound[i] = Some(value.as_ref());
        }
        Ok(bound)
    }

    fn evaluate(
        &self,
        inputs: &[Input],
        event: Option<&[AxisSet]>,
        depth: usize,
    ) -> Result<Answer, Failure> {
        // Missing coverage on an external slab belongs to the nearest enclosing integral.
        for (input, (_, domain)) in inputs.iter().zip(self.inputs()) {
            if let Input::Slab { owner, axis, set } = *input {
                if domain.intersection(set).is_none() {
                    return Err(Failure::Undefined);
                }
                if !set.difference(domain).is_empty() {
                    return Err(Failure::Split {
                        owner,
                        axis,
                        cut: domain.clone(),
                    });
                }
            }
        }
        let (terms, weights) = match &self.0.kind {
            Kind::Restricted { base, fixed } => {
                return base.evaluate(&restore_inputs(inputs, fixed), event, depth);
            }
            Kind::Constant(law) => {
                return Ok(match event {
                    Some(e) => Answer::Probability(law.probability(e)?),
                    None => Answer::Law(law.clone()),
                });
            }
            Kind::Tree {
                nodes,
                category_codes,
            } => {
                let terms = self.tree_terms(nodes, category_codes, inputs, &[])?;
                if terms.is_empty() {
                    return Err(Failure::Undefined);
                }
                let weights = terms.iter().map(|t| t.weight).collect();
                (terms, weights)
            }
            Kind::Composition {
                upstream,
                downstream,
                downstream_inputs,
            } => {
                let law = if let Kind::Constant(law) = &upstream.0.kind {
                    Cow::Borrowed(law)
                } else {
                    let Answer::Law(law) =
                        upstream.evaluate(&inputs[..upstream.inputs().len()], None, depth + 1)?
                    else {
                        unreachable!()
                    };
                    Cow::Owned(law)
                };
                let mut shared: Region = law.domain().iter().map(|(_, set)| set.clone()).collect();
                let mut bindings = Vec::with_capacity(downstream_inputs.len());
                for (j, s) in downstream_inputs.iter().enumerate() {
                    bindings.push(match *s {
                        Source::Shared(i) => {
                            shared[i] = shared[i]
                                .intersection(&downstream.inputs()[j].1)
                                .ok_or(Failure::Undefined)?;
                            Input::Integrated(i)
                        }
                        Source::External(i) => inputs[i],
                    });
                }
                let mut terms =
                    downstream.terms(&bindings, &shared, law.components(), depth + 1)?;
                let activation = terms
                    .iter_mut()
                    .map(|t| (std::mem::take(&mut t.active), t.weight))
                    .collect::<Vec<_>>();
                let fractions = event.map(|e| {
                    terms
                        .iter()
                        .map(|t| box_probability(&t.outcome, e))
                        .collect::<Vec<_>>()
                });
                let weights = sweep::integrate(law.components(), &activation, fractions.as_deref())
                    .map_err(|err| match err {
                        sweep::SweepError::Unsupported => Failure::Undefined,
                        sweep::SweepError::Invalid(reason) => Failure::Invalid(reason),
                    })?;
                if event.is_some() {
                    return Ok(Answer::Probability(weights[0]));
                }
                (terms, weights)
            }
        };
        let law = Distribution::new(
            self.outputs().clone(),
            terms
                .into_iter()
                .zip(weights)
                .filter(|(_, w)| *w > 0.)
                .map(|(t, w)| (t.outcome.into_owned(), w))
                .collect(),
        )?;
        Ok(match event {
            Some(e) => Answer::Probability(law.probability(e)?),
            None => Answer::Law(law),
        })
    }

    fn terms(
        &self,
        inputs: &[Input],
        shared: &[AxisSet],
        support: &[(Region, f64)],
        depth: usize,
    ) -> Result<Vec<Term<'_>>, Failure> {
        if let Kind::Restricted { base, fixed } = &self.0.kind {
            return base.terms(&restore_inputs(inputs, fixed), shared, support, depth);
        }
        if let Kind::Tree {
            nodes,
            category_codes,
        } = &self.0.kind
        {
            return self.tree_terms(nodes, category_codes, inputs, shared);
        }
        let mut terms = Vec::new();
        self.visit_slices(
            inputs,
            shared,
            depth,
            |region| {
                support.iter().any(|(r, _)| {
                    r.iter()
                        .zip(region)
                        .all(|(a, b)| a.intersection(b).is_some_and(|i| i.measure() > 0.))
                })
            },
            |region, law| {
                if let Some(law) = law {
                    terms.extend(law.components().iter().map(|(outcome, w)| Term {
                        active: region.to_vec(),
                        outcome: Cow::Owned(outcome.clone()),
                        weight: *w,
                    }));
                }
            },
        )?;
        Ok(terms)
    }

    /// Visit each disjoint input region and its conditional law. A region with no
    /// defined conditional law is delivered as None. Call restrict first to fix observed axes.
    pub fn visit_regions(
        &self,
        visit: impl FnMut(&[AxisSet], Option<Distribution>),
    ) -> Result<(), PredictError> {
        let region = self
            .inputs()
            .iter()
            .map(|(_, r)| r.clone())
            .collect::<Region>();
        let inputs = (0..region.len()).map(Input::Integrated).collect::<Vec<_>>();
        self.visit_slices(&inputs, &region, 0, |_| true, visit)
            .map_err(Failure::prediction_error)
    }

    fn visit_slices(
        &self,
        inputs: &[Input],
        shared: &[AxisSet],
        depth: usize,
        relevant: impl Fn(&[AxisSet]) -> bool,
        mut visit: impl FnMut(&[AxisSet], Option<Distribution>),
    ) -> Result<(), Failure> {
        // Refine only on a split reached by this factor at the current binding.
        let mut pending = vec![shared.to_vec()];
        while let Some(region) = pending.pop() {
            if !relevant(&region) {
                continue;
            }
            let bindings = inputs
                .iter()
                .map(|&input| match input {
                    Input::Integrated(i) => Input::Slab {
                        owner: depth,
                        axis: i,
                        set: &region[i],
                    },
                    other => other,
                })
                .collect::<Vec<_>>();
            match self.evaluate(&bindings, None, depth + 1) {
                Ok(Answer::Law(law)) => visit(&region, Some(law)),
                Ok(Answer::Probability(_)) => unreachable!(),
                Err(Failure::Undefined) => visit(&region, None),
                Err(Failure::Split { owner, axis, cut }) if owner == depth => {
                    for subset in region[axis]
                        .intersection(&cut)
                        .into_iter()
                        .chain(region[axis].difference(&cut))
                    {
                        let mut child = region.clone();
                        child[axis] = subset;
                        pending.push(child);
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn tree_terms<'a>(
        &self,
        nodes: &'a [Node],
        category_codes: &[HashMap<String, usize>],
        inputs: &[Input],
        shared: &[AxisSet],
    ) -> Result<Vec<Term<'a>>, Failure> {
        let observed = inputs
            .iter()
            .enumerate()
            .map(|(i, v)| match v {
                Input::Point(Some(Value::Continuous(x))) => Some(DynValue::Continuous(*x)),
                Input::Point(Some(Value::Integer(x))) => Some(DynValue::Integer(*x)),
                Input::Point(Some(Value::Lattice(x))) => {
                    let AxisSet::Lattice { resolution, .. } = self.inputs()[i].1 else {
                        unreachable!()
                    };
                    Some(DynValue::Continuous(*x as f64 * resolution))
                }
                Input::Point(Some(Value::Category(label))) => category_codes[i]
                    .get(label)
                    .map(|&code| DynValue::Categorical(code)),
                _ => None,
            })
            .collect::<Vec<_>>();
        let mut stack = vec![(0usize, shared.to_vec())];
        let mut terms = Vec::new();
        while let Some((node, region)) = stack.pop() {
            match &nodes[node] {
                Node::Leaf { outcome, weight } if *weight > 0. => terms.push(Term {
                    active: region,
                    outcome: Cow::Borrowed(outcome),
                    weight: *weight,
                }),
                Node::Leaf { .. } => (),
                Node::Output { left, right } => {
                    stack.push((*right, region.clone()));
                    stack.push((*left, region));
                }
                Node::Input {
                    axis,
                    set,
                    observed_rule,
                    left,
                    right,
                } => match inputs[*axis] {
                    Input::Point(_) => {
                        let goes_left = observed_rule
                            .contains(observed[*axis].as_ref())
                            .map_err(|e| Failure::Invalid(e.to_string()))?;
                        stack.push((if goes_left { *left } else { *right }, region));
                    }
                    Input::Slab {
                        owner,
                        axis: i,
                        set: slab,
                    } => {
                        let child = if slab.intersection(set).is_none() {
                            *right
                        } else if slab.difference(set).is_empty() {
                            *left
                        } else {
                            return Err(Failure::Split {
                                owner,
                                axis: i,
                                cut: set.clone(),
                            });
                        };
                        stack.push((child, region));
                    }
                    Input::Integrated(i) => {
                        for r in region[i].difference(set) {
                            let mut child = region.clone();
                            child[i] = r;
                            stack.push((*right, child));
                        }
                        if let Some(l) = region[i].intersection(set) {
                            let mut child = region;
                            child[i] = l;
                            stack.push((*left, child));
                        }
                    }
                },
            }
        }
        Ok(terms)
    }
}

fn axis_index(domain: &Domain, name: &str) -> Result<usize, PredictError> {
    domain
        .iter()
        .position(|(n, _)| n == name)
        .ok_or_else(|| PredictError::InvalidInput(format!("unknown kernel axis {name}")))
}

fn restore_inputs<'a>(free: &[Input<'a>], fixed: &'a [Option<Option<Value>>]) -> Vec<Input<'a>> {
    let mut inputs = free.iter().copied();
    fixed
        .iter()
        .map(|value| match value {
            Some(v) => Input::Point(v.as_ref()),
            None => inputs.next().expect("validated free input count"),
        })
        .collect()
}
