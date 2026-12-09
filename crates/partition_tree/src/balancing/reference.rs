use std::collections::HashMap;
use std::rc::Rc;

use estimators::api::PredictError;
use serde::{Deserialize, Serialize};

use crate::rule::{DynRule, DynValue};
use crate::rules::{BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval};

use crate::dataset_view::{ColumnView, DatasetView, LogicalDType};
use crate::predict::TargetReferenceSummary;
use crate::split_result::SplitKind;
use crate::tree::Tree;

/// Full-training empirical target-reference statistics aligned with a tree arena.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferencePartitionSummary {
    pub total_weight: f64,
    pub nodes: Vec<TargetReferenceSummary>,
}

impl ReferencePartitionSummary {
    /// Aggregate the target marginal over the full, non-bootstrap training data.
    pub fn from_full_dataset(tree: &Tree, dataset: &dyn DatasetView) -> Result<Self, String> {
        if tree.nodes.is_empty() {
            return Err("cannot summarize an empty tree".to_string());
        }
        if dataset.target_columns().is_empty() {
            return Err("target reference requires at least one target column".to_string());
        }
        if dataset.weights_y().len() != dataset.n_rows() {
            return Err(format!(
                "Y weights have length {}, expected {}",
                dataset.weights_y().len(),
                dataset.n_rows()
            ));
        }
        if dataset
            .weights_y()
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        {
            return Err("Y weights must contain only finite non-negative values".to_string());
        }

        let total_weight = dataset.weights_y().iter().sum::<f64>();
        if !total_weight.is_finite() || total_weight <= 0.0 {
            return Err("target reference weight must be positive and finite".to_string());
        }

        let target_columns = dataset.target_columns();
        let in_target_cell = |checks: &Option<Vec<(&dyn DynRule, &dyn ColumnView)>>,
                              row_index: usize| {
            checks.as_ref().is_some_and(|checks| {
                checks.iter().all(|(rule, column)| {
                    let value = column.get_dyn_value(row_index);
                    rule.contains(value.as_ref())
                })
            })
        };
        let summarize = |rows: &[u32]| {
            let weights = dataset.weights_y();
            let mut summary = TargetReferenceSummary::default();
            for &row in rows {
                summary.mass += weights[row as usize];
            }
            for column in &target_columns {
                let name = column.name().to_string();
                match column.logical_dtype() {
                    LogicalDType::Continuous | LogicalDType::QuantizedContinuous(_) => {
                        let mut moment = 0.0;
                        for &row in rows {
                            if let Some(value) = column.get_f64(row as usize) {
                                moment += weights[row as usize] * value;
                            }
                        }
                        summary.numeric_first_moments.insert(name, moment);
                    }
                    LogicalDType::Integer => {
                        let mut moment = 0.0;
                        for &row in rows {
                            if let Some(value) = column.get_i64(row as usize) {
                                moment += weights[row as usize] * value as f64;
                            }
                        }
                        summary.numeric_first_moments.insert(name, moment);
                    }
                    LogicalDType::Categorical => {
                        let mut masses = vec![0.0; column.cat_labels().map_or(0, <[String]>::len)];
                        for &row in rows {
                            if let Some(code) = column.get_cat(row as usize) {
                                if code >= masses.len() {
                                    masses.resize(code + 1, 0.0);
                                }
                                masses[code] += weights[row as usize];
                            }
                        }
                        summary.categorical_masses.insert(name, masses);
                    }
                }
            }

            summary.mass /= total_weight;
            for moment in summary.numeric_first_moments.values_mut() {
                *moment /= total_weight;
            }
            for masses in summary.categorical_masses.values_mut() {
                for mass in masses {
                    *mass /= total_weight;
                }
            }
            summary
        };

        // A child's target cell is nested in its parent's, so its rows are
        // found among the parent's rows, and a feature split leaves the target
        // cell, its rows and its summary unchanged. Visiting the arena
        // parent-first keeps every row list ascending, so each summary
        // accumulates its rows in row-index order.
        let mut node_rows: Vec<Rc<Vec<u32>>> = Vec::with_capacity(tree.nodes.len());
        let mut nodes: Vec<TargetReferenceSummary> = Vec::with_capacity(tree.nodes.len());
        for (index, node) in tree.nodes.iter().enumerate() {
            if let Some(parent) = node.parent {
                if parent >= index {
                    return Err(format!(
                        "node {index} precedes its parent {parent} in the tree arena"
                    ));
                }
                if matches!(tree.nodes[parent].split_kind, Some(SplitKind::XSplit)) {
                    node_rows.push(Rc::clone(&node_rows[parent]));
                    nodes.push(nodes[parent].clone());
                    continue;
                }
            }
            // The node's target rules with their dataset columns; `None` when
            // the dataset lacks one of them, in which case no row is in the cell.
            let checks: Option<Vec<(&dyn DynRule, &dyn ColumnView)>> = node
                .cell
                .target_rules()
                .map(|(column_name, rule)| Some((rule, dataset.column(column_name)?)))
                .collect();
            let rows: Vec<u32> = match node.parent {
                Some(parent) => node_rows[parent]
                    .iter()
                    .copied()
                    .filter(|&row| in_target_cell(&checks, row as usize))
                    .collect(),
                None => (0..dataset.n_rows() as u32)
                    .filter(|&row| in_target_cell(&checks, row as usize))
                    .collect(),
            };
            nodes.push(summarize(&rows));
            node_rows.push(Rc::new(rows));
        }
        Ok(Self {
            total_weight,
            nodes,
        })
    }
}

pub(crate) type TargetRules = HashMap<String, Box<dyn DynRule>>;

#[derive(Serialize, Deserialize)]
pub(crate) struct TargetReference {
    pub(crate) columns: Vec<(String, LogicalDType)>,
    pub(crate) rows: Vec<Vec<Option<DynValue>>>,
    pub(crate) weights: Vec<f64>,
    #[serde(skip)]
    pub(crate) cumulative_weights: std::sync::OnceLock<Vec<f64>>,
}

pub(super) fn canonicalize(value: &mut Option<DynValue>, dtype: LogicalDType) {
    if let Some(DynValue::Continuous(x)) = value {
        if let LogicalDType::QuantizedContinuous(spec) = dtype {
            // The prepared column has already validated the lattice index.
            *x = spec.quantize_value(*x).unwrap() as f64 * spec.resolution();
        } else if *x == 0. {
            *x = 0.;
        }
    }
}

pub(crate) fn compare_atoms(a: &[Option<DynValue>], b: &[Option<DynValue>]) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    for (a, b) in a.iter().zip(b) {
        let order = match (a, b) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Less,
            (Some(_), None) => Ordering::Greater,
            (Some(DynValue::Continuous(a)), Some(DynValue::Continuous(b))) => a.total_cmp(b),
            (Some(DynValue::Integer(a)), Some(DynValue::Integer(b))) => a.cmp(b),
            (Some(DynValue::Categorical(a)), Some(DynValue::Categorical(b))) => a.cmp(b),
            _ => unreachable!("empirical atoms must follow the fitted target schema"),
        };
        if order != Ordering::Equal {
            return order;
        }
    }
    a.len().cmp(&b.len())
}

impl TargetReference {
    pub(crate) fn from_dataset(dataset: &dyn DatasetView) -> Self {
        let total: f64 = dataset.weights_y().iter().sum();
        let columns = dataset.target_columns();
        Self {
            columns: columns
                .iter()
                .map(|c| (c.name().to_string(), c.logical_dtype()))
                .collect(),
            rows: (0..dataset.n_rows())
                .map(|row| columns.iter().map(|c| c.get_dyn_value(row)).collect())
                .collect(),
            weights: dataset.weights_y().iter().map(|w| w / total).collect(),
            cumulative_weights: Default::default(),
        }
    }

    /// Aggregate coincident joint outcomes, preserving dependence across target axes.
    pub(crate) fn empirical(dataset: &dyn DatasetView) -> Self {
        let mut table = Self::from_dataset(dataset);
        table.aggregate_atoms();
        table
    }

    pub(crate) fn aggregate_atoms(&mut self) {
        self.cumulative_weights.take();
        let mut atoms: Vec<_> = std::mem::take(&mut self.rows)
            .into_iter()
            .zip(std::mem::take(&mut self.weights))
            .filter(|(_, mass)| *mass > 0.)
            .collect();
        for (atom, _) in &mut atoms {
            for (value, (_, dtype)) in atom.iter_mut().zip(&self.columns) {
                canonicalize(value, *dtype);
            }
        }
        atoms.sort_by(|(a, _), (b, _)| compare_atoms(a, b));
        for (atom, weight) in atoms {
            if self
                .rows
                .last()
                .is_some_and(|previous| compare_atoms(previous, &atom).is_eq())
            {
                *self.weights.last_mut().unwrap() += weight;
            } else {
                self.rows.push(atom);
                self.weights.push(weight);
            }
        }
    }

    pub(super) fn index(&self, atom: &[Option<DynValue>]) -> Option<usize> {
        self.rows
            .binary_search_by(|row| compare_atoms(row, atom))
            .ok()
    }

    pub(crate) fn summarize(
        &self,
        rules: &TargetRules,
        labels: &HashMap<String, Vec<String>>,
    ) -> TargetReferenceSummary {
        let mut summary = TargetReferenceSummary::default();
        for (name, dtype) in &self.columns {
            if *dtype == LogicalDType::Categorical {
                summary
                    .categorical_masses
                    .insert(name.clone(), vec![0.0; labels[name].len()]);
            } else {
                summary.numeric_first_moments.insert(name.clone(), 0.0);
            }
        }
        for (row, &weight) in self.rows.iter().zip(&self.weights) {
            if !self
                .columns
                .iter()
                .zip(row)
                .all(|((name, _), value)| rules[name].contains(value.as_ref()))
            {
                continue;
            }
            summary.mass += weight;
            for ((name, _), value) in self.columns.iter().zip(row) {
                match value {
                    Some(DynValue::Continuous(value)) => {
                        *summary.numeric_first_moments.get_mut(name).unwrap() += weight * value
                    }
                    Some(DynValue::Integer(value)) => {
                        *summary.numeric_first_moments.get_mut(name).unwrap() +=
                            weight * (*value as f64)
                    }
                    Some(DynValue::Categorical(code)) => {
                        summary.categorical_masses.get_mut(name).unwrap()[*code] += weight
                    }
                    None => (),
                }
            }
        }
        summary
    }
}

pub(crate) fn intersect(
    a: &dyn DynRule,
    b: &dyn DynRule,
) -> Result<Option<Box<dyn DynRule>>, PredictError> {
    if let (Some(a), Some(b)) = (
        a.as_any().downcast_ref::<ContinuousInterval>(),
        b.as_any().downcast_ref::<ContinuousInterval>(),
    ) {
        let mut r = a.clone() & b.clone();
        // Only the operand contributing an endpoint determines its closure.
        r.lower_closed = if a.low > b.low {
            a.lower_closed
        } else if b.low > a.low {
            b.lower_closed
        } else {
            a.lower_closed && b.lower_closed
        };
        r.upper_closed = if a.high < b.high {
            a.upper_closed
        } else if b.high < a.high {
            b.upper_closed
        } else {
            a.upper_closed && b.upper_closed
        };
        let nonempty = r.low < r.high
            || (r.low == r.high && r.lower_closed && r.upper_closed)
            || r.accept_none;
        Ok(nonempty.then(|| Box::new(r) as Box<dyn DynRule>))
    } else if let (Some(a), Some(b)) = (
        a.as_any().downcast_ref::<IntegerInterval>(),
        b.as_any().downcast_ref::<IntegerInterval>(),
    ) {
        let r = a.clone() & b.clone();
        Ok((r.low <= r.high || r.accept_none).then(|| Box::new(r) as Box<dyn DynRule>))
    } else if let (Some(a), Some(b)) = (
        a.as_any().downcast_ref::<QuantizedContinuousInterval>(),
        b.as_any().downcast_ref::<QuantizedContinuousInterval>(),
    ) {
        let mut r = a.clone() & b.clone();
        let lower = |r: &QuantizedContinuousInterval| {
            2 * i128::from(r.low_idx) + if r.lower_closed { -1 } else { 1 }
        };
        let upper = |r: &QuantizedContinuousInterval| {
            2 * i128::from(r.high_idx) + if r.upper_closed { 1 } else { -1 }
        };
        let lo = if lower(a) > lower(b) || (lower(a) == lower(b) && !a.lower_closed) {
            a
        } else {
            b
        };
        let hi = if upper(a) < upper(b) || (upper(a) == upper(b) && !a.upper_closed) {
            a
        } else {
            b
        };
        r.low_idx = lo.low_idx;
        r.lower_closed = lo.lower_closed;
        r.high_idx = hi.high_idx;
        r.upper_closed = hi.upper_closed;
        let nonempty = lower(&r) < upper(&r)
            || (lower(&r) == upper(&r) && r.lower_closed && r.upper_closed)
            || r.accept_none;
        Ok(nonempty.then(|| Box::new(r) as Box<dyn DynRule>))
    } else if let (Some(a), Some(b)) = (
        a.as_any().downcast_ref::<BelongsTo>(),
        b.as_any().downcast_ref::<BelongsTo>(),
    ) {
        let mut b = b.clone();
        b.domain = a.domain.clone();
        let r = a.clone() & b;
        Ok((!r.values.is_empty() || r.accept_none).then(|| Box::new(r) as Box<dyn DynRule>))
    } else {
        Err(PredictError::InvalidInput(
            "incompatible target rules in balancing ensemble".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use crate::conf::target_name;
    use std::sync::Arc;

    use crate::dataset_view::NativeDataset;
    use arrow_array::{ArrayRef, Float64Array, Int64Array};
    use estimators::PTFrame;

    use super::*;
    use crate::balancing::{BalancingTreeBuilder, BalancingTreeBuilderConfig};
    use crate::{BalancedLogLoss, DTypeRegistry};

    /// Every node's summary equals the Y-weighted aggregate of the full
    /// training rows inside its target cell, divided by the total Y weight.
    #[test]
    fn every_node_summarizes_the_full_rows_of_its_target_cell() {
        let n = 60_usize;
        let x: Vec<f64> = (0..n).map(|i| ((i * 37) % n) as f64).collect();
        let y: Vec<f64> = x.iter().map(|&x| x + ((x * 7.0) % 11.0)).collect();
        let k: Vec<i64> = x
            .iter()
            .map(|&x| (x as i64 / 20) + (x as i64 % 2))
            .collect();
        let frame = PTFrame::from_columns([
            ("x", Arc::new(Float64Array::from(x)) as ArrayRef),
            (
                target_name("y").as_str(),
                Arc::new(Float64Array::from(y)) as ArrayRef,
            ),
            (
                target_name("k").as_str(),
                Arc::new(Int64Array::from(k)) as ArrayRef,
            ),
        ])
        .unwrap();
        let weights_y: Vec<f64> = (0..n).map(|i| 0.5 + (i % 5) as f64 * 0.25).collect();
        let dataset = NativeDataset::presorted(&frame, &Default::default())
            .unwrap()
            .with_measure_weights([None, None, Some(weights_y.clone())])
            .unwrap();
        let tree = BalancingTreeBuilder {
            config: BalancingTreeBuilderConfig {
                max_leaves: Some(24),
                seed: Some(3),
                ..Default::default()
            },
            loss: Box::new(BalancedLogLoss),
            registry: Arc::new(DTypeRegistry::default()),
        }
        .build(&dataset)
        .unwrap()
        .tree;
        for kind in [SplitKind::XSplit, SplitKind::YSplit] {
            assert!(
                tree.nodes.iter().any(|node| node.split_kind == Some(kind)),
                "the fixture tree must contain a {kind:?}"
            );
        }

        let summary = ReferencePartitionSummary::from_full_dataset(&tree, &dataset).unwrap();
        let total: f64 = weights_y.iter().sum();
        assert_eq!(summary.total_weight, total);
        let y_column = dataset.column(target_name("y").as_str()).unwrap();
        let k_column = dataset.column(target_name("k").as_str()).unwrap();
        for (index, node) in tree.nodes.iter().enumerate() {
            let (mut mass, mut y_moment, mut k_moment) = (0.0, 0.0, 0.0);
            for row in 0..n {
                let inside = node.cell.target_rules().all(|(name, rule)| {
                    rule.contains(dataset.column(name).unwrap().get_dyn_value(row).as_ref())
                });
                if inside {
                    mass += weights_y[row];
                    y_moment += weights_y[row] * y_column.get_f64(row).unwrap();
                    k_moment += weights_y[row] * k_column.get_i64(row).unwrap() as f64;
                }
            }
            let actual = &summary.nodes[index];
            assert_eq!(actual.mass, mass / total, "node {index}: mass");
            assert_eq!(
                actual.numeric_first_moments[target_name("y").as_str()],
                y_moment / total,
                "node {index}: target y moment"
            );
            assert_eq!(
                actual.numeric_first_moments[target_name("k").as_str()],
                k_moment / total,
                "node {index}: target k moment"
            );
        }
    }
}
