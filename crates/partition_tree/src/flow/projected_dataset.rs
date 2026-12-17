//! Dataset adapters used while fitting projected interval outcomes.

use crate::api::FitError;

use crate::dataset_view::NativeDataset;
use crate::dataset_view::{ColumnView, DatasetView, LogicalDType};
use crate::flow::fiber_law::ProjectedLaw;
use crate::node::Node;
use crate::rules::ContinuousInterval;

use super::flow_target_name;

struct ProjectedTargetColumn {
    midpoints: Vec<f64>,
}

impl ColumnView for ProjectedTargetColumn {
    fn name(&self) -> &str {
        flow_target_name()
    }

    fn len(&self) -> usize {
        self.midpoints.len()
    }

    fn logical_dtype(&self) -> LogicalDType {
        LogicalDType::Continuous
    }

    fn get_f64(&self, idx: usize) -> Option<f64> {
        self.midpoints.get(idx).copied()
    }

    fn get_cat(&self, _idx: usize) -> Option<usize> {
        None
    }

    fn get_i64(&self, _idx: usize) -> Option<i64> {
        None
    }

    fn is_null(&self, idx: usize) -> bool {
        idx >= self.midpoints.len()
    }
}

pub(super) struct ProjectedFlowDataset<'a> {
    features: &'a NativeDataset,
    laws: &'a [ProjectedLaw],
    target: ProjectedTargetColumn,
    target_order: Vec<u32>,
    unit_weights: Vec<f64>,
}

impl<'a> ProjectedFlowDataset<'a> {
    pub(super) fn new(
        features: &'a NativeDataset,
        laws: &'a [ProjectedLaw],
    ) -> Result<Self, FitError> {
        if features.n_rows() != laws.len() {
            return Err(FitError::InvalidInput(format!(
                "projected target length {} does not match feature row count {}",
                laws.len(),
                features.n_rows()
            )));
        }
        // The scalar adapter exists only to satisfy the generic DatasetView
        // contract. Projected target search consumes `laws` directly and does
        // not use these midpoint values or their order.
        let midpoints = laws
            .iter()
            .map(|law| {
                let (low, high) = law.support();
                0.5 * (low + high)
            })
            .collect::<Vec<_>>();
        let mut target_order = (0..laws.len() as u32).collect::<Vec<_>>();
        target_order.sort_by(|&left, &right| {
            midpoints[left as usize].total_cmp(&midpoints[right as usize])
        });
        Ok(Self {
            features,
            laws,
            target: ProjectedTargetColumn { midpoints },
            target_order,
            unit_weights: vec![1.0; laws.len()],
        })
    }

    pub(super) fn laws(&self) -> &[ProjectedLaw] {
        self.laws
    }

    pub(super) fn node_weights<'b>(
        &'b self,
        node: &Node,
    ) -> Result<ProjectedNodeWeights<'b, 'a>, FitError> {
        let target_rule = node
            .cell
            .get_rule(flow_target_name())
            .and_then(|rule| rule.as_any().downcast_ref::<ContinuousInterval>())
            .expect("projected flow node requires a continuous unit target rule");
        let mut target_weights = vec![0.0; self.laws.len()];
        // Only exact feature scanners need the full Y marginal for X splits.
        let rows = if node.sorted.sorted_xy.len() == 1 {
            &node.sorted.sorted_xy
        } else {
            &node.sorted.sorted_y
        };
        for &row in &rows[flow_target_name()] {
            let row = row as usize;
            target_weights[row] = self.laws[row].mass_in_rule(target_rule).map_err(|error| {
                FitError::Numerical(format!(
                    "projected law mass query failed for row {row}: {error}"
                ))
            })?;
        }
        Ok(ProjectedNodeWeights {
            base: self,
            target_weights,
        })
    }
}

impl DatasetView for ProjectedFlowDataset<'_> {
    fn n_rows(&self) -> usize {
        self.laws.len()
    }

    fn n_columns(&self) -> usize {
        self.features.n_columns() + 1
    }

    fn column(&self, name: &str) -> Option<&dyn ColumnView> {
        if name == flow_target_name() {
            Some(&self.target)
        } else {
            self.features.column(name)
        }
    }

    fn columns(&self) -> Vec<&dyn ColumnView> {
        let mut columns = self.features.columns();
        columns.push(&self.target);
        columns
    }

    fn feature_columns(&self) -> Vec<&dyn ColumnView> {
        self.features.feature_columns()
    }

    fn target_columns(&self) -> Vec<&dyn ColumnView> {
        vec![&self.target]
    }

    fn column_names(&self) -> Vec<&str> {
        let mut names = self.features.column_names();
        names.push(flow_target_name());
        names
    }

    fn sorted_indices(&self, name: &str) -> &[u32] {
        if name == flow_target_name() {
            &self.target_order
        } else {
            self.features.sorted_indices(name)
        }
    }

    fn weights_xy(&self) -> &[f64] {
        &self.unit_weights
    }

    fn weights_x(&self) -> &[f64] {
        &self.unit_weights
    }

    fn weights_y(&self) -> &[f64] {
        &self.unit_weights
    }
}

pub(super) struct ProjectedNodeWeights<'b, 'a> {
    base: &'b ProjectedFlowDataset<'a>,
    target_weights: Vec<f64>,
}

impl DatasetView for ProjectedNodeWeights<'_, '_> {
    fn n_rows(&self) -> usize {
        self.base.n_rows()
    }
    fn n_columns(&self) -> usize {
        self.base.n_columns()
    }
    fn column(&self, name: &str) -> Option<&dyn ColumnView> {
        self.base.column(name)
    }
    fn columns(&self) -> Vec<&dyn ColumnView> {
        self.base.columns()
    }
    fn feature_columns(&self) -> Vec<&dyn ColumnView> {
        self.base.feature_columns()
    }
    fn target_columns(&self) -> Vec<&dyn ColumnView> {
        self.base.target_columns()
    }
    fn column_names(&self) -> Vec<&str> {
        self.base.column_names()
    }
    fn sorted_indices(&self, name: &str) -> &[u32] {
        self.base.sorted_indices(name)
    }
    fn weights_xy(&self) -> &[f64] {
        &self.target_weights
    }
    fn weights_x(&self) -> &[f64] {
        &self.base.unit_weights
    }
    fn weights_y(&self) -> &[f64] {
        &self.target_weights
    }
}

#[cfg(test)]
mod tests {
    use crate::PTFrame;
    use crate::flow::test_frame::floats;

    use std::collections::HashMap;

    use super::*;
    use crate::cell::Cell;
    use crate::flow::fiber_law::ProjectedLaw;
    use crate::flow::interval_state::ProjectedObservation;

    #[test]
    fn node_weights_integrate_projected_laws_inside_the_target_cell() {
        let x = PTFrame::from_columns([("x", floats([0.0, 1.0, 2.0]))]).unwrap();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let laws = vec![
            ProjectedLaw::from_observation(ProjectedObservation::new(0.0, 1.0).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.1, 0.5).unwrap()).unwrap(),
            ProjectedLaw::from_observation(ProjectedObservation::new(0.6, 0.6).unwrap()).unwrap(),
        ];
        let dataset = ProjectedFlowDataset::new(&features, &laws).unwrap();
        let target_rule = ContinuousInterval::new(0.2, 0.6, false, true, Some((0.0, 1.0)), true);
        let mut node = Node::root(
            &dataset,
            Cell::new().with_rule(flow_target_name(), Box::new(target_rule.clone())),
        );

        let weights = dataset.node_weights(&node).unwrap();

        let direct = laws
            .iter()
            .map(|law| law.mass_in_rule(&target_rule))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(weights.weights_xy(), direct);
        assert_eq!(weights.weights_y(), direct);
        for (actual, expected) in weights.weights_xy().iter().zip([0.4, 0.75, 1.0]) {
            assert!((actual - expected).abs() <= f64::EPSILON);
        }
        for (actual, expected) in weights.weights_y().iter().zip([0.4, 0.75, 1.0]) {
            assert!((actual - expected).abs() <= f64::EPSILON);
        }
        assert_eq!(weights.weights_x(), &[1.0, 1.0, 1.0]);

        for rows in [&mut node.sorted.sorted_xy, &mut node.sorted.sorted_y] {
            rows.get_mut(flow_target_name())
                .unwrap()
                .retain(|&row| row != 1);
        }
        let sampled = dataset.node_weights(&node).unwrap();
        assert_eq!(sampled.weights_xy(), &[direct[0], 0.0, direct[2]]);

        node.sorted
            .sorted_xy
            .retain(|name, _| name == flow_target_name());
        node.sorted
            .sorted_xy
            .get_mut(flow_target_name())
            .unwrap()
            .retain(|&row| row == 2);
        let compact = dataset.node_weights(&node).unwrap();
        assert_eq!(compact.weights_xy(), &[0.0, 0.0, direct[2]]);
    }
}
