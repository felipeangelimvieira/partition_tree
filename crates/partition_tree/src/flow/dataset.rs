use crate::api::FitError;

use crate::dataset_view::{ColumnView, DatasetView, LogicalDType, NativeDataset};

use super::flow_target_name;

struct FlowTargetColumn {
    values: Vec<f64>,
}

impl ColumnView for FlowTargetColumn {
    fn support(&self) -> Option<crate::frame::ContinuousSupport> {
        Some(crate::frame::ContinuousSupport::UNIT)
    }

    fn name(&self) -> &str {
        flow_target_name()
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn logical_dtype(&self) -> LogicalDType {
        LogicalDType::Continuous
    }

    fn get_f64(&self, idx: usize) -> Option<f64> {
        self.values.get(idx).copied()
    }

    fn get_cat(&self, _idx: usize) -> Option<usize> {
        None
    }

    fn get_i64(&self, _idx: usize) -> Option<i64> {
        None
    }

    fn is_null(&self, idx: usize) -> bool {
        idx >= self.values.len()
    }
}

pub(super) struct FlowDatasetView<'a> {
    features: &'a NativeDataset,
    target: FlowTargetColumn,
    target_order: Vec<u32>,
}

impl<'a> FlowDatasetView<'a> {
    pub(super) fn new(features: &'a NativeDataset, u: &[f64]) -> Result<Self, FitError> {
        if features.n_rows() != u.len() {
            return Err(FitError::InvalidInput(format!(
                "flow target length {} does not match feature row count {}",
                u.len(),
                features.n_rows()
            )));
        }
        let mut view = Self {
            features,
            target: FlowTargetColumn { values: Vec::new() },
            target_order: Vec::with_capacity(u.len()),
        };
        view.set_target(u)?;
        Ok(view)
    }

    pub(super) fn set_target(&mut self, u: &[f64]) -> Result<(), FitError> {
        if self.features.n_rows() != u.len() {
            return Err(FitError::InvalidInput(format!(
                "flow target length {} does not match feature row count {}",
                u.len(),
                self.features.n_rows()
            )));
        }
        self.target.values.clear();
        self.target.values.extend_from_slice(u);
        self.target_order.clear();
        self.target_order.extend(0..u.len() as u32);
        self.target_order.sort_by(|&a, &b| {
            u[a as usize]
                .partial_cmp(&u[b as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(())
    }
}

impl DatasetView for FlowDatasetView<'_> {
    fn n_rows(&self) -> usize {
        self.features.n_rows()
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
        let mut columns = self.features.target_columns();
        columns.push(&self.target);
        columns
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
        self.features.weights_xy()
    }

    fn weights_x(&self) -> &[f64] {
        self.features.weights_x()
    }

    fn weights_y(&self) -> &[f64] {
        self.features.weights_y()
    }
}

#[cfg(test)]
mod tests {
    use crate::PTFrame;
    use crate::flow::test_frame::floats;

    use std::collections::HashMap;
    use std::sync::Arc;

    use super::*;
    use crate::dtype_plugin::DTypeRegistry;
    use crate::loss::SplitObjective;
    use crate::tree::Tree;
    use crate::tree_builder::{TreeBuilder, TreeBuilderConfig};

    fn mixed_features_and_target() -> (PTFrame, Vec<f64>) {
        let x = PTFrame::from_columns([
            (
                "x0",
                floats([Some(2.0), None, Some(1.0), Some(1.0), Some(3.0)]),
            ),
            (
                "x1",
                Arc::new(arrow_array::Int64Array::from(vec![3, 1, 2, 2, 4]))
                    as arrow_array::ArrayRef,
            ),
            (
                "x2",
                Arc::new(arrow_array::StringArray::from(vec![
                    "b", "a", "b", "c", "a",
                ])),
            ),
        ])
        .unwrap();
        (x, vec![0.4, 0.9, 0.1, 0.4, 0.8])
    }

    #[test]
    fn feature_view_materializes_explicit_quantized_feature() {
        let x = PTFrame::from_columns([("x", floats([0.02, 0.24, 0.51]))]).unwrap();
        let overrides = HashMap::from([(
            "x".to_string(),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        )]);
        let features = NativeDataset::presorted(&x, &overrides).unwrap();
        assert!(matches!(
            features.column("x").unwrap().logical_dtype(),
            LogicalDType::QuantizedContinuous(_)
        ));
    }

    #[test]
    fn feature_view_reuses_category_labels_with_quantized_feature_override() {
        let x = PTFrame::from_columns([
            (
                "category",
                Arc::new(arrow_array::StringArray::from(vec!["b", "a"])) as arrow_array::ArrayRef,
            ),
            ("x", floats([0.02, 0.51])),
        ])
        .unwrap();
        let labels = HashMap::from([(
            "category".to_string(),
            vec!["a".to_string(), "b".to_string()],
        )]);
        let overrides = HashMap::from([(
            "x".to_string(),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        )]);

        let features = NativeDataset::prediction(&x, &labels, &overrides).unwrap();

        assert_eq!(features.column("category").unwrap().get_cat(0), Some(1));
        assert_eq!(features.column("category").unwrap().get_cat(1), Some(0));
        assert!(matches!(
            features.column("x").unwrap().logical_dtype(),
            LogicalDType::QuantizedContinuous(_)
        ));
    }

    fn prepared(x: &PTFrame, u: &[f64]) -> NativeDataset {
        let target = PTFrame::from_columns([(flow_target_name(), floats(u.iter().copied()))])
            .unwrap()
            .with_support(flow_target_name(), crate::frame::ContinuousSupport::UNIT)
            .unwrap();
        NativeDataset::training(x, &target, None, &HashMap::new()).unwrap()
    }

    #[test]
    fn reusable_view_preserves_column_values_weights_and_order() {
        let (x, u) = mixed_features_and_target();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let reusable = FlowDatasetView::new(&features, &u).unwrap();
        let fresh = prepared(&x, &u);

        assert_eq!(reusable.n_rows(), fresh.n_rows());
        assert_eq!(reusable.column_names(), fresh.column_names());
        assert_eq!(
            reusable.feature_columns().len(),
            fresh.feature_columns().len()
        );
        assert_eq!(reusable.target_columns().len(), 1);
        for name in reusable.column_names() {
            assert_eq!(reusable.sorted_indices(name), fresh.sorted_indices(name));
            let left = reusable.column(name).unwrap();
            let right = fresh.column(name).unwrap();
            assert_eq!(left.logical_dtype(), right.logical_dtype());
            for row in 0..u.len() {
                assert_eq!(
                    format!("{:?}", left.get_dyn_value(row)),
                    format!("{:?}", right.get_dyn_value(row))
                );
            }
        }
        assert_eq!(reusable.weights_xy(), fresh.weights_xy());
        assert_eq!(reusable.weights_x(), fresh.weights_x());
        assert_eq!(reusable.weights_y(), fresh.weights_y());
    }

    #[test]
    fn member_views_share_features_but_keep_targets_local() {
        let (x, first_u) = mixed_features_and_target();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let second_u = [0.8, 0.1, 0.4, 0.4, 0.9];

        let first = FlowDatasetView::new(&features, &first_u).unwrap();
        let second = FlowDatasetView::new(&features, &second_u).unwrap();

        assert!(std::ptr::eq(first.features, second.features));
        assert_eq!(first.sorted_indices("x0"), second.sorted_indices("x0"));
        assert_ne!(
            first.sorted_indices(flow_target_name()),
            second.sorted_indices(flow_target_name())
        );
    }

    #[test]
    fn reusable_tree_matches_fresh_view() {
        let (x, u) = mixed_features_and_target();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let reusable = FlowDatasetView::new(&features, &u).unwrap();
        let fresh = prepared(&x, &u);
        let builder = || {
            TreeBuilder::new(
                TreeBuilderConfig::default(),
                Box::new(SplitObjective::Nll),
                Arc::new(DTypeRegistry::default()),
            )
            .unwrap()
        };

        let reusable_tree = builder().build(&reusable);
        let fresh_tree = builder().build(&fresh);
        let signature = |tree: &Tree| {
            tree.split_history
                .iter()
                .map(|split| {
                    (
                        split.col_name.clone(),
                        split.split_kind,
                        split.gain.to_bits(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(signature(&reusable_tree), signature(&fresh_tree));
        assert_eq!(reusable_tree.leaves, fresh_tree.leaves);
        for (left, right) in reusable_tree.nodes.iter().zip(&fresh_tree.nodes) {
            assert_eq!(left.w_xy.to_bits(), right.w_xy.to_bits());
            assert_eq!(left.w_x.to_bits(), right.w_x.to_bits());
            assert_eq!(left.w_y.to_bits(), right.w_y.to_bits());
        }
    }

    #[test]
    fn set_target_changes_only_target_values_and_order() {
        let (x, u) = mixed_features_and_target();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let mut reusable = FlowDatasetView::new(&features, &u).unwrap();
        let feature_orders: Vec<(String, Vec<u32>)> = reusable
            .feature_columns()
            .into_iter()
            .map(|column| {
                (
                    column.name().to_string(),
                    reusable.sorted_indices(column.name()).to_vec(),
                )
            })
            .collect();
        let replacement = [0.8, 0.1, 0.4, 0.4, 0.9];

        reusable.set_target(&replacement).unwrap();

        assert_eq!(
            reusable.sorted_indices(flow_target_name()),
            &[1, 2, 3, 0, 4]
        );
        for (name, order) in feature_orders {
            assert_eq!(reusable.sorted_indices(&name), order);
        }
    }

    #[test]
    fn set_target_rejects_length_mismatch() {
        let (x, u) = mixed_features_and_target();
        let features = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
        let mut reusable = FlowDatasetView::new(&features, &u).unwrap();
        let err = reusable.set_target(&u[..u.len() - 1]).unwrap_err();
        assert!(err.to_string().contains("target length"));
    }
}
