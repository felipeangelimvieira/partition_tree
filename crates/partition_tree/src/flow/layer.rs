//! One flow layer: a fitted partition `Tree` over `(X, u) ∈ 𝒳×(0,1]` plus a
//! learning rate, Bayesian pseudo-count smoothing, and post-hoc density floor.
//! Produces the damped conditional CDF `Ψ_t(·|x)` used to transport the scalar
//! state.

use super::flow_target_name;

use serde::{Deserialize, Serialize};

use crate::api::PredictError;

use crate::dataset_view::DatasetView;
use crate::flow::transport::PiecewiseLinearMap;
use crate::tree::Tree;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowLayer {
    pub tree: Tree,
    pub eta: f64,
    /// Bayesian pseudo-count used when evaluating this layer's leaf densities.
    pub smoothing_lambda: f64,
    pub density_floor: f64,
}

/// Clamp the outer edges of a tiling of slices to `[0,1]`, apply a density floor
/// (positivity for `eta = 1`), and return slices sorted by `low`.
///
/// Input slices are assumed contiguous and increasing (as produced by
/// `pdf_segments` on a single-tree matched column). The minimum `low` is snapped
/// to `0.0` and the maximum `high` to `1.0` so the resulting CDF spans the unit
/// interval; densities are left otherwise unchanged (the CDF builder rescales to
/// integrate to 1).
pub fn segments_to_unit_domain(
    segments: &[(f64, f64, f64)],
    density_floor: f64,
) -> Vec<(f64, f64, f64)> {
    let mut segs = segments.to_vec();
    prepare_unit_segments(&mut segs, density_floor);
    segs
}

fn prepare_unit_segments(segs: &mut [(f64, f64, f64)], density_floor: f64) {
    for (density, _, _) in segs.iter_mut() {
        *density = density.max(density_floor);
    }
    segs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    if let Some(first) = segs.first_mut() {
        first.1 = 0.0;
    }
    if let Some(last) = segs.last_mut() {
        last.2 = 1.0;
    }
}

impl FlowLayer {
    pub fn new(tree: Tree, eta: f64, smoothing_lambda: f64, density_floor: f64) -> Self {
        Self {
            tree,
            eta,
            smoothing_lambda,
            density_floor,
        }
    }

    /// One damped conditional map `Ψ_t(·|x_i)` per row of `dataset`.
    pub fn damped_maps(
        &self,
        dataset: &dyn DatasetView,
    ) -> Result<Vec<PiecewiseLinearMap>, PredictError> {
        let row_segments = if self.smoothing_lambda == 0.0 && self.density_floor == 0.0 {
            self.tree
                .predict_continuous_segments(dataset, flow_target_name())?
        } else {
            self.tree.predict_continuous_segments_smoothed(
                dataset,
                flow_target_name(),
                self.smoothing_lambda,
            )?
        };
        Ok(row_segments
            .into_iter()
            .map(|mut segments| {
                prepare_unit_segments(&mut segments, self.density_floor);
                PiecewiseLinearMap::from_sorted_density_segments(&segments).into_damped(self.eta)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use crate::PTFrame;
    use crate::flow::test_frame::floats;

    use super::*;

    use std::sync::Arc;

    use crate::dataset_view::NativeDataset;
    use crate::dtype_plugin::DTypeRegistry;
    use crate::loss::SplitObjective;
    use crate::rule::DynRule;
    use crate::rules::ContinuousInterval;
    use crate::split_result::SplitKind;
    use crate::tree::{FittedNode, Tree};
    use crate::tree_builder::{TreeBuilder, TreeBuilderConfig};

    fn smoothing_and_flooring_tree() -> Tree {
        let target_interval = |low, high| {
            Box::new(ContinuousInterval::new(
                low,
                high,
                true,
                true,
                Some((0.0, 1.0)),
                false,
            )) as Box<dyn DynRule>
        };
        let root = FittedNode {
            cell: crate::cell::Cell::new().with_rule(flow_target_name(), target_interval(0.0, 1.0)),
            w_xy: 10.0,
            w_x: 100.0,
            w_y: 10.0,
            depth: 0,
            parent: None,
            left_child: Some(1),
            right_child: Some(2),
            is_leaf: false,
            split_col: Some(flow_target_name().to_string()),
            split_kind: Some(SplitKind::YSplit),
        };
        let left = FittedNode {
            cell: crate::cell::Cell::new()
                .with_rule(flow_target_name(), target_interval(0.0, 0.25)),
            w_xy: 0.1,
            w_x: 100.0,
            w_y: 0.1,
            depth: 1,
            parent: Some(0),
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        };
        let right = FittedNode {
            cell: crate::cell::Cell::new()
                .with_rule(flow_target_name(), target_interval(0.25, 1.0)),
            w_xy: 9.9,
            w_x: 100.0,
            w_y: 9.9,
            depth: 1,
            parent: Some(0),
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        };
        Tree {
            nodes: vec![root, left, right],
            leaves: vec![1, 2],
            split_history: vec![],
        }
    }

    fn mixed_x_y_flooring_tree() -> Tree {
        let target_interval = |low, high| {
            Box::new(ContinuousInterval::new(
                low,
                high,
                true,
                true,
                Some((0.0, 1.0)),
                false,
            )) as Box<dyn DynRule>
        };
        let x_interval = |low, high, include_high| {
            Box::new(ContinuousInterval::new(
                low,
                high,
                true,
                include_high,
                Some((0.0, 10.0)),
                false,
            )) as Box<dyn DynRule>
        };
        let cell = |x_low, x_high, include_high, y_low, y_high| {
            crate::cell::Cell::new()
                .with_rule("x", x_interval(x_low, x_high, include_high))
                .with_rule(flow_target_name(), target_interval(y_low, y_high))
        };
        let root = FittedNode {
            cell: cell(0.0, 10.0, true, 0.0, 1.0),
            w_xy: 80.0,
            w_x: 100.0,
            w_y: 80.0,
            depth: 0,
            parent: None,
            left_child: Some(1),
            right_child: Some(2),
            is_leaf: false,
            split_col: Some(flow_target_name().to_string()),
            split_kind: Some(SplitKind::YSplit),
        };
        let low = FittedNode {
            cell: cell(0.0, 10.0, true, 0.0, 0.5),
            w_xy: 30.0,
            w_x: 100.0,
            w_y: 30.0,
            depth: 1,
            parent: Some(0),
            left_child: Some(3),
            right_child: Some(4),
            is_leaf: false,
            split_col: Some("x".to_string()),
            split_kind: Some(SplitKind::XSplit),
        };
        let high = FittedNode {
            cell: cell(0.0, 10.0, true, 0.5, 1.0),
            w_xy: 50.0,
            w_x: 100.0,
            w_y: 50.0,
            depth: 1,
            parent: Some(0),
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        };
        let low_x_left = FittedNode {
            cell: cell(0.0, 5.0, false, 0.0, 0.5),
            w_xy: 20.0,
            w_x: 25.0,
            w_y: 30.0,
            depth: 2,
            parent: Some(1),
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        };
        let low_x_right = FittedNode {
            cell: cell(5.0, 10.0, true, 0.0, 0.5),
            w_xy: 10.0,
            w_x: 25.0,
            w_y: 30.0,
            depth: 2,
            parent: Some(1),
            left_child: None,
            right_child: None,
            is_leaf: true,
            split_col: None,
            split_kind: None,
        };
        Tree {
            nodes: vec![root, low, high, low_x_left, low_x_right],
            leaves: vec![2, 3, 4],
            split_history: vec![],
        }
    }

    fn assert_maps_close(actual: &PiecewiseLinearMap, expected: &PiecewiseLinearMap) {
        assert_eq!(actual.knots_x, expected.knots_x);
        assert_eq!(actual.knots_y.len(), expected.knots_y.len());
        for (&actual_y, &expected_y) in actual.knots_y.iter().zip(&expected.knots_y) {
            assert!(
                (actual_y - expected_y).abs() < 1e-12,
                "ordinate {actual_y} differs from expected {expected_y}"
            );
        }
    }

    fn generic_damped_maps(
        layer: &FlowLayer,
        dataset: &dyn DatasetView,
    ) -> Vec<PiecewiseLinearMap> {
        layer
            .tree
            .predict_distributions(dataset)
            .into_iter()
            .map(|distribution| {
                let segments =
                    segments_to_unit_domain(&distribution.pdf_segments(), layer.density_floor);
                PiecewiseLinearMap::from_density_segments(&segments).damp(layer.eta)
            })
            .collect()
    }

    #[test]
    fn segments_clamp_to_unit_and_floor() {
        // Two slices not quite covering [0,1]; a zero-density slice.
        let raw = [(2.0, 0.02, 0.5), (0.0, 0.5, 0.97)];
        let out = segments_to_unit_domain(&raw, 0.0);
        // Domain extended to [0,1].
        assert!((out.first().unwrap().1 - 0.0).abs() < 1e-12);
        assert!((out.last().unwrap().2 - 1.0).abs() < 1e-12);
        // Build the CDF: must be a valid [0,1]→[0,1] map.
        let m = PiecewiseLinearMap::from_density_segments(&out);
        assert!((m.eval(0.0) - 0.0).abs() < 1e-9);
        assert!((m.eval(1.0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn density_floor_makes_all_slices_positive() {
        let raw = [(2.0, 0.0, 0.5), (0.0, 0.5, 1.0)];
        let out = segments_to_unit_domain(&raw, 0.1);
        for &(d, _, _) in &out {
            assert!(d >= 0.1 - 1e-12, "density {d} below floor");
        }
    }

    #[test]
    fn smoothing_and_density_floor_are_independent_and_ordered() {
        let x = PTFrame::from_columns([("x", floats([0.0_f64]))]).unwrap();
        let dataset = NativeDataset::presorted(&x, &Default::default()).unwrap();
        let tree = smoothing_and_flooring_tree();
        let raw = FlowLayer::new(tree.clone(), 1.0, 0.0, 0.0);
        let smoothed = FlowLayer::new(tree.clone(), 1.0, 2.0, 0.0);
        let floored = FlowLayer::new(tree.clone(), 1.0, 0.0, 0.2);
        let both = FlowLayer::new(tree, 1.0, 2.0, 0.2);

        let raw_segments = [(0.04, 0.0, 0.25), (1.32, 0.25, 1.0)];
        let smoothed_segments = [
            ((0.1 + 2.0) / (100.0 * 0.25 + 2.0), 0.0, 0.25),
            ((9.9 + 2.0) / (100.0 * 0.75 + 2.0), 0.25, 1.0),
        ];
        let floored_segments = [(0.2, 0.0, 0.25), (0.2, 0.25, 1.0)];
        let both_segments = [(0.2, 0.0, 0.25), (0.2, 0.25, 1.0)];

        assert_maps_close(
            &raw.damped_maps(&dataset).unwrap()[0],
            &PiecewiseLinearMap::from_density_segments(&raw_segments),
        );
        assert_maps_close(
            &smoothed.damped_maps(&dataset).unwrap()[0],
            &PiecewiseLinearMap::from_density_segments(&smoothed_segments),
        );
        assert_maps_close(
            &floored.damped_maps(&dataset).unwrap()[0],
            &PiecewiseLinearMap::from_density_segments(&floored_segments),
        );
        assert_maps_close(
            &both.damped_maps(&dataset).unwrap()[0],
            &PiecewiseLinearMap::from_density_segments(&both_segments),
        );
    }

    #[test]
    fn zero_smoothing_floors_raw_mixed_x_y_densities_before_normalizing() {
        let x = PTFrame::from_columns([("x", floats([2.0_f64, 8.0]))]).unwrap();
        let dataset = NativeDataset::presorted(&x, &Default::default()).unwrap();
        let tree = mixed_x_y_flooring_tree();

        let unsmoothed = FlowLayer::new(tree.clone(), 1.0, 0.0, 0.0);
        assert_eq!(
            unsmoothed.damped_maps(&dataset).unwrap(),
            generic_damped_maps(&unsmoothed, &dataset),
            "unsmoothed maps must match direct density integration"
        );

        let floored = FlowLayer::new(tree, 1.0, 0.0, 0.9);
        let maps = floored.damped_maps(&dataset).unwrap();
        assert_eq!(maps[0].knots_x, vec![0.0, 0.5, 1.0]);
        assert_eq!(maps[1].knots_x, vec![0.0, 0.5, 1.0]);
        assert!((maps[0].knots_y[1] - 8.0 / 13.0).abs() < 1e-12);
        assert!((maps[1].knots_y[1] - 9.0 / 19.0).abs() < 1e-12);
    }

    #[test]
    fn direct_damped_maps_match_generic_distribution_construction() {
        let x = PTFrame::from_columns([("x", floats([0., 0., 1., 1., 2., 2., 3., 3.]))]).unwrap();
        let y = PTFrame::from_columns([(
            flow_target_name(),
            floats([0.1, 0.8, 0.2, 0.7, 0.3, 0.9, 0.4, 0.6]),
        )])
        .unwrap();
        let dataset = NativeDataset::training(&x, &y, None, &Default::default()).unwrap();
        let mut config = TreeBuilderConfig::default();
        config.max_leaves = 6;
        config.restrictions.max_depth = 3;
        let tree = TreeBuilder::new(
            config,
            Box::new(SplitObjective::Nll),
            Arc::new(DTypeRegistry::default()),
        )
        .unwrap()
        .build(&dataset);
        assert!(
            tree.split_history
                .iter()
                .any(|split| split.split_kind == SplitKind::XSplit),
            "equivalence fixture must contain an X split"
        );
        assert!(
            tree.split_history
                .iter()
                .any(|split| split.split_kind == SplitKind::YSplit),
            "equivalence fixture must contain a Y split"
        );
        let layer = FlowLayer::new(tree, 0.3, 0.0, 0.0);

        assert_eq!(
            layer.damped_maps(&dataset).unwrap(),
            generic_damped_maps(&layer, &dataset)
        );
    }
}
