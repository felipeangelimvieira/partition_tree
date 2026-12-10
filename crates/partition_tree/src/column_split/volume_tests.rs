use crate::conf::target_name;
use std::collections::HashMap;
use std::fmt;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use crate::PTFrame;

use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray};

use super::*;
use crate::dtype_plugin::DTypeRegistry;
use crate::rule::{DynRule, DynValue};
use crate::split_searcher::XSplitStrategy;
use crate::x_split::histogram::HistogramXSplitStrategy;
use crate::{ConditionalLogLoss, LogicalDType, NativeDataset};

#[derive(Clone, Debug)]
struct CountedRule {
    rule: Box<dyn DynRule>,
    calls: Arc<AtomicUsize>,
}

impl fmt::Display for CountedRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.rule.fmt(f)
    }
}

impl DynRule for CountedRule {
    fn volume(&self) -> f64 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.rule.volume()
    }
    fn domain_volume(&self) -> f64 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.rule.domain_volume()
    }
    fn relative_volume(&self) -> f64 {
        self.rule.relative_volume()
    }
    fn phi_volume(&self) -> f64 {
        self.rule.phi_volume()
    }
    fn mean(&self) -> Vec<f64> {
        self.rule.mean()
    }
    fn accept_none(&self) -> bool {
        self.rule.accept_none()
    }
    fn contains(&self, value: Option<&DynValue>) -> bool {
        self.rule.contains(value)
    }
    fn clone_box(&self) -> Box<dyn DynRule> {
        Box::new(self.clone())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self.rule.as_any()
    }
    fn is_continuous(&self) -> bool {
        self.rule.is_continuous()
    }
}

fn assert_same_split(actual: &SplitPoint, expected: &SplitPoint) {
    assert_eq!(actual.col_name, expected.col_name);
    assert_eq!(actual.op.to_string(), expected.op.to_string());
    assert_eq!(
        actual.op.candidate_boundary(),
        expected.op.candidate_boundary()
    );
    assert_eq!(actual.none_to_left, expected.none_to_left);
    assert_eq!(actual.gain.to_bits(), expected.gain.to_bits());
    for (a, e) in [
        (&actual.left_stats, &expected.left_stats),
        (&actual.right_stats, &expected.right_stats),
    ] {
        assert_eq!(
            [a.w_xy, a.w_x, a.w_y, a.volume].map(f64::to_bits),
            [e.w_xy, e.w_x, e.w_y, e.volume].map(f64::to_bits)
        );
    }
}

#[test]
fn feature_search_evaluates_invariant_volumes_once() {
    let n = 96;
    let labels = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let categorical = (
        "category".to_owned(),
        Arc::new(StringArray::from(
            (0..n)
                .map(|i| (i % 11 != 0).then_some(labels[i % 8]))
                .collect::<Vec<_>>(),
        )) as ArrayRef,
    );
    let frame = PTFrame::from_columns([
        (
            "continuous".to_owned(),
            Arc::new(Float64Array::from(
                (0..n)
                    .map(|i| (i % 11 != 0).then_some(i as f64))
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "integer".to_owned(),
            Arc::new(Int64Array::from(
                (0..n)
                    .map(|i| (i % 11 != 0).then_some(i as i64))
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "quantized".to_owned(),
            Arc::new(Float64Array::from(
                (0..n)
                    .map(|i| (i % 11 != 0).then_some(i as f64 * 0.5))
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        categorical.into(),
        (
            target_name("y"),
            Arc::new(Float64Array::from(
                (0..n)
                    .map(|i| (i % 8) as f64 + i as f64 / n as f64)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
    ])
    .unwrap();
    let overrides = HashMap::from([(
        "quantized".to_string(),
        LogicalDType::quantized_continuous(0.5).unwrap(),
    )]);
    let weights: Vec<f64> = (0..n).map(|i| 0.25 + (i % 7) as f64 / 7.0).collect();
    let dataset = NativeDataset::presorted(&frame, &overrides)
        .and_then(|view| {
            view.with_measure_weights([Some(weights.clone()), Some(weights.clone()), Some(weights)])
        })
        .unwrap();
    let registry = DTypeRegistry::default();
    let mut cell = Cell::new();
    for col in dataset.columns() {
        cell.set_rule(
            col.name(),
            registry
                .get_or_panic(col.logical_dtype())
                .default_rule(col, 0.1),
        );
    }
    let node = Node::root(&dataset, cell.clone());
    let histogram = HistogramXSplitStrategy::fit(&dataset, 32).unwrap();
    let restrictions = SplitRestrictions::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut counted = cell.clone();
    counted.set_rule(
        target_name("y").as_str(),
        Box::new(CountedRule {
            rule: cell
                .get_rule(target_name("y").as_str())
                .unwrap()
                .clone_box(),
            calls: calls.clone(),
        }),
    );
    for name in ["continuous", "integer", "quantized", "category"] {
        let column = dataset.column(name).unwrap();
        for binned in [false, true] {
            if binned && name == "category" {
                continue;
            }
            let search = |cell: &Cell| {
                if binned {
                    histogram
                        .select(
                            &crate::column_split::ColumnScanContext {
                                node: &node,
                                cell,
                                col: column,
                                split_kind: crate::split_result::SplitKind::XSplit,
                                dataset: &dataset,
                                loss: &ConditionalLogLoss,
                                restrictions: &restrictions,
                                max_candidate_split_points: None,
                                context: crate::ReferenceMeasure::Geometric.context(n as f64),
                                first_occurrence: false,
                            },
                            Default::default(),
                        )
                        .split
                } else {
                    registry
                        .get_or_panic(column.logical_dtype())
                        .split_searcher()
                        .select(
                            &crate::column_split::ColumnScanContext {
                                node: &node,
                                cell,
                                col: column,
                                split_kind: SplitKind::XSplit,
                                dataset: &dataset,
                                loss: &ConditionalLogLoss,
                                restrictions: &restrictions,
                                max_candidate_split_points: None,
                                context: crate::ReferenceMeasure::Geometric.context(n as f64),
                                first_occurrence: false,
                            },
                            Default::default(),
                        )
                        .split
                }
                .expect("fixture must admit a split")
            };
            let expected = search(&cell);
            calls.store(0, Ordering::Relaxed);
            let actual = search(&counted);
            assert_same_split(&actual, &expected);
            assert!(
                calls.load(Ordering::Relaxed) <= 4,
                "{name} binned={binned}: {} volume evaluations",
                calls.load(Ordering::Relaxed)
            );
        }
    }
}

#[test]
fn continuous_child_volumes_match_interval_lengths_at_boundaries() {
    use crate::rules::ContinuousInterval;
    use crate::split_result::{ContinuousSplitOp, SplitOp};

    for (low, high, threshold, expected) in [
        (2., 2., 2., (0., 0.)),
        (-1., 3., -1., (0., 4.)),
        (-1., 3., 3., (4., 0.)),
        (f64::NEG_INFINITY, 3., 0., (f64::INFINITY, 3.)),
        (-1., f64::INFINITY, 0., (1., f64::INFINITY)),
    ] {
        let parent = ContinuousInterval::new(low, high, true, false, None, true);
        let split = ContinuousSplitOp {
            threshold,
            k_candidate: 0,
            p_xy: 0,
        };
        for none_to_left in [true, false] {
            assert_eq!(split.child_volumes(&parent, none_to_left), expected);
        }
    }
}
