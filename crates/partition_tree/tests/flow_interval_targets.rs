#[path = "support/flow_frame.rs"]
mod flow_frame;

use std::{collections::HashMap, sync::Arc};

use arrow_array::{Array, ArrayRef, BooleanArray, Float64Array, RecordBatch, StructArray};
use arrow_schema::{DataType, Field, Schema};
use flow_frame::floats;
use partition_tree::{
    FlowPartitionTree, PTFrame,
    artifact::{ArtifactOptions, LoadOptions},
    flow::{BaseCdfKind, FlowTargetKind, ValidationCriterion},
};

fn intervals(rows: &[(f64, f64)]) -> PTFrame {
    let bounds = StructArray::new(
        vec![
            Field::new("low", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("lower_closed", DataType::Boolean, false),
            Field::new("upper_closed", DataType::Boolean, false),
        ]
        .into(),
        vec![
            Arc::new(Float64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            Arc::new(Float64Array::from_iter_values(rows.iter().map(|r| r.1))),
            Arc::new(BooleanArray::from(vec![true; rows.len()])),
            Arc::new(BooleanArray::from(
                rows.iter().map(|r| r.0 == r.1).collect::<Vec<_>>(),
            )),
        ],
        None,
    );
    let field = Field::new("time", bounds.data_type().clone(), false)
        .with_metadata(HashMap::from([("pt.observation".into(), "range".into())]));
    PTFrame::from_batch(
        RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![Arc::new(bounds)]).unwrap(),
    )
    .unwrap()
}

fn features(n: usize) -> PTFrame {
    PTFrame::from_columns([("x", floats(vec![0.; n]))]).unwrap()
}

fn flow() -> FlowPartitionTree {
    FlowPartitionTree {
        base_cdf_kind: BaseCdfKind::Affine,
        n_members: 1,
        n_rounds: 1,
        max_leaves: 1,
        seed: Some(7),
        early_stopping_rounds: None,
        validation_fraction: Some(0.),
        boundaries_expansion_factor: 0.,
        ..Default::default()
    }
}

#[test]
fn mixed_validation_keeps_exact_points() {
    let train = intervals(&[(0., 2.), (1., 3.), (2., 4.)].repeat(16));
    let val = intervals(&[(2., 2.), (1., 3.)]);
    let mut model = flow();
    model
        .fit_with_validation(&features(48), &train, &features(2), &val)
        .unwrap();
    assert_eq!(model.target_kind(), Some(FlowTargetKind::Continuous));
    assert!((model.validation_losses()[0][0] - 2f64.ln() / 2.).abs() < 1e-12);
    let cdf = model.predict_cdf(&features(2), &[1., 3.]).unwrap();
    assert!((cdf[1] - cdf[0] - 0.5).abs() < 1e-12);
}

#[test]
fn matching_grid_and_explicit_ranges_give_the_same_bin_masses() {
    let x = features(4);
    let ranges = intervals(&[(-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), (0.5, 1.5)]);
    let grid = PTFrame::from_columns([("time", floats([0., 0., 0., 1.]))])
        .unwrap()
        .quantize(&[("time", 1.)])
        .unwrap();
    let configuration = || FlowPartitionTree {
        max_depth: 1,
        max_leaves: 2,
        min_samples_xy: 1.,
        min_samples_y: 0.,
        learning_rate: 1.0.into(),
        ..flow()
    };
    let mut rounded = configuration();
    let mut bounded = configuration();
    rounded.fit_frames(&x, &grid).unwrap();
    bounded.fit_frames(&x, &ranges).unwrap();
    let cdf = bounded
        .predict_cdf(&features(3), &[-0.5, 0.5, 1.5])
        .unwrap();
    let pmf = rounded.predict_pmf(&features(2), &[0., 1.]).unwrap();
    assert!((cdf[1] - 0.75).abs() < 1e-12);
    for (pair, mass) in cdf.windows(2).zip(pmf) {
        assert!((pair[1] - pair[0] - mass).abs() < 1e-12);
    }
}

#[test]
fn mixed_ensemble_retains_support_and_predictions_after_loading_and_failed_refit() {
    let x = PTFrame::from_columns([("x", floats([0., 1., 0., 1., 1.].repeat(32)))]).unwrap();
    let y = intervals(&[(0., 0.), (1., 2.), (0.2, 0.8), (1.5, 3.), (4., 4.)].repeat(32));
    let mut model = FlowPartitionTree {
        n_members: 2,
        n_exhaustive_members: 1,
        member_pair_budget: Some(4),
        n_rounds: 4,
        max_leaves: 6,
        validation_fraction: Some(0.2),
        ..flow()
    };
    model.fit_frames(&x, &y).unwrap();
    assert_eq!(model.member_layer_counts(), [4, 4]);
    for history in model.validation_losses() {
        assert_eq!(history.len(), 4);
        assert!(history.iter().all(|v| v.is_finite()));
    }
    let query = features(4);
    let edges = [0., 1., 2., 4.];
    let cdf = model.predict_cdf(&query, &edges).unwrap();
    assert_eq!((cdf[0], cdf[3]), (0., 1.));
    assert!(cdf.windows(2).all(|pair| pair[1] >= pair[0]));
    let bytes = model.to_bytes(ArtifactOptions::production()).unwrap();
    let restored = FlowPartitionTree::from_bytes(&bytes, LoadOptions::default()).unwrap();
    assert_eq!(restored.target_kind(), Some(FlowTargetKind::Continuous));
    assert_eq!(restored.predict_cdf(&query, &edges).unwrap(), cdf);
    model.validation_fraction = Some(0.);
    let invalid = intervals(&[(5., 6.)]);
    let error = model
        .fit_with_validation(&x, &y, &features(1), &invalid)
        .unwrap_err();
    assert!(error.to_string().contains("zero projected probability"));
    assert_eq!(model.predict_cdf(&query, &edges).unwrap(), cdf);
}

#[test]
fn validation_point_scores_require_exact_labels() {
    let train = intervals(&[(0., 1.), (1., 3.), (2., 4.)].repeat(16));
    let points = PTFrame::from_columns([("time", floats([1., 2.]))]).unwrap();
    let singletons = intervals(&[(1., 1.), (2., 2.)]);
    let mixed = intervals(&[(1., 1.), (2., 3.)]);
    for validation_criterion in [ValidationCriterion::Mae, ValidationCriterion::Crps] {
        let mut model = FlowPartitionTree {
            validation_criterion,
            ..flow()
        };
        model
            .fit_with_validation(&features(48), &train, &features(2), &points)
            .unwrap();
        let expected = model.validation_losses();
        model
            .fit_with_validation(&features(48), &train, &features(2), &singletons)
            .unwrap();
        assert_eq!(model.validation_losses(), expected);
        let error = model
            .fit_with_validation(&features(48), &train, &features(2), &mixed)
            .unwrap_err();
        assert!(error.to_string().contains("validation_criterion='nll'"));
    }
}
