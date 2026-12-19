use partition_tree::{
    BalancingPartitionForest, BalancingPartitionTree, EstimatorCapabilities, FitError,
    FlowPartitionTree, OutcomeForm, PartitionForest, PartitionTree,
};

fn check<T: EstimatorCapabilities>() {
    assert!(T::supports(OutcomeForm::Point));
    assert!(T::supports(OutcomeForm::QuantizedInterval));
    for form in [
        OutcomeForm::ExplicitInterval,
        OutcomeForm::ClassSet,
        OutcomeForm::Distribution,
    ] {
        assert!(
            matches!(T::validate_outcome("temperature", form), Err(FitError::UnsupportedOutcome { column, received, .. }) if column == "temperature" && received == form)
        );
    }
}

#[test]
fn all_estimators_enforce_declared_outcomes() {
    let x = points("hour");
    let y = points("temperature");
    let grid = y.quantize(&[("temperature", 1.)]).unwrap();
    macro_rules! exercise {
        ($kind:ty, $model:expr) => {{
            check::<$kind>();
            for target in [&y, &grid] {
                let mut model = $model;
                model = model.fit(&x, target, None).unwrap();
                let before = model.predict(&x).unwrap();
                for singleton in [false, true] {
                    let explicit = targets(singleton).select(&["public temperature"]).unwrap();
                    let error = model.fit(&x, &explicit, None).err().unwrap();
                    assert_unsupported::<$kind>(error, "target");
                    assert_eq!(before.batch(), model.predict(&x).unwrap().batch());
                }
            }
        }};
    }
    exercise!(PartitionTree, PartitionTree::with_defaults());
    exercise!(PartitionForest, PartitionForest::default());
    exercise!(BalancingPartitionTree, BalancingPartitionTree::default());
    exercise!(
        BalancingPartitionForest,
        BalancingPartitionForest::default()
    );
    exercise!(FlowPartitionTree, FlowPartitionTree::default());
}

fn targets(singleton: bool) -> partition_tree::PTFrame {
    use arrow_array::{Array, ArrayRef, BooleanArray, Float64Array, RecordBatch, StructArray};
    use arrow_schema::{DataType, Field, Schema};
    use std::{collections::HashMap, sync::Arc};
    let fields = vec![
        Field::new("low", DataType::Float64, false),
        Field::new("high", DataType::Float64, false),
        Field::new("lower_closed", DataType::Boolean, false),
        Field::new("upper_closed", DataType::Boolean, false),
    ];
    let bounds = StructArray::new(
        fields.into(),
        vec![
            Arc::new(Float64Array::from(if singleton {
                vec![0., 1.]
            } else {
                vec![-0.5, 0.5]
            })) as ArrayRef,
            Arc::new(Float64Array::from(if singleton {
                vec![0., 1.]
            } else {
                vec![0.5, 1.5]
            })),
            Arc::new(BooleanArray::from(vec![true; 2])),
            Arc::new(BooleanArray::from(vec![true; 2])),
        ],
        None,
    );
    let range = Field::new("public temperature", bounds.data_type().clone(), false)
        .with_metadata(HashMap::from([("pt.observation".into(), "range".into())]));
    partition_tree::PTFrame::from_batch(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("first", DataType::Float64, false),
                range,
            ])),
            vec![Arc::new(Float64Array::from(vec![0., 1.])), Arc::new(bounds)],
        )
        .unwrap(),
    )
    .unwrap()
}

#[test]
fn second_target_reports_public_name() {
    let x = points("hour");
    assert_unsupported::<PartitionTree>(
        PartitionTree::with_defaults()
            .fit(&x, &targets(false), None)
            .err()
            .unwrap(),
        "target",
    );
}

#[test]
fn external_validation_is_checked_before_fitting() {
    let x = points("hour");
    let y = points("public temperature");
    let mut model = FlowPartitionTree::default();
    model.fit_frames(&x, &y).unwrap();
    let before = model.predict(&x).unwrap();
    for singleton in [false, true] {
        let explicit = targets(singleton).select(&["public temperature"]).unwrap();
        let error = model
            .fit_with_validation(&x, &y, &x, &explicit)
            .unwrap_err();
        assert_unsupported::<FlowPartitionTree>(error, "validation target");
        assert_eq!(before.batch(), model.predict(&x).unwrap().batch());
        let error = model.fit_frames(&x, &explicit).unwrap_err();
        assert_unsupported::<FlowPartitionTree>(error, "target");
        assert_eq!(before.batch(), model.predict(&x).unwrap().batch());
    }
    model.fit_with_validation(&x, &y, &x, &y).unwrap();
}

fn points(name: &str) -> partition_tree::PTFrame {
    use arrow_array::{ArrayRef, Float64Array};
    use std::sync::Arc;
    partition_tree::PTFrame::from_columns(vec![(
        name,
        Arc::new(Float64Array::from(vec![0., 1.])) as ArrayRef,
    )])
    .unwrap()
}

fn assert_unsupported<T: EstimatorCapabilities>(error: FitError, expected_role: &str) {
    let message = error.to_string();
    assert!(message.contains("explicit interval"), "{message}");
    assert!(message.contains(T::NAME), "{message}");
    assert!(message.contains(expected_role), "{message}");
    assert!(message.contains("public temperature"), "{message}");
    assert!(
        matches!(error, FitError::UnsupportedOutcome { column, role, received: OutcomeForm::ExplicitInterval, supported, .. }
        if column == "public temperature" && role == expected_role && supported == T::SUPPORTED_OUTCOMES)
    );
}
