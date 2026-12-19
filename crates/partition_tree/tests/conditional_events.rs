use arrow_array::{ArrayRef, Float64Array, Int64Array};
use partition_tree::PredictDistribution;
use partition_tree::predict::events::{Event, EventOperator};
use partition_tree::rule::DynValue;
use partition_tree::{BalancingPartitionTree, PTFrame};
use std::sync::Arc;

#[test]
fn empirical_joint_events_sum_shared_atoms() {
    let x = PTFrame::from_columns([("x", Arc::new(Float64Array::from(vec![0.; 4])) as ArrayRef)])
        .unwrap();
    let y = PTFrame::from_columns([
        (
            "a",
            Arc::new(Int64Array::from(vec![0i64, 0, 1, 1])) as ArrayRef,
        ),
        (
            "b",
            Arc::new(Int64Array::from(vec![0i64, 0, 1, 1])) as ArrayRef,
        ),
    ])
    .unwrap();
    let mut builder = BalancingPartitionTree::default();
    builder.max_leaves = Some(1);
    let model = builder.fit(&x, &y, None).unwrap();
    let law = model.predict_distribution(&x).unwrap();
    let a = Event {
        field: "a".into(),
        operator: EventOperator::Equal,
        value: DynValue::Integer(0),
    };
    let b = Event {
        field: "b".into(),
        operator: EventOperator::Equal,
        value: DynValue::Integer(0),
    };
    assert_eq!(law.probability(&[a.clone(), b]).unwrap(), vec![0.5; 4]);
    let b = Event {
        field: "b".into(),
        operator: EventOperator::Equal,
        value: DynValue::Integer(1),
    };
    assert_eq!(law.probability(&[a.clone(), b]).unwrap(), vec![0.; 4]);
    let projected = law.select_outputs(&["a"]).unwrap();
    assert_eq!(projected.probability(&[a]).unwrap(), vec![0.5; 4]);
}
