use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use estimators::{Estimator, PTFrame};
use partition_tree::PartitionForest;
use std::sync::Arc;

fn x(values: &[Option<&str>]) -> PTFrame {
    let labels = Arc::new(StringArray::from(values.to_vec())) as ArrayRef;
    PTFrame::from_batch(RecordBatch::try_from_iter([("group", labels)]).unwrap()).unwrap()
}

#[test]
fn forest_reuses_fitted_categories_across_row_orders() {
    let train = x(&[
        Some("red"),
        Some("blue"),
        Some("red"),
        None,
        Some("blue"),
        Some("red"),
    ]);
    let response = Arc::new(Float64Array::from(vec![4., 1., 4., 2., 1., 4.])) as ArrayRef;
    let y =
        PTFrame::from_batch(RecordBatch::try_from_iter([("response", response)]).unwrap()).unwrap();
    let mut forest = PartitionForest::with_defaults();
    forest.params_mut().n_estimators = 3;
    forest.params_mut().seed = Some(42);
    let fitted = forest.fit(&train, &y, None).unwrap();
    let means = |frame: &PTFrame| {
        let out = fitted.predict(frame).unwrap();
        assert_eq!(out.batch().schema().field(0).name(), "response");
        out.batch()
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .values()
            .to_vec()
    };
    let train_means = means(&train);
    let query = x(&[None, Some("red"), Some("blue")]);
    assert_eq!(
        means(&query),
        [train_means[3], train_means[0], train_means[1]]
    );
    let leaves = fitted.apply_x(&train).unwrap();
    let query_leaves = fitted.apply_x(&query).unwrap();
    assert_eq!(query_leaves.len(), 3);
    for (tree, permuted) in leaves.iter().zip(query_leaves) {
        assert_eq!(
            permuted,
            [tree[3].clone(), tree[0].clone(), tree[1].clone()]
        );
    }
}
