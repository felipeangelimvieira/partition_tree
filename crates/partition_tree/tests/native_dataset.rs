use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, UInt64Array};
use partition_tree::PTFrame;
use partition_tree::conf::target_name;
use partition_tree::dataset_view::{DatasetView, LogicalDType, NativeDataset};
use std::collections::HashMap;
use std::sync::Arc;

fn frame(name: &str, data: impl arrow_array::Array + 'static) -> PTFrame {
    PTFrame::from_batch(RecordBatch::try_from_iter([(name, Arc::new(data) as ArrayRef)]).unwrap())
        .unwrap()
}

#[test]
fn training_presorts_nullable_features_and_aligns_targets() {
    let x = frame(
        "visits",
        Int64Array::from(vec![Some(2), None, Some(1), Some(2), None]),
    );
    let y = frame(
        "result",
        StringArray::from(vec![Some("z"), None, Some("a"), Some("z"), Some("")]),
    );
    let weights = [0., 1., 2., 3., 4.];
    let dataset = NativeDataset::training(&x, &y, Some(&weights), &HashMap::new()).unwrap();
    assert_eq!(dataset.sorted_indices("visits"), &[2, 0, 3, 1, 4]);
    assert_eq!(dataset.weights_xy(), weights);
    assert_eq!(dataset.weights_y(), weights);
    let name = target_name("result");
    let col = dataset.column(&name).unwrap();
    assert!(col.is_target());
    assert_eq!(col.cat_labels().unwrap(), &["", "a", "z"]);
    assert_eq!(col.get_cat(0), Some(2));
    assert_eq!(col.get_cat(1), None);

    let query = frame(
        "result",
        StringArray::from(vec![Some("z"), Some("novel"), Some("a"), None]),
    );
    let labels = HashMap::from([("result".into(), col.cat_labels().unwrap().to_vec())]);
    let pred = NativeDataset::prediction(&query, &labels, &HashMap::new()).unwrap();
    let vals: Vec<_> = (0..4)
        .map(|i| pred.column("result").unwrap().get_cat(i))
        .collect();
    assert_eq!(vals, [Some(2), None, Some(1), None]);
}

#[test]
fn checked_numeric_conversions_report_the_field() {
    for values in [
        Float64Array::from(vec![1.5]),
        Float64Array::from(vec![2_f64.powi(63)]),
    ] {
        let x = frame("amount", values);
        let overrides = HashMap::from([("amount".into(), LogicalDType::Integer)]);
        assert!(
            NativeDataset::prediction(&x, &HashMap::new(), &overrides)
                .err()
                .unwrap()
                .contains("amount")
        );
    }
    let x = frame("unsigned", UInt64Array::from(vec![u64::MAX]));
    assert!(
        NativeDataset::prediction(&x, &HashMap::new(), &HashMap::new())
            .err()
            .unwrap()
            .contains("unsigned")
    );
    let x = frame("amount", Int64Array::from(vec![(1_i64 << 53) + 1]));
    let overrides = HashMap::from([("amount".into(), LogicalDType::Continuous)]);
    assert!(
        NativeDataset::prediction(&x, &HashMap::new(), &overrides)
            .err()
            .unwrap()
            .contains("amount")
    );
}

#[test]
fn explicit_field_meaning_is_checked_before_training() {
    let source = frame("visits", Int64Array::from(vec![1, 2]));
    let typed = source
        .with_field_metadata(
            "visits",
            HashMap::from([
                ("pt.logical_dtype".into(), "quantized_continuous".into()),
                ("pt.resolution".into(), "0.5".into()),
            ]),
        )
        .unwrap();
    let y = frame("outcome", Float64Array::from(vec![0.0, 0.1]));
    let view = NativeDataset::training(&typed, &y, None, &HashMap::new()).unwrap();
    assert_eq!(
        view.column("visits").unwrap().logical_dtype(),
        LogicalDType::quantized_continuous(0.5).unwrap()
    );
    assert!(
        NativeDataset::training(
            &typed,
            &y,
            None,
            &HashMap::from([("visits".into(), LogicalDType::Continuous)])
        )
        .err()
        .unwrap()
        .contains("conflicts")
    );
    let mixed = source
        .with_field_metadata(
            "visits",
            HashMap::from([
                ("pt.logical_dtype".into(), "continuous".into()),
                (
                    "pt.reference_measure".into(),
                    "lebesgue_plus_zero_atom".into(),
                ),
                ("pt.atom_weight".into(), "1".into()),
            ]),
        )
        .unwrap();
    assert!(
        NativeDataset::training(&mixed, &y, None, &HashMap::new())
            .err()
            .unwrap()
            .contains("lebesgue_plus_zero_atom")
    );
}

#[test]
fn native_dataset_rejects_misaligned_weights_and_targets() {
    let x = frame("x", Int64Array::from(vec![1, 2]));
    let y = frame("y", Float64Array::from(vec![0.0, 2.0]));
    for (weights, expected) in [
        (vec![1.0], "length"),
        (vec![0.0, 0.0], "total mass"),
        (vec![-1.0, 1.0], "nonnegative"),
        (vec![f64::MAX; 2], "total mass"),
    ] {
        assert!(
            NativeDataset::training(&x, &y, Some(&weights), &HashMap::new())
                .err()
                .unwrap()
                .contains(expected)
        );
    }
    let short = frame("y", Float64Array::from(vec![0.0]));
    assert!(
        NativeDataset::training(&x, &short, None, &HashMap::new())
            .err()
            .unwrap()
            .contains("row counts")
    );
}

#[test]
fn zero_feature_training_preserves_the_target_population() {
    let y = frame("response", Float64Array::from(vec![1.0, 3.0]));
    let x = y.select(&[]).unwrap();
    let dataset = NativeDataset::training(&x, &y, None, &HashMap::new()).unwrap();
    assert_eq!(dataset.n_rows(), 2);
    assert!(dataset.feature_columns().is_empty());
    assert_eq!(dataset.target_columns()[0].get_f64(1), Some(3.0));
    assert!(NativeDataset::training(&x, &x, None, &HashMap::new()).is_err());
    let zero = frame("response", Float64Array::from(Vec::<f64>::new()));
    assert!(
        NativeDataset::training(&zero.select(&[]).unwrap(), &zero, None, &HashMap::new()).is_err()
    );
}

#[test]
fn flow_training_features_have_presorts_and_unit_weights() {
    let x = frame("visits", Int64Array::from(vec![Some(2), None, Some(1)]));
    let view = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
    assert_eq!(view.sorted_indices("visits"), [2, 0, 1]);
    assert_eq!(view.weights_xy(), [1., 1., 1.]);
}

#[test]
fn null_dictionary_values_inherit_fitted_categories() {
    use arrow_array::{DictionaryArray, Int8Array, NullArray, types::Int8Type};
    let dictionary = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![Some(0), None]),
        Arc::new(NullArray::new(1)),
    )
    .unwrap();
    let x = frame("group", dictionary);
    let labels = HashMap::from([("group".into(), vec!["a".into(), "b".into()])]);
    let view = NativeDataset::prediction(&x, &labels, &HashMap::new()).unwrap();
    let group = view.column("group").unwrap();
    assert_eq!(group.cat_labels().unwrap(), ["a", "b"]);
    assert!((0..2).all(|row| group.is_null(row)));
}

#[test]
fn continuous_presort_keeps_ties_stable_and_orders_nan_before_null() {
    let x = frame(
        "temperature",
        Float64Array::from(vec![
            None,
            Some(f64::NAN),
            Some(0.0),
            Some(f64::NEG_INFINITY),
            Some(-0.0),
            Some(f64::INFINITY),
            None,
            Some(f64::NAN),
        ]),
    );
    let view = NativeDataset::presorted(&x, &HashMap::new()).unwrap();
    assert_eq!(view.sorted_indices("temperature"), [3, 2, 4, 5, 1, 7, 0, 6]);
}

#[test]
fn numeric_category_labels_align_independent_dictionaries() {
    use arrow_array::{DictionaryArray, Int8Array, types::Int8Type};
    let dictionary = |codes, values| {
        frame(
            "level",
            DictionaryArray::<Int8Type>::try_new(
                Int8Array::from(codes),
                Arc::new(Int64Array::from(values)),
            )
            .unwrap(),
        )
    };
    let train = dictionary(vec![Some(1), Some(0), None], vec![7_i64, 12]);
    let view = NativeDataset::presorted(&train, &HashMap::new()).unwrap();
    let labels = view.category_labels();
    assert_eq!(labels["level"], ["12", "7"]);
    let x = dictionary(vec![Some(1), None, Some(2), Some(0)], vec![12_i64, 7, 42]);
    let query = NativeDataset::prediction(&x, &labels, &HashMap::new()).unwrap();
    let col = query.column("level").unwrap();
    assert_eq!(
        (0..4).map(|row| col.get_cat(row)).collect::<Vec<_>>(),
        [Some(1), None, None, Some(0)]
    );
}
