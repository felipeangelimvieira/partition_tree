use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Float64Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use partition_tree::PTFrame;

#[test]
fn projection_preserves_order_metadata_and_nullable_slices() {
    let source = Float64Array::from(vec![Some(3.0), None, Some(f64::NAN), Some(-0.0)]);
    let floats = Arc::new(source.slice(1, 3)) as ArrayRef;
    let integers = Arc::new(Int64Array::from(vec![
        1_i64 << 53,
        (1_i64 << 53) + 1,
        i64::MAX,
    ])) as ArrayRef;
    let measure = HashMap::from([("reference".into(), "counting".into())]);
    let fields = Schema::new(vec![
        Field::new("x", DataType::Float64, true),
        Field::new("y", DataType::Int64, false).with_metadata(measure.clone()),
    ]);
    let frame = PTFrame::from_batch(
        RecordBatch::try_new(Arc::new(fields), vec![floats, integers]).unwrap(),
    )
    .unwrap();
    let projected = frame.select(&["y", "x"]).unwrap();
    let batch = projected.batch();
    assert_eq!(batch.schema().field(0).name(), "y");
    assert_eq!(batch.schema().field(0).metadata(), &measure);
    let ints = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(ints.value(1), (1_i64 << 53) + 1);
    let values = batch
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert!(values.is_null(0));
    assert!(values.is_valid(1) && values.value(1).is_nan());
    assert_eq!(values.value(2).to_bits(), (-0.0_f64).to_bits());
    let empty = frame.select(&[]).unwrap();
    assert_eq!(
        (empty.batch().num_rows(), empty.batch().num_columns()),
        (3, 0)
    );
}

#[test]
fn frame_fields_have_unambiguous_names() {
    let column = Arc::new(Int64Array::from(vec![7])) as ArrayRef;
    let duplicate =
        RecordBatch::try_from_iter([("sample_id", column.clone()), ("sample_id", column.clone())])
            .unwrap();
    assert!(
        PTFrame::from_batch(duplicate)
            .unwrap_err()
            .contains("sample_id")
    );
    let frame =
        PTFrame::from_batch(RecordBatch::try_from_iter([("sample_id", column)]).unwrap()).unwrap();
    assert!(frame.select(&["missing"]).unwrap_err().contains("missing"));
    assert!(
        frame
            .select(&["sample_id", "sample_id"])
            .unwrap_err()
            .contains("sample_id")
    );
}

#[test]
fn field_edits_replace_metadata_and_share_column_storage() {
    let source = PTFrame::from_batch(
        RecordBatch::try_from_iter([("x", Arc::new(Int64Array::from(vec![1])) as ArrayRef)])
            .unwrap(),
    )
    .unwrap();
    let first = source
        .with_field_metadata("x", HashMap::from([("resolution".into(), "0.5".into())]))
        .unwrap();
    let second = first
        .with_field_metadata(
            "x",
            HashMap::from([("reference".into(), "counting".into())]),
        )
        .unwrap();
    assert!(source.batch().schema().field(0).metadata().is_empty());
    assert_eq!(
        second.batch().schema().field(0).metadata(),
        &HashMap::from([("reference".into(), "counting".into())])
    );
    assert!(Arc::ptr_eq(
        source.batch().column(0),
        second.batch().column(0)
    ));
}

#[test]
fn row_gather_preserves_duplicates_nulls_and_empty_field_height() {
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int64Type;
    let column = Arc::new(Int64Array::from(vec![Some(3), None, Some(9)])) as ArrayRef;
    let frame = PTFrame::from_batch(RecordBatch::try_from_iter([("v", column)]).unwrap()).unwrap();
    let rows = frame.take(&[2, 1, 2, 0]).unwrap();
    assert_eq!(
        rows.batch()
            .column(0)
            .as_primitive::<Int64Type>()
            .iter()
            .collect::<Vec<_>>(),
        [Some(9), None, Some(9), Some(3)]
    );
    let empty = frame.select(&[]).unwrap();
    assert_eq!(empty.take(&[1, 1]).unwrap().batch().num_rows(), 2);
    assert!(empty.take(&[3]).is_err());
}

#[test]
fn field_contract_validates_mixed_measure_and_preserves_metadata() {
    use arrow_schema::{DataType, Field};
    use partition_tree::frame::FieldSemantics;
    let metadata = HashMap::from([
        ("pt.logical_dtype".into(), "continuous".into()),
        (
            "pt.reference_measure".into(),
            "lebesgue_plus_zero_atom".into(),
        ),
        ("source".into(), "sensor".into()),
    ]);
    let field = Field::new("reading", DataType::Int64, true).with_metadata(metadata.clone());
    assert!(FieldSemantics::decode(&field).is_err());
    let mut metadata = metadata;
    metadata.insert("pt.atom_weight".into(), "1".into());
    let field = field.with_metadata(metadata);
    let semantics = FieldSemantics::decode(&field).unwrap();
    assert_eq!(semantics.atom_weight, Some(1.));
    assert_eq!(field.metadata()["source"], "sensor");
}

#[test]
fn explicit_integer_intervals_validate_exact_bounds_and_parent_validity() {
    use arrow_array::{BooleanArray, StructArray};
    use arrow_buffer::NullBuffer;
    let n = (1_i64 << 53) + 1;
    let children: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![n, 9])),
        Arc::new(Int64Array::from(vec![n + 1, 1])),
        Arc::new(BooleanArray::from(vec![false, true])),
        Arc::new(BooleanArray::from(vec![true, false])),
    ];
    let fields = vec![
        Field::new("low", DataType::Int64, true),
        Field::new("high", DataType::Int64, true),
        Field::new("lower_closed", DataType::Boolean, true),
        Field::new("upper_closed", DataType::Boolean, true),
    ];
    let array = StructArray::new(
        fields.into(),
        children,
        Some(NullBuffer::from(vec![true, false])),
    );
    let field =
        Field::new("count", array.data_type().clone(), true).with_metadata(HashMap::from([
            ("pt.logical_dtype".into(), "integer".into()),
            ("pt.observation".into(), "range".into()),
        ]));
    let batch =
        RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![Arc::new(array)]).unwrap();
    let frame = PTFrame::from_batch(batch).unwrap();
    let ranges = frame.intervals("count").unwrap();
    assert!(ranges.is_null(1));
    assert_eq!(
        ranges
            .column_by_name("low")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        n
    );
}

#[test]
fn reading_bin_and_representative() {
    let raw = PTFrame::from_columns([(
        "t",
        Arc::new(Float64Array::from(vec![
            Some(-1.5),
            Some(-0.5),
            Some(0.5),
            Some(20.3),
            None,
        ])) as ArrayRef,
    )])
    .unwrap();
    let q = raw.quantize(&[("t", 1.)]).unwrap();
    assert_eq!(
        q.representatives("t").unwrap(),
        Float64Array::from(vec![Some(-1.), Some(0.), Some(1.), Some(20.), None])
    );
    let bounds = q.intervals("t").unwrap();
    assert_eq!(
        bounds
            .column_by_name("low")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(3),
        19.5
    );
    assert!(bounds.is_null(4));
    assert!(Arc::ptr_eq(raw.batch().column(0), q.batch().column(0)));
    assert_ne!(raw.batch().schema(), q.batch().schema());
    assert_eq!(q.quantize(&[("t", 1.)]).unwrap(), q);
    assert!(q.quantize(&[("t", 2.)]).is_err());
}

#[test]
fn grid_validation_and_sparse_storage() {
    for value in [f64::NAN, f64::INFINITY, 1e30] {
        let raw =
            PTFrame::from_columns([("t", Arc::new(Float64Array::from(vec![value])) as ArrayRef)])
                .unwrap();
        assert!(raw.quantize(&[("t", 1.)]).is_err());
    }
    let raw = PTFrame::from_columns([(
        "t",
        Arc::new(Float64Array::from(vec![-1e12, 1e12])) as ArrayRef,
    )])
    .unwrap();
    let q = raw.quantize(&[("t", 0.1)]).unwrap();
    assert_eq!(q.representatives("t").unwrap().len(), 2);
    assert!(raw.quantize(&[("t", 1.), ("missing", 1.)]).is_err());
}

#[test]
fn grids_restore_metadata_and_preserve_empty_and_null_rows() {
    for values in [
        vec![],
        vec![None, None],
        vec![
            Some(0.1),
            Some(0.1_f64.next_up()),
            Some(0.1_f64.next_down()),
        ],
    ] {
        let raw = PTFrame::from_columns([("t", Arc::new(Float64Array::from(values)) as ArrayRef)])
            .unwrap();
        let q = raw.quantize(&[("t", 0.1)]).unwrap();
        let restored = PTFrame::from_batch(q.batch().clone()).unwrap();
        assert_eq!(restored, q);
        assert_eq!(q.intervals("t").unwrap().len(), raw.height());
        assert_eq!(
            q.representatives("t").unwrap().null_count(),
            raw.batch().column(0).null_count()
        );
    }
    let metadata = HashMap::from([
        ("pt.logical_dtype".into(), "quantized_continuous".into()),
        ("pt.resolution".into(), "1".into()),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("t", DataType::Float64, false).with_metadata(metadata),
        ])),
        vec![Arc::new(Float64Array::from(vec![f64::NAN]))],
    )
    .unwrap();
    assert!(PTFrame::from_batch(batch).is_err());
}

#[test]
fn grid_measurement_has_implicit_interval_observation() {
    use partition_tree::frame::FieldSemantics;
    let raw = PTFrame::from_columns([(
        "temperature",
        Arc::new(Float64Array::from(vec![1.])) as ArrayRef,
    )])
    .unwrap();
    let grid = raw.quantize(&[("temperature", 1.)]).unwrap();
    let field = grid.batch().schema_ref().field(0);
    assert_eq!(
        FieldSemantics::decode(field).unwrap().observation,
        "interval"
    );
    for observation in ["point", "range", "class_set", "piecewise"] {
        let mut metadata = field.metadata().clone();
        metadata.insert("pt.observation".into(), observation.into());
        let explicit = field.clone().with_metadata(metadata.clone());
        assert!(FieldSemantics::decode(&explicit).is_err());
        let error = grid
            .with_field_metadata("temperature", metadata)
            .unwrap_err();
        assert!(error.contains("temperature"), "{error}");
    }
}
