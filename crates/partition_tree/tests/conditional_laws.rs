use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray};
use partition_tree::PTFrame;
use partition_tree::conf::target_name;
use partition_tree::{PartitionForest, PartitionTree};
use std::sync::Arc;

#[test]
fn integer_laws_evaluate_real_thresholds_and_assign_mass_only_to_atoms() {
    let x = PTFrame::from_columns([("x", Arc::new(Float64Array::from(vec![0.; 5])) as ArrayRef)])
        .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        Arc::new(Int64Array::from(vec![-1i64, 0, 1, 2, 3])) as ArrayRef,
    )])
    .unwrap();
    let mut model = PartitionTree::with_defaults();
    model.max_leaves = 1;
    model.boundaries_expansion_factor = 0.;
    let model = model.fit(&x, &y, None).unwrap();
    let law = model.predict_distribution(&x).unwrap();
    let queries = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(vec![
            f64::NEG_INFINITY,
            -0.5,
            0.,
            1.25,
            f64::INFINITY,
        ])) as ArrayRef,
    )])
    .unwrap();
    assert_eq!(law.cdf(&queries).unwrap(), [0., 0.2, 0.4, 0.6, 1.]);
    let described = queries
        .with_field_metadata(
            "y",
            [
                ("pt.logical_dtype".into(), "integer".into()),
                ("pt.reference_measure".into(), "counting".into()),
            ]
            .into(),
        )
        .unwrap();
    for (logical_dtype, reference_measure) in [("integer", "lebesgue"), ("continuous", "counting")]
    {
        let invalid = queries
            .with_field_metadata(
                "y",
                [
                    ("pt.logical_dtype".into(), logical_dtype.into()),
                    ("pt.reference_measure".into(), reference_measure.into()),
                ]
                .into(),
            )
            .unwrap();
        assert!(law.cdf(&invalid).is_err());
    }
    for (key, value) in [
        ("pt.logical_dtype", "integer"),
        ("pt.reference_measure", "counting"),
    ] {
        let query = queries
            .with_field_metadata("y", [(key.into(), value.into())].into())
            .unwrap();
        assert_eq!(law.cdf(&query).unwrap(), [0., 0.2, 0.4, 0.6, 1.]);
    }
    let original = described.clone();
    assert_eq!(law.cdf(&described).unwrap(), [0., 0.2, 0.4, 0.6, 1.]);
    let masses = [0., 0., 0.2, 0., 0.];
    assert_eq!(law.probability_mass(&described).unwrap(), masses);
    assert_eq!(model.predict_density(&x, &described).unwrap(), masses);
    assert_eq!(described, original);
    assert_eq!(law.probability_mass(&queries).unwrap(), masses);
    assert_eq!(model.predict_density(&x, &queries).unwrap(), masses);
}

#[test]
fn ordinary_density_and_cdf_use_the_fitted_uniform_interval() {
    let x = PTFrame::from_columns([("x", Arc::new(Float64Array::from(vec![0.; 5])) as ArrayRef)])
        .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(vec![0., 0.5, 1., 1.5, 2.])) as ArrayRef,
    )])
    .unwrap();
    let q = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(vec![-1., 0.5, 1., 1.5, 3.])) as ArrayRef,
    )])
    .unwrap();
    let expected = [0., 0.5, 0.5, 0.5, 0.];
    let mut tree = PartitionTree::with_defaults();
    tree.max_leaves = 1;
    tree.boundaries_expansion_factor = 0.;
    let tree = tree.fit(&x, &y, None).unwrap();
    let law = tree.predict_distribution(&x).unwrap();
    assert_eq!(law.density(&q).unwrap(), expected);
    assert_eq!(law.cdf(&q).unwrap(), [0., 0.25, 0.5, 0.75, 1.]);
    assert_eq!(tree.predict_density(&x, &q).unwrap(), expected);
    assert!(tree.predict_density(&x, &q.slice(0, 1)).is_err());

    let mut forest = PartitionForest::default();
    forest.n_estimators = 3;
    forest.max_leaves = 1;
    forest.boundaries_expansion_factor = 0.;
    forest.row_subsampling_per_tree_with_replacement = false;
    forest.row_subsampling_per_tree = Some(1.);
    let forest = forest.fit(&x, &y, None).unwrap();
    let law = forest.predict_distribution(&x).unwrap();
    assert_eq!(forest.predict_density(&x, &q).unwrap(), expected);
    assert_eq!(law.density(&q).unwrap(), expected);
    assert_eq!(law.cdf(&q).unwrap(), [0., 0.25, 0.5, 0.75, 1.]);
    assert!(
        forest
            .predict_density(&x.slice(0, 0), &q.slice(0, 0))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn atomic_queries_preserve_category_counts_and_large_integer_identity() {
    let x = PTFrame::from_columns([("x", Arc::new(Float64Array::from(vec![0.; 4])) as ArrayRef)])
        .unwrap();
    let lower = 1i64 << 54;
    let outcomes = PTFrame::from_columns([(
        "count",
        Arc::new(Int64Array::from(vec![
            lower,
            lower + 1,
            lower + 2,
            lower + 3,
        ])) as ArrayRef,
    )])
    .unwrap();
    let mut model = PartitionTree::with_defaults();
    model.max_leaves = 1;
    model.boundaries_expansion_factor = 0.;
    let tree = model.fit(&x, &outcomes, None).unwrap();
    let laws = tree.predict_distribution(&x).unwrap();
    assert_eq!(tree.predict_density(&x, &outcomes).unwrap(), [0.25; 4]);
    assert_eq!(laws.probability_mass(&outcomes).unwrap(), [0.25; 4]);
    assert_eq!(laws.cdf(&outcomes).unwrap(), [0.25, 0.5, 0.75, 1.]);
    let quantiles = laws.quantile(&[0.25, 0.5, 0.75, 1.]).unwrap();
    assert_eq!(
        quantiles
            .batch()
            .column_by_name("count")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .iter()
            .flatten()
            .collect::<Vec<_>>(),
        [lower, lower + 1, lower + 2, lower + 3]
    );

    let y = PTFrame::from_columns([
        (
            "group",
            Arc::new(StringArray::from(vec!["left", "right", "right", "left"])) as ArrayRef,
        ),
        (
            "value",
            Arc::new(Float64Array::from(vec![0., 1., 2., 2.])) as ArrayRef,
        ),
    ])
    .unwrap();
    model.dtype_overrides.insert(
        target_name("group"),
        partition_tree::LogicalDType::Categorical,
    );
    let tree = model.fit(&x, &y, None).unwrap();
    let q = PTFrame::from_columns([
        (
            "value",
            Arc::new(Float64Array::from(vec![0.5, 1., 1., 3.])) as ArrayRef,
        ),
        (
            "group",
            Arc::new(StringArray::from(vec!["right", "left", "new", "right"])) as ArrayRef,
        ),
    ])
    .unwrap();
    let laws = tree.predict_distribution(&x).unwrap();
    assert_eq!(tree.predict_density(&x, &q).unwrap(), [0.25, 0.25, 0., 0.]);
    assert_eq!(laws.density(&q).unwrap(), [0.25, 0.25, 0., 0.]);
    assert!(laws.probability_mass(&q).is_err());
}

#[test]
fn quantized_laws_integrate_across_lattice_boundaries() {
    let x = PTFrame::from_columns([("x", Arc::new(Float64Array::from(vec![0.; 4])) as ArrayRef)])
        .unwrap();
    let outcomes = |values: [f64; 4]| {
        PTFrame::from_columns([(
            "y",
            Arc::new(Float64Array::from(values.to_vec())) as ArrayRef,
        )])
        .unwrap()
    };
    for (offset, step) in [(0., 0.5), (-4., 2.), (2_f64.powi(40), 0.25)] {
        let atoms = [
            offset,
            offset + step,
            offset + 2. * step,
            offset + 3. * step,
        ];
        let y = outcomes(atoms);
        let mut model = PartitionTree::with_defaults();
        model.dtype_overrides.insert(
            target_name("y"),
            partition_tree::LogicalDType::quantized_continuous(step).unwrap(),
        );
        model.boundaries_expansion_factor = 0.;
        model.max_leaves = 1;
        let tree = model.fit(&x, &y, None).unwrap();
        let laws = tree.predict_distribution(&x).unwrap();
        let expected = [0.25 / step; 4];
        assert_eq!(laws.density(&y).unwrap(), expected);
        assert_eq!(laws.probability_mass(&y).unwrap(), [0.25; 4]);
        assert_eq!(tree.predict_density(&x, &y).unwrap(), expected);
        let below = outcomes(atoms.map(f64::next_down));
        assert_eq!(laws.cdf(&below).unwrap(), [0., 0.25, 0.5, 0.75]);
        for query in [&y, &outcomes(atoms.map(f64::next_up))] {
            assert_eq!(laws.cdf(query).unwrap(), [0.25, 0.5, 0.75, 1.]);
        }
        let q = laws
            .quantile(&[0.25, 0.25_f64.next_up(), 0.75, 1.])
            .unwrap();
        assert_eq!(
            q.batch()
                .column(0)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap(),
            &Float64Array::from(atoms.to_vec())
        );
    }
}

#[test]
fn lattice_spacing_must_be_positive_and_finite() {
    for step in [0., -0.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(partition_tree::LogicalDType::quantized_continuous(step).is_err());
    }
}
