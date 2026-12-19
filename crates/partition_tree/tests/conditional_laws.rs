use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray};
use partition_tree::conf::target_name;
use partition_tree::{PTFrame, PredictDistribution};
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
        let invalid = queries.with_field_metadata(
            "y",
            [
                ("pt.logical_dtype".into(), logical_dtype.into()),
                ("pt.reference_measure".into(), reference_measure.into()),
            ]
            .into(),
        );
        assert!(invalid.is_err());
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
    assert!(laws.quantiles(0.5).is_err());
    let value = laws.select_outputs(&["value"]).unwrap();
    assert_eq!(value.mean().unwrap(), [1.; 4]);
    let threshold = PTFrame::from_columns([("value", q.batch().column(0).clone())]).unwrap();
    assert_eq!(value.density(&threshold).unwrap(), [0.5, 0.5, 0.5, 0.]);
    assert!(value.select_outputs(&["group"]).is_err());
    assert!(laws.select_outputs(&["group", "group"]).is_err());
    assert!(laws.select_outputs(&[]).is_err());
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

#[test]
fn materialized_means_outlive_the_model_and_follow_query_rows() {
    use arrow_array::cast::AsArray;
    use partition_tree::{
        BalancingPartitionForest, BalancingPartitionTree, ConditionalDistributions,
        FlowPartitionTree,
    };

    fn materialize(model: &impl PredictDistribution, query: &PTFrame) -> ConditionalDistributions {
        model.predict_distribution(query).unwrap()
    }

    fn check<M: PredictDistribution>(
        model: M,
        predict: impl Fn(&M, &PTFrame) -> Result<PTFrame, partition_tree::api::PredictError>,
    ) {
        let query = PTFrame::from_columns([(
            "x",
            Arc::new(Float64Array::from(vec![7., 0., 7.])) as ArrayRef,
        )])
        .unwrap();
        let expected = predict(&model, &query.slice(0, 2)).unwrap();
        let means = expected
            .batch()
            .column(0)
            .as_primitive::<arrow_array::types::Float64Type>();
        let (high, low) = (means.value(0), means.value(1));
        assert!(high > low);
        let batch = materialize(&model, &query);
        drop(model);
        drop(query);
        assert_eq!(batch.len(), 3);
        for (actual, expected) in batch.mean().unwrap().iter().zip([high, low, high]) {
            assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
        }
    }

    let x = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from_iter_values(
            (0..96).map(|i| (i % 8) as f64),
        )) as ArrayRef,
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(
            [0., 0.25, 0.25, 0.5, 0.75, 1., 0.75, 0.5].repeat(12),
        )) as ArrayRef,
    )])
    .unwrap();
    let mut tree = PartitionTree::with_defaults();
    tree.seed = Some(23);
    let mut forest = PartitionForest::default();
    forest.n_estimators = 3;
    forest.seed = Some(23);
    check(tree.fit(&x, &y, None).unwrap(), PartitionTree::predict);
    check(forest.fit(&x, &y, None).unwrap(), PartitionForest::predict);
    check(
        BalancingPartitionTree::from_bytes(
            include_bytes!("data/artifact/balancing_tree.bin"),
            Default::default(),
        )
        .unwrap(),
        BalancingPartitionTree::predict,
    );
    check(
        BalancingPartitionForest::from_bytes(
            include_bytes!("data/artifact/balancing_forest.bin"),
            Default::default(),
        )
        .unwrap(),
        BalancingPartitionForest::predict,
    );
    check(
        FlowPartitionTree::from_bytes(include_bytes!("data/artifact/flow.bin"), Default::default())
            .unwrap(),
        FlowPartitionTree::predict,
    );
}

#[test]
fn numeric_means_keep_fitted_target_order_for_joint_and_empty_batches() {
    use arrow_array::record_batch;
    use partition_tree::BalancingPartitionTree;

    let x = PTFrame::from_batch(record_batch!(("x", Float64, [0., 0., 0., 0.])).unwrap()).unwrap();
    let y = PTFrame::from_batch(
        record_batch!(
            ("z", Float64, [10., 11., 12., 13.]),
            ("a", Int64, [1_i64, 2, 3, 4])
        )
        .unwrap(),
    )
    .unwrap();
    let mut tree = PartitionTree::with_defaults();
    tree.max_leaves = 1;
    tree.boundaries_expansion_factor = 0.;
    let mut balancing = BalancingPartitionTree::default();
    balancing.max_leaves = Some(1);
    let tree = tree.fit(&x, &y, None).unwrap();
    let balancing = balancing.fit(&x, &y, None).unwrap();
    for model in [&tree as &dyn PredictDistribution, &balancing] {
        let batch = model.predict_distribution(&x).unwrap();
        assert_eq!(batch.means().unwrap(), [vec![11.5; 4], vec![2.5; 4]]);
        let reordered = batch.select_outputs(&["a", "z"]).unwrap();
        assert_eq!(reordered.means().unwrap(), [vec![2.5; 4], vec![11.5; 4]]);
        let median = reordered.quantiles(0.5).unwrap();
        assert_eq!(median.batch().schema_ref().field(0).name(), "a");
        assert_eq!(median.batch().schema_ref().field(1).name(), "z");
        assert_eq!(
            median.batch().column(0).as_ref(),
            &Int64Array::from(vec![2_i64; 4])
        );
        let empty = model.predict_distribution(&x.slice(0, 0)).unwrap();
        assert_eq!(empty.means().unwrap(), [Vec::<f64>::new(), vec![]]);
    }
}

#[test]
fn projected_empirical_mass_sums_conditional_weights_over_hidden_atoms() {
    use arrow_array::record_batch;
    use partition_tree::BalancingPartitionTree;
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(
        record_batch!(
            ("a", Int64, [1, 2, 2, 2]),
            ("b", Utf8, ["red", "blue", "red", "blue"])
        )
        .unwrap(),
    )
    .unwrap();
    let mut tree = BalancingPartitionTree::default();
    tree.max_leaves = Some(6);
    tree.seed = Some(17);
    tree.row_subsampling_per_tree_with_replacement = false;
    tree.row_subsampling_per_tree = Some(1.);
    let joint = tree
        .fit(&x, &y, None)
        .unwrap()
        .predict_distribution(&x)
        .unwrap();
    let masses = |color: &str| {
        let query = PTFrame::from_batch(
            record_batch!(
                ("a", Int64, [2, 2, 2, 2]),
                ("b", Utf8, [color, color, color, color])
            )
            .unwrap(),
        )
        .unwrap();
        joint.probability_mass(&query).unwrap()
    };
    let a = PTFrame::from_batch(record_batch!(("a", Int64, [2, 2, 2, 2])).unwrap()).unwrap();
    let selected = joint
        .select_outputs(&["b", "a"])
        .unwrap()
        .select_outputs(&["a"])
        .unwrap();
    let actual = selected.probability_mass(&a).unwrap();
    for ((mass, red), blue) in actual.iter().zip(masses("red")).zip(masses("blue")) {
        assert!((mass - red - blue).abs() < 1e-12);
    }
    assert_ne!(actual[0], actual[2]);
}

#[test]
fn point_density_counts_recorded_grid_values_and_integrates_hidden_coordinates() {
    use arrow_array::record_batch;
    use partition_tree::{BalancingPartitionTree, FlowPartitionTree};
    let x = PTFrame::from_batch(record_batch!(("x", Float64, [0., 0., 0., 0.])).unwrap()).unwrap();
    let y = PTFrame::from_batch(
        record_batch!(
            ("grid", Float64, [20., 20., 22., 22.]),
            ("raw", Float64, [0., 4., 0., 4.])
        )
        .unwrap(),
    )
    .unwrap()
    .quantize(&[("grid", 2.)])
    .unwrap();
    let points = PTFrame::from_batch(
        record_batch!(
            ("raw", Float64, [2., 2., 5., 1.]),
            ("grid", Float64, [20., 20.3, 22., 22.])
        )
        .unwrap(),
    )
    .unwrap();
    let mut tree = PartitionTree::with_defaults();
    tree.boundaries_expansion_factor = 0.;
    tree.max_leaves = 1;
    let joint = tree
        .fit(&x, &y, None)
        .unwrap()
        .predict_distribution(&x)
        .unwrap();
    assert_eq!(
        joint.point_density(&points).unwrap(),
        [0.125, 0., 0., 0.125]
    );
    let grid = y.select(&["grid"]).unwrap();
    let query = points.select(&["grid"]).unwrap();
    let mut flow = FlowPartitionTree::default();
    flow.n_rounds = 1;
    flow.n_members = 1;
    flow.boundaries_expansion_factor = 0.;
    flow.max_leaves = 1;
    flow.fit_frames(&x, &grid).unwrap();
    let mut balancing = BalancingPartitionTree::default();
    balancing.max_leaves = Some(1);
    let empirical = balancing
        .fit(&x, &y, None)
        .unwrap()
        .predict_distribution(&x)
        .unwrap();
    assert_eq!(empirical.point_density(&points).unwrap(), [0.; 4]);
    for batch in [
        joint.select_outputs(&["grid"]).unwrap(),
        empirical.select_outputs(&["grid"]).unwrap(),
        flow.predict_distribution(&x).unwrap(),
    ] {
        assert_eq!(batch.point_density(&query).unwrap(), [0.5, 0., 0.5, 0.5]);
    }
}

#[test]
fn seeded_samples_keep_query_order_and_integer_support() {
    let x = PTFrame::from_columns([("x", Arc::new(Float64Array::from(vec![0.; 2])) as ArrayRef)])
        .unwrap();
    let y = PTFrame::from_columns([("y", Arc::new(Int64Array::from(vec![0i64, 3])) as ArrayRef)])
        .unwrap();
    let mut tree = PartitionTree::with_defaults();
    tree.max_leaves = 1;
    tree.boundaries_expansion_factor = 0.;
    let model = tree.fit(&x, &y, None).unwrap();
    let law = model.predict_distribution(&x).unwrap();
    let draws = law.sample(100, Some(7)).unwrap();
    assert_eq!(draws, law.sample(100, Some(7)).unwrap());
    assert_eq!(draws.height(), 200);
    let values = draws
        .batch()
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert!(values.values().iter().all(|v| (0..=3).contains(v)));
    assert_eq!(law.sample(1, Some(7)).unwrap().height(), 2);
    assert_eq!(
        law.take(&[]).unwrap().sample(2, Some(7)).unwrap().height(),
        0
    );
}
#[test]
fn empirical_samples_keep_tuples_and_projected_masses() {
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
    let mut builder = partition_tree::BalancingPartitionTree::default();
    builder.max_leaves = Some(1);
    let model = builder.fit(&x, &y, None).unwrap();
    let law = model.predict_distribution(&x).unwrap();
    let draws = law.sample(100, Some(7)).unwrap();
    assert_eq!(draws.batch().column(0), draws.batch().column(1));
    let marginal = law.select_outputs(&["b"]).unwrap();
    let draws = marginal.sample(100, Some(7)).unwrap();
    let values = draws
        .batch()
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert!(values.values().contains(&0) && values.values().contains(&1));
    assert_eq!(draws, marginal.sample(100, Some(7)).unwrap());
}
