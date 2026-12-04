use estimators::api::Estimator;
use partition_tree::conf::target_name;
use partition_tree::{PartitionForest, PartitionTree};
use polars::df;

#[test]
fn integer_laws_evaluate_real_thresholds_and_assign_mass_only_to_atoms() {
    let x = df!("x" => [0.; 5]).unwrap();
    let y = df!("y" => [-1i64, 0, 1, 2, 3]).unwrap();
    let mut model = PartitionTree::with_defaults();
    model.max_leaves = 1;
    model.boundaries_expansion_factor = 0.;
    let model = model.fit(&x, &y, None).unwrap();
    let law = model.predict_distribution(&x).unwrap();
    let queries = df!("y" => [f64::NEG_INFINITY, -0.5, 0., 1.25, f64::INFINITY]).unwrap();
    assert_eq!(law.cdf(&queries).unwrap(), [0., 0.2, 0.4, 0.6, 1.]);
    let masses = [0., 0., 0.2, 0., 0.];
    assert_eq!(law.probability_mass(&queries).unwrap(), masses);
    assert_eq!(model.predict_density(&x, &queries).unwrap(), masses);
}

#[test]
fn ordinary_density_and_cdf_use_the_fitted_uniform_interval() {
    let x = df!("x" => [0.; 5]).unwrap();
    let y = df!("y" => [0., 0.5, 1., 1.5, 2.]).unwrap();
    let q = df!("y" => [-1., 0.5, 1., 1.5, 3.]).unwrap();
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
    let x = df!("x" => [0.; 4]).unwrap();
    let lower = 1i64 << 54;
    let outcomes = df!("count" => [lower,lower+1,lower+2,lower+3]).unwrap();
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
            .column("count")
            .unwrap()
            .i64()
            .unwrap()
            .into_no_null_iter()
            .collect::<Vec<_>>(),
        [lower, lower + 1, lower + 2, lower + 3]
    );

    let y = df!("group" => ["left","right","right","left"], "value" => [0.,1.,2.,2.]).unwrap();
    model.dtype_overrides.insert(
        target_name("group"),
        partition_tree::LogicalDType::Categorical,
    );
    let tree = model.fit(&x, &y, None).unwrap();
    let q = df!("value" => [0.5,1.,1.,3.], "group" => ["right", "left", "new", "right"]).unwrap();
    let laws = tree.predict_distribution(&x).unwrap();
    assert_eq!(tree.predict_density(&x, &q).unwrap(), [0.25, 0.25, 0., 0.]);
    assert_eq!(laws.density(&q).unwrap(), [0.25, 0.25, 0., 0.]);
    assert!(laws.probability_mass(&q).is_err());
}

#[test]
fn quantized_density_times_resolution_is_point_mass() {
    let x = df!("x"=>[0.;4]).unwrap();
    let y = df!("y"=>[0.,0.5,1.,1.5]).unwrap();
    let mut model = PartitionTree::with_defaults();
    model.dtype_overrides.insert(
        target_name("y"),
        partition_tree::LogicalDType::quantized_continuous(0.5).unwrap(),
    );
    model.boundaries_expansion_factor = 0.;
    model.max_leaves = 1;
    let tree = model.fit(&x, &y, None).unwrap();
    let laws = tree.predict_distribution(&x).unwrap();
    assert_eq!(laws.density(&y).unwrap(), [0.5; 4]);
    assert_eq!(laws.probability_mass(&y).unwrap(), [0.25; 4]);
    assert_eq!(tree.predict_density(&x, &y).unwrap(), [0.5; 4]);
}
