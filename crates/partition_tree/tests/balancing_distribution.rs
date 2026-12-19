use arrow_array::{ArrayRef, Int64Array, record_batch};
use partition_tree::conf::target_name;
use partition_tree::{BalancingPartitionForest, BalancingPartitionTree};
use partition_tree::{PTFrame, PredictDistribution};
use std::sync::Arc;

use std::collections::HashMap;

use partition_tree::{
    ContinuousInterval, DensityRatioCell, PiecewiseDensityRatioDistribution, TargetReferenceSummary,
};

fn continuous_cell(
    low: f64,
    high: f64,
    conditional_mass: f64,
    reference_mass: f64,
    reference_mean: f64,
) -> DensityRatioCell {
    DensityRatioCell::new(
        HashMap::from([(
            target_name("t"),
            Box::new(ContinuousInterval::new(low, high, true, false, None, true)) as _,
        )]),
        conditional_mass,
        TargetReferenceSummary {
            mass: reference_mass,
            numeric_first_moments: HashMap::from([(
                target_name("t"),
                reference_mass * reference_mean,
            )]),
            categorical_masses: HashMap::new(),
        },
        1.0,
    )
    .unwrap()
}

#[test]
fn ratio_distribution_integrates_against_empirical_reference() {
    let dist = PiecewiseDensityRatioDistribution::try_from_cells(vec![
        continuous_cell(f64::NEG_INFINITY, 0.5, 0.75, 0.25, 0.2),
        continuous_cell(0.5, f64::INFINITY, 0.25, 0.75, 0.8),
    ])
    .unwrap();

    assert!((dist.normalization_constant() - 1.0).abs() < 1e-12);
    assert!((dist.reference_integral() - 1.0).abs() < 1e-12);
    assert!((dist.cells()[0].normalized_ratio() - 3.0).abs() < 1e-12);
    assert!((dist.cells()[1].normalized_ratio() - (1.0 / 3.0)).abs() < 1e-12);
}

#[test]
fn ratio_distribution_mean_uses_empirical_reference_moments() {
    let dist = PiecewiseDensityRatioDistribution::try_from_cells(vec![
        continuous_cell(f64::NEG_INFINITY, 0.5, 0.75, 0.25, 0.2),
        continuous_cell(0.5, f64::INFINITY, 0.25, 0.75, 0.8),
    ])
    .unwrap();

    assert!((dist.mean_vector()[&target_name("t")][0] - 0.35).abs() < 1e-12);
}

#[test]
fn zero_reference_or_zero_normalizer_is_rejected() {
    let zero_reference = continuous_cell(f64::NEG_INFINITY, f64::INFINITY, 1.0, 0.0, 0.0);
    assert!(PiecewiseDensityRatioDistribution::try_from_cells(vec![zero_reference]).is_err());
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-12, "{actual:?} != {expected:?}");
    }
}

#[test]
fn weighted_empirical_cdf_retains_the_atoms_inside_one_leaf() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0, 0, 0, 0])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("y", Int64, [8_i64, 2, 5, 2])).unwrap()).unwrap();
    let weights = [2., 1., 3., 2.];
    let mut model = BalancingPartitionTree::default();
    model.max_leaves = Some(1);
    let model = model.fit(&x, &y, Some(&weights)).unwrap();
    let laws = model.predict_distribution(&x).unwrap();
    let query =
        PTFrame::from_batch(record_batch!(("y", Int64, [2_i64, 4, 5, 8])).unwrap()).unwrap();
    close(&laws.density(&query).unwrap(), &[1., 0., 1., 1.]);
    close(
        &model.predict_density(&x, &query).unwrap(),
        &[1., 0., 1., 1.],
    );
    close(
        &laws.probability_mass(&query).unwrap(),
        &[0.375, 0., 0.375, 0.25],
    );
    close(&laws.cdf(&query).unwrap(), &[0.375, 0.375, 0.75, 1.]);
    let q = laws.quantile(&[0., 0.375, 0.5, 1.]).unwrap();
    assert_eq!(
        q.batch()
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec(),
        vec![2, 2, 5, 8]
    );
}

#[test]
fn joint_reference_preserves_correlations_and_rejects_unseen_atoms() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0, 0, 0, 0])).unwrap()).unwrap();
    let y = PTFrame::from_batch(
        record_batch!(
            ("a", Int64, [1_i64, 2, 2, 2]),
            ("b", Utf8, ["red", "blue", "blue", "blue"])
        )
        .unwrap(),
    )
    .unwrap();
    let mut forest = BalancingPartitionForest::default();
    forest.n_estimators = 3;
    forest.max_leaves = Some(1);
    forest.normalization = "xy".to_string();
    let model = forest.fit(&x, &y, None).unwrap();
    let laws = model.predict_distribution(&x).unwrap();
    let query = PTFrame::from_batch(
        record_batch!(
            ("b", Utf8, ["red", "blue", "blue", "green"]),
            ("a", Int64, [1_i64, 2, 1, 2])
        )
        .unwrap(),
    )
    .unwrap();
    close(
        &laws.probability_mass(&query).unwrap(),
        &[0.25, 0.75, 0., 0.],
    );
    close(&laws.density(&query).unwrap(), &[1., 1., 0., 0.]);
    close(
        &model.predict_density(&x, &query).unwrap(),
        &[1., 1., 0., 0.],
    );
    assert!(laws.cdf(&query).is_err());
    assert!(laws.quantile(&[0.5; 4]).is_err());
    assert_eq!(model.predict_density_ratio(&x, &query).unwrap()[3], 1.);
}

#[test]
fn conditional_derivative_multiplies_the_weight_of_each_atom() {
    let x = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 1, 1])).unwrap()).unwrap();
    let y = PTFrame::from_batch(record_batch!(("y", Int64, [0_i64, 1, 1, 1])).unwrap()).unwrap();
    let qx = PTFrame::from_batch(record_batch!(("x", Int64, [0_i64, 0, 0, 0])).unwrap()).unwrap();
    let qy = PTFrame::from_batch(record_batch!(("y", Int64, [0_i64, 1, 2, 1])).unwrap()).unwrap();
    let mut model = BalancingPartitionTree::default();
    model.max_leaves = Some(4);
    model.seed = Some(17);
    model.row_subsampling_per_tree_with_replacement = false;
    model.row_subsampling_per_tree = Some(1.);
    model.normalization = "none".into();
    let model = model.fit(&x, &y, None).unwrap();
    let laws = model.predict_distribution(&qx).unwrap();
    close(&laws.density(&qy).unwrap(), &[2., 2. / 3., 0., 2. / 3.]);
    close(&laws.probability_mass(&qy).unwrap(), &[0.5, 0.5, 0., 0.5]);
    close(
        &model.predict_density(&qx, &qy).unwrap(),
        &[2., 2. / 3., 0., 2. / 3.],
    );
}

#[test]
fn integer_cdf_accepts_real_thresholds_and_preserves_large_native_quantiles() {
    let x = PTFrame::from_columns([("x", Arc::new(Int64Array::from(vec![0_i64; 3])) as ArrayRef)])
        .unwrap();
    let high = (1_i64 << 53) + 1;
    let y =
        PTFrame::from_batch(record_batch!(("y", Int64, [2_i64, high, high + 1])).unwrap()).unwrap();
    let mut builder = BalancingPartitionTree::default();
    builder.max_leaves = Some(1);
    let fitted = builder.fit(&x, &y, None).unwrap();
    let law = fitted.predict_distribution(&x).unwrap();
    let query =
        PTFrame::from_batch(record_batch!(("y", Float64, [1.9, 2.9, f64::INFINITY])).unwrap())
            .unwrap();
    close(&law.cdf(&query).unwrap(), &[0., 1. / 3., 1.]);
    close(&law.probability_mass(&query).unwrap(), &[0.; 3]);
    close(&fitted.predict_density(&x, &query).unwrap(), &[0.; 3]);
    let q = law.quantile(&[0., 0.5, 1.]).unwrap();
    assert_eq!(
        q.batch()
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec(),
        vec![2, high, high + 1]
    );
}

#[test]
fn quantized_atoms_use_the_fitted_lattice_representatives() {
    let x = PTFrame::from_columns([("x", Arc::new(Int64Array::from(vec![0_i64; 4])) as ArrayRef)])
        .unwrap();
    let y =
        PTFrame::from_batch(record_batch!(("y", Float64, [0.1, 0.4, 0.9, 1.1])).unwrap()).unwrap();
    let mut builder = BalancingPartitionTree::default();
    builder.max_leaves = Some(1);
    builder.dtype_overrides.insert(
        target_name("y"),
        partition_tree::LogicalDType::quantized_continuous(1.).unwrap(),
    );
    let fitted = builder.fit(&x, &y, None).unwrap();
    let law = fitted.predict_distribution(&x).unwrap();
    let query =
        PTFrame::from_batch(record_batch!(("y", Float64, [-0.2, 0.8, 1., 2.])).unwrap()).unwrap();
    close(&law.probability_mass(&query).unwrap(), &[0.5, 0.5, 0.5, 0.]);
    close(&law.cdf(&query).unwrap(), &[0., 0.5, 1., 1.]);
    close(&law.mean().unwrap(), &[0.5; 4]);
}

#[test]
fn categorical_treatment_batches_pair_original_names_through_selection_and_mixtures() {
    let x = PTFrame::from_columns([(
        "feature",
        Arc::new(Int64Array::from(vec![0_i64; 4])) as ArrayRef,
    )])
    .unwrap();
    let treatment = PTFrame::from_batch(
        record_batch!(("treated", Utf8, ["False", "True", "True", "True"])).unwrap(),
    )
    .unwrap();
    let mut tree = BalancingPartitionTree::default();
    tree.max_leaves = Some(1);
    let tree = tree.fit(&x, &treatment, None).unwrap();
    let mut forest = BalancingPartitionForest::default();
    forest.max_leaves = Some(1);
    forest.n_estimators = 2;
    let forest = forest.fit(&x, &treatment, None).unwrap();
    for law in [
        tree.predict_distribution(&x).unwrap(),
        forest.predict_distribution(&x).unwrap(),
    ] {
        close(&law.density(&treatment).unwrap(), &[1.; 4]);
        close(
            &law.probability_mass(&treatment).unwrap(),
            &[0.25, 0.75, 0.75, 0.75],
        );
        let query =
            PTFrame::from_batch(record_batch!(("treated", Utf8, ["True", "False"])).unwrap())
                .unwrap();
        let selected = law.take(&[3, 0]).unwrap();
        close(&selected.probability_mass(&query).unwrap(), &[0.75, 0.25]);
        let mixture = law
            .weighted_mixture(vec![vec![(0, 0.5), (1, 0.5)]], vec![0, 0])
            .unwrap();
        close(&mixture.density(&query).unwrap(), &[1., 1.]);
        close(&mixture.probability_mass(&query).unwrap(), &[0.75, 0.25]);
    }
}

#[test]
fn empirical_treatment_quantiles_return_the_callers_column_name_and_integer_type() {
    let x = PTFrame::from_columns([(
        "feature",
        Arc::new(Int64Array::from(vec![0_i64; 4])) as ArrayRef,
    )])
    .unwrap();
    let treatment =
        PTFrame::from_batch(record_batch!(("dose", Int64, [2_i64, 5, 5, 5])).unwrap()).unwrap();
    let mut builder = BalancingPartitionTree::default();
    builder.max_leaves = Some(1);
    let model = builder.fit(&x, &treatment, None).unwrap();
    let law = model.predict_distribution(&x).unwrap();
    let quantiles = law.quantile(&[0., 0.5, 0.75, 1.]).unwrap();
    assert_eq!(quantiles.column_names().collect::<Vec<_>>(), vec!["dose"]);
    assert_eq!(
        quantiles.batch().column(0).data_type(),
        &arrow_schema::DataType::Int64
    );
    close(
        &law.probability_mass(&quantiles).unwrap(),
        &[0.25, 0.75, 0.75, 0.75],
    );
}

#[test]
fn median_uses_the_first_atom_at_an_exact_half_mass_boundary() {
    use partition_tree::predict::events::{Event, EventOperator};
    use partition_tree::rule::DynValue;
    let x = PTFrame::from_columns([("x", Arc::new(Int64Array::from(vec![0; 48])) as ArrayRef)])
        .unwrap();
    let y = PTFrame::from_columns([
        (
            "y",
            Arc::new(Int64Array::from([1, 2].repeat(24))) as ArrayRef,
        ),
        (
            "z",
            Arc::new(Int64Array::from([0, 0, 1, 1].repeat(12))) as ArrayRef,
        ),
    ])
    .unwrap();
    let mut tree = BalancingPartitionTree::default();
    tree.max_leaves = Some(1);
    let query = x.slice(0, 2);
    let atoms = y.select(&["y"]).unwrap();
    let scalar = tree
        .fit(&x, &atoms, None)
        .unwrap()
        .predict_distribution(&query)
        .unwrap();
    let projected = tree
        .fit(&x, &y, None)
        .unwrap()
        .predict_distribution(&query)
        .unwrap()
        .select_outputs(&["y"])
        .unwrap();
    let lower = Event {
        field: "y".into(),
        operator: EventOperator::Equal,
        value: DynValue::Integer(1),
    };
    for laws in [scalar, projected] {
        let observed = atoms.slice(0, 2);
        let quantiles = laws.quantile(&[0.5, 0.5_f64.next_up()]).unwrap();
        assert_eq!(quantiles, observed);
        assert_eq!(laws.cdf(&observed).unwrap(), [0.5, 1.]);
        close(&laws.point_density(&observed).unwrap(), &[0.5, 0.5]);
        close(
            &laws.probability(std::slice::from_ref(&lower)).unwrap(),
            &[0.5; 2],
        );
        close(&laws.mean().unwrap(), &[1.5; 2]);
    }
}
