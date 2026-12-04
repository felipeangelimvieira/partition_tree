use estimators::api::Estimator;
use partition_tree::conf::target_name;
use partition_tree::{BalancingPartitionForest, BalancingPartitionTree};
use polars::prelude::*;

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
    let x = df!("x" => [0, 0, 0, 0]).unwrap();
    let y = df!("y" => [8_i64, 2, 5, 2]).unwrap();
    let weights = Float64Chunked::from_slice("w".into(), &[2., 1., 3., 2.]);
    let mut model = BalancingPartitionTree::default();
    model.max_leaves = Some(1);
    let model = model.fit(&x, &y, Some(&weights)).unwrap();
    let laws = model.predict_distribution(&x).unwrap();
    let query = df!("y" => [2_i64, 4, 5, 8]).unwrap();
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
        q[0].i64().unwrap().into_no_null_iter().collect::<Vec<_>>(),
        vec![2, 2, 5, 8]
    );
}

#[test]
fn joint_reference_preserves_correlations_and_rejects_unseen_atoms() {
    let x = df!("x" => [0, 0, 0, 0]).unwrap();
    let y = df!("a" => [1_i64, 2, 2, 2], "b" => ["red", "blue", "blue", "blue"]).unwrap();
    let mut forest = BalancingPartitionForest::default();
    forest.n_estimators = 3;
    forest.max_leaves = Some(1);
    forest.normalization = "xy".to_string();
    let model = forest.fit(&x, &y, None).unwrap();
    let laws = model.predict_distribution(&x).unwrap();
    let query = df!("b" => ["red", "blue", "blue", "green"], "a" => [1_i64, 2, 1, 2]).unwrap();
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
    let x = df!("x" => [0_i64, 0, 1, 1]).unwrap();
    let y = df!("y" => [0_i64, 1, 1, 1]).unwrap();
    let qx = df!("x" => [0_i64, 0, 0, 0]).unwrap();
    let qy = df!("y" => [0_i64, 1, 2, 1]).unwrap();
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
    let x = df!("x" => [0_i64; 3]).unwrap();
    let high = (1_i64 << 53) + 1;
    let y = df!("y" => [2_i64, high, high + 1]).unwrap();
    let mut builder = BalancingPartitionTree::default();
    builder.max_leaves = Some(1);
    let fitted = builder.fit(&x, &y, None).unwrap();
    let law = fitted.predict_distribution(&x).unwrap();
    let query = df!("y" => [1.9, 2.9, f64::INFINITY]).unwrap();
    close(&law.cdf(&query).unwrap(), &[0., 1. / 3., 1.]);
    close(&law.probability_mass(&query).unwrap(), &[0.; 3]);
    close(&fitted.predict_density(&x, &query).unwrap(), &[0.; 3]);
    let q = law.quantile(&[0., 0.5, 1.]).unwrap();
    assert_eq!(
        q[0].i64().unwrap().into_no_null_iter().collect::<Vec<_>>(),
        vec![2, high, high + 1]
    );
}

#[test]
fn quantized_atoms_use_the_fitted_lattice_representatives() {
    let x = df!("x" => [0_i64; 4]).unwrap();
    let y = df!("y" => [0.1, 0.4, 0.9, 1.1]).unwrap();
    let mut builder = BalancingPartitionTree::default();
    builder.max_leaves = Some(1);
    builder.dtype_overrides.insert(
        target_name("y"),
        partition_tree::LogicalDType::quantized_continuous(1.).unwrap(),
    );
    let fitted = builder.fit(&x, &y, None).unwrap();
    let law = fitted.predict_distribution(&x).unwrap();
    let query = df!("y" => [-0.2, 0.8, 1., 2.]).unwrap();
    close(&law.probability_mass(&query).unwrap(), &[0.5, 0.5, 0.5, 0.]);
    close(&law.cdf(&query).unwrap(), &[0., 0.5, 1., 1.]);
    close(&law.mean().unwrap(), &[0.5; 4]);
}

#[test]
fn categorical_treatment_batches_pair_original_names_through_selection_and_mixtures() {
    let x = df!("feature" => [0_i64; 4]).unwrap();
    let treatment = df!("treated" => ["False", "True", "True", "True"]).unwrap();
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
        let query = df!("treated" => ["True", "False"]).unwrap();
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
    let x = df!("feature" => [0_i64; 4]).unwrap();
    let treatment = df!("dose" => [2_i64, 5, 5, 5]).unwrap();
    let mut builder = BalancingPartitionTree::default();
    builder.max_leaves = Some(1);
    let model = builder.fit(&x, &treatment, None).unwrap();
    let law = model.predict_distribution(&x).unwrap();
    let quantiles = law.quantile(&[0., 0.5, 0.75, 1.]).unwrap();
    assert_eq!(quantiles.get_column_names_str(), vec!["dose"]);
    assert_eq!(quantiles[0].dtype(), &DataType::Int64);
    close(
        &law.probability_mass(&quantiles).unwrap(),
        &[0.25, 0.75, 0.75, 0.75],
    );
}
