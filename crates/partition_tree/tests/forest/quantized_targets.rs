use estimators::api::{Estimator, PredictError};
use partition_tree::PartitionForest;
use partition_tree::artifact::{LoadError, LoadOptions};
use partition_tree::conf::target_name;
use partition_tree::dataset_view::LogicalDType;
use polars::prelude::*;

fn fit_quantized_forest(
    target_values: Vec<f64>,
    resolution: f64,
    max_leaves: usize,
) -> (PartitionForest, DataFrame) {
    fit_quantized_forest_with_sampling(target_values, resolution, max_leaves, None)
}

fn fit_quantized_forest_with_sampling(
    target_values: Vec<f64>,
    resolution: f64,
    max_leaves: usize,
    row_subsampling_per_tree: Option<f64>,
) -> (PartitionForest, DataFrame) {
    let n_rows = target_values.len();
    let x = DataFrame::new(vec![Column::new(
        PlSmallStr::from_static("x"),
        (0..n_rows)
            .map(|i| i as f64 / (n_rows - 1) as f64)
            .collect::<Vec<_>>(),
    )])
    .unwrap();
    let y = DataFrame::new(vec![Column::new(
        PlSmallStr::from_static("y"),
        target_values,
    )])
    .unwrap();
    let mut dtype_overrides = std::collections::HashMap::new();
    dtype_overrides.insert(
        target_name("y"),
        LogicalDType::quantized_continuous(resolution).unwrap(),
    );
    let mut model = PartitionForest::new(
        3,
        max_leaves,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        4,
        2.0,
        row_subsampling_per_tree,
        true,
        None,
        None,
        Some(7),
        dtype_overrides,
    );
    let fitted = model.fit(&x, &y, None).unwrap();
    (fitted, x)
}

#[test]
fn checked_reconstruction_requires_quantized_dtype_override_captured_by_fitted_schema() {
    let (fitted_forest, _) = fit_quantized_forest(vec![0.0, 0.5, 1.0, 1.5], 0.5, 3);
    let mut params = fitted_forest.params().clone();
    assert!(params.dtype_overrides.remove(&target_name("y")).is_some());

    let error = PartitionForest::try_from_parts(
        params,
        fitted_forest.fitted_state().cloned(),
        &LoadOptions::default(),
    )
    .err()
    .expect("quantized fitted schema without its defining override must be rejected");

    assert!(matches!(error, LoadError::InvalidArtifact { .. }));
}

#[test]
fn quantized_merged_segments_match_ensemble_distribution() {
    let (fitted, x) = fit_quantized_forest_with_sampling(
        (0..24)
            .map(|i| [-0.5, 0.0, 0.5, 1.0][i % 4])
            .collect::<Vec<_>>(),
        0.5,
        7,
        Some(1.0),
    );
    let probe = x.head(Some(1));

    let ensemble = fitted.predict_proba(&probe).unwrap();
    let expected = ensemble[0].checked_pdf_segments().unwrap();
    assert!(!expected.is_empty(), "ensemble distribution must be valid");

    let (densities, lows, highs, offsets) = fitted.predict_proba_merged_segments(&probe).unwrap();
    assert_eq!(offsets, vec![0, densities.len()]);
    assert_eq!(densities.len(), lows.len());
    assert_eq!(densities.len(), highs.len());
    assert!(
        !densities.is_empty(),
        "quantized merged output must not be empty"
    );

    let merged_mass: f64 = densities
        .iter()
        .zip(&lows)
        .zip(&highs)
        .map(|((&density, &low), &high)| density * (high - low))
        .sum();
    let expected_mass: f64 = expected
        .iter()
        .map(|&(density, low, high)| density * (high - low))
        .sum();
    assert!((merged_mass - expected_mass).abs() < 1e-12);

    for (&density, (&low, &high)) in densities.iter().zip(lows.iter().zip(&highs)) {
        let midpoint = 0.5 * (low + high);
        let expected_density: f64 = expected
            .iter()
            .filter(|&&(_, expected_low, expected_high)| {
                expected_low <= midpoint && midpoint < expected_high
            })
            .map(|&(value, _, _)| value)
            .sum();
        assert!((density - expected_density).abs() < 1e-12);
    }
}

#[test]
fn quantized_merged_segments_average_tiny_finite_densities_without_overflow() {
    let resolution = 1e-308;
    let (fitted, x) = fit_quantized_forest(vec![0.0; 24], resolution, 1);

    let (densities, lows, highs, offsets) = fitted
        .predict_proba_merged_segments(&x.head(Some(1)))
        .unwrap();

    assert_eq!(offsets, vec![0, 1]);
    assert!(densities[0].is_finite(), "density={}", densities[0]);
    let mass = densities[0] * (highs[0] - lows[0]);
    assert!(mass.is_finite(), "mass={mass}");
    assert!((mass - 1.0).abs() < 1e-12, "mass={mass}");
}

#[test]
fn quantized_merged_segments_use_finite_midpoint_near_f64_max() {
    let resolution = 2.0_f64.powi(983);
    let representative = 2.0_f64.powi(1023);
    let (fitted, x) = fit_quantized_forest(vec![representative; 24], resolution, 1);

    let (densities, lows, highs, offsets) = fitted
        .predict_proba_merged_segments(&x.head(Some(1)))
        .unwrap();

    assert_eq!(offsets, vec![0, 1]);
    assert!(densities[0].is_finite(), "density={}", densities[0]);
    assert!(lows[0].is_finite(), "low={}", lows[0]);
    assert!(highs[0].is_finite(), "high={}", highs[0]);
    let mass = densities[0] * (highs[0] - lows[0]);
    assert!((mass - 1.0).abs() < 1e-12, "mass={mass}");
}

#[test]
fn quantized_merged_segments_preserve_sub_epsilon_bins() {
    let resolution = 1e-13;
    let (fitted, x) = fit_quantized_forest(
        (0..24)
            .map(|i| [-resolution, 0.0, resolution, 2.0 * resolution][i % 4])
            .collect(),
        resolution,
        7,
    );
    let probe = x.head(Some(1));
    let expected = fitted.predict_proba(&probe).unwrap()[0]
        .checked_pdf_segments()
        .unwrap();
    assert!(!expected.is_empty(), "checked per-tree ensemble is valid");

    let (densities, lows, highs, offsets) = fitted.predict_proba_merged_segments(&probe).unwrap();
    assert_eq!(offsets, vec![0, densities.len()]);
    assert!(
        !densities.is_empty(),
        "sub-epsilon quantized bins must survive forest merging"
    );

    let merged_mass: f64 = densities
        .iter()
        .zip(&lows)
        .zip(&highs)
        .map(|((&density, &low), &high)| density * (high - low))
        .sum();
    let expected_mass: f64 = expected
        .iter()
        .map(|&(density, low, high)| density * (high - low))
        .sum();
    assert!((merged_mass - expected_mass).abs() < 1e-12);
}

#[test]
fn quantized_merged_segments_report_unrepresentable_physical_bounds() {
    let low_idx = 9_000_000_000_000_001_i64;
    let high_idx = low_idx + 128;
    let resolution = 0.5;
    let (fitted, x) = fit_quantized_forest(
        (0..24)
            .map(|i| {
                if i % 2 == 0 {
                    low_idx as f64 * resolution
                } else {
                    high_idx as f64 * resolution
                }
            })
            .collect::<Vec<_>>(),
        resolution,
        3,
    );

    let error = fitted
        .predict_proba_merged_segments(&x.head(Some(1)))
        .unwrap_err();
    match error {
        PredictError::InvalidInput(message) => {
            assert!(message.contains("quantized_mass_segments"), "{message}");
        }
        other => panic!("expected InvalidInput, got {}", other.to_string()),
    }
}
