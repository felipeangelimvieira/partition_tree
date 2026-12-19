//! Probability queries on stored fitted model fixtures.
use arrow_array::{ArrayRef, Float64Array};
use partition_tree::{BalancingPartitionForest, BalancingPartitionTree, FlowPartitionTree};
use partition_tree::{PTFrame, PredictDistribution};
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Deserialize)]
struct Expected {
    bytes: usize,
    density: Vec<f64>,
    cdf: Vec<f64>,
    median: Vec<f64>,
}

fn assert_values(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= 1e-12 * e.abs().max(1.0), "{a} != {e}");
    }
}

#[test]
fn model_files_reproduce_their_conditional_laws() {
    let x = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(vec![0., 2., 5., 7.])) as ArrayRef,
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(vec![0., 0.25, 1., 0.5])) as ArrayRef,
    )])
    .unwrap();
    let expected: HashMap<String, Expected> =
        serde_json::from_str(include_str!("data/artifact/conditional_outputs.json")).unwrap();
    macro_rules! check {
        ($model:ty, $name:literal) => {{
            let bytes = include_bytes!(concat!("data/artifact/", $name, ".bin"));
            let reference = &expected[$name];
            assert_eq!(bytes.len(), reference.bytes);
            let model = <$model>::from_bytes(bytes, Default::default()).unwrap();
            assert_eq!(
                model
                    .to_bytes(partition_tree::artifact::ArtifactOptions::production())
                    .unwrap()
                    .as_slice(),
                bytes
            );
            let laws = model.predict_distribution(&x).unwrap();
            assert_values(&model.predict_density(&x, &y).unwrap(), &reference.density);
            assert_values(&laws.density(&y).unwrap(), &reference.density);
            assert_values(&laws.cdf(&y).unwrap(), &reference.cdf);
            let medians = laws.quantile(&[0.5; 4]).unwrap();
            let values: Vec<_> = medians
                .batch()
                .column(0)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .iter()
                .flatten()
                .collect();
            assert_values(&values, &reference.median);
        }};
    }
    check!(BalancingPartitionTree, "balancing_tree");
    check!(BalancingPartitionForest, "balancing_forest");
    check!(FlowPartitionTree, "flow");
}

#[test]
fn typed_readers_enforce_limits_for_fitted_models() {
    use partition_tree::artifact::{LoadError, LoadOptions};

    macro_rules! check {
        ($model:ty, $fixture:literal) => {
            for limits in [
                LoadOptions {
                    max_encoded_bytes: 1,
                    ..Default::default()
                },
                LoadOptions {
                    max_decoded_bytes: 1,
                    ..Default::default()
                },
                LoadOptions {
                    max_allocated_bytes: 1,
                    ..Default::default()
                },
                LoadOptions {
                    max_collection_items: 1,
                    ..Default::default()
                },
                LoadOptions {
                    max_nodes: 1,
                    ..Default::default()
                },
                LoadOptions {
                    max_members: 0,
                    ..Default::default()
                },
            ] {
                assert!(matches!(
                    <$model>::from_bytes(
                        include_bytes!(concat!("data/artifact/", $fixture, ".bin")),
                        limits
                    ),
                    Err(LoadError::SizeLimitExceeded { .. })
                ));
            }
        };
    }
    check!(BalancingPartitionTree, "balancing_tree");
    check!(BalancingPartitionForest, "balancing_forest");
}
