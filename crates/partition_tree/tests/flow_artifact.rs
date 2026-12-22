#[path = "support/flow_frame.rs"]
mod flow_frame;
use flow_frame::floats;
use partition_tree::{
    LogicalDType,
    artifact::{ArtifactMetadata, ArtifactOptions, LoadOptions, ModelKind},
    flow::{BaseCdfKind, FlowPartitionTree},
    parallelism::WorkerBudget,
};
use partition_tree::{PTFrame, PredictDistribution};

#[test]
fn flow_artifacts_preserve_conditional_laws_and_attempted_scores() {
    let x = PTFrame::from_columns([
        (
            "x",
            std::sync::Arc::new(arrow_array::Float32Array::from(
                (0..96).map(|i| (i % 7) as f32).collect::<Vec<_>>(),
            )) as arrow_array::ArrayRef,
        ),
        (
            "group",
            std::sync::Arc::new(arrow_array::StringArray::from(
                (0..96)
                    .map(|i| if i % 3 == 0 { "abc" } else { "xyz" })
                    .collect::<Vec<_>>(),
            )) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let y = PTFrame::from_columns([(
        "outcome",
        floats(
            (0..96)
                .map(|i| ((i % 7 + 4 * (i % 3)) as f64) * 0.5)
                .collect::<Vec<_>>(),
        ),
    )])
    .unwrap();
    let probe = x.slice(0, 9);
    let observed = y.slice(0, 9);
    for quantized in [false, true] {
        for kind in [
            BaseCdfKind::Affine,
            BaseCdfKind::Marginal,
            BaseCdfKind::MarginalExpanded,
        ] {
            let mut m = FlowPartitionTree {
                base_cdf_kind: kind,
                n_members: 2,
                n_rounds: 3,
                max_depth: 3,
                col_subsample_per_tree: Some(0.5),
                col_subsample_per_node: Some(0.8),
                seed: Some(8),
                early_stopping_rounds: Some(1),
                n_jobs: WorkerBudget::new(Some(1)).unwrap(),
                ..Default::default()
            };
            m.dtype_overrides
                .insert("group".into(), LogicalDType::Categorical);
            if quantized {
                m.dtype_overrides.insert(
                    "outcome".into(),
                    LogicalDType::quantized_continuous(0.5).unwrap(),
                );
            }
            m.refit = quantized;
            m.fit_with_validation(&x, &y, &probe, &observed).unwrap();
            let law = m.predict_distribution(&probe).unwrap();
            let bytes = m.to_bytes(ArtifactOptions::production()).unwrap();
            assert_eq!(
                ArtifactMetadata::inspect(&bytes).unwrap().model_kind,
                ModelKind::FlowPartitionTree
            );
            let loaded = FlowPartitionTree::from_bytes(&bytes, LoadOptions::default()).unwrap();
            assert_eq!(loaded.refit, m.refit);
            assert_eq!(loaded.col_subsample_per_tree, Some(0.5));
            assert_eq!(loaded.col_subsample_per_node, Some(0.8));
            let reloaded = loaded.predict_distribution(&probe).unwrap();
            assert_eq!(m.feature_schema, loaded.feature_schema);
            assert_eq!(m.feature_category_labels, loaded.feature_category_labels);
            assert_eq!(m.validation_losses(), loaded.validation_losses());
            assert_eq!(m.member_layer_counts(), loaded.member_layer_counts());
            assert_eq!(m.fitted_learning_rates(), loaded.fitted_learning_rates());
            assert_eq!(m.fitted_split_counts(), loaded.fitted_split_counts());
            assert_eq!(loaded.n_jobs.requested(), Some(1));
            assert_eq!(
                law.density(&observed).unwrap(),
                reloaded.density(&observed).unwrap()
            );
            assert_eq!(law.mean().unwrap(), reloaded.mean().unwrap());
            assert_eq!(
                law.cdf(&observed).unwrap(),
                reloaded.cdf(&observed).unwrap()
            );
            assert_eq!(
                law.quantile(&[0.75; 9]).unwrap().batch(),
                reloaded.quantile(&[0.75; 9]).unwrap().batch()
            );
            assert_eq!(
                m.predict_density(&probe, &observed).unwrap(),
                loaded.predict_density(&probe, &observed).unwrap()
            );
            if quantized {
                assert_eq!(
                    law.probability_mass(&observed).unwrap(),
                    reloaded.probability_mass(&observed).unwrap()
                );
            }
            assert_eq!(
                bytes,
                loaded.to_bytes(ArtifactOptions::production()).unwrap()
            );
            for options in [
                LoadOptions {
                    max_nodes: 1,
                    ..Default::default()
                },
                LoadOptions {
                    max_members: 1,
                    ..Default::default()
                },
                LoadOptions {
                    max_allocated_bytes: 32,
                    ..Default::default()
                },
            ] {
                assert!(FlowPartitionTree::from_bytes(&bytes, options).is_err());
            }
        }
    }
}

#[test]
fn configured_flow_artifact_can_be_refitted() {
    let m = FlowPartitionTree {
        n_rounds: 2,
        n_members: 1,
        seed: Some(34),
        ..Default::default()
    };
    let data = m.to_bytes(ArtifactOptions::research()).unwrap();
    let mut restored = FlowPartitionTree::from_bytes(&data, LoadOptions::default()).unwrap();
    assert!(restored.members.is_empty());
    let x = PTFrame::from_columns([("x", floats([0., 1., 1., 2.]))]).unwrap();
    let y = PTFrame::from_columns([("y", floats([0., 0.5, 0.5, 1.]))]).unwrap();
    restored.fit_frames(&x, &y).unwrap();
    assert_eq!(restored.member_layer_counts(), vec![2]);
}

#[test]
fn flow_artifacts_preserve_target_named_features() {
    let x = PTFrame::from_columns([(
        "feature",
        floats((0..96).map(|i| (i % 2) as f64).collect::<Vec<_>>()),
    )])
    .unwrap();
    let y = PTFrame::from_columns([(
        "outcome",
        floats(
            (0..96)
                .map(|i| (i % 2) as f64 + (i % 7) as f64 * 0.1)
                .collect::<Vec<_>>(),
        ),
    )])
    .unwrap();
    for quantized in [false, true] {
        let mut reference = FlowPartitionTree {
            n_rounds: 2,
            max_depth: 3,
            seed: Some(14),
            n_jobs: WorkerBudget::new(Some(1)).unwrap(),
            ..Default::default()
        };
        if quantized {
            reference.dtype_overrides.insert(
                "outcome".into(),
                LogicalDType::quantized_continuous(0.1).unwrap(),
            );
        }
        let mut model = reference.clone();
        reference.fit_frames(&x, &y).unwrap();
        let expected = reference.predict_quantiles(&x, &[0.25, 0.75]).unwrap();
        let named_x = x.rename("feature", "target__u").unwrap();
        model.fit_frames(&named_x, &y).unwrap();
        assert_eq!(
            model.predict_quantiles(&named_x, &[0.25, 0.75]).unwrap(),
            expected
        );
        let bytes = model.to_bytes(ArtifactOptions::production()).unwrap();
        let loaded = FlowPartitionTree::from_bytes(&bytes, LoadOptions::default()).unwrap();
        assert_eq!(
            loaded.predict_quantiles(&named_x, &[0.25, 0.75]).unwrap(),
            expected
        );
    }
}
