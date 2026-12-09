use arrow_array::{Int64Array, record_batch};
use estimators::PTFrame;
use estimators::api::Estimator;
use partition_tree::artifact::{
    ArtifactMetadata, ArtifactOptions, LoadError, LoadOptions, ModelKind,
};
use partition_tree::conf::target_name;
use partition_tree::{
    BalancingPartitionForest, BalancingPartitionTree, DensityRatioSquaredError, LogicalDType,
};

#[test]
fn forest_file_retains_weighted_mixed_target_atoms_and_member_laws() {
    let x = PTFrame::from_batch(
        record_batch!(
            ("num", Int64, [0i64, 1, 2, 3, 4, 5, 6, 7]),
            (
                "group",
                Utf8,
                ["red", "blue", "red", "blue", "red", "blue", "red", "blue"]
            )
        )
        .unwrap(),
    )
    .unwrap();
    let y = PTFrame::from_batch(
        record_batch!(
            ("step", Float64, [0., 0.5, 1., 1.5, 0., 0.5, 1., 1.5]),
            ("class", Utf8, ["a", "a", "z", "z", "a", "a", "z", "z"])
        )
        .unwrap(),
    )
    .unwrap();
    let w = [1., 3., 1., 5., 4., 1., 3., 2.];
    let mut f = BalancingPartitionForest::with_defaults();
    f.n_estimators = 3;
    f.seed = Some(9);
    f.max_leaves = Some(7);
    f.max_exploration_rounds = 8;
    f.max_x_splits = Some(4);
    f.y_max_bins = Some(8);
    f.loss = Some(Box::new(DensityRatioSquaredError));
    f.dtype_overrides.insert(
        target_name("step").into(),
        LogicalDType::quantized_continuous(0.5).unwrap(),
    );
    let model = f.fit(&x, &y, Some(&w)).unwrap();
    for options in [ArtifactOptions::production(), ArtifactOptions::research()] {
        let bytes = model.to_bytes(options).unwrap();
        let actual = BalancingPartitionForest::from_bytes(&bytes, Default::default()).unwrap();
        assert_eq!(
            ArtifactMetadata::inspect(&bytes).unwrap().model_kind,
            ModelKind::BalancingPartitionForest
        );
        assert_eq!(
            actual.predict_density(&x, &y).unwrap(),
            model.predict_density(&x, &y).unwrap()
        );
        assert_eq!(
            actual.predict_density_ratio(&x, &y).unwrap(),
            model.predict_density_ratio(&x, &y).unwrap()
        );
        assert_eq!(
            actual
                .predict_distribution(&x)
                .unwrap()
                .probability_mass(&y)
                .unwrap(),
            model
                .predict_distribution(&x)
                .unwrap()
                .probability_mass(&y)
                .unwrap()
        );
        assert_eq!(actual.apply_x(&x).unwrap(), model.apply_x(&x).unwrap());
        assert_eq!(
            actual.apply_xy(&x, &y).unwrap(),
            model.apply_xy(&x, &y).unwrap()
        );
        assert_eq!(actual.to_bytes(options).unwrap(), bytes);
        assert!(matches!(
            BalancingPartitionTree::from_bytes(&bytes, Default::default()),
            Err(LoadError::WrongModelKind { .. })
        ));
        assert!(matches!(
            BalancingPartitionForest::from_bytes(
                &bytes,
                LoadOptions {
                    max_members: 2,
                    ..Default::default()
                }
            ),
            Err(LoadError::SizeLimitExceeded { .. })
        ));
    }
}

#[test]
fn tree_artifact_reconstructs_quantiles_inside_a_single_leaf() {
    let x = PTFrame::from_batch(record_batch!(("x", Float64, [1., 2., 3., 4.])).unwrap()).unwrap();
    let y =
        PTFrame::from_batch(record_batch!(("response", Int64, [8i64, 2, 5, 2])).unwrap()).unwrap();
    let w = [2., 1., 3., 2.];
    let mut m = BalancingPartitionTree::with_defaults();
    m.max_leaves = Some(1);
    let fitted = m.fit(&x, &y, Some(&w)).unwrap();
    let bytes = fitted.to_bytes(ArtifactOptions::production()).unwrap();
    let restored = BalancingPartitionTree::from_bytes(&bytes, Default::default()).unwrap();
    let law = restored.predict_distribution(&x).unwrap();
    assert_eq!(law.cdf(&y).unwrap(), [1., 0.375, 0.75, 0.375]);
    assert_eq!(law.mean().unwrap(), [4.625; 4]);
    assert_eq!(
        law.quantile(&[0.5; 4])
            .unwrap()
            .batch()
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec(),
        [5i64; 4]
    );
}
