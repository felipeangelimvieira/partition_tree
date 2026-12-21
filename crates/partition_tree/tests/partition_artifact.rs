use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray};
use partition_tree::conf::target_name;
use partition_tree::{PTFrame, PredictDistribution};
use std::collections::HashMap;
use std::sync::Arc;

use partition_tree::artifact::{
    ArtifactMetadata, ArtifactOptions, ArtifactProfile, Compression, Encoding, LoadError,
    LoadOptions, ModelKind, SaveError,
};
use partition_tree::{PartitionForest, PartitionTree, SplitObjective};

fn continuous_fixture() -> (PTFrame, PTFrame) {
    (
        PTFrame::from_columns([(
            "x",
            Arc::new(Float64Array::from(vec![0.0_f64, 1.0, 2.0, 3.0])) as ArrayRef,
        )])
        .unwrap(),
        PTFrame::from_columns([(
            "y",
            Arc::new(Float64Array::from(vec![0.0_f64, 0.0, 1.0, 1.0])) as ArrayRef,
        )])
        .unwrap(),
    )
}

#[test]
fn joint_queries_preserve_overlapping_raw_target_names() {
    let first = target_name("a");
    let second = format!("{}{first}", partition_tree::conf::TARGET_PREFIX);
    let x = PTFrame::from_columns([("x", Arc::new(Float64Array::from(vec![0.; 4])) as ArrayRef)])
        .unwrap();
    let y = PTFrame::from_columns([
        (
            first.as_str(),
            Arc::new(Float64Array::from(vec![0., 1., 0., 1.])) as ArrayRef,
        ),
        (
            second.as_str(),
            Arc::new(Float64Array::from(vec![10., 10., 12., 12.])) as ArrayRef,
        ),
    ])
    .unwrap();
    let mut model = PartitionTree::with_defaults();
    model.max_leaves = 1;
    model.boundaries_expansion_factor = 0.;
    let model = model.fit(&x, &y, None).unwrap();
    let query_x = x.slice(0, 2);
    let query_y = PTFrame::from_columns([
        (
            "a",
            Arc::new(Float64Array::from(vec![0.25, 0.75])) as ArrayRef,
        ),
        (
            first.as_str(),
            Arc::new(Float64Array::from(vec![10.5, 11.5])) as ArrayRef,
        ),
    ])
    .unwrap();
    assert_eq!(
        model.predict_density(&query_x, &query_y).unwrap(),
        [0.5, 0.5]
    );
    assert_eq!(
        model
            .predict_distribution(&query_x)
            .unwrap()
            .density(&query_y)
            .unwrap(),
        [0.5, 0.5]
    );
    assert_eq!(
        model.apply_xy(&query_x, &query_y).unwrap(),
        vec![vec![0], vec![0]]
    );
}

fn fitted_continuous_tree_fixture() -> (PartitionTree, PTFrame) {
    let (x, y) = continuous_fixture();
    let mut model = PartitionTree::with_defaults();
    model.params_mut().max_leaves = 3;
    model.params_mut().seed = Some(7);
    model.params_mut().boundaries_expansion_factor = 0.0;
    let fitted = model.fit(&x, &y, None).unwrap();
    (fitted, x)
}

fn probability_bytes(model: &PartitionTree, query: &PTFrame) -> Vec<u8> {
    let snapshot = model
        .predict_proba(query)
        .unwrap()
        .into_iter()
        .map(|distribution| {
            (
                distribution.total_mass().to_bits(),
                distribution.pdf_segments(),
            )
        })
        .collect::<Vec<_>>();
    bincode::serialize(&snapshot).unwrap()
}

fn assert_nll(loss: &Option<Box<dyn partition_tree::LossFunc>>) {
    assert_eq!(
        loss.as_deref().and_then(|loss| loss.split_objective()),
        Some(SplitObjective::Nll)
    );
}

#[test]
fn partition_tree_production_round_trip_preserves_predictions_and_params() {
    let (fitted, query) = fitted_continuous_tree_fixture();
    let before = probability_bytes(&fitted, &query);

    let bytes = fitted.to_bytes(ArtifactOptions::production()).unwrap();
    let restored = PartitionTree::from_bytes(&bytes, LoadOptions::default()).unwrap();

    assert_eq!(restored.params(), fitted.params());
    assert_eq!(probability_bytes(&restored, &query), before);
    assert!(restored.leaves_info().is_ok());
    assert!(restored.feature_importances(false).is_ok());
    assert!(matches!(
        restored.get_split_history(),
        Err(partition_tree::ResearchDiagnosticsError::ResearchDiagnosticsUnavailable)
    ));
    let metadata = ArtifactMetadata::inspect(&bytes).unwrap();
    assert_eq!(metadata.model_kind, ModelKind::PartitionTree);
    assert_eq!(metadata.model_schema_version, 5);
    assert_eq!(metadata.profile, ArtifactProfile::Production);
}

#[test]
fn partition_models_round_trip_preserves_leaf_smoothing() {
    let (x, y) = continuous_fixture();
    macro_rules! check {
        ($model:expr, $kind:ty) => {
            for lambda in [0.0, 0.5] {
                let mut model = $model;
                let params = model.params_mut();
                params.leaf_smoothing_lambda = lambda;
                params.max_leaves = 3;
                params.min_samples_split = 0.0;
                params.min_samples_x = 0.0;
                params.min_samples_y = 0.0;
                params.min_samples_xy = 0.0;
                params.seed = Some(7);
                let fitted = model.fit(&x, &y, None).unwrap();
                let expected = fitted.predict_density(&x, &y).unwrap();
                for profile in [ArtifactProfile::Production, ArtifactProfile::Research] {
                    for compress in [false, true] {
                        let options = ArtifactOptions { profile, compress };
                        let bytes = fitted.to_bytes(options).unwrap();
                        let restored = <$kind>::from_bytes(&bytes, LoadOptions::default()).unwrap();
                        assert_eq!(restored.params(), fitted.params());
                        assert_eq!(restored.predict_density(&x, &y).unwrap(), expected);
                        assert_eq!(restored.to_bytes(options).unwrap(), bytes);
                    }
                }
            }
        };
    }
    check!(PartitionTree::with_defaults(), PartitionTree);
    let mut forest = PartitionForest::with_defaults();
    forest.n_estimators = 3;
    check!(forest.clone(), PartitionForest);
}

#[test]
fn partition_tree_research_round_trip_preserves_research_diagnostics() {
    let (fitted, query) = fitted_continuous_tree_fixture();
    let before_history = fitted.get_split_history().unwrap().len();

    let bytes = fitted.to_bytes(ArtifactOptions::research()).unwrap();
    let restored = PartitionTree::from_bytes(&bytes, LoadOptions::default()).unwrap();

    assert_eq!(
        probability_bytes(&restored, &query),
        probability_bytes(&fitted, &query)
    );
    assert_eq!(restored.get_split_history().unwrap().len(), before_history);
    assert_eq!(
        ArtifactMetadata::inspect(&bytes).unwrap().profile,
        ArtifactProfile::Research
    );
}

#[test]
fn unfitted_tree_and_forest_round_trip_under_both_profiles_and_can_refit() {
    let (x, y) = continuous_fixture();
    for options in [ArtifactOptions::production(), ArtifactOptions::research()] {
        let configured_tree = PartitionTree::with_defaults();
        let tree_bytes = configured_tree.to_bytes(options).unwrap();
        let mut restored_tree =
            PartitionTree::from_bytes(&tree_bytes, LoadOptions::default()).unwrap();
        assert!(!restored_tree.is_fitted());
        assert_eq!(
            ArtifactMetadata::inspect(&tree_bytes).unwrap().profile,
            options.profile
        );
        assert!(restored_tree.fit(&x, &y, None).unwrap().is_fitted());

        let mut configured_forest = PartitionForest::with_defaults();
        configured_forest.params_mut().n_estimators = 2;
        let forest_bytes = configured_forest.to_bytes(options).unwrap();
        let mut restored_forest =
            PartitionForest::from_bytes(&forest_bytes, LoadOptions::default()).unwrap();
        assert!(!restored_forest.is_fitted());
        assert_eq!(restored_forest.params(), configured_forest.params());
        assert_eq!(
            ArtifactMetadata::inspect(&forest_bytes).unwrap().profile,
            options.profile
        );
        assert!(restored_forest.fit(&x, &y, None).unwrap().is_fitted());
    }
}

#[test]
fn fitted_forest_round_trip_preserves_ordered_member_predictions() {
    let (x, y) = continuous_fixture();
    let mut forest = PartitionForest::with_defaults();
    forest.params_mut().n_estimators = 3;
    forest.params_mut().max_leaves = 3;
    forest.params_mut().row_subsampling_per_tree = Some(0.75);
    forest.params_mut().seed = Some(17);
    forest.params_mut().boundaries_expansion_factor = 0.0;
    let fitted = forest.fit(&x, &y, None).unwrap();
    let before = fitted
        .predict_trees_proba(&x)
        .unwrap()
        .into_iter()
        .map(|member| {
            member
                .into_iter()
                .map(|distribution| {
                    (
                        distribution.total_mass().to_bits(),
                        distribution.pdf_segments(),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let bytes = fitted.to_bytes(ArtifactOptions::production()).unwrap();
    let restored = PartitionForest::from_bytes(&bytes, LoadOptions::default()).unwrap();

    assert_eq!(restored.params(), fitted.params());
    assert_eq!(restored.n_trees(), 3);
    let members = restored.fitted_state().unwrap().members();
    assert!(std::sync::Arc::ptr_eq(
        members[0].predictor().shared_schema(),
        members[1].predictor().shared_schema(),
    ));
    let after = restored
        .predict_trees_proba(&x)
        .unwrap()
        .into_iter()
        .map(|member| {
            member
                .into_iter()
                .map(|distribution| {
                    (
                        distribution.total_mass().to_bits(),
                        distribution.pdf_segments(),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(after, before);
    assert!(matches!(
        restored.research_diagnostics(),
        Err(partition_tree::ResearchDiagnosticsError::ResearchDiagnosticsUnavailable)
    ));
}

#[test]
fn repeated_bytes_are_deterministic_and_compression_can_be_disabled() {
    let (fitted, _) = fitted_continuous_tree_fixture();
    let options = ArtifactOptions {
        profile: ArtifactProfile::Production,
        compress: false,
    };

    let first = fitted.to_bytes(options).unwrap();
    let second = fitted.to_bytes(options).unwrap();

    assert_eq!(first, second);
    assert_eq!(
        ArtifactMetadata::inspect(&first).unwrap().compression,
        Compression::None
    );
}

#[test]
fn typed_loaders_reject_the_other_partition_model_kind() {
    let tree = PartitionTree::with_defaults()
        .to_bytes(ArtifactOptions::production())
        .unwrap();
    let mut forest = PartitionForest::with_defaults()
        .to_bytes(ArtifactOptions::production())
        .unwrap();

    assert!(matches!(
        PartitionForest::from_bytes(&tree, LoadOptions::default()),
        Err(LoadError::WrongModelKind {
            expected: ModelKind::PartitionForest,
            actual: ModelKind::PartitionTree,
        })
    ));
    assert!(matches!(
        PartitionTree::from_bytes(&forest, LoadOptions::default()),
        Err(LoadError::WrongModelKind {
            expected: ModelKind::PartitionTree,
            actual: ModelKind::PartitionForest,
        })
    ));

    *forest.last_mut().unwrap() ^= 1;
    assert!(matches!(
        PartitionTree::from_bytes(&forest, LoadOptions::default()),
        Err(LoadError::WrongModelKind {
            expected: ModelKind::PartitionTree,
            actual: ModelKind::PartitionForest,
        })
    ));
}

#[test]
fn file_round_trip_writes_exact_canonical_bytes() {
    let configured = PartitionTree::with_defaults();
    let expected = configured.to_bytes(ArtifactOptions::production()).unwrap();
    let path = std::env::temp_dir().join(format!(
        "partition-tree-v0-{}-{}.bin",
        std::process::id(),
        expected.len()
    ));

    configured
        .save(&path, ArtifactOptions::production())
        .unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), expected);
    let restored = PartitionTree::load(&path, LoadOptions::default()).unwrap();
    assert_eq!(restored.params(), configured.params());
    std::fs::remove_file(path).unwrap();
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct CustomLoss;

#[typetag::serde]
impl partition_tree::LossFunc for CustomLoss {
    fn cell_loss(
        &self,
        _stats: &partition_tree::CellStats,
        _context: partition_tree::ScoreContext,
    ) -> f64 {
        0.0
    }

    fn clone_box(&self) -> Box<dyn partition_tree::LossFunc> {
        Box::new(self.clone())
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct ObjectiveSpoofingLoss;

#[typetag::serde]
impl partition_tree::LossFunc for ObjectiveSpoofingLoss {
    fn cell_loss(
        &self,
        _stats: &partition_tree::CellStats,
        _context: partition_tree::ScoreContext,
    ) -> f64 {
        123.0
    }

    fn split_objective(&self) -> Option<partition_tree::SplitObjective> {
        Some(partition_tree::SplitObjective::Nll)
    }

    fn clone_box(&self) -> Box<dyn partition_tree::LossFunc> {
        Box::new(self.clone())
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct ZeroSizedTypetagSpoof;

#[typetag::serde(name = "InverseWeightSquaredError")]
impl partition_tree::LossFunc for ZeroSizedTypetagSpoof {
    fn cell_loss(
        &self,
        _stats: &partition_tree::CellStats,
        _context: partition_tree::ScoreContext,
    ) -> f64 {
        -456.0
    }

    fn clone_box(&self) -> Box<dyn partition_tree::LossFunc> {
        Box::new(self.clone())
    }
}

#[test]
fn custom_loss_is_rejected_as_not_representable() {
    let mut model = PartitionTree::with_defaults();
    model.params_mut().loss = Some(Box::new(CustomLoss));

    assert!(matches!(
        model.to_bytes(ArtifactOptions::production()),
        Err(SaveError::NotRepresentable { .. })
    ));
}

#[test]
fn custom_losses_cannot_spoof_builtin_artifact_identity() {
    for loss in [
        Box::new(ObjectiveSpoofingLoss) as Box<dyn partition_tree::LossFunc>,
        Box::new(ZeroSizedTypetagSpoof) as Box<dyn partition_tree::LossFunc>,
    ] {
        let mut model = PartitionTree::with_defaults();
        model.params_mut().loss = Some(loss);

        assert!(matches!(
            model.to_bytes(ArtifactOptions::production()),
            Err(SaveError::NotRepresentable { .. })
        ));
    }
}

#[test]
fn production_loaded_fitted_models_cannot_be_resaved_as_research() {
    let (tree, _) = fitted_continuous_tree_fixture();
    let production_tree = PartitionTree::from_bytes(
        &tree.to_bytes(ArtifactOptions::production()).unwrap(),
        LoadOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        production_tree.to_bytes(ArtifactOptions::research()),
        Err(SaveError::NotRepresentable { .. })
    ));

    let (x, y) = continuous_fixture();
    let mut forest = PartitionForest::with_defaults();
    forest.params_mut().n_estimators = 2;
    forest.params_mut().max_leaves = 3;
    forest.params_mut().boundaries_expansion_factor = 0.0;
    let forest = forest.fit(&x, &y, None).unwrap();
    let production_forest = PartitionForest::from_bytes(
        &forest.to_bytes(ArtifactOptions::production()).unwrap(),
        LoadOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        production_forest.to_bytes(ArtifactOptions::research()),
        Err(SaveError::NotRepresentable { .. })
    ));
}

#[test]
fn inverse_weight_estimators_require_empirical_reference_for_fit_and_persistence() {
    use partition_tree::{InverseWeightSquaredError, ReferenceMeasure};
    let (x, y) = continuous_fixture();
    macro_rules! check {
        ($model:expr) => {{
            let mut model = $model;
            model.params_mut().loss = Some(Box::new(InverseWeightSquaredError));
            let error = model
                .fit(&x, &y, None)
                .err()
                .expect("geometric inverse fit must fail");
            assert!(error.to_string().contains("empirical reference"));
            assert!(model.to_bytes(ArtifactOptions::production()).is_err());
            model.params_mut().reference_measure = ReferenceMeasure::Empirical;
            let fitted = model.fit(&x, &y, None).unwrap();
            assert!(fitted.to_bytes(ArtifactOptions::production()).is_ok());
        }};
    }
    check!(PartitionTree::with_defaults());
    check!(PartitionForest::with_defaults());
}

#[test]
fn every_builtin_loss_configuration_round_trips_exactly() {
    let losses: Vec<Box<dyn partition_tree::LossFunc>> = vec![
        Box::new(partition_tree::InverseWeightSquaredError),
        Box::new(partition_tree::SplitObjective::Nll),
        Box::new(partition_tree::SplitObjective::Mise),
        Box::new(partition_tree::SplitObjective::SkewKl { weight: 0.375 }),
        Box::new(partition_tree::SplitObjective::JensenShannon),
        Box::new(partition_tree::SplitObjective::Hellinger),
    ];

    for loss in losses {
        let mut model = PartitionTree::with_defaults();
        model.params_mut().reference_measure = partition_tree::ReferenceMeasure::Empirical;
        model.params_mut().loss = Some(loss);
        let bytes = model.to_bytes(ArtifactOptions::production()).unwrap();
        let restored = PartitionTree::from_bytes(&bytes, LoadOptions::default()).unwrap();
        assert_eq!(restored.params(), model.params());
    }
}

#[test]
fn corrupt_truncated_future_and_size_limited_bytes_fail_without_unwinding() {
    let bytes = PartitionTree::with_defaults()
        .to_bytes(ArtifactOptions::production())
        .unwrap();
    let mut corrupt = bytes.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    let truncated = &bytes[..bytes.len() - 1];
    let mut future = bytes.clone();
    future[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    let limited = LoadOptions {
        max_encoded_bytes: 1,
        ..LoadOptions::default()
    };

    for result in [
        std::panic::catch_unwind(|| PartitionTree::from_bytes(&corrupt, LoadOptions::default())),
        std::panic::catch_unwind(|| PartitionTree::from_bytes(truncated, LoadOptions::default())),
        std::panic::catch_unwind(|| PartitionTree::from_bytes(&future, LoadOptions::default())),
        std::panic::catch_unwind(|| PartitionTree::from_bytes(&bytes, limited)),
    ] {
        assert!(matches!(result, Ok(Err(_))));
    }
}

#[test]
fn parameter_maps_are_canonical_independent_of_hashmap_insertion_order() {
    let mut first = PartitionTree::with_defaults();
    first.params_mut().dtype_overrides = HashMap::from([
        ("z".to_string(), partition_tree::LogicalDType::Integer),
        ("a".to_string(), partition_tree::LogicalDType::Continuous),
    ]);
    let mut second = PartitionTree::with_defaults();
    second.params_mut().dtype_overrides = HashMap::from([
        ("a".to_string(), partition_tree::LogicalDType::Continuous),
        ("z".to_string(), partition_tree::LogicalDType::Integer),
    ]);

    assert_eq!(
        first.to_bytes(ArtifactOptions::production()).unwrap(),
        second.to_bytes(ArtifactOptions::production()).unwrap()
    );
}

#[test]
fn all_tree_and_forest_parameters_round_trip_exactly() {
    let quantized = partition_tree::LogicalDType::quantized_continuous(0.25).unwrap();
    let mut tree = PartitionTree::with_defaults();
    {
        let params = tree.params_mut();
        params.max_x_splits = Some(2);
        params.max_y_splits = Some(0);
        params.n_jobs = partition_tree::parallelism::WorkerBudget::new(Some(-1)).unwrap();
        params.max_leaves = 19;
        params.boundaries_expansion_factor = 0.25;
        params.min_samples_xy = 0.5;
        params.min_samples_x = 0.75;
        params.min_samples_y = 1.25;
        params.min_gain = -0.125;
        params.min_volume_fraction = 0.2;
        params.max_depth = 7;
        params.min_samples_split = 3.5;
        params.row_subsampling_per_tree = Some(0.8);
        params.row_subsampling_per_tree_with_replacement = false;
        params.col_subsample_per_node = Some(0.5);
        params.max_candidate_split_points = Some(23);
        params.x_split_backend = partition_tree::XSplitBackend::Histogram;
        params.x_max_bins = 17;
        params.reference_measure = partition_tree::ReferenceMeasure::Empirical;
        params.loss = Some(Box::new(partition_tree::SplitObjective::Nll));
        params.seed = Some(u64::MAX - 2);
        params.dtype_overrides = HashMap::from([("q".to_string(), quantized)]);
    }
    let restored_tree = PartitionTree::from_bytes(
        &tree.to_bytes(ArtifactOptions::production()).unwrap(),
        LoadOptions::default(),
    )
    .unwrap();
    assert_eq!(restored_tree.params(), tree.params());

    let mut forest = PartitionForest::with_defaults();
    {
        let params = forest.params_mut();
        params.n_estimators = 7;
        params.max_x_splits = Some(2);
        params.max_y_splits = Some(0);
        params.n_jobs = partition_tree::parallelism::WorkerBudget::new(Some(-1)).unwrap();
        params.max_leaves = 11;
        params.boundaries_expansion_factor = 0.3;
        params.min_samples_xy = 0.25;
        params.min_samples_x = 0.5;
        params.min_samples_y = 0.75;
        params.min_gain = -0.25;
        params.min_volume_fraction = 0.1;
        params.max_depth = 9;
        params.min_samples_split = 4.0;
        params.loss = Some(Box::new(partition_tree::SplitObjective::SkewKl {
            weight: 0.4,
        }));
        params.seed = Some(12345);
        params.row_subsampling_per_tree = Some(0.7);
        params.row_subsampling_per_tree_with_replacement = false;
        params.col_subsample_per_node = Some(0.6);
        params.max_candidate_split_points = Some(31);
        params.x_split_backend = partition_tree::XSplitBackend::Histogram;
        params.x_max_bins = 29;
        params.dtype_overrides = HashMap::from([("q".to_string(), quantized)]);
    }
    let restored_forest = PartitionForest::from_bytes(
        &forest.to_bytes(ArtifactOptions::production()).unwrap(),
        LoadOptions::default(),
    )
    .unwrap();
    assert_eq!(restored_forest.params(), forest.params());
}

#[test]
fn integer_quantized_and_multitarget_predictions_survive_reordered_queries() {
    let x = PTFrame::from_columns([
        (
            "q",
            Arc::new(Float64Array::from(vec![
                0.0_f64, 0.25, 0.5, 0.75, 1.0, 1.25,
            ])) as ArrayRef,
        ),
        (
            "i",
            Arc::new(Int64Array::from(vec![0_i64, 0, 1, 1, 2, 2])) as ArrayRef,
        ),
    ])
    .unwrap();
    let y = PTFrame::from_columns([
        (
            "yi",
            Arc::new(Int64Array::from(vec![0_i64, 0, 1, 1, 2, 2])) as ArrayRef,
        ),
        (
            "yq",
            Arc::new(Float64Array::from(vec![0.0_f64, 0.0, 0.5, 0.5, 1.0, 1.0])) as ArrayRef,
        ),
    ])
    .unwrap();
    let mut model = PartitionTree::with_defaults();
    model.params_mut().max_leaves = 5;
    model.params_mut().boundaries_expansion_factor = 0.0;
    model.params_mut().dtype_overrides = HashMap::from([
        (
            "q".to_string(),
            partition_tree::LogicalDType::quantized_continuous(0.25).unwrap(),
        ),
        (
            target_name("yq"),
            partition_tree::LogicalDType::quantized_continuous(0.5).unwrap(),
        ),
    ]);
    let fitted = model.fit(&x, &y, None).unwrap();
    let reordered = PTFrame::from_columns([
        ("i", Arc::new(Int64Array::from(vec![0_i64, 2])) as ArrayRef),
        (
            "q",
            Arc::new(Float64Array::from(vec![0.0_f64, 1.25])) as ArrayRef,
        ),
    ])
    .unwrap();
    let before = fitted.predict(&reordered).unwrap();
    let restored = PartitionTree::from_bytes(
        &fitted.to_bytes(ArtifactOptions::production()).unwrap(),
        LoadOptions::default(),
    )
    .unwrap();

    assert_eq!(restored.predict(&reordered).unwrap(), before);
    assert_eq!(
        restored.apply_x(&reordered).unwrap(),
        fitted.apply_x(&reordered).unwrap()
    );
}

#[test]
fn categorical_labels_nulls_and_missing_query_columns_round_trip() {
    let x = PTFrame::from_columns([
        (
            "group",
            Arc::new(StringArray::from(vec![
                Some("red"),
                Some("blue"),
                None,
                Some("green"),
                Some("red"),
                Some("green"),
            ])) as ArrayRef,
        ),
        (
            "unused",
            Arc::new(Float64Array::from(vec![0., 1., 2., 3., 4., 5.])) as ArrayRef,
        ),
    ])
    .unwrap();
    let y = PTFrame::from_columns([(
        "label",
        Arc::new(StringArray::from(vec![
            Some("low"),
            Some("high"),
            Some("low"),
            Some("high"),
            None,
            Some("low"),
        ])) as ArrayRef,
    )])
    .unwrap();
    let mut model = PartitionTree::with_defaults();
    model.params_mut().max_leaves = 5;
    model.params_mut().reference_measure = partition_tree::ReferenceMeasure::Empirical;
    model.params_mut().loss = Some(Box::new(partition_tree::SplitObjective::Nll));
    let fitted = model.fit(&x, &y, None).unwrap();
    let partial = PTFrame::from_columns([(
        "group",
        Arc::new(StringArray::from(vec![Some("green"), None, Some("red")])) as ArrayRef,
    )])
    .unwrap();
    let over = ["unused".into()];
    let outcomes = y.slice(0, 3);
    let probabilities = |model: &PartitionTree| {
        model
            .predict_marginal(&partial, &over)
            .unwrap()
            .probability_mass(&outcomes)
            .unwrap()
    };
    let before = probabilities(&fitted);
    let before_apply = fitted.apply_x(&partial).unwrap();
    let restored = PartitionTree::from_bytes(
        &fitted.to_bytes(ArtifactOptions::production()).unwrap(),
        LoadOptions::default(),
    )
    .unwrap();

    assert_eq!(probabilities(&restored), before);
    assert_eq!(restored.apply_x(&partial).unwrap(), before_apply);
}

#[test]
fn fitted_forest_research_profile_retains_every_members_history() {
    let (x, y) = continuous_fixture();
    let mut forest = PartitionForest::with_defaults();
    forest.params_mut().n_estimators = 3;
    forest.params_mut().max_leaves = 3;
    forest.params_mut().boundaries_expansion_factor = 0.0;
    let fitted = forest.fit(&x, &y, None).unwrap();
    let before = fitted
        .research_diagnostics()
        .unwrap()
        .into_iter()
        .map(|diagnostics| diagnostics.split_history().len())
        .collect::<Vec<_>>();
    let restored = PartitionForest::from_bytes(
        &fitted.to_bytes(ArtifactOptions::research()).unwrap(),
        LoadOptions::default(),
    )
    .unwrap();

    assert_eq!(
        restored
            .research_diagnostics()
            .unwrap()
            .into_iter()
            .map(|diagnostics| diagnostics.split_history().len())
            .collect::<Vec<_>>(),
        before
    );
}

#[test]
fn every_public_load_budget_is_enforced() {
    let (tree, _) = fitted_continuous_tree_fixture();
    let tree_bytes = tree.to_bytes(ArtifactOptions::production()).unwrap();
    let (x, y) = continuous_fixture();
    let mut forest = PartitionForest::with_defaults();
    forest.params_mut().n_estimators = 3;
    forest.params_mut().max_leaves = 3;
    forest.params_mut().boundaries_expansion_factor = 0.0;
    let forest_bytes = forest
        .fit(&x, &y, None)
        .unwrap()
        .to_bytes(ArtifactOptions::production())
        .unwrap();

    let cases = [
        LoadOptions {
            max_nodes: 0,
            ..LoadOptions::default()
        },
        LoadOptions {
            max_collection_items: 0,
            ..LoadOptions::default()
        },
        LoadOptions {
            max_allocated_bytes: 0,
            ..LoadOptions::default()
        },
        LoadOptions {
            max_decoded_bytes: 1,
            ..LoadOptions::default()
        },
    ];
    for options in cases {
        assert!(matches!(
            PartitionTree::from_bytes(&tree_bytes, options),
            Err(LoadError::SizeLimitExceeded { .. })
        ));
    }
    assert!(matches!(
        PartitionForest::from_bytes(
            &forest_bytes,
            LoadOptions {
                max_members: 2,
                ..LoadOptions::default()
            }
        ),
        Err(LoadError::SizeLimitExceeded {
            limit: 2,
            actual: 3
        })
    ));
}

const PARTITION_TREE_FIXTURE: &[u8] = include_bytes!("data/artifact/partition_tree.bin");
const PARTITION_FOREST_FIXTURE: &[u8] = include_bytes!("data/artifact/partition_forest.bin");

fn continuous_probability_snapshot(
    model: &PartitionTree,
    query: &PTFrame,
) -> Vec<(u64, Vec<(u64, u64, u64)>)> {
    model
        .predict_proba(query)
        .unwrap()
        .into_iter()
        .map(|distribution| {
            (
                distribution.total_mass().to_bits(),
                distribution
                    .pdf_segments()
                    .into_iter()
                    .map(|(density, low, high)| (density.to_bits(), low.to_bits(), high.to_bits()))
                    .collect(),
            )
        })
        .collect()
}

fn categorical_probability_snapshot(
    model: &PartitionForest,
    query: &PTFrame,
) -> Vec<(Vec<String>, Vec<u64>)> {
    model
        .predict_proba(query)
        .unwrap()
        .into_iter()
        .map(|distribution| {
            let names = distribution
                .categorical_domain_names(&target_name("class"))
                .unwrap();
            let probabilities = distribution
                .category_probabilities()
                .remove(&target_name("class"))
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect();
            (names, probabilities)
        })
        .collect()
}

fn leaf_snapshot(model: &PartitionTree) -> Vec<(usize, usize, u64, u64, u64, u64, u64)> {
    model
        .leaves_info()
        .unwrap()
        .into_iter()
        .map(|leaf| {
            (
                leaf.index,
                leaf.depth,
                leaf.w_xy.to_bits(),
                leaf.w_x.to_bits(),
                leaf.w_y.to_bits(),
                leaf.conditional_density.to_bits(),
                leaf.target_volume.to_bits(),
            )
        })
        .collect()
}

fn forest_leaf_snapshots(
    model: &PartitionForest,
) -> Vec<Vec<(usize, usize, u64, u64, u64, u64, u64)>> {
    model
        .fitted_state()
        .unwrap()
        .members()
        .iter()
        .map(|member| {
            member
                .predictor()
                .leaf_info()
                .unwrap()
                .into_iter()
                .map(|leaf| {
                    (
                        leaf.index,
                        leaf.depth,
                        leaf.w_xy.to_bits(),
                        leaf.w_x.to_bits(),
                        leaf.w_y.to_bits(),
                        leaf.conditional_density.to_bits(),
                        leaf.target_volume.to_bits(),
                    )
                })
                .collect()
        })
        .collect()
}

fn compact_leaf_mapping(model: &PartitionTree) -> Vec<(usize, u32)> {
    model
        .fitted_state()
        .unwrap()
        .predictor()
        .tree()
        .nodes()
        .iter()
        .enumerate()
        .filter_map(|(node_id, node)| match node {
            partition_tree::predict::CompactNode::Leaf { payload } => Some((node_id, *payload)),
            partition_tree::predict::CompactNode::Split { .. } => None,
        })
        .collect()
}

fn forest_compact_leaf_mappings(model: &PartitionForest) -> Vec<Vec<(usize, u32)>> {
    model
        .fitted_state()
        .unwrap()
        .members()
        .iter()
        .map(|member| {
            member
                .predictor()
                .tree()
                .nodes()
                .iter()
                .enumerate()
                .filter_map(|(node_id, node)| match node {
                    partition_tree::predict::CompactNode::Leaf { payload } => {
                        Some((node_id, *payload))
                    }
                    partition_tree::predict::CompactNode::Split { .. } => None,
                })
                .collect()
        })
        .collect()
}

fn assert_released_tree_params(model: &PartitionTree) {
    let params = model.params();
    assert_eq!(params.max_leaves, 3);
    assert_eq!(
        params.boundaries_expansion_factor.to_bits(),
        0.1_f64.to_bits()
    );
    assert_eq!(params.min_samples_xy.to_bits(), 1.0_f64.to_bits());
    assert_eq!(params.min_samples_x.to_bits(), 1.0_f64.to_bits());
    assert_eq!(params.min_samples_y.to_bits(), 1.0_f64.to_bits());
    assert_eq!(params.min_gain.to_bits(), 0);
    assert_eq!(params.min_volume_fraction.to_bits(), 0);
    assert_eq!(params.max_depth, usize::MAX);
    assert_eq!(params.min_samples_split.to_bits(), 2.0_f64.to_bits());
    assert_eq!(params.row_subsampling_per_tree, None);
    assert!(params.row_subsampling_per_tree_with_replacement);
    assert_eq!(params.col_subsample_per_node, None);
    assert_eq!(params.max_candidate_split_points, None);
    assert_eq!(params.x_split_backend, partition_tree::XSplitBackend::Exact);
    assert_eq!(params.x_max_bins, 256);
    assert_nll(&params.loss);
    assert_eq!(params.seed, Some(7));
    assert!(params.dtype_overrides.is_empty());
}

fn assert_released_forest_params(model: &PartitionForest) {
    let params = model.params();
    assert_eq!(params.n_estimators, 3);
    assert_eq!(params.max_leaves, 5);
    assert_eq!(
        params.boundaries_expansion_factor.to_bits(),
        0.1_f64.to_bits()
    );
    assert_eq!(params.min_samples_xy.to_bits(), 0);
    assert_eq!(params.min_samples_x.to_bits(), 0);
    assert_eq!(params.min_samples_y.to_bits(), 0);
    assert_eq!(params.min_gain.to_bits(), 0);
    assert_eq!(params.min_volume_fraction.to_bits(), 0);
    assert_eq!(params.max_depth, 4);
    assert_eq!(params.min_samples_split.to_bits(), 0);
    assert_nll(&params.loss);
    assert_eq!(params.seed, Some(19));
    assert_eq!(params.row_subsampling_per_tree, Some(0.75));
    assert!(params.row_subsampling_per_tree_with_replacement);
    assert_eq!(params.col_subsample_per_node, None);
    assert_eq!(params.max_candidate_split_points, None);
    assert_eq!(params.x_split_backend, partition_tree::XSplitBackend::Exact);
    assert_eq!(params.x_max_bins, 256);
    assert!(params.dtype_overrides.is_empty());
}

#[test]
fn partition_tree_fixture_preserves_predictions_and_metadata() {
    let restored =
        PartitionTree::from_bytes(PARTITION_TREE_FIXTURE, LoadOptions::default()).unwrap();
    let metadata = ArtifactMetadata::inspect(PARTITION_TREE_FIXTURE).unwrap();
    assert_eq!(
        restored
            .to_bytes(ArtifactOptions::production())
            .unwrap()
            .as_slice(),
        PARTITION_TREE_FIXTURE
    );
    let query = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(vec![0.5_f64, 2.5])) as ArrayRef,
    )])
    .unwrap();
    let target_query = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(vec![0.0_f64, 1.0])) as ArrayRef,
    )])
    .unwrap();

    assert_eq!(PARTITION_TREE_FIXTURE.len(), 290);
    assert_eq!(metadata.model_kind, ModelKind::PartitionTree);
    assert_eq!(metadata.model_schema_version, 5);
    assert_eq!(metadata.encoding, Encoding::Bincode1FixintLittleEndian);
    assert_eq!(metadata.profile, ArtifactProfile::Production);
    assert_eq!(metadata.compression, Compression::Zstd3);
    assert_eq!(metadata.encoded_len, 250);
    assert_eq!(metadata.decoded_len, 758);
    assert_eq!(metadata.checksum, 0xfc18cef0);
    assert_released_tree_params(&restored);
    assert_eq!(
        restored
            .predict(&query)
            .unwrap()
            .batch()
            .column_by_name("y")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .iter()
            .flatten()
            .map(f64::to_bits)
            .collect::<Vec<_>>(),
        vec![4_603_174_215_131_657_667; 2]
    );
    assert_eq!(
        continuous_probability_snapshot(&restored, &query),
        vec![
            (
                4_605_681_218_924_227_242,
                vec![
                    (
                        4_604_725_909_912_360_774,
                        13_810_738_617_294_363_040,
                        4_602_678_819_172_646_912,
                    ),
                    (
                        4_607_591_836_947_960_181,
                        4_602_678_819_172_646_912,
                        4_607_407_598_781_385_933,
                    ),
                ],
            );
            2
        ]
    );
    assert_eq!(restored.apply_x(&query).unwrap(), vec![vec![4, 2]; 2]);
    let restored_joint = restored.apply_xy(&query, &target_query).unwrap();
    assert_eq!(restored_joint, vec![vec![4], vec![2]]);
    assert_eq!(
        restored.feature_importances(false).unwrap()["x"].to_bits(),
        4_589_846_840_160_344_976
    );
    assert_eq!(
        leaf_snapshot(&restored),
        vec![
            (
                2,
                1,
                4_611_686_018_427_387_904,
                4_616_189_618_054_758_400,
                4_611_686_018_427_387_904,
                4_606_363_582_504_131_863,
                4_603_129_179_135_383_962,
            ),
            (
                3,
                2,
                4_607_182_418_800_017_408,
                4_607_182_418_800_017_408,
                4_611_686_018_427_387_904,
                4_610_867_182_131_502_359,
                4_603_129_179_135_383_962,
            ),
            (
                4,
                2,
                4_607_182_418_800_017_408,
                4_613_937_818_241_073_152,
                4_611_686_018_427_387_904,
                4_603_634_128_184_513_380,
                4_603_129_179_135_383_962,
            ),
        ]
    );
    assert_eq!(
        compact_leaf_mapping(&restored),
        vec![(2, 0), (3, 1), (4, 2)]
    );
    assert!(matches!(
        restored.get_split_history(),
        Err(partition_tree::ResearchDiagnosticsError::ResearchDiagnosticsUnavailable)
    ));
}

#[test]
fn partition_forest_fixture_preserves_predictions_and_metadata() {
    let restored =
        PartitionForest::from_bytes(PARTITION_FOREST_FIXTURE, LoadOptions::default()).unwrap();
    let metadata = ArtifactMetadata::inspect(PARTITION_FOREST_FIXTURE).unwrap();
    assert_eq!(
        restored
            .to_bytes(ArtifactOptions::production())
            .unwrap()
            .as_slice(),
        PARTITION_FOREST_FIXTURE
    );
    let query = PTFrame::from_columns([(
        "x",
        Arc::new(Float64Array::from(vec![-0.1_f64, 0.25, 2.25, 3.0])) as ArrayRef,
    )])
    .unwrap();
    let target_query = PTFrame::from_columns([(
        "class",
        Arc::new(StringArray::from(vec!["red", "red", "blue", "blue"])) as ArrayRef,
    )])
    .unwrap();
    assert_eq!(PARTITION_FOREST_FIXTURE.len(), 506);
    assert_eq!(metadata.model_kind, ModelKind::PartitionForest);
    assert_eq!(metadata.model_schema_version, 5);
    assert_eq!(metadata.encoding, Encoding::Bincode1FixintLittleEndian);
    assert_eq!(metadata.profile, ArtifactProfile::Production);
    assert_eq!(metadata.compression, Compression::Zstd3);
    assert_eq!(metadata.encoded_len, 466);
    assert_eq!(metadata.decoded_len, 2539);
    assert_eq!(metadata.checksum, 0x875b26b0);
    assert_released_forest_params(&restored);
    assert_eq!(
        restored
            .predict(&query)
            .unwrap()
            .batch()
            .column_by_name("class")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .iter()
            .flatten()
            .collect::<Vec<_>>(),
        vec!["red", "red", "blue", "blue"]
    );
    assert_eq!(
        categorical_probability_snapshot(&restored, &query),
        vec![
            (
                vec!["blue".to_owned(), "red".to_owned()],
                vec![0, 4_607_182_418_800_017_408],
            ),
            (
                vec!["blue".to_owned(), "red".to_owned()],
                vec![0, 4_607_182_418_800_017_408],
            ),
            (
                vec!["blue".to_owned(), "red".to_owned()],
                vec![4_607_182_418_800_017_408, 0],
            ),
            (
                vec!["blue".to_owned(), "red".to_owned()],
                vec![4_607_182_418_800_017_408, 0],
            ),
        ]
    );
    assert_eq!(
        restored.apply_x(&query).unwrap(),
        vec![vec![vec![7, 5], vec![8, 5], vec![4, 6], vec![4, 6]]; 3]
    );
    let restored_joint = restored.apply_xy(&query, &target_query).unwrap();
    assert_eq!(
        restored_joint,
        vec![
            vec![vec![5], vec![5], vec![4], vec![4]],
            vec![vec![7], vec![8], vec![6], vec![6]],
            vec![vec![5], vec![5], vec![4], vec![4]],
        ]
    );
    let importances = restored.feature_importances(false).unwrap();
    assert_eq!(
        importances[&target_name("class")].to_bits(),
        4_587_619_238_163_867_296
    );
    assert_eq!(importances["x"].to_bits(), 4_609_469_472_751_580_664);
    assert_eq!(
        restored
            .fitted_state()
            .unwrap()
            .members()
            .iter()
            .map(|member| member
                .diagnostics()
                .feature_importances
                .raw()
                .iter()
                .map(|(axis, gain)| (*axis, gain.to_bits()))
                .collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        vec![
            vec![
                (0, 4_602_815_919_395_848_747),
                (1, 4_571_998_659_024_299_008)
            ],
            vec![
                (0, 4_602_815_919_395_848_747),
                (1, 4_571_998_659_024_299_008)
            ],
            vec![
                (0, 4_602_271_434_831_351_602),
                (1, 4_586_282_078_946_213_280)
            ],
        ]
    );
    assert_eq!(
        forest_leaf_snapshots(&restored),
        vec![
            vec![
                (
                    4,
                    2,
                    4_616_189_618_054_758_400,
                    4_616_189_618_054_758_400,
                    4_616_189_618_054_758_400,
                    4_607_182_418_800_017_408,
                    4_607_182_418_800_017_408
                ),
                (
                    5,
                    2,
                    4_617_315_517_961_601_024,
                    4_617_315_517_961_601_024,
                    4_617_315_517_961_601_024,
                    4_607_182_418_800_017_408,
                    4_607_182_418_800_017_408
                ),
                (
                    6,
                    2,
                    0,
                    4_616_189_618_054_758_400,
                    4_617_315_517_961_601_024,
                    0,
                    4_607_182_418_800_017_408
                ),
                (
                    7,
                    3,
                    0,
                    4_613_937_818_241_073_152,
                    4_616_189_618_054_758_400,
                    0,
                    4_607_182_418_800_017_408
                ),
                (
                    8,
                    3,
                    0,
                    4_611_686_018_427_387_904,
                    4_616_189_618_054_758_400,
                    0,
                    4_607_182_418_800_017_408
                ),
            ],
            vec![
                (
                    4,
                    2,
                    0,
                    4_617_315_517_961_601_024,
                    4_616_189_618_054_758_400,
                    0,
                    4_607_182_418_800_017_408
                ),
                (
                    5,
                    2,
                    0,
                    4_616_189_618_054_758_400,
                    4_617_315_517_961_601_024,
                    0,
                    4_607_182_418_800_017_408
                ),
                (
                    6,
                    2,
                    4_617_315_517_961_601_024,
                    4_617_315_517_961_601_024,
                    4_617_315_517_961_601_024,
                    4_607_182_418_800_017_408,
                    4_607_182_418_800_017_408
                ),
                (
                    7,
                    3,
                    4_607_182_418_800_017_408,
                    4_607_182_418_800_017_408,
                    4_616_189_618_054_758_400,
                    4_607_182_418_800_017_408,
                    4_607_182_418_800_017_408
                ),
                (
                    8,
                    3,
                    4_613_937_818_241_073_152,
                    4_613_937_818_241_073_152,
                    4_616_189_618_054_758_400,
                    4_607_182_418_800_017_408,
                    4_607_182_418_800_017_408
                ),
            ],
            vec![
                (
                    4,
                    2,
                    4_613_937_818_241_073_152,
                    4_613_937_818_241_073_152,
                    4_613_937_818_241_073_152,
                    4_607_182_418_800_017_408,
                    4_607_182_418_800_017_408
                ),
                (
                    5,
                    2,
                    4_618_441_417_868_443_648,
                    4_618_441_417_868_443_648,
                    4_618_441_417_868_443_648,
                    4_607_182_418_800_017_408,
                    4_607_182_418_800_017_408
                ),
                (
                    6,
                    2,
                    0,
                    4_613_937_818_241_073_152,
                    4_618_441_417_868_443_648,
                    0,
                    4_607_182_418_800_017_408
                ),
                (
                    7,
                    3,
                    0,
                    4_611_686_018_427_387_904,
                    4_613_937_818_241_073_152,
                    0,
                    4_607_182_418_800_017_408
                ),
                (
                    8,
                    3,
                    0,
                    4_616_189_618_054_758_400,
                    4_613_937_818_241_073_152,
                    0,
                    4_607_182_418_800_017_408
                ),
            ],
        ]
    );
    assert_eq!(
        forest_compact_leaf_mappings(&restored),
        vec![vec![(4, 0), (5, 1), (6, 2), (7, 3), (8, 4)]; 3]
    );
    assert!(matches!(
        restored.research_diagnostics(),
        Err(partition_tree::ResearchDiagnosticsError::ResearchDiagnosticsUnavailable)
    ));
}
