//! Immutable Partition Forest artifact schema.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{
    PartitionForest,
    artifact::{
        ArtifactOptions, ArtifactProfile, LoadError, LoadOptions, ModelKind, SaveError,
        model::{
            ModelPersistence, ProvenanceV0, invalid_artifact, profile_id, validate_payload_profile,
        },
        partition_options::{self, FitOptions},
        tree::v0::{
            DTypeOverrideV0, LossSpecV0, PartitionTreeMemberV0, PredictionSchemaV0,
            XSplitBackendV0, dtype_overrides_from_runtime, dtype_overrides_into_runtime,
            validate_partition_float_params,
        },
        wire::{LoadBudget, WireVec},
    },
    estimators::{PartitionForestFittedState, PartitionForestParams},
    validate_max_bins,
};

const PAYLOAD_VERSION: u32 = 0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PartitionForestParamsV0 {
    n_estimators: u64,
    max_leaves: u64,
    boundaries_expansion_factor: f64,
    min_samples_xy: f64,
    min_samples_x: f64,
    min_samples_y: f64,
    min_gain: f64,
    min_volume_fraction: f64,
    max_depth: u64,
    min_samples_split: f64,
    loss: LossSpecV0,
    seed: Option<u64>,
    row_subsampling_per_tree: Option<f64>,
    row_subsampling_per_tree_with_replacement: bool,
    col_subsample_per_node: Option<f64>,
    max_candidate_split_points: Option<u64>,
    x_split_backend: XSplitBackendV0,
    x_max_bins: u64,
    dtype_overrides: WireVec<DTypeOverrideV0>,
}

impl PartitionForestParamsV0 {
    fn try_from_runtime(params: &PartitionForestParams) -> Result<Self, SaveError> {
        validate_partition_float_params(
            params.boundaries_expansion_factor,
            params.min_samples_xy,
            params.min_samples_x,
            params.min_samples_y,
            params.min_gain,
            params.min_volume_fraction,
            params.min_samples_split,
            params.row_subsampling_per_tree,
            params.col_subsample_per_node,
        )
        .map_err(SaveError::not_representable)?;
        validate_max_bins("x_max_bins", params.x_max_bins).map_err(SaveError::not_representable)?;
        if params.max_candidate_split_points == Some(0) {
            return Err(SaveError::not_representable(
                "max_candidate_split_points must be positive when present",
            ));
        }
        Ok(Self {
            n_estimators: u64::try_from(params.n_estimators)
                .map_err(SaveError::not_representable)?,
            max_leaves: u64::try_from(params.max_leaves).map_err(SaveError::not_representable)?,
            boundaries_expansion_factor: params.boundaries_expansion_factor,
            min_samples_xy: params.min_samples_xy,
            min_samples_x: params.min_samples_x,
            min_samples_y: params.min_samples_y,
            min_gain: params.min_gain,
            min_volume_fraction: params.min_volume_fraction,
            max_depth: u64::try_from(params.max_depth).map_err(SaveError::not_representable)?,
            min_samples_split: params.min_samples_split,
            loss: LossSpecV0::try_from_runtime(partition_options::base_loss(
                params.loss.as_deref(),
            ))?,
            seed: params.seed.map(u64::try_from).transpose().map_err(|_| {
                SaveError::not_representable("forest seed cannot be represented as u64")
            })?,
            row_subsampling_per_tree: params.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: params
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: params.col_subsample_per_node,
            max_candidate_split_points: params
                .max_candidate_split_points
                .map(u64::try_from)
                .transpose()
                .map_err(SaveError::not_representable)?,
            x_split_backend: params.x_split_backend.into(),
            x_max_bins: u64::try_from(params.x_max_bins).map_err(SaveError::not_representable)?,
            dtype_overrides: dtype_overrides_from_runtime(&params.dtype_overrides)?,
        })
    }

    fn into_runtime(
        self,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionForestParams, LoadError> {
        validate_partition_float_params(
            self.boundaries_expansion_factor,
            self.min_samples_xy,
            self.min_samples_x,
            self.min_samples_y,
            self.min_gain,
            self.min_volume_fraction,
            self.min_samples_split,
            self.row_subsampling_per_tree,
            self.col_subsample_per_node,
        )
        .map_err(|reason| invalid_artifact("params", reason))?;
        let x_max_bins = checked_usize(self.x_max_bins, "params.x_max_bins")?;
        validate_max_bins("x_max_bins", x_max_bins)
            .map_err(|reason| invalid_artifact("params.x_max_bins", reason))?;
        let max_candidate_split_points = self
            .max_candidate_split_points
            .map(|value| checked_usize(value, "params.max_candidate_split_points"))
            .transpose()?;
        if max_candidate_split_points == Some(0) {
            return Err(invalid_artifact(
                "params.max_candidate_split_points",
                "value must be positive when present",
            ));
        }
        Ok(PartitionForestParams {
            split_selection: Default::default(),
            reference_measure: Default::default(),
            max_x_splits: None,
            max_y_splits: None,
            n_jobs: Default::default(),
            n_estimators: checked_usize(self.n_estimators, "params.n_estimators")?,
            max_leaves: checked_usize(self.max_leaves, "params.max_leaves")?,
            boundaries_expansion_factor: self.boundaries_expansion_factor,
            min_samples_xy: self.min_samples_xy,
            min_samples_x: self.min_samples_x,
            min_samples_y: self.min_samples_y,
            min_gain: self.min_gain,
            min_volume_fraction: self.min_volume_fraction,
            max_depth: checked_usize(self.max_depth, "params.max_depth")?,
            min_samples_split: self.min_samples_split,
            loss: self.loss.into_runtime(budget)?,
            seed: self
                .seed
                .map(|value| checked_usize(value, "params.seed"))
                .transpose()?,
            row_subsampling_per_tree: self.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: self
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: self.col_subsample_per_node,
            max_candidate_split_points,
            x_split_backend: self.x_split_backend.into(),
            x_max_bins,
            dtype_overrides: dtype_overrides_into_runtime(self.dtype_overrides, options, budget)?,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FittedForestV0 {
    schema: PredictionSchemaV0,
    members: WireVec<PartitionTreeMemberV0>,
}

impl FittedForestV0 {
    fn try_from_runtime(
        state: &PartitionForestFittedState,
        include_research: bool,
    ) -> Result<Self, SaveError> {
        let mut members = Vec::new();
        members
            .try_reserve_exact(state.members().len())
            .map_err(|_| {
                SaveError::not_representable("unable to allocate forest artifact members")
            })?;
        for member in state.members() {
            members.push(PartitionTreeMemberV0::try_from_runtime(
                member,
                include_research,
            )?);
        }
        Ok(Self {
            schema: PredictionSchemaV0::try_from_runtime(state.schema())?,
            members: members.into(),
        })
    }

    fn preflight(&self, include_research: bool, options: &LoadOptions) -> Result<(), LoadError> {
        let member_count = u64::try_from(self.members.len()).unwrap_or(u64::MAX);
        if member_count > u64::from(options.max_members) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_members),
                actual: member_count,
            });
        }
        if self.members.is_empty() {
            return Err(invalid_artifact(
                "forest.members",
                "a fitted forest must contain at least one member",
            ));
        }
        let total_nodes =
            self.members
                .iter()
                .enumerate()
                .try_fold(0_u64, |total, (index, member)| {
                    let member_nodes = member.preflight(
                        include_research,
                        options,
                        &format!("forest.members[{index}]"),
                    )?;
                    total.checked_add(member_nodes).ok_or_else(|| {
                        invalid_artifact("forest.members", "total node count overflows u64")
                    })
                })?;
        if total_nodes > u64::from(options.max_nodes) {
            return Err(LoadError::SizeLimitExceeded {
                limit: u64::from(options.max_nodes),
                actual: total_nodes,
            });
        }
        Ok(())
    }

    fn into_runtime(
        self,
        include_research: bool,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionForestFittedState, LoadError> {
        self.preflight(include_research, options)?;
        let schema_value = self.schema.into_runtime_with_budget(options, budget)?;
        budget.charge_arc::<crate::predict::PredictionSchema>()?;
        let schema = Arc::new(schema_value);
        budget.charge_items::<crate::PartitionTreeFittedState>(self.members.len())?;
        let mut members = Vec::new();
        members.try_reserve_exact(self.members.len()).map_err(|_| {
            invalid_artifact("forest.members", "unable to allocate runtime members")
        })?;
        for (index, member) in self.members.into_inner().into_iter().enumerate() {
            members.push(member.into_runtime(
                Arc::clone(&schema),
                include_research,
                options,
                budget,
                index,
            )?);
        }
        budget.charge_bytes(
            PartitionForestFittedState::validation_scratch_bytes_for_members(&members)?,
        )?;
        PartitionForestFittedState::try_from_shared_parts(schema, members, options)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ArtifactV0 {
    payload_version: u32,
    profile: u8,
    params: PartitionForestParamsV0,
    fitted: Option<FittedForestV0>,
    provenance: ProvenanceV0,
}

impl ArtifactV0 {
    fn try_from_runtime(
        model: &PartitionForest,
        options: ArtifactOptions,
    ) -> Result<Self, SaveError> {
        let include_research = options.profile == ArtifactProfile::Research;
        Ok(Self {
            payload_version: PAYLOAD_VERSION,
            profile: profile_id(options.profile),
            params: PartitionForestParamsV0::try_from_runtime(model.params())?,
            fitted: model
                .fitted_state()
                .map(|state| FittedForestV0::try_from_runtime(state, include_research))
                .transpose()?,
            provenance: ProvenanceV0::current(),
        })
    }

    fn into_runtime(
        self,
        fit: FitOptions,
        envelope_profile: ArtifactProfile,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionForest, LoadError> {
        if self.payload_version != PAYLOAD_VERSION {
            return Err(LoadError::UnsupportedModelVersion {
                kind: ModelKind::PartitionForest,
                version: self.payload_version,
            });
        }
        validate_payload_profile(self.profile, envelope_profile)?;
        self.provenance.validate()?;
        let include_research = envelope_profile == ArtifactProfile::Research;
        if let Some(state) = &self.fitted {
            state.preflight(include_research, options)?;
            let member_count = u64::try_from(state.members.len()).map_err(|_| {
                invalid_artifact(
                    "forest.members",
                    "member count cannot be represented as a fixed-width u64",
                )
            })?;
            if member_count != self.params.n_estimators {
                return Err(invalid_artifact(
                    "forest.members",
                    format!(
                        "member count {member_count} does not match n_estimators {}",
                        self.params.n_estimators
                    ),
                ));
            }
        }
        let mut params = self.params.into_runtime(options, budget)?;
        fit.restore(
            &mut params.split_selection,
            &mut params.reference_measure,
            &mut params.max_x_splits,
            &mut params.max_y_splits,
            &mut params.n_jobs,
            &mut params.loss,
        )?;
        let fitted = self
            .fitted
            .map(|state| state.into_runtime(include_research, options, budget))
            .transpose()?;
        if let Some(state) = &fitted {
            budget.charge_bytes(
                PartitionForestFittedState::validation_scratch_bytes_for_members(state.members())?,
            )?;
        }
        PartitionForest::try_from_parts(params, fitted, options)
    }
}

impl ModelPersistence for PartitionForest {
    const MODEL_KIND: ModelKind = ModelKind::PartitionForest;

    fn to_bytes(&self, options: ArtifactOptions) -> Result<Vec<u8>, SaveError> {
        let artifact = ArtifactV0::try_from_runtime(self, options)?;
        let params = self.params();
        let fit = FitOptions::from_runtime(
            params.split_selection,
            params.reference_measure,
            params.max_x_splits,
            params.max_y_splits,
            &params.n_jobs,
            params.loss.as_deref(),
        )?;
        partition_options::encode(Self::MODEL_KIND, artifact, fit, options)
    }

    fn from_bytes(bytes: &[u8], options: LoadOptions) -> Result<Self, LoadError> {
        let (artifact, fit, profile, mut budget) =
            partition_options::decode::<ArtifactV0>(Self::MODEL_KIND, bytes, &options)?;
        artifact.into_runtime(fit, profile, &options, &mut budget)
    }
}

fn checked_usize(value: u64, path: &str) -> Result<usize, LoadError> {
    usize::try_from(value).map_err(|_| {
        invalid_artifact(
            path,
            format!("fixed-width value {value} cannot be represented on this platform"),
        )
    })
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use crate::PTFrame;
    use arrow_array::record_batch;

    use crate::artifact::codec::encode_enveloped;

    use super::*;

    fn fitted_model() -> PartitionForest {
        let x =
            PTFrame::from_batch(record_batch!(("x", Float64, [0.0_f64, 1.0, 2.0, 3.0])).unwrap())
                .unwrap();
        let y =
            PTFrame::from_batch(record_batch!(("y", Float64, [0.0_f64, 0.0, 1.0, 1.0])).unwrap())
                .unwrap();
        let mut model = PartitionForest::with_defaults();
        model.params_mut().n_estimators = 3;
        model.params_mut().max_leaves = 3;
        model.params_mut().boundaries_expansion_factor = 0.0;
        model.fit(&x, &y, None).unwrap()
    }

    fn load_dto(
        artifact: &ArtifactV0,
        profile: ArtifactProfile,
    ) -> Result<PartitionForest, LoadError> {
        let bytes = encode_enveloped(
            ModelKind::PartitionForest,
            partition_options::SCHEMA_VERSION,
            &(artifact, FitOptions::default()),
            ArtifactOptions {
                profile,
                compress: false,
            },
        )
        .unwrap();
        PartitionForest::from_bytes(&bytes, LoadOptions::default())
    }

    #[test]
    fn fitted_member_count_and_member_research_profile_are_consistent() {
        let model = fitted_model();
        let mut mismatched_count =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::production()).unwrap();
        mismatched_count.params.n_estimators += 1;
        assert!(matches!(
            load_dto(&mismatched_count, ArtifactProfile::Production),
            Err(LoadError::InvalidArtifact { .. })
        ));

        let mut empty =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::production()).unwrap();
        empty.fitted.as_mut().unwrap().members.0.clear();
        empty.params.n_estimators = 0;
        assert!(matches!(
            load_dto(&empty, ArtifactProfile::Production),
            Err(LoadError::InvalidArtifact { .. })
        ));

        let mut partial_research =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::research()).unwrap();
        partial_research.fitted.as_mut().unwrap().members[0].clear_research_for_test();
        assert!(matches!(
            load_dto(&partial_research, ArtifactProfile::Research),
            Err(LoadError::InvalidArtifact { .. })
        ));
    }

    #[test]
    fn fitted_member_count_is_rejected_before_parameter_allocations() {
        let model = fitted_model();
        let mut artifact =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::production()).unwrap();
        artifact.params.n_estimators = u64::MAX;
        artifact.params.loss = LossSpecV0::SplitObjectiveSkewKl { weight: 0.5 };
        let allocating_overrides = (0..64)
            .map(|index| {
                (
                    format!("poison_{index:02}"),
                    crate::LogicalDType::Continuous,
                )
            })
            .collect();
        artifact.params.dtype_overrides =
            dtype_overrides_from_runtime(&allocating_overrides).unwrap();

        let options = LoadOptions::default();
        let mut budget = LoadBudget::new(&options);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            artifact.into_runtime(
                FitOptions::default(),
                ArtifactProfile::Production,
                &options,
                &mut budget,
            )
        }));

        assert!(matches!(
            outcome,
            Ok(Err(LoadError::InvalidArtifact { path, reason }))
                if path == "forest.members"
                    && reason.contains("member count")
                    && reason.contains("n_estimators")
        ));
        assert_eq!(
            budget.used(),
            0,
            "fitted member-count preflight must precede all parameter allocations"
        );
    }

    #[test]
    fn late_member_cardinality_is_preflighted_before_any_runtime_allocation() {
        let model = fitted_model();
        let mut artifact =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::production()).unwrap();
        let fitted = artifact.fitted.as_mut().unwrap();
        fitted
            .members
            .last_mut()
            .unwrap()
            .append_poison_leaf_for_test();
        artifact.params.loss = LossSpecV0::SplitObjectiveNll;
        let options = LoadOptions::default();
        let mut budget = LoadBudget::new(&options);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            artifact.into_runtime(
                FitOptions::default(),
                ArtifactProfile::Production,
                &options,
                &mut budget,
            )
        }));
        assert!(matches!(
            outcome,
            Ok(Err(LoadError::InvalidArtifact { path, reason }))
                if path == "forest.members[2].tree.leaf_payloads" && reason.contains("count")
        ));
        assert_eq!(
            budget.used(),
            0,
            "preflight must precede schema/member allocation"
        );
    }

    #[test]
    fn every_research_forest_member_cross_checks_feature_importance_history() {
        let model = fitted_model();
        let mut artifact =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::research()).unwrap();
        artifact
            .fitted
            .as_mut()
            .unwrap()
            .members
            .last_mut()
            .unwrap()
            .perturb_feature_importance_for_test();
        assert!(matches!(
            load_dto(&artifact, ArtifactProfile::Research),
            Err(LoadError::InvalidArtifact { path, .. })
                if path == "diagnostics.feature_importances"
        ));
    }

    #[test]
    fn later_members_cannot_reuse_the_first_members_runtime_budget() {
        let model = fitted_model();
        let artifact = ArtifactV0::try_from_runtime(&model, ArtifactOptions::production()).unwrap();
        let fitted = artifact.fitted.as_ref().unwrap();
        let options = LoadOptions::default();
        let mut budget = LoadBudget::new(&options);
        let schema_value = fitted
            .schema
            .clone()
            .into_runtime_with_budget(&options, &mut budget)
            .unwrap();
        budget
            .charge_arc::<crate::predict::PredictionSchema>()
            .unwrap();
        let schema = Arc::new(schema_value);
        budget
            .charge_items::<crate::PartitionTreeFittedState>(fitted.members.len())
            .unwrap();
        fitted.members[0]
            .clone()
            .into_runtime(Arc::clone(&schema), false, &options, &mut budget, 0)
            .unwrap();
        let first_member_limit = budget.used();
        assert!(first_member_limit > 0);

        let limited = LoadOptions {
            max_allocated_bytes: first_member_limit,
            ..LoadOptions::default()
        };
        let mut limited_budget = LoadBudget::new(&limited);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            fitted
                .clone()
                .into_runtime(false, &limited, &mut limited_budget)
        }));
        assert!(matches!(
            outcome,
            Ok(Err(LoadError::SizeLimitExceeded { limit, actual }))
                if limit == first_member_limit && actual > limit
        ));
    }
}
