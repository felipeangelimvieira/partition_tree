//! Immutable Partition Tree artifact schema.

use serde::{Deserialize, Serialize};

use crate::{
    PartitionTree,
    artifact::{
        ArtifactOptions, ArtifactProfile, LoadError, LoadOptions, ModelKind, SaveError,
        model::{
            ModelPersistence, ProvenanceV0, invalid_artifact, profile_id, validate_payload_profile,
        },
        partition_options::{self, FitOptions},
        tree::v0::{
            DTypeOverrideV0, LossSpecV0, PartitionTreeStateV0, XSplitBackendV0,
            dtype_overrides_from_runtime, dtype_overrides_into_runtime,
            validate_partition_float_params,
        },
        wire::{LoadBudget, WireVec},
    },
    estimators::PartitionTreeParams,
    validate_max_bins,
};

const PAYLOAD_VERSION: u32 = 0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PartitionTreeParamsV0 {
    max_leaves: u64,
    boundaries_expansion_factor: f64,
    min_samples_xy: f64,
    min_samples_x: f64,
    min_samples_y: f64,
    min_gain: f64,
    min_volume_fraction: f64,
    max_depth: u64,
    min_samples_split: f64,
    row_subsampling_per_tree: Option<f64>,
    row_subsampling_per_tree_with_replacement: bool,
    col_subsample_per_node: Option<f64>,
    max_candidate_split_points: Option<u64>,
    x_split_backend: XSplitBackendV0,
    x_max_bins: u64,
    loss: LossSpecV0,
    seed: Option<u64>,
    dtype_overrides: WireVec<DTypeOverrideV0>,
}

impl PartitionTreeParamsV0 {
    fn try_from_runtime(params: &PartitionTreeParams) -> Result<Self, SaveError> {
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
            max_leaves: u64::try_from(params.max_leaves).map_err(SaveError::not_representable)?,
            boundaries_expansion_factor: params.boundaries_expansion_factor,
            min_samples_xy: params.min_samples_xy,
            min_samples_x: params.min_samples_x,
            min_samples_y: params.min_samples_y,
            min_gain: params.min_gain,
            min_volume_fraction: params.min_volume_fraction,
            max_depth: u64::try_from(params.max_depth).map_err(SaveError::not_representable)?,
            min_samples_split: params.min_samples_split,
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
            loss: LossSpecV0::try_from_runtime(partition_options::base_loss(
                params.loss.as_deref(),
            ))?,
            seed: params.seed,
            dtype_overrides: dtype_overrides_from_runtime(&params.dtype_overrides)?,
        })
    }

    fn into_runtime(
        self,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionTreeParams, LoadError> {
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
        Ok(PartitionTreeParams {
            split_selection: Default::default(),
            reference_measure: Default::default(),
            max_x_splits: None,
            max_y_splits: None,
            n_jobs: Default::default(),
            max_leaves: checked_usize(self.max_leaves, "params.max_leaves")?,
            boundaries_expansion_factor: self.boundaries_expansion_factor,
            min_samples_xy: self.min_samples_xy,
            min_samples_x: self.min_samples_x,
            min_samples_y: self.min_samples_y,
            min_gain: self.min_gain,
            min_volume_fraction: self.min_volume_fraction,
            max_depth: checked_usize(self.max_depth, "params.max_depth")?,
            min_samples_split: self.min_samples_split,
            row_subsampling_per_tree: self.row_subsampling_per_tree,
            row_subsampling_per_tree_with_replacement: self
                .row_subsampling_per_tree_with_replacement,
            col_subsample_per_node: self.col_subsample_per_node,
            max_candidate_split_points,
            x_split_backend: self.x_split_backend.into(),
            x_max_bins,
            loss: self.loss.into_runtime(budget)?,
            seed: self.seed,
            dtype_overrides: dtype_overrides_into_runtime(self.dtype_overrides, options, budget)?,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ArtifactV0 {
    payload_version: u32,
    profile: u8,
    params: PartitionTreeParamsV0,
    fitted: Option<PartitionTreeStateV0>,
    provenance: ProvenanceV0,
}

impl ArtifactV0 {
    fn try_from_runtime(
        model: &PartitionTree,
        options: ArtifactOptions,
    ) -> Result<Self, SaveError> {
        let include_research = options.profile == ArtifactProfile::Research;
        Ok(Self {
            payload_version: PAYLOAD_VERSION,
            profile: profile_id(options.profile),
            params: PartitionTreeParamsV0::try_from_runtime(model.params())?,
            fitted: model
                .fitted_state()
                .map(|state| PartitionTreeStateV0::try_from_runtime(state, include_research))
                .transpose()?,
            provenance: ProvenanceV0::current(),
        })
    }

    fn into_runtime_with_budget(
        self,
        fit: FitOptions,
        envelope_profile: ArtifactProfile,
        options: &LoadOptions,
        budget: &mut LoadBudget,
    ) -> Result<PartitionTree, LoadError> {
        if self.payload_version != PAYLOAD_VERSION {
            return Err(LoadError::UnsupportedModelVersion {
                kind: ModelKind::PartitionTree,
                version: self.payload_version,
            });
        }
        validate_payload_profile(self.profile, envelope_profile)?;
        self.provenance.validate()?;
        let include_research = envelope_profile == ArtifactProfile::Research;
        if let Some(state) = &self.fitted {
            state.preflight(include_research, options)?;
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
            .map(|state| state.into_runtime_with_budget(include_research, options, budget))
            .transpose()?;
        if let Some(state) = &fitted {
            budget.charge_bytes(
                crate::estimators::PartitionTreeFittedState::validation_scratch_bytes_for_parts(
                    state.predictor(),
                    state.has_research_diagnostics(),
                )?,
            )?;
        }
        PartitionTree::try_from_parts(params, fitted, options)
    }

    #[cfg(test)]
    fn into_runtime(
        self,
        envelope_profile: ArtifactProfile,
        options: &LoadOptions,
    ) -> Result<PartitionTree, LoadError> {
        let mut budget = LoadBudget::new(options);
        self.into_runtime_with_budget(
            FitOptions::default(),
            envelope_profile,
            options,
            &mut budget,
        )
    }
}

impl ModelPersistence for PartitionTree {
    const MODEL_KIND: ModelKind = ModelKind::PartitionTree;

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
        artifact.into_runtime_with_budget(fit, profile, &options, &mut budget)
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
    use std::{
        collections::HashMap,
        panic::{AssertUnwindSafe, catch_unwind},
    };

    use crate::PTFrame;
    use arrow_array::record_batch;

    use crate::{
        LogicalDType,
        artifact::codec::{decode_enveloped, encode_enveloped},
    };

    use super::*;

    fn fitted_model() -> PartitionTree {
        let x =
            PTFrame::from_batch(record_batch!(("x", Float64, [0.0_f64, 1.0, 2.0, 3.0])).unwrap())
                .unwrap();
        let y =
            PTFrame::from_batch(record_batch!(("y", Float64, [0.0_f64, 0.0, 1.0, 1.0])).unwrap())
                .unwrap();
        let mut model = PartitionTree::with_defaults();
        model.params_mut().max_leaves = 3;
        model.params_mut().boundaries_expansion_factor = 0.0;
        model.fit(&x, &y, None).unwrap()
    }

    fn load_dto(
        artifact: &ArtifactV0,
        profile: ArtifactProfile,
    ) -> Result<PartitionTree, LoadError> {
        let bytes = encode_enveloped(
            ModelKind::PartitionTree,
            partition_options::SCHEMA_VERSION,
            &(artifact, FitOptions::default()),
            ArtifactOptions {
                profile,
                compress: false,
            },
        )
        .unwrap();
        PartitionTree::from_bytes(&bytes, LoadOptions::default())
    }

    fn minimum_allocation_limit(mut accepts: impl FnMut(u64) -> bool) -> u64 {
        let mut low = 0_u64;
        let mut high = LoadOptions::default().max_allocated_bytes;
        assert!(accepts(high));
        while low < high {
            let middle = low + (high - low) / 2;
            if accepts(middle) {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        low
    }

    #[test]
    fn payload_version_profile_and_research_presence_must_match_the_envelope() {
        let model = fitted_model();

        let mut future =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::production()).unwrap();
        future.payload_version = 1;
        assert!(matches!(
            load_dto(&future, ArtifactProfile::Production),
            Err(LoadError::UnsupportedModelVersion {
                kind: ModelKind::PartitionTree,
                version: 1,
            })
        ));

        let profile_mismatch =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::production()).unwrap();
        assert!(matches!(
            load_dto(&profile_mismatch, ArtifactProfile::Research),
            Err(LoadError::InvalidArtifact { .. })
        ));

        let mut production_with_research =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::research()).unwrap();
        production_with_research.profile = profile_id(ArtifactProfile::Production);
        assert!(matches!(
            load_dto(&production_with_research, ArtifactProfile::Production),
            Err(LoadError::InvalidArtifact { .. })
        ));

        let mut research_without_diagnostics =
            ArtifactV0::try_from_runtime(&model, ArtifactOptions::research()).unwrap();
        research_without_diagnostics
            .fitted
            .as_mut()
            .unwrap()
            .clear_research_for_test();
        assert!(matches!(
            load_dto(&research_without_diagnostics, ArtifactProfile::Research),
            Err(LoadError::InvalidArtifact { .. })
        ));
    }

    #[test]
    fn duplicate_or_unsorted_dtype_overrides_and_nonfinite_params_are_rejected() {
        let mut model = PartitionTree::with_defaults();
        model.params_mut().dtype_overrides = HashMap::from([
            ("a".to_string(), LogicalDType::Continuous),
            ("z".to_string(), LogicalDType::Integer),
        ]);
        let artifact = ArtifactV0::try_from_runtime(&model, ArtifactOptions::production()).unwrap();

        let mut unsorted = artifact.clone();
        unsorted.params.dtype_overrides.0.swap(0, 1);
        assert!(matches!(
            load_dto(&unsorted, ArtifactProfile::Production),
            Err(LoadError::InvalidArtifact { .. })
        ));

        let mut duplicate = artifact.clone();
        duplicate.params.dtype_overrides.0[1] = duplicate.params.dtype_overrides[0].clone();
        assert!(matches!(
            load_dto(&duplicate, ArtifactProfile::Production),
            Err(LoadError::InvalidArtifact { .. })
        ));

        let mut nonfinite = artifact;
        nonfinite.params.min_gain = f64::NAN;
        assert!(matches!(
            load_dto(&nonfinite, ArtifactProfile::Production),
            Err(LoadError::InvalidArtifact { .. })
        ));
    }

    #[test]
    fn wire_and_runtime_allocations_share_one_nonzero_cumulative_budget() {
        let model = fitted_model();
        let artifact = ArtifactV0::try_from_runtime(&model, ArtifactOptions::production()).unwrap();
        let bytes = encode_enveloped(
            ModelKind::PartitionTree,
            partition_options::SCHEMA_VERSION,
            &(&artifact, FitOptions::default()),
            ArtifactOptions {
                profile: ArtifactProfile::Production,
                compress: false,
            },
        )
        .unwrap();

        let wire_minimum = minimum_allocation_limit(|limit| {
            decode_enveloped::<(ArtifactV0, FitOptions)>(
                &bytes,
                ModelKind::PartitionTree,
                partition_options::SCHEMA_VERSION,
                &LoadOptions {
                    max_allocated_bytes: limit,
                    ..LoadOptions::default()
                },
            )
            .is_ok()
        });
        let runtime_minimum = minimum_allocation_limit(|limit| {
            artifact
                .clone()
                .into_runtime(
                    ArtifactProfile::Production,
                    &LoadOptions {
                        max_allocated_bytes: limit,
                        ..LoadOptions::default()
                    },
                )
                .is_ok()
        });
        let independent_limit = wire_minimum.max(runtime_minimum);
        assert!(independent_limit > 0);

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            PartitionTree::from_bytes(
                &bytes,
                LoadOptions {
                    max_allocated_bytes: independent_limit,
                    ..LoadOptions::default()
                },
            )
        }));
        assert!(
            matches!(outcome, Ok(Err(LoadError::SizeLimitExceeded { .. }))),
            "independent wire/runtime ceilings incorrectly accepted a cumulative budget: wire={wire_minimum}, runtime={runtime_minimum}, limit={independent_limit}"
        );

        let cumulative_minimum = minimum_allocation_limit(|limit| {
            PartitionTree::from_bytes(
                &bytes,
                LoadOptions {
                    max_allocated_bytes: limit,
                    ..LoadOptions::default()
                },
            )
            .is_ok()
        });
        assert!(cumulative_minimum > independent_limit);
        assert!(
            PartitionTree::from_bytes(
                &bytes,
                LoadOptions {
                    max_allocated_bytes: cumulative_minimum,
                    ..LoadOptions::default()
                },
            )
            .is_ok()
        );
        let just_below = catch_unwind(AssertUnwindSafe(|| {
            PartitionTree::from_bytes(
                &bytes,
                LoadOptions {
                    max_allocated_bytes: cumulative_minimum - 1,
                    ..LoadOptions::default()
                },
            )
        }));
        assert!(matches!(
            just_below,
            Ok(Err(LoadError::SizeLimitExceeded { .. }))
        ));
    }
}
