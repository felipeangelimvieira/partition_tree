//! Shared fit options for tree and forest artifacts.
use std::any::TypeId;

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::{
    ArtifactOptions, ArtifactProfile, LoadError, LoadOptions, ModelKind, SaveError,
    codec::{decode_model, encode_enveloped},
    model::invalid_artifact,
    wire::LoadBudget,
};
use crate::loss::{InverseWeightSquaredError, LossFunc, SplitObjective};
use crate::parallelism::WorkerBudget;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
enum LossSpec {
    Objective(SplitObjective),
    InverseWeightSquaredError,
}

impl LossSpec {
    fn from_runtime(loss: &dyn LossFunc) -> Result<Self, SaveError> {
        if loss.type_id() == TypeId::of::<InverseWeightSquaredError>() {
            return Ok(Self::InverseWeightSquaredError);
        }
        if loss.type_id() == TypeId::of::<SplitObjective>() {
            if let Some(objective) = loss.split_objective() {
                objective.validate().map_err(SaveError::not_representable)?;
                return Ok(Self::Objective(objective));
            }
        }
        Err(SaveError::not_representable(
            "custom loss cannot be represented in a model artifact",
        ))
    }

    fn into_runtime(self, budget: &mut LoadBudget) -> Result<Box<dyn LossFunc>, LoadError> {
        match self {
            Self::Objective(objective) => {
                objective
                    .validate()
                    .map_err(|reason| invalid_artifact("params.loss", reason))?;
                budget.charge_items::<SplitObjective>(1)?;
                Ok(Box::new(objective))
            }
            Self::InverseWeightSquaredError => Ok(Box::new(InverseWeightSquaredError)),
        }
    }
}

#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct FitOptions {
    split_selection: crate::SplitSelection,
    reference: crate::ReferenceMeasure,
    max_x_splits: Option<u64>,
    max_y_splits: Option<u64>,
    n_jobs: Option<i64>,
    loss: Option<LossSpec>,
    #[serde(skip)]
    pub(super) leaf_smoothing_lambda: f64,
}

impl FitOptions {
    pub(super) fn from_runtime(
        split_selection: crate::SplitSelection,
        reference: crate::ReferenceMeasure,
        x: Option<usize>,
        y: Option<usize>,
        jobs: &WorkerBudget,
        loss: Option<&dyn LossFunc>,
    ) -> Result<Self, SaveError> {
        reference
            .validate_loss(loss)
            .map_err(SaveError::not_representable)?;
        let fixed = |value: Option<usize>| {
            value
                .map(u64::try_from)
                .transpose()
                .map_err(SaveError::not_representable)
        };
        Ok(Self {
            leaf_smoothing_lambda: 0.0,
            split_selection,
            reference,
            max_x_splits: fixed(x)?,
            max_y_splits: fixed(y)?,
            n_jobs: jobs.requested(),
            loss: loss.map(LossSpec::from_runtime).transpose()?,
        })
    }

    pub(super) fn restore(
        self,
        split_selection: &mut crate::SplitSelection,
        reference: &mut crate::ReferenceMeasure,
        x: &mut Option<usize>,
        y: &mut Option<usize>,
        jobs: &mut WorkerBudget,
        loss: &mut Option<Box<dyn LossFunc>>,
        budget: &mut LoadBudget,
    ) -> Result<(), LoadError> {
        let local = |value: Option<u64>| {
            value
                .map(usize::try_from)
                .transpose()
                .map_err(|error| invalid_artifact("params.split_limits", error.to_string()))
        };
        *split_selection = self.split_selection;
        *reference = self.reference;
        *x = local(self.max_x_splits)?;
        *y = local(self.max_y_splits)?;
        *jobs = WorkerBudget::new(self.n_jobs)
            .map_err(|error| invalid_artifact("params.n_jobs", error))?;
        *loss = self
            .loss
            .map(|spec| spec.into_runtime(budget))
            .transpose()?;
        reference
            .validate_loss(loss.as_deref())
            .map_err(|error| invalid_artifact("params.reference", error))
    }
}

pub(super) const SCHEMA_VERSION: u32 = 4;

pub(super) fn encode<T: Serialize>(
    kind: ModelKind,
    base: T,
    fit: FitOptions,
    options: ArtifactOptions,
) -> Result<Vec<u8>, SaveError> {
    let lambda = fit.leaf_smoothing_lambda;
    crate::loss::validate_leaf_smoothing(lambda).map_err(SaveError::not_representable)?;
    if lambda == 0.0 {
        encode_enveloped(kind, SCHEMA_VERSION, &(base, fit), options)
    } else {
        encode_enveloped(kind, 5, &(base, fit, lambda), options)
    }
}

pub(super) fn decode<T: DeserializeOwned>(
    kind: ModelKind,
    bytes: &[u8],
    options: &LoadOptions,
) -> Result<(T, FitOptions, ArtifactProfile, LoadBudget), LoadError> {
    if super::EnvelopeHeader::parse(bytes)?.model_schema_version == 5 {
        let ((base, mut fit, lambda), header, budget) =
            decode_model::<(T, FitOptions, f64)>(bytes, kind, 5, options)?;
        fit.leaf_smoothing_lambda = lambda;
        return Ok((base, fit, header.profile, budget));
    }
    let ((base, fit), header, budget) = decode_model(bytes, kind, SCHEMA_VERSION, options)?;
    Ok((base, fit, header.profile, budget))
}
