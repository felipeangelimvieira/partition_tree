//! Shared fit options for tree and forest artifacts.
use std::any::TypeId;

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::{
    ArtifactOptions, ArtifactProfile, LoadError, LoadOptions, ModelKind, SaveError,
    codec::{decode_model, encode_enveloped},
    model::invalid_artifact,
    wire::LoadBudget,
};
use crate::loss::{DensityRatioSquaredError, InverseWeightSquaredError, LossFunc};
use crate::parallelism::WorkerBudget;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
enum QuadraticLoss {
    DensityRatio,
    InverseWeight,
}

impl QuadraticLoss {
    fn from_loss(loss: Option<&dyn LossFunc>) -> Option<Self> {
        let ty = loss?.type_id();
        if ty == TypeId::of::<DensityRatioSquaredError>() {
            Some(Self::DensityRatio)
        } else if ty == TypeId::of::<InverseWeightSquaredError>() {
            Some(Self::InverseWeight)
        } else {
            None
        }
    }
}

pub(super) fn base_loss(loss: Option<&dyn LossFunc>) -> Option<&dyn LossFunc> {
    loss.filter(|_| QuadraticLoss::from_loss(loss).is_none())
}

#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct FitOptions {
    split_selection: crate::SplitSelection,
    reference: crate::ReferenceMeasure,
    max_x_splits: Option<u64>,
    max_y_splits: Option<u64>,
    n_jobs: Option<i64>,
    quadratic_loss: Option<QuadraticLoss>,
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
            split_selection,
            reference,
            max_x_splits: fixed(x)?,
            max_y_splits: fixed(y)?,
            n_jobs: jobs.requested(),
            quadratic_loss: QuadraticLoss::from_loss(loss),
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
        if let Some(quadratic) = self.quadratic_loss {
            if loss.is_some() {
                return Err(invalid_artifact("params.loss", "two loss specifications"));
            }
            *loss = Some(match quadratic {
                QuadraticLoss::DensityRatio => Box::new(DensityRatioSquaredError),
                QuadraticLoss::InverseWeight => Box::new(InverseWeightSquaredError),
            });
        }
        reference
            .validate_loss(loss.as_deref())
            .map_err(|error| invalid_artifact("params.reference", error))
    }
}

pub(super) const SCHEMA_VERSION: u32 = 3;

pub(super) fn encode<T: Serialize>(
    kind: ModelKind,
    base: T,
    fit: FitOptions,
    options: ArtifactOptions,
) -> Result<Vec<u8>, SaveError> {
    encode_enveloped(kind, SCHEMA_VERSION, &(base, fit), options)
}

pub(super) fn decode<T: DeserializeOwned>(
    kind: ModelKind,
    bytes: &[u8],
    options: &LoadOptions,
) -> Result<(T, FitOptions, ArtifactProfile, LoadBudget), LoadError> {
    let ((base, fit), header, budget) = decode_model(bytes, kind, SCHEMA_VERSION, options)?;
    Ok((base, fit, header.profile, budget))
}
