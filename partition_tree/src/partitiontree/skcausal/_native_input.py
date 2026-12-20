"""Preserve native buffers while applying skcausal treatment schema checks."""
import pandas as pd

from partitiontree import PTFrame
from partitiontree._adapter import fit_transaction
from partitiontree.utils import _scalar_target_batch, _validate_outcome_frames


def treatment_dataframe(frame, *, schema_only=False):
    """Provide pandas labels to framework code that inspects treatment dtypes."""
    batch = _scalar_target_batch(frame)
    result = (batch.slice(0, 0) if schema_only else batch).to_pandas()
    for field in batch.schema:
        if (field.metadata or {}).get(b"pt.logical_dtype") == b"categorical":
            result[field.name] = pd.Categorical(result[field.name])
    return result


class NativeDensityInputs:
    def fit(self, X, t):
        _validate_outcome_frames(self, t, role="treatment")
        with fit_transaction(self):
            return super().fit(X, t)

    def _check_and_transform_X(self, X, is_fit=False):
        if isinstance(X, PTFrame):
            return X
        return super()._check_and_transform_X(X, is_fit=is_fit)

    def _check_and_transform_t(self, t, *, is_fit=False):
        if isinstance(t, PTFrame):
            super()._check_and_transform_t(treatment_dataframe(t, schema_only=True), is_fit=is_fit)
            return t
        return super()._check_and_transform_t(t, is_fit=is_fit)
