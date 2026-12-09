"""Preserve native buffers while applying skcausal treatment schema checks."""
import pandas as pd

from partition_tree import PTFrame
from partition_tree.utils import _scalar_target_batch


def treatment_dataframe(frame, *, schema_only=False):
    """Provide pandas labels to framework code that inspects treatment dtypes."""
    batch = _scalar_target_batch(frame)
    result = (batch.slice(0, 0) if schema_only else batch).to_pandas()
    for field in batch.schema:
        if (field.metadata or {}).get(b"pt.logical_dtype") == b"categorical":
            result[field.name] = pd.Categorical(result[field.name])
    return result


class NativeDensityInputs:
    def _check_and_transform_X(self, X, is_fit=False):
        if isinstance(X, PTFrame):
            return X
        return super()._check_and_transform_X(X, is_fit=is_fit)

    def _check_and_transform_t(self, t, *, is_fit=False):
        if isinstance(t, PTFrame):
            super()._check_and_transform_t(treatment_dataframe(t, schema_only=True), is_fit=is_fit)
            return t
        return super()._check_and_transform_t(t, is_fit=is_fit)
