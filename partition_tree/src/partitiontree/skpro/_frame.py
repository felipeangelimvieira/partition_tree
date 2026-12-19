"""Skpro table validation for native estimator inputs."""

import numpy as np
from skpro.regression.base import BaseProbaRegressor

from partitiontree import PTFrame
from partitiontree.utils import _validate_outcome_frames


class FrameRegressor(BaseProbaRegressor):
    def fit(self, X, y, C=None):
        _validate_outcome_frames(self, y)
        return super().fit(X, y, C=C)

    def _check_X(self, X, return_metadata=False):
        if not isinstance(X, PTFrame):
            return super()._check_X(X, return_metadata=return_metadata)
        names = np.asarray(X.column_names, dtype=object)
        if hasattr(self, "feature_names_in_") and not np.array_equal(self.feature_names_in_, names):
            raise ValueError(f"Expected fitted feature columns {list(self.feature_names_in_)}, got {list(names)}")
        self.feature_names_in_ = names
        self.n_features_in_ = len(names)
        return (X, _table_metadata(X)) if return_metadata else X

    def _check_y(self, y):
        return (y, _table_metadata(y)) if isinstance(y, PTFrame) else super()._check_y(y)


def _table_metadata(frame):
    # Skpro converts point predictions back to the fitted target's table format.
    return {"n_instances": len(frame), "feature_names": frame.column_names,
            "mtype": "pd_DataFrame_Table", "scitype": "Table"}
