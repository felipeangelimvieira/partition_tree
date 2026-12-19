"""Conditional treatment densities backed by partition estimators."""

from pyo3_partition_tree import PyFlowPartitionTree, PyPartitionForest, PyPartitionTree
import numpy as np
from sklearn.base import clone
from skcausal.density.base import BaseDensityEstimator
from skcausal.density.sklearn import SklearnCategoricalDensity

from partitiontree import PTFrame, sklearn, skpro
from partitiontree.skcausal._native_input import NativeDensityInputs, treatment_dataframe
from partitiontree.utils import (
    _prepare_density_prediction_data,
    _prepare_density_training_data,
)


class _CategoricalDensity(NativeDensityInputs, SklearnCategoricalDensity):
    pass


class _ConditionalTreatmentDensity(NativeDensityInputs, BaseDensityEstimator):
    """Evaluate the fitted treatment law at each observed treatment.

    Pass an unfitted `estimator` to configure the model. Use a probabilistic
    regressor for numeric treatments or a classifier for categorical treatments.
    """

    _tags = {"backend": "pandas"}
    _regressor = None
    _classifier = None

    def __init__(self, estimator=None):
        self.estimator = estimator
        super().__init__()

    def _check_and_transform(self, X, t, is_fit=False):
        if not is_fit:
            self.check_is_fitted()
        X, t = super()._check_and_transform(X, t, is_fit=is_fit)
        if len(X) != len(t):
            raise ValueError("Covariates and treatments must have the same number of rows.")
        return X, t if isinstance(t, PTFrame) or isinstance(X, PTFrame) else t.set_axis(X.index)

    def _fit(self, X, t):
        treatment_type = next(iter(self._t_metadata["t_column_types"].values()))
        self._is_categorical = treatment_type == "categorical"
        estimator = self.estimator
        if self._is_categorical:
            if estimator is None:
                estimator = self._classifier()
            labels = treatment_dataframe(t) if isinstance(t, PTFrame) else t
            fitted = _CategoricalDensity(classifier=estimator).fit(X, labels)
        else:
            fitted = self._regressor() if estimator is None else clone(estimator)
            fitted.fit(X, t)
        self.estimator_ = fitted
        self._is_fitted = True
        return self

    def _predict_density(self, X, t):
        if isinstance(t, PTFrame):
            t = treatment_dataframe(t)
        if self._is_categorical:
            return self.estimator_.predict_density(X, t)
        law = self.estimator_.predict_proba(X)
        if law.get_tag("distr:measuretype") in {"discrete", "mixed"}:
            return law.pmf(t)
        return law.pdf(t)


class _JointTreatmentDensity(_ConditionalTreatmentDensity):
    _tags = {"capability:multidimensional_treatment": True}

    def _fit(self, X, t):
        if t.shape[1] == 1:
            result = super()._fit(X, t)
            self._joint = False
            return result

        estimator = self._regressor() if self.estimator is None else self.estimator
        if not isinstance(estimator, self._regressor):
            raise ValueError(f"Joint treatments require {self._regressor.__name__}")
        features, treatments, x_categories, t_categories, resolved = (
            _prepare_density_training_data(X, t, estimator.dtype_overrides)
        )
        backend = estimator._make_backend(len(X), resolved)
        backend.fit(features, treatments, None)
        self.estimator_ = backend
        self._x_categories = x_categories
        self._t_categories = t_categories
        self._joint = True
        self._is_fitted = True
        return self

    def _predict_density(self, X, t):
        if self._joint:
            features, treatments = _prepare_density_prediction_data(
                X, t, self._x_categories, self._t_categories
            )
            return np.asarray(self.estimator_.predict_density(features, treatments))
        return super()._predict_density(X, t)


class PartitionTreeDensity(_JointTreatmentDensity):
    """Conditional treatment density estimated by a partition tree."""

    _native_estimator = PyPartitionTree

    _regressor = skpro.PartitionTreeRegressor
    _classifier = sklearn.PartitionTreeClassifier


class PartitionForestDensity(_JointTreatmentDensity):
    """Conditional treatment density estimated by a partition forest."""

    _native_estimator = PyPartitionForest

    _regressor = skpro.PartitionForestRegressor
    _classifier = sklearn.PartitionForestClassifier


class FlowPartitionTreeDensity(_ConditionalTreatmentDensity):
    """Conditional density of a numeric treatment estimated by Flow."""

    _native_estimator = PyFlowPartitionTree

    _tags = {"capability:t_type": ["continuous"]}
    _regressor = skpro.FlowPartitionTreeRegressor
