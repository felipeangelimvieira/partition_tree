import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from partition_tree.sklearn import PartitionForestClassifier, PartitionTreeClassifier


@pytest.fixture(
    ids=["tree", "forest"],
    params=[
        (PartitionTreeClassifier, {}),
        (PartitionForestClassifier, {"n_estimators": 2, "row_subsampling_per_tree": None}),
    ],
)
def classifier(request):
    estimator, kwargs = request.param
    return estimator(max_leaves=1, **kwargs)


def test_sparse_features_report_unsupported_input(classifier):
    features = sparse.csr_matrix([[0, 1], [1, 0]])
    for X in (features, np.asarray(features)):
        with pytest.raises(ValueError, match="(?i)sparse"):
            classifier.fit(X, [0, 1])


def test_failed_refit_preserves_fitted_classifier(classifier):
    X = pd.DataFrame({"feature": pd.Categorical(["low", "high"] * 6)})
    y = pd.Series(["a", "b"] * 6, name="original")
    classifier.fit(X, y)
    predictions = classifier.predict(X)
    probabilities = classifier.predict_proba(X)
    metadata = (
        classifier._y_columns,
        classifier._categorical_metadata,
        classifier._category_labels,
    )

    with pytest.raises(ValueError, match="sample weights have length"):
        classifier.fit(
            pd.DataFrame({"feature": pd.Categorical(["left", "right"] * 6)}),
            pd.Series(["x", "y"] * 6, name="replacement"),
            sample_weight=np.ones(11),
        )

    np.testing.assert_array_equal(classifier.classes_, ["a", "b"])
    np.testing.assert_array_equal(classifier.label_encoder_.classes_, ["a", "b"])
    assert (
        classifier._y_columns,
        classifier._categorical_metadata,
        classifier._category_labels,
    ) == metadata
    np.testing.assert_array_equal(classifier.predict(X), predictions)
    np.testing.assert_array_equal(classifier.predict_proba(X), probabilities)


@pytest.mark.filterwarnings("ignore:A column-vector y was passed")
def test_classifier_fits_integer_named_target_column(classifier):
    X = pd.DataFrame({"x": np.arange(8, dtype=float)})
    y = pd.DataFrame({2: [10, 2, 10, 2, 10, 2, 10, 2]})

    classifier.fit(X, y)

    np.testing.assert_array_equal(classifier.classes_, [2, 10])
    np.testing.assert_allclose(classifier.predict_proba(X.iloc[:2]), [[0.5, 0.5], [0.5, 0.5]])


@pytest.mark.parametrize("container", [np.asarray, pd.Series, pd.DataFrame])
@pytest.mark.filterwarnings("ignore:A column-vector y was passed")
def test_classifier_accepts_integer_valued_float_labels(classifier, container):
    labels = np.arange(21, dtype=float)
    y = container(np.tile(labels, 2))
    X = np.arange(42, dtype=float).reshape(-1, 1)

    classifier.fit(X, y)

    np.testing.assert_array_equal(classifier.classes_, labels)
    probabilities = classifier.predict_proba(X[:3])
    assert probabilities.shape == (3, len(labels))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(
        classifier.predict(X[:3]), labels[probabilities.argmax(axis=1)]
    )


def test_classifier_rejects_continuous_targets(classifier):
    X = np.arange(6).reshape(-1, 1)
    y = [0.25, 1.25] * 3

    with pytest.raises(ValueError, match="continuous"):
        classifier.fit(X, y)


@pytest.mark.parametrize(
    "min_samples_y,sample_weight,threshold,minority_support",
    [
        (5, None, 5, 3),
        (Decimal("5"), None, 5, 3),
        ("sqrt", None, 4, 3),
        (2, [0.125] * 13 + [1.0] * 3, 2, 1.625),
    ],
    ids=["count", "decimal", "rule", "weighted"],
)
def test_classifier_warns_when_min_samples_y_exceeds_minority_support(
    classifier, min_samples_y, sample_weight, threshold, minority_support
):
    X = np.arange(16, dtype=float).reshape(-1, 1)
    y = np.array([0] * 13 + [1] * 3)
    classifier.set_params(min_samples_y=min_samples_y)

    with pytest.warns(UserWarning, match="min_samples_y") as recorded:
        classifier.fit(X, y, sample_weight=sample_weight)

    message = str(recorded.pop(UserWarning).message)
    assert str(threshold) in message
    assert str(minority_support) in message
    probabilities = classifier.predict_proba(X[:1])
    assert probabilities.shape == (1, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), [1.0])


def test_classifier_accepts_min_samples_y_equal_to_minority_support(classifier):
    X = np.arange(16, dtype=float).reshape(-1, 1)
    y = np.array([0] * 13 + [1] * 3)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        classifier.set_params(min_samples_y=3).fit(X, y)


def test_classifier_fits_single_class_with_large_min_samples_y(classifier):
    X = np.arange(16, dtype=float).reshape(-1, 1)
    y = np.zeros(16, dtype=int)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        classifier.set_params(min_samples_y=17).fit(X, y)

    np.testing.assert_array_equal(classifier.predict(X[:1]), [0])
