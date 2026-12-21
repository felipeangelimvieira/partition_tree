"""Tests for sklearn classifier class mapping.

Verifies that the Partition Tree classifiers correctly map the internal
Rust-backend category codes (cat_0, cat_1, …) back to the original class
labels, regardless of label dtype, class ordering in the data, or number
of classes.

Test organisation
-----------------
- **TestClassMapping**: Predicted labels are a subset of the training labels
  and preserve the original dtype (int, string, binary).
- **TestProbabilities**: ``predict_proba`` output has the right shape, rows
  sum to 1, and ``argmax`` matches ``predict``.
- **TestAccuracy**: Accuracy exceeds a threshold that any systematic class
  permutation would violate (a cyclic permutation gives ~0 % on Iris).
- **TestDataOrdering**: Shuffling or reversing the training data does not
  break the mapping — directly targets the insertion-order bug.
- **TestWineDataset**: Sanity check on a second dataset with a different
  feature space and class distribution.
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris, load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split

from partitiontree.sklearn import (
    PartitionForestClassifier,
    PartitionTreeClassifier,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def iris_data():
    """Iris dataset split into train/test (integer labels 0, 1, 2)."""
    X, y = load_iris(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, random_state=42)


@pytest.fixture()
def iris_string_labels(iris_data):
    """Iris with string class labels: 'setosa', 'versicolor', 'virginica'."""
    X_train, X_test, y_train, y_test = iris_data
    mapping = {0: "setosa", 1: "versicolor", 2: "virginica"}
    y_train_str = np.array([mapping[c] for c in y_train])
    y_test_str = np.array([mapping[c] for c in y_test])
    return X_train, X_test, y_train_str, y_test_str


@pytest.fixture()
def binary_data():
    """Simple binary classification dataset."""
    rng = np.random.RandomState(42)
    X = rng.randn(200, 4)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return train_test_split(X, y, test_size=0.3, random_state=42)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TREE_PARAMS = dict(max_leaves=20, max_depth=5, min_samples_xy=1.0)
FOREST_PARAMS = dict(n_estimators=30, max_leaves=20, max_depth=5, random_state=42)


def _fit_predict(estimator_cls, params, X_train, y_train, X_test):
    """Fit an estimator and return (predictions, probabilities)."""
    model = estimator_cls(**params)
    model.fit(X_train, y_train)
    return model, model.predict(X_test), model.predict_proba(X_test)


# ---------------------------------------------------------------------------
# Tests: class label consistency
# ---------------------------------------------------------------------------


class TestClassMapping:
    """Predictions use the original class labels, not internal cat_N codes."""

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_predictions_are_subset_of_original_classes(self, iris_data, cls, params):
        X_train, X_test, y_train, y_test = iris_data
        _, y_pred, _ = _fit_predict(cls, params, X_train, y_train, X_test)
        assert set(y_pred).issubset(set(y_train))

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_predicted_classes_dtype_matches_input(self, iris_data, cls, params):
        X_train, X_test, y_train, y_test = iris_data
        _, y_pred, _ = _fit_predict(cls, params, X_train, y_train, X_test)
        assert y_pred.dtype == y_train.dtype

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_string_labels_preserved(self, iris_string_labels, cls, params):
        X_train, X_test, y_train_str, y_test_str = iris_string_labels
        _, y_pred, _ = _fit_predict(cls, params, X_train, y_train_str, X_test)
        valid = {"setosa", "versicolor", "virginica"}
        assert set(y_pred).issubset(valid)

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_binary_labels(self, binary_data, cls, params):
        X_train, X_test, y_train, y_test = binary_data
        _, y_pred, _ = _fit_predict(cls, params, X_train, y_train, X_test)
        assert set(y_pred).issubset({0, 1})


# ---------------------------------------------------------------------------
# Tests: probability shape and ordering
# ---------------------------------------------------------------------------


class TestProbabilities:
    """predict_proba returns valid, correctly ordered probability arrays."""

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_proba_shape_matches_classes(self, iris_data, cls, params):
        X_train, X_test, y_train, _ = iris_data
        model, _, proba = _fit_predict(cls, params, X_train, y_train, X_test)
        assert proba.shape == (len(X_test), len(model.classes_))

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_proba_rows_sum_to_one(self, iris_data, cls, params):
        X_train, X_test, y_train, _ = iris_data
        _, _, proba = _fit_predict(cls, params, X_train, y_train, X_test)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_argmax_proba_equals_predict(self, iris_data, cls, params):
        """predict() must return the class with highest predict_proba()."""
        X_train, X_test, y_train, _ = iris_data
        model, y_pred, proba = _fit_predict(cls, params, X_train, y_train, X_test)
        expected = model.classes_[np.argmax(proba, axis=1)]
        np.testing.assert_array_equal(y_pred, expected)


# ---------------------------------------------------------------------------
# Tests: better-than-random accuracy (guards against permuted classes)
# ---------------------------------------------------------------------------


class TestAccuracy:
    """Classifiers must beat random on easy datasets.

    A systematic class permutation (the original bug) would yield ~0%
    accuracy on Iris and ~50% on a binary task, so a simple accuracy
    threshold catches any remaining mapping errors.
    """

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_iris_accuracy_above_80_percent(self, iris_data, cls, params):
        X_train, X_test, y_train, y_test = iris_data
        _, y_pred, _ = _fit_predict(cls, params, X_train, y_train, X_test)
        acc = accuracy_score(y_test, y_pred)
        assert acc > 0.80, f"Accuracy {acc:.2%} too low — possible class permutation"

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_binary_accuracy_above_75_percent(self, binary_data, cls, params):
        X_train, X_test, y_train, y_test = binary_data
        _, y_pred, _ = _fit_predict(cls, params, X_train, y_train, X_test)
        acc = accuracy_score(y_test, y_pred)
        assert acc > 0.75, f"Accuracy {acc:.2%} too low — possible class permutation"

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_string_labels_accuracy_above_80_percent(
        self, iris_string_labels, cls, params
    ):
        X_train, X_test, y_train, y_test = iris_string_labels
        _, y_pred, _ = _fit_predict(cls, params, X_train, y_train, X_test)
        acc = accuracy_score(y_test, y_pred)
        assert acc > 0.80, f"Accuracy {acc:.2%} too low — possible class permutation"


# ---------------------------------------------------------------------------
# Tests: shuffled data ordering (guards against first-seen-order bugs)
# ---------------------------------------------------------------------------


class TestDataOrdering:
    """Class mapping must be independent of row ordering in the data."""

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_shuffled_train_data_same_accuracy(self, iris_data, cls, params):
        """Shuffling training rows must not break class mapping."""
        X_train, X_test, y_train, y_test = iris_data

        # Fit on original order
        _, y_pred_orig, _ = _fit_predict(cls, params, X_train, y_train, X_test)
        acc_orig = accuracy_score(y_test, y_pred_orig)

        # Fit on shuffled order
        rng = np.random.RandomState(99)
        idx = rng.permutation(len(y_train))
        _, y_pred_shuf, _ = _fit_predict(
            cls, params, X_train[idx], y_train[idx], X_test
        )
        acc_shuf = accuracy_score(y_test, y_pred_shuf)

        # Both must beat random — a broken mapping gives ~0%
        assert acc_orig > 0.80
        assert acc_shuf > 0.80

    @pytest.mark.parametrize(
        "cls,params",
        [
            (PartitionTreeClassifier, TREE_PARAMS),
            (PartitionForestClassifier, FOREST_PARAMS),
        ],
        ids=["tree", "forest"],
    )
    def test_reversed_class_order_same_accuracy(self, cls, params):
        """When the first sample seen belongs to the last class, mapping
        must still be correct (catches insertion-order physical code bugs)."""
        X, y = load_iris(return_X_y=True)
        # Reverse so class 2 is seen first
        X_rev, y_rev = X[::-1].copy(), y[::-1].copy()
        X_train, X_test, y_train, y_test = train_test_split(
            X_rev, y_rev, test_size=0.3, random_state=42
        )
        _, y_pred, _ = _fit_predict(cls, params, X_train, y_train, X_test)
        acc = accuracy_score(y_test, y_pred)
        assert acc > 0.80, f"Accuracy {acc:.2%} with reversed class order"


# ---------------------------------------------------------------------------
# Tests: many classes (wine dataset, 3 classes with different int labels)
# ---------------------------------------------------------------------------


class TestWineDataset:
    """Verify correct mapping on Wine (classes 0/1/2, different feature space).

    The accuracy threshold is intentionally conservative (>50%) because the
    purpose of this test is to guard against class *permutation* bugs (which
    would yield ~33% for a 3-class cyclic permutation), not to benchmark peak
    accuracy.  ``PartitionTreeClassifier`` with ``max_leaves=20`` is capacity-
    limited on Wine and achieves ~65 %; ``PartitionForestClassifier`` exceeds
    70 % comfortably.  Both are well above the permutation baseline of ~33 %.
    """

    @pytest.mark.parametrize(
        "cls,params,threshold",
        [
            (PartitionTreeClassifier, TREE_PARAMS, 0.55),
            (PartitionForestClassifier, FOREST_PARAMS, 0.70),
        ],
        ids=["tree", "forest"],
    )
    def test_wine_accuracy_above_threshold(self, cls, params, threshold):
        X, y = load_wine(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        _, y_pred, _ = _fit_predict(cls, params, X_train, y_train, X_test)
        acc = accuracy_score(y_test, y_pred)
        assert acc > threshold, (
            f"Wine accuracy {acc:.2%} too low (threshold {threshold:.0%}) — "
            "possible class permutation bug"
        )


@pytest.mark.parametrize("classifier", [PartitionTreeClassifier, PartitionForestClassifier])
def test_frame_numeric_labels_remain_categories(classifier):
    from partitiontree import Domain, PTFrame
    from partitiontree.sklearn.partition_tree import _prepare_classification_training_data

    X = PTFrame({"hour": [8., 9., 10., 11.] * 12})
    y = PTFrame({"label": [7, 12] * 24}, schema={"label": Domain.categorical()})
    _, targets, _, _, levels = _prepare_classification_training_data(X, y)
    assert targets.schema[targets.columns[0]].domain.kind == "categorical"
    assert set(levels) == {"7", "12"}
    fitted = classifier(dtype_overrides="auto", random_state=7).fit(X, y)
    assert fitted.classes_.tolist() == [7, 12]
    np.testing.assert_allclose(fitted.predict_proba(X.take([0, 1])).sum(axis=1), 1.)


@pytest.mark.parametrize("classifier", [PartitionTreeClassifier, PartitionForestClassifier])
def test_grid_refit_preserves_observed_classes(classifier):
    import pandas as pd
    from partitiontree import Domain, PTFrame

    X = PTFrame({"hour": [8., 9.] * 24})
    labels = pd.Series(pd.Categorical([7, 12] * 24, categories=[12, 42, 7]),
                       name="label", index=np.arange(48) + 41)
    model = classifier(random_state=7).fit(X, labels)
    before = model.predict_proba(X)
    grid = PTFrame({"label": [7., 12.] * 24}).quantize("label", resolution=1.)
    with pytest.raises(ValueError, match="label.*point"):
        model.fit(X, grid)
    assert model.classes_.tolist() == [7, 12]
    np.testing.assert_allclose(model.predict_proba(X), before)
    with pytest.raises(ValueError, match="label.*categorical"):
        classifier(dtype_overrides={"label": Domain.quantized_continuous(1.)}).fit(X, labels)


@pytest.mark.parametrize("loss, expected", [(None, [0.5, 0.5]), ("balanced_log_loss", [0.75, 0.25])])
def test_strong_leaf_smoothing_recovers_target_reference(loss, expected):
    y = np.array([0] * 6 + [1] * 2)
    x = y[:, None].astype(float)
    model = PartitionTreeClassifier(loss=loss, leaf_smoothing_lambda=1e10).fit(x, y)
    np.testing.assert_allclose(model.predict_proba(x[[0, -1]]), [expected, expected], atol=1e-8)
