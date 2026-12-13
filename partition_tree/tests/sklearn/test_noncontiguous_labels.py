"""Each probability column corresponds to the original label in classes_."""

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from partition_tree.sklearn import PartitionForestClassifier, PartitionTreeClassifier


@pytest.fixture(params=[PartitionTreeClassifier, PartitionForestClassifier])
def classifier(request):
    options = {"n_estimators": 5} if request.param is PartitionForestClassifier else {}
    return request.param(max_depth=10, min_samples_xy=1.0, random_state=42, **options)


def check_probabilities(model, X, labels):
    classes = np.unique(labels)
    np.testing.assert_array_equal(model.classes_, classes)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), len(classes))
    assert np.all(proba >= 0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    predictions = model.predict(X)
    np.testing.assert_array_equal(predictions, classes[proba.argmax(axis=1)])
    return predictions


@pytest.mark.parametrize("labels", [
    pytest.param([5, 10], id="binary"),
    pytest.param([999, 1, 500], id="unsorted"),
    pytest.param([-5, 0, 7], id="signed"),
    pytest.param([0.0, 2.0, 5.0], id="integral-float"),
    pytest.param(["red", "blue", "green"], id="string"),
    pytest.param([1, 3, 7, 15], id="four-classes"),
    pytest.param([1, 2, 3, 5, 8, 13, 21, 34], id="uneven-gaps"),
    pytest.param(range(2, 30, 3), id="ten-classes"),
])
def test_probability_columns_follow_sorted_labels(classifier, labels):
    rng = np.random.default_rng(42)
    centers = np.repeat(np.arange(len(labels))[:, None] * 10.0, 2, axis=1)
    X = np.repeat(centers, 30, axis=0)
    X += rng.normal(size=X.shape)
    y = np.repeat(labels, 30)
    order = rng.permutation(len(X))
    classifier.fit(X[order], y[order])
    check_probabilities(classifier, X, labels)
    predictions = check_probabilities(classifier, centers, labels)
    if len(labels) <= 3:
        np.testing.assert_array_equal(predictions, labels)


@pytest.mark.parametrize("X, y", [
    pytest.param([[0], [1], [2]], [0, 5, 10], id="singleton-classes"),
    pytest.param([[1], [1], [2], [2]], [1, 3, 7, 9], id="conflicting-labels"),
    pytest.param([[0]] * 100 + [[10]] * 100 + [[5]], [0] * 100 + [100] * 100 + [50],
                 id="rare-class"),
])
def test_all_training_classes_receive_columns(classifier, X, y):
    X = np.asarray(X)
    classifier.fit(X, np.asarray(y))
    check_probabilities(classifier, X, y)


@pytest.mark.parametrize("labels, centers, minimum_accuracy", [
    ([0, 2], [[0, 0], [5, 5]], 0.9),
    ([0, 2, 5], [[0, 0], [5, 0], [2.5, 5]], 0.85),
])
def test_separated_training_clusters(labels, centers, minimum_accuracy):
    rng = np.random.RandomState(42)
    X = np.repeat(centers, 50, axis=0) + rng.normal(size=(50 * len(labels), 2))
    y = np.repeat(labels, 50)
    model = PartitionTreeClassifier(max_depth=5, min_samples_xy=1.0, random_state=42)
    predictions = check_probabilities(model.fit(X, y), X, labels)
    assert np.mean(y == predictions) > minimum_accuracy


def test_noncontiguous_labels_on_held_out_clusters():
    rng = np.random.RandomState(42)
    X = np.repeat([0, 3, 6], 100)[:, None] + rng.normal(size=(300, 4))
    y = np.repeat([0, 5, 99], 100)
    train, query, labels, expected = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    model = PartitionTreeClassifier(max_depth=5, min_samples_xy=1.0, random_state=42)
    predictions = check_probabilities(model.fit(train, labels), query, labels)
    assert np.mean(predictions == expected) > 0.8
