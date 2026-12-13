import numpy as np
from sklearn.datasets import load_digits, load_iris

from partition_tree.sklearn import PartitionTreeClassifier


def test_intervening_fit_preserves_seeded_class_probabilities():
    digits, labels = load_digits(return_X_y=True)
    iris, species = load_iris(return_X_y=True)
    params = dict(
        max_leaves=200, max_depth=100, min_samples_x=1, min_samples_split=1,
        random_state=42,
    )
    first = PartitionTreeClassifier(**params).fit(digits, labels).predict_proba(digits)
    PartitionTreeClassifier(**params).fit(iris, species)
    second = PartitionTreeClassifier(**params).fit(digits, labels).predict_proba(digits)
    np.testing.assert_allclose(first, second)
