import numpy as np
import pandas as pd
import polars as pl

from partition_tree.utils import (
    _prepare_regression_features,
    _prepare_regression_training_data,
)


def test_pandas_category_features_stay_categorical():
    X = pd.DataFrame(
        {"level": pd.Categorical([1, 2, 3, 1]), "x": [0.1, 0.2, 0.3, 0.4]}
    )
    X_pol, _, _, categories, _ = _prepare_regression_training_data(
        X, np.arange(4.0)
    )
    assert X_pol.schema["level"] == pl.Categorical
    assert categories == {"level": ["1", "2", "3"]}
    assert _prepare_regression_features(X, categories).schema["level"] == pl.Categorical
