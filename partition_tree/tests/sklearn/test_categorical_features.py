import numpy as np
import pandas as pd
import pyarrow as pa

from partition_tree.utils import (
    _prepare_regression_features,
    _prepare_regression_training_data,
)


def test_pandas_category_features_stay_categorical():
    X = pd.DataFrame(
        {"level": pd.Categorical([1, 2, 3, 1]), "x": [0.1, 0.2, 0.3, 0.4]}
    )
    features, _, _, categories, _ = _prepare_regression_training_data(
        X, np.arange(4.0)
    )
    assert pa.types.is_dictionary(features.to_arrow().schema.field("level").type)
    assert categories == {"level": ["1", "2", "3"]}
    assert pa.types.is_dictionary(_prepare_regression_features(X, categories).to_arrow().schema.field("level").type)
