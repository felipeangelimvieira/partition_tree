"""Saved forecasts preserve their labeled probability laws."""

import pickle

import numpy as np
import pandas as pd
import pytest

from partition_tree import Domain, skpro
from partition_tree.skpro._quantized_packed import PackedQuantizedData
from partition_tree.skpro.quantized_distribution import QuantizedDistribution
from pyo3_partition_tree import PyQuantizedDistributionBatch


@pytest.mark.parametrize("protocol", [4, 5])
@pytest.mark.parametrize("selection", ["batch", "scalar", "empty"])
def test_quantized_forecast_pickle_preserves_law(protocol, selection):
    batch = PyQuantizedDistributionBatch.from_arrays(
        .5, (-1, 1), np.array([0, 3, 6], dtype=np.uintp),
        np.tile(np.array([-1, 0, 1], dtype=np.int64), 2),
        np.tile(np.array([-1, 0, 1], dtype=np.int64), 2),
        np.array([.1, .2, .7, .6, .3, .1]),
    )
    law = QuantizedDistribution(batch, .5, index=pd.Index(["left", "right"]),
                                columns=pd.Index(["demand"]))
    if selection == "scalar":
        law = law.at["right", "demand"]
    elif selection == "empty":
        law = law.iloc[[]]

    restored = pickle.loads(pickle.dumps(law, protocol=protocol))

    assert restored.shape == law.shape
    for name in ["row_offsets", "low_indices", "high_indices", "atom_masses"]:
        np.testing.assert_array_equal(getattr(restored.rust_distributions, name),
                                      getattr(law.rust_distributions, name))
    if selection != "scalar":
        pd.testing.assert_index_equal(restored.index, law.index)
        pd.testing.assert_index_equal(restored.columns, law.columns)
    for method, args in [("mean", ()), ("var", ()), ("pmf", (.5,)),
                         ("cdf", (0.,)), ("ppf", (.5,)), ("energy", (0.,))]:
        np.testing.assert_array_equal(getattr(restored, method)(*args),
                                      getattr(law, method)(*args))


def test_flow_forecast_pickle_preserves_issued_probabilities():
    X = pd.DataFrame({"x": np.arange(18.)})
    y = pd.Series(np.resize([-.5, 0., .5], 18), name="demand")
    model = skpro.FlowPartitionTreeRegressor(
        n_rounds=2, n_members=1, random_state=7,
        dtype_overrides={"demand": Domain.quantized_continuous(.5)},
    ).fit(X, y)
    law = model.predict_proba(X.iloc[[2, 0, 2]])

    restored = pickle.loads(pickle.dumps(law))

    pd.testing.assert_frame_equal(restored.pmf(.5), law.pmf(.5))
    pd.testing.assert_frame_equal(restored.cdf(0.), law.cdf(0.))


def test_packed_forecast_pickle_validates_probability_arrays():
    packed = PackedQuantizedData.__new__(PackedQuantizedData)
    with pytest.raises(ValueError, match="mass|finite|nonnegative|non-negative"):
        packed.__setstate__((1., (0, 0), np.array([0, 1], dtype=np.uintp),
                             np.array([0], dtype=np.int64),
                             np.array([0], dtype=np.int64), np.array([np.nan])))
