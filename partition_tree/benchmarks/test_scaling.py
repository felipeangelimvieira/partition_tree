import numpy as np
import pandas as pd
from scaling import FEATURES, ROWS, SEED, data, extrapolate


def test_nested_data_preserves_signal_when_adding_noise_features():
    X, y = data(100, 1, SEED)
    larger_X, larger_y = data(1_000, 10, SEED)
    pd.testing.assert_frame_equal(X, larger_X.iloc[:100, :1])
    pd.testing.assert_frame_equal(y, larger_y.iloc[:100])
    assert y.y[X.x0 >= 0.5].mean() - y.y[X.x0 < 0.5].mean() > 2


def test_extrapolation_extends_both_axes_and_corner():
    measured = {
        (n, p): np.array([n * p, p], dtype=float) for n in ROWS for p in FEATURES
    }
    estimates = list(extrapolate(measured))
    expected = {(100_000, p) for p in FEATURES} | {
        (n, 10_000) for n in (*ROWS, 100_000)
    }
    assert {(n, p) for n, p, *_ in estimates} == expected
    for n, p, fit, predict in estimates:
        assert fit == n * p
        assert predict == p
