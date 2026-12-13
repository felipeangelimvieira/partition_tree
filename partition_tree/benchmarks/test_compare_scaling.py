import numpy as np
import pandas as pd
import pytest
from compare_scaling import compare, measurements
from scaling import FAMILIES, FEATURES, ROWS


def test_comparison_uses_complete_measured_grid(tmp_path):
    path = tmp_path / "timings.csv"
    grid = pd.MultiIndex.from_product(
        [FAMILIES, ROWS, FEATURES], names=["family", "rows", "features"]
    )
    results = grid.to_frame(index=False).assign(
        kind="measured", fit_ms=100, predict_ms=1
    )
    results.to_csv(path, index=False)
    base = measurements(path)
    results.loc[len(results)] = ["tree", 100_000, 1, "extrapolated", 10000, 500]
    results.loc[0, "predict_ms"] = 2
    results.to_csv(path, index=False)
    compare(base, measurements(path))
    results.iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="full grid"):
        measurements(path)


def test_comparison_detects_broad_and_isolated_regressions(monkeypatch):
    grid = pd.MultiIndex.from_product([["tree"], ROWS], names=["family", "rows"])
    base = pd.DataFrame({"fit_ms": 100, "predict_ms": 10}, index=grid)
    with pytest.raises(SystemExit):
        compare(base, base.assign(predict_ms=13))
    with pytest.raises(SystemExit):
        compare(base, base.assign(fit_ms=[100, 100, 160]))
    monkeypatch.setattr("compare_scaling.measure", lambda *case: [100, 10])
    compare(base, base.assign(predict_ms=13), confirm=True)
    monkeypatch.setattr("compare_scaling.measure", lambda *case: [100, 14])
    with pytest.raises(SystemExit):
        compare(base, base.assign(predict_ms=13), confirm=True)


def test_confirmation_requires_the_same_operation_to_slow_down_twice(monkeypatch):
    grid = pd.MultiIndex.from_product(
        [["tree"], ROWS, [10]], names=["family", "rows", "features"]
    )
    base = pd.DataFrame({"fit_ms": 100, "predict_ms": 10}, index=grid)
    candidate = base.assign(fit_ms=[100, 100, 160])
    repeats = iter([np.array([100, 30]), np.array([160, 10])])

    def measure(family, rows, features):
        assert (family, rows, features) == ("tree", 10_000, 10)
        return next(repeats)

    monkeypatch.setattr("compare_scaling.measure", measure)
    compare(base, candidate, confirm=True)
    with pytest.raises(SystemExit):
        compare(base, candidate, confirm=True)
