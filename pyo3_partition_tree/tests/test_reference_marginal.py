import numpy as np
import polars as pl
import pytest

import pyo3_partition_tree as pt


@pytest.mark.parametrize(
    "cls, options",
    [
        (pt.PyPartitionTree, {}),
        (pt.PyPartitionForest, {"n_estimators": 2}),
        (pt.PyBalancingPartitionTree, {}),
        (pt.PyBalancingPartitionForest, {"n_estimators": 2}),
        (pt.PyFlowPartitionTree, {"n_rounds": 3, "n_members": 1}),
    ],
)
def test_reference_mixture_averages_full_row_laws(cls, options):
    model = cls(max_depth=3, **options)
    x = pl.DataFrame({
        "stratum": np.tile([0.0, 1.0], 48),
        "route": np.repeat([0.0, 1.0], 48),
    })
    values = x["route"].to_numpy() * 5 + np.arange(len(x)) % 13 / 13
    model.fit(x, pl.DataFrame({"y": values}), None)
    reference = x[[0, 48, 1]]
    observed = pl.DataFrame({"stratum": [0.0, 1.0, 0.0]})
    laws = model.predict_marginal(
        observed, over=["route"], reference=reference, reference_sample_weights=[1, 3, 5]
    )
    full = model.predict_distribution(reference)

    def expected(values):
        first = (values[0] + 3 * values[1]) / 4
        return [first, values[2], first]

    np.testing.assert_allclose(laws.mean(), expected(full.mean()))
    y = pl.DataFrame({"y": [0.0] * 3})
    for method in ("density", "cdf"):
        np.testing.assert_allclose(getattr(laws, method)(y), expected(getattr(full, method)(y)))
    probabilities = [0.37, 0.63, 0.81]
    quantiles = laws.quantile(probabilities)
    assert np.all(np.asarray(laws.cdf(quantiles)) >= np.array(probabilities) - 1e-12)
    left = pl.DataFrame({"y": np.nextafter(quantiles.to_arrow()["y"].to_numpy(), -np.inf)})
    assert np.all(np.asarray(laws.cdf(left)) <= np.array(probabilities) + 1e-12)
    np.testing.assert_allclose(laws.take([2, 0, 2]).mean(), np.asarray(laws.mean())[[2, 0, 2]])


@pytest.mark.parametrize(
    "cls, options",
    [(pt.PyBalancingPartitionTree, {}), (pt.PyBalancingPartitionForest, {"n_estimators": 2})],
)
def test_empirical_quantiles_preserve_adjacent_large_integers(cls, options):
    base = 2**54
    x = pl.DataFrame({"route": [0.0] * 30 + [1.0] * 30})
    y = pl.DataFrame({"y": [base + 1] * 30 + [base + 2] * 30})
    model = cls(max_depth=3, seed=3, **options)
    model.fit(x, y)
    laws = model.predict_marginal(
        pl.DataFrame([{}] * 5), over=["route"], reference=x[[0, -1]],
        reference_sample_weights=[2, 7],
    )
    threshold = pl.DataFrame({"y": [base + 1] * 5})
    mass = laws.probability_mass(threshold)[0]
    assert 0 < mass < 1
    probs = [0, mass / 2, (1 + mass) / 2, 1, mass / 2]
    assert laws.quantile(probs).to_arrow()["y"].to_pylist() == [base + 1, base + 1, base + 2, base + 2, base + 1]


@pytest.mark.parametrize("model", [
    pt.PyPartitionTree(max_depth=1),
    pt.PyFlowPartitionTree(n_rounds=1, n_members=1, base_cdf="affine"),
])
def test_unit_mass_and_extreme_quantile_for_repeated_donor(model):
    x = pl.DataFrame({"x": np.arange(40, dtype=float)})
    model.fit(x, pl.DataFrame({"y": np.sin(x["x"].to_numpy())}), None)
    reference = x[[0] * 7]
    law = model.predict_marginal(pl.DataFrame([{}]), over=["x"], reference=reference)
    assert law.cdf(pl.DataFrame({"y": [100.0]})) == [1.0]
    for p in [1e-15, np.nextafter(1.0, 0.0)]:
        q = law.quantile([p])
        assert np.isfinite(q.to_arrow()["y"][0].as_py())
        assert law.cdf(q)[0] >= p
        left = pl.DataFrame({"y": [np.nextafter(q.to_arrow()["y"][0].as_py(), -np.inf)]})
        assert law.cdf(left)[0] < p


def test_reference_matches_numeric_dictionary_labels_to_numeric_values():
    import pyarrow as pa

    base = 2**53
    codes = pa.array([0, 1], type=pa.int32())
    labels = pa.array([base + 1, base + 2], type=pa.int64())
    category = pa.DictionaryArray.from_arrays(codes, labels)
    reference = pt.PTFrame.from_data({"group": category, "route": [0.0, 1.0]})
    query = pt.PTFrame.from_data({"group": [base + 2, base + 1]})
    from pyo3_partition_tree.pyo3_partition_tree import _marginal_reference

    selected, groups, query_groups = _marginal_reference(query, ["route"], reference, None)
    assert [selected[groups[group][0][0]] for group in query_groups] == [1, 0]
