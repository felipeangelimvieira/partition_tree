import numpy as np
import pandas as pd
import pytest

from partition_tree import Domain, skpro


@pytest.mark.parametrize(
    "estimator",
    [
        skpro.PartitionTreeRegressor(random_state=3),
        skpro.PartitionForestRegressor(n_estimators=2, random_state=3),
        skpro.FlowPartitionTreeRegressor(
            n_rounds=2, n_members=1, random_state=3
        ),
        skpro.FlowPartitionTreeRegressor(
            n_rounds=2,
            n_members=1,
            random_state=3,
            dtype_overrides={"response": Domain.quantized_continuous(0.05)},
        ),
    ],
    ids=lambda estimator: type(estimator).__name__,
)
def test_reference_marginal_mixes_full_conditional_laws(estimator):
    X = pd.DataFrame(
        {"route": np.tile([0.0, 1.0], 40), "site": np.repeat([4.0, 9.0], 40)}
    )
    y = pd.DataFrame({"response": (80 * X.route + np.arange(80) % 7) * 0.05})
    estimator.fit(X, y)
    ref = X.iloc[[0, 1, 40, 41]]
    full = estimator.predict_proba(ref)
    query = pd.DataFrame(
        {"site": [9.0, 4.0, 9.0]}, index=pd.Index([8, 3, 8], name="id")
    )
    kwargs = {
        "over": ["route"],
        "reference": ref[["site", "route"]],
        "reference_sample_weights": [1, 3, 2, 1],
    }
    law = estimator.predict_marginal(query, **kwargs)

    assert law.index.equals(query.index)
    assert law.columns.equals(y.columns)
    for method, args in [
        ("mean", ()),
        ("cdf", (0.15,)),
        ("pdf", (0.15,)),
        ("pmf", (0.15,)),
    ]:
        values = getattr(full, method)(*args).to_numpy().ravel()
        site4 = np.average(values[:2], weights=[1, 3])
        site9 = np.average(values[2:], weights=[2, 1])
        np.testing.assert_allclose(
            getattr(law, method)(*args).iloc[:, 0], [site9, site4, site9]
        )

    q = law.ppf(0.65)
    assert (law.cdf(q) >= 0.65 - 1e-12).all().all()
    assert (law.cdf(q - 1e-7) < 0.65).all().all()
    assert law.iat[1, 0].ppf(0.65) == pytest.approx(q.iloc[1, 0])
    pd.testing.assert_frame_equal(law.iloc[1:].mean(), law.mean().iloc[1:])
    pd.testing.assert_frame_equal(law.loc[8].mean(), law.mean().loc[[8]])
    pd.testing.assert_frame_equal(law.iloc[:, :0].mean(), law.mean().iloc[:, :0])
    empty = estimator.predict_marginal(query.iloc[:0], **kwargs)
    pd.testing.assert_frame_equal(empty.mean(), law.mean().iloc[:0])
    for selection in [empty, law.iloc[:0]]:
        assert selection.get_tag("distr:measuretype") == full.get_tag(
            "distr:measuretype"
        )


@pytest.mark.parametrize(
    "estimator",
    [
        skpro.PartitionTreeRegressor(max_leaves=1),
        skpro.FlowPartitionTreeRegressor(
            n_rounds=1,
            n_members=1,
            random_state=3,
            dtype_overrides={"y": Domain.quantized_continuous(0.125)},
        ),
        skpro.FlowPartitionTreeRegressor(
            n_rounds=1, n_members=1, random_state=3
        ),
    ],
)
@pytest.mark.parametrize("n_components", [1, 2])
def test_reference_tail_quantiles_are_cdf_left_inverses(estimator, n_components):
    X = pd.DataFrame({"x": np.tile([0.0, 1.0], 40)})
    y = pd.DataFrame({"y": 2.0 + X.x + np.round(np.linspace(0.0, 8.0, len(X))) / 8})
    estimator.fit(X, y)
    law = estimator.predict_marginal(
        pd.DataFrame(index=[1]), over=["x"], reference=X.iloc[:n_components]
    ).iat[0, 0]
    for p in [1e-18, 1 - 1e-13]:
        q = law.ppf(p)
        assert law.cdf(q) >= p
        if law.cdf(-np.inf) >= p:
            assert q == -np.inf
        else:
            assert law.cdf(np.nextafter(q, -np.inf)) < p


def test_repeated_queries_share_cdf_evaluations(monkeypatch):
    X = pd.DataFrame({"x": [0.0, 1.0]})
    y = pd.DataFrame({"y": [0.0, 1.0]})
    model = skpro.PartitionTreeRegressor(max_leaves=1).fit(X, y)
    full = model.predict_proba(X)
    expected = [full.cdf(x).mean().item() for x in (0.25, 0.75)]
    law = model.predict_marginal(pd.DataFrame(index=range(5)), over=["x"], reference=X)

    component_rows = 0
    cdf = skpro.IntervalDistribution.cdf

    def count_rows(components, x):
        nonlocal component_rows
        component_rows += len(components)
        return cdf(components, x)

    monkeypatch.setattr(skpro.IntervalDistribution, "cdf", count_rows)
    outcomes = [0.75, 0.25, 0.25, 0.75, 0.25]
    np.testing.assert_allclose(
        law.cdf(outcomes).iloc[:, 0], np.take(expected, [1, 0, 0, 1, 0])
    )
    assert component_rows <= len(X) * len(set(outcomes))
