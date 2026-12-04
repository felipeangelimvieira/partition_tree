"""Reproduce skpro arrival-time windows, calibration, and shipment ID checks."""

from importlib.metadata import PackageNotFoundError, version
import platform
import numpy as np
import pandas as pd
from partition_tree.skpro import PartitionTreeRegressor

SEED = 1607


def deliveries(rng, n):
    regional = rng.integers(0, 2, n)
    rainy = rng.integers(0, 2, n)
    minutes = (
        27.0 + 35.0 * regional + 7.0 * rainy + (2.4 + 6.6 * rainy) * rng.normal(size=n)
    )
    X = pd.DataFrame({"regional": regional, "rainy": rainy})
    y = pd.DataFrame({"minutes": minutes})
    return X, y


def main():
    print("python", platform.python_version())
    for package in (
        "partition-tree",
        "pyo3-partition-tree",
        "skpro",
        "numpy",
        "pandas",
        "scikit-learn",
        "polars",
    ):
        try:
            print(package, version(package))
        except PackageNotFoundError:
            print(package, "metadata unavailable")
    rng = np.random.default_rng(SEED)
    X_train, y_train = deliveries(rng, 2400)
    X, y = deliveries(rng, 1200)
    model = PartitionTreeRegressor(
        max_leaves=100, min_samples_x=15, min_samples_y=15, random_state=SEED
    )
    model.fit(X_train, y_train)
    dist = model.predict_proba(X)
    print("model", model)
    print("distribution", type(dist))
    lo, med, hi = [dist.ppf(p)["minutes"] for p in (0.1, 0.5, 0.9)]
    actual = y["minutes"]
    assert len(actual) == len(lo) == len(med) == len(hi)
    assert np.isfinite([lo, med, hi]).all() and (lo <= med).all() and (med <= hi).all()
    covered = actual.between(lo, hi)
    lo0, med0, hi0 = y_train["minutes"].quantile([0.1, 0.5, 0.9])
    typical = model.predict(X)["minutes"]
    metrics = X.assign(
        covered=covered,
        width=hi - lo,
        median_error=(med - actual).abs(),
        median_eta=med,
        global_covered=actual.between(lo0, hi0),
        global_error=(med0 - actual).abs(),
        global_width=hi0 - lo0,
    )
    print("overall", metrics.iloc[:, 2:].mean().round(4).to_dict())
    print(
        metrics.groupby(["regional", "rainy"])
        .agg(
            n=("covered", "size"),
            coverage=("covered", "mean"),
            width=("width", "mean"),
            median_eta=("median_eta", "mean"),
            global_coverage=("global_covered", "mean"),
        )
        .round(4)
    )
    keys = ["regional", "rainy"]
    empirical = (
        X_train.join(y_train)
        .groupby(keys)["minutes"]
        .quantile([0.1, 0.5, 0.9])
        .unstack()
    )
    by_route = X.join(empirical, on=keys)
    empirical_hits = actual.between(by_route[0.1], by_route[0.9])
    print(
        "empirical by route and weather",
        "coverage",
        empirical_hits.mean(),
        "width",
        (by_route[0.9] - by_route[0.1]).mean(),
        "median MAE",
        (actual - by_route[0.5]).abs().mean(),
    )
    print("predict.mean max error", np.max(np.abs(typical - dist.mean()["minutes"])))
    docs_coverage = (y.values >= lo.values) & (y.values <= hi.values)
    print(
        "tutorial coverage",
        docs_coverage.shape,
        docs_coverage.mean(),
        "aligned",
        covered.shape,
        covered.mean(),
    )
    print(
        "first 4 (target, low, median, high)",
        list(zip(actual[:4], lo[:4], med[:4], hi[:4])),
    )
    ids = pd.Index(["SHP-415", "SHP-093", "SHP-752", "SHP-021"], name="shipment_id")
    shipments = X.iloc[:4].set_axis(ids)
    selected = model.predict_proba(shipments)
    outcomes = y.iloc[:4].set_axis(ids)
    queries = {
        "distribution.cdf": lambda: selected.cdf(outcomes),
        "distribution.pdf": lambda: selected.pdf(outcomes),
        "predict": lambda: model.predict(shipments),
        "predict_interval": lambda: model.predict_interval(shipments, coverage=0.8),
        "predict_quantiles": lambda: model.predict_quantiles(
            shipments, alpha=[0.1, 0.5, 0.9]
        ),
        "distribution.ppf": lambda: selected.ppf(0.5),
        "distribution.loc[list].ppf": lambda: selected.loc[[ids[1]]].ppf(0.5),
        "distribution.loc[scalar].ppf": lambda: selected.loc[ids[1]].ppf(0.5),
    }
    for method in ("cdf", "pdf"):
        score = getattr(selected, method)
        ordered = score(outcomes)
        shuffled = score(outcomes.iloc[::-1])
        print(
            method,
            "same keyed scores after reversing outcome rows",
            np.allclose(ordered.sort_index(), shuffled.sort_index()),
            "returned IDs",
            shuffled.index.tolist(),
        )
    for name, query in queries.items():
        try:
            result = query()
            print(
                name,
                "shape",
                result.shape,
                "index",
                result.index.tolist(),
                "values",
                result.iloc[1:2].round(4).to_dict("records")
                if len(result) > 1
                else result.round(4).to_dict("records"),
            )
        except Exception as exc:
            print(name, type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
