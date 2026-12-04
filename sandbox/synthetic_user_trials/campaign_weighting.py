"""Measure held-out balance when high-engagement customers receive more ads."""

from importlib import metadata
import platform
import numpy as np
import pandas as pd
import polars as pl
from partition_tree.skcausal import BalancingPartitionTreeDensity

SEED = 6429
CONFIG = dict(
    max_leaves=4,
    row_subsampling_per_tree=1.0,
    row_subsampling_per_tree_with_replacement=False,
    random_state=SEED,
    n_jobs=1,
)


def campaign(rng, n):
    engaged = rng.binomial(1, 0.5, n)
    member = rng.binomial(1, 0.5, n)
    propensity = np.where(engaged, 0.8, 0.2)
    sent = rng.binomial(1, propensity).astype(bool)
    converted = rng.binomial(1, 0.07 + 0.35 * engaged + 0.08 * sent)
    X = pd.DataFrame({"engaged": engaged, "member": member})
    treatment = pd.DataFrame(
        {"campaign": pd.Categorical(np.where(sent, "exposed", "holdout"))}
    )
    return X, treatment, propensity, sent, converted


def contrast(values, sent, weights):
    return np.average(values[sent], weights=weights[sent]) - np.average(
        values[~sent], weights=weights[~sent]
    )


def main():
    print("Python", platform.python_version())
    for pkg in (
        "partition_tree",
        "pyo3-partition-tree",
        "skcausal",
        "scikit-learn",
        "pandas",
        "numpy",
        "polars",
        "pyarrow",
    ):
        try:
            print(pkg, metadata.version(pkg))
        except metadata.PackageNotFoundError:
            print(pkg, "(source import)")
    print("configuration:", CONFIG)
    rng = np.random.default_rng(SEED)
    X_train, T_train, *_ = campaign(rng, 1600)
    X, T, propensity, sent, converted = campaign(rng, 4000)
    model = BalancingPartitionTreeDensity(**CONFIG).fit(X_train, T_train)
    result = model.predict_density(X, T)
    print("prediction type and shape:", type(result).__name__, result.shape)
    ratio = np.asarray(result).reshape(-1)
    assert len(ratio) == len(X) and np.all(np.isfinite(ratio)) and np.all(ratio > 0)
    print("model ratios range:", ratio.min(), ratio.max())
    observed_p = np.where(sent, propensity, 1 - propensity)
    weights = {
        "unweighted": np.ones(len(X)),
        "oracle": 0.5 / observed_p,
        "model": 1 / ratio,
    }
    print(
        "engagement gap using the returned ratio directly:",
        f"{contrast(X.engaged.to_numpy(), sent, ratio):.6f}",
    )
    try:
        swapped = model.predict_density(X[["member", "engaged"]], T)
    except Exception as error:
        print("reordered columns rejected:", type(error).__name__, str(error))
    else:
        swapped_ratio = np.asarray(swapped).reshape(-1)
        print(
            "reordered columns: changed ratio rows, maximum absolute difference:",
            np.count_nonzero(~np.isclose(ratio, swapped_ratio)),
            np.max(np.abs(ratio - swapped_ratio)),
        )
        weights["reordered columns"] = 1 / swapped_ratio
    polars_model = BalancingPartitionTreeDensity(**CONFIG).fit(
        pl.from_pandas(X_train), pl.from_pandas(T_train)
    )
    polars_ratio = polars_model.predict_density(
        pl.from_pandas(X), pl.from_pandas(T)
    ).ravel()
    print(
        "Polars input: maximum absolute difference:",
        np.max(np.abs(ratio - polars_ratio)),
    )
    try:
        BalancingPartitionTreeDensity(**CONFIG).fit(X_train, T_train["campaign"])
    except ValueError as error:
        print("Series treatment:", str(error))
    for method, w in weights.items():
        print(
            method,
            "engaged-share difference, conversion difference, ESS:",
            f"{contrast(X.engaged.to_numpy(), sent, w):.6f}",
            f"{contrast(converted, sent, w):.6f}",
            f"{w.sum() ** 2 / (w @ w):.1f}",
        )


if __name__ == "__main__":
    main()
