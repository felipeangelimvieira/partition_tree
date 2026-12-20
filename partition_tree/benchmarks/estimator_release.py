"""Measure one fitted estimator per process and emit one JSON record.

Set RAYON_NUM_THREADS and POLARS_MAX_THREADS before starting Python. Use the
same inputs, process settings and adapter when comparing revisions.
"""

import argparse
import json
import os
import pickle
import resource
import sys
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from partitiontree.core._operations import artifact_size
from partitiontree.skcausal import (
    BalancingPartitionForestDensity,
    BalancingPartitionTreeDensity,
)
from partitiontree.sklearn import (
    FlowPartitionTreeRegressor,
)
from partitiontree.skpro import (
    FlowPartitionTreeRegressor as ProbabilisticFlow,
)
from partitiontree.skpro import (
    PartitionForestRegressor,
    PartitionTreeRegressor,
)

from pyo3_partition_tree import Domain

SEED = 42
FAMILIES = ("tree", "forest", "balancing", "balancing-forest", "flow")


def data(rows, seed):
    rng = np.random.default_rng(seed)
    group = rng.integers(2, size=rows)
    X = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["x1", "x2", "x3"])
    X["group"] = group.astype(float)
    y = rng.uniform(-1, 1, rows) * np.where(group == 0, 1, 4)
    return X, pd.DataFrame({"y": y})


def estimator(family, mode):
    params = {"max_leaves": 16, "random_state": SEED}
    if mode == "validation":
        params.update(validation_fraction=0.2, early_stopping_rounds=3)
    if family in ("forest", "balancing-forest"):
        params["n_estimators"] = 8
    if family.startswith("balancing"):
        if mode == "binned":
            params.update(x_max_bins=32, y_max_bins=32)
        cls = (
            BalancingPartitionTreeDensity
            if family == "balancing"
            else BalancingPartitionForestDensity
        )
        return cls(**params)
    if mode == "binned":
        params.update(x_split_backend="histogram", x_max_bins=32)
    if family == "flow":
        params.update(n_rounds=4, n_members=2, boundaries_expansion_factor=0.1)
        if mode == "quantized":
            return ProbabilisticFlow(
                base_cdf="affine",
                dtype_overrides={"y": Domain.quantized_continuous(0.01)},
                **params,
            )
        return FlowPartitionTreeRegressor(base_cdf="affine", **params)
    cls = PartitionTreeRegressor if family == "tree" else PartitionForestRegressor
    return cls(min_volume_fraction=0.01, **params)


def timed(call, repeats):
    times = []
    for _ in range(repeats):
        value = None  # Release the previous law before measuring a new prediction.
        started = perf_counter()
        value = call()
        times.append(1000 * (perf_counter() - started))
    return median(times), value


def peak_mib():
    divisor = 2**20 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def quantile_metrics(bounds, group, y, training_y):
    levels = np.array([0.1, 0.9])
    pooled = np.quantile(training_y, levels)

    def loss(q):
        residual = y - q
        return np.maximum(levels * residual, (levels - 1) * residual).mean()

    width = bounds[:, 1] - bounds[:, 0]
    return {
        "widths": [
            float(width[group == i].mean()) if (group == i).any() else None
            for i in (0, 1)
        ],
        "pooled_width": pooled[1] - pooled[0],
        "pinball": loss(bounds),
        "pooled_pinball": loss(pooled),
    }


def run(family, mode, rows, queries):
    X, y = data(rows, SEED)
    query, target = data(queries, SEED + 1)
    if mode == "quantized":
        y, target = y.round(2), target.round(2)
    model = estimator(family, mode)
    training_target = (
        y.y if family == "flow" and mode != "quantized" else y
    )
    result = {
        "family": family,
        "mode": mode,
        "rows": rows,
        "queries": queries,
        "workers": os.getenv("RAYON_NUM_THREADS"),
    }
    result["fit_ms"], _ = timed(lambda: model.fit(X, training_target), 1)
    result["fit_peak_mib"] = peak_mib()
    if family.startswith("balancing"):
        result["rust_bytes"] = len(model.estimator_.__getstate__())
    elif family == "flow":
        result["rust_bytes"] = len(model.partition_tree_.__getstate__())
    else:
        result["rust_bytes"] = artifact_size(model.core_)
    result["pickle_bytes"] = len(pickle.dumps(model, protocol=5))
    if family == "flow":
        result["validation_scores"] = sum(map(len, model.validation_losses_))

    if family.startswith("balancing"):
        paired = lambda: model.predict_density(query, target)
    elif family == "flow":
        method = model.predict_pmf if mode == "quantized" else model.predict_pdf
        paired = lambda: method(query, target.y.to_numpy())
    else:
        paired = None
    if paired:
        result["paired_ms"], paired_values = timed(paired, 3)
        assert np.isfinite(paired_values).all()
    result["law_ms"], law = timed(lambda: model.predict_proba(query), 3)
    result["query_peak_mib"] = peak_mib()

    if family.startswith("balancing"):
        np.testing.assert_allclose(
            [row.reference_integral() for row in law], 1, atol=1e-10
        )
    elif family in ("tree", "forest") or mode == "quantized":
        bounds = np.column_stack([law.ppf(p).to_numpy() for p in (0.1, 0.9)])
        if mode == "quantized":
            np.testing.assert_allclose(
                law.pmf(target).to_numpy().ravel(),
                paired_values.ravel(),
                rtol=1e-10,
                atol=1e-12,
            )
        result.update(quantile_metrics(bounds, query.group, target.to_numpy(), y))
    else:
        # Both bounded continuous backends expose physical PDF segments.
        density = [
            sum(h for h, lo, hi in row.pdf_segments() if lo < v <= hi)
            for row, v in zip(law, target.y, strict=True)
        ]
        np.testing.assert_allclose(paired_values, density, rtol=1e-10, atol=1e-12)
        if family == "flow":
            bounds = model.predict_quantiles(query, [0.1, 0.9])
            result.update(quantile_metrics(bounds, query.group, target.to_numpy(), y))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument(
        "--mode",
        choices=["default", "binned", "validation", "quantized"],
        default="default",
    )
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--queries", type=int, default=256)
    args = parser.parse_args()
    if args.mode == "validation" and args.family != "flow":
        parser.error("validation requires flow")
    if args.mode == "quantized" and args.family != "flow":
        parser.error("quantized requires flow")
    if args.rows < 2 or args.queries < 2:
        parser.error("rows and queries must both be at least two")
    print(
        json.dumps(
            run(args.family, args.mode, args.rows, args.queries), allow_nan=False
        )
    )
