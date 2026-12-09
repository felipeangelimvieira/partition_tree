"""Measure paired evaluation, returned-law construction and repeated evaluation in Rust."""
import argparse
import json

import numpy as np
import polars as pl
from pyo3_partition_tree import (
    Domain,
    PyBalancingPartitionForest,
    PyBalancingPartitionTree,
    PyFlowPartitionTree,
    PyPartitionForest,
    PyPartitionTree,
)

from estimator_release import data, peak_mib, timed


MODELS = {
    "tree": (PyPartitionTree, {}),
    "forest": (PyPartitionForest, {"n_estimators": 8}),
    "balancing": (PyBalancingPartitionTree, {}),
    "balancing-forest": (PyBalancingPartitionForest, {"n_estimators": 8}),
    "flow": (PyFlowPartitionTree, {"n_rounds": 4, "n_members": 2}),
    "flow-quantized": (PyFlowPartitionTree, {
        "n_rounds": 4, "n_members": 2, "dtype_overrides": {"y": Domain.quantized_continuous(0.004)}
    }),
}


def frames(family, rows, seed):
    x, y = data(rows, seed)
    if family == "flow-quantized":
        y["y"] = np.rint(y.y / 0.004) * 0.004
    return pl.from_pandas(x), pl.from_pandas(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cls, extras = MODELS[args.family]
    params = {"max_leaves": 16, **extras}
    params.update(n_jobs=args.workers, seed=42)
    model = cls(**params)
    x, y = frames(args.family, args.rows, 42)
    fit, _ = timed(lambda: model.fit(x, y, None), 1)
    for rows in (1, 256, 4096):
        x, y = frames(args.family, rows, 43)
        direct, paired = timed(lambda: model.predict_density(x, y), 3)
        build, law = timed(lambda: model.predict_distribution(x), 3)
        evaluate, probabilities = timed(lambda: law.density(y), 3)
        np.testing.assert_allclose(paired, probabilities, atol=1e-14, rtol=1e-9)
        assert np.isfinite(probabilities).all() and np.all(np.asarray(probabilities) >= 0)
        print(json.dumps(dict(family=args.family, rows=rows, fit_ms=fit, direct_ms=direct,
                              construct_ms=build, evaluate_ms=evaluate, peak_mib=peak_mib())), flush=True)


if __name__ == "__main__":
    main()
