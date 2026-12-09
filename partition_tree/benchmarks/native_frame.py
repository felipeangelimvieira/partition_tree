"""Measure frame construction, Forest fit and reused prediction in a fresh process."""
import argparse
import json
import resource
import sys
from statistics import median
from time import perf_counter, process_time

import numpy as np
import pyarrow as pa
from pyo3_partition_tree import PTFrame, PyPartitionForest


def tables(case):
    rng = np.random.default_rng(3491)
    rows = 4096
    cols = {
        f"x{i}": pa.array(rng.standard_normal(rows).astype("f4" if case == "f32" else "f8"))
        for i in range(32 if case == "wide" else 4)
    }
    target = np.asarray(cols["x0"]) + 0.05 * rng.normal(size=rows)
    if case == "mixed":
        cols["x2"] = pa.array(rng.normal(size=rows), mask=rng.random(rows) < 0.1)
        cols["class"] = pa.array(rng.choice(["cat", "dog", "duck", "moose"], rows)).dictionary_encode()
    if case == "strings":
        cols["tag"] = pa.array([f"label{i % 733}" for i in rng.permutation(rows)])
    x = pa.table(cols)
    if case == "mixed":
        x = pa.concat_tables([x.slice(i, 512) for i in range(0, rows, 512)])
    return x, pa.table({"y": target})


def clock():
    return np.array([perf_counter(), process_time()])


def benchmark(case, workers):
    x, y = tables(case)
    options = dict(n_estimators=4, max_leaves=12, max_depth=6, n_jobs=workers, seed=42,
                   boundaries_expansion_factor=0.1, min_samples_xy=1., min_samples_y=0.,
                   min_samples_x=0., min_gain=0.)
    warmup = PyPartitionForest(**options)
    warmup.fit(PTFrame.from_data(x.slice(0, 128)), PTFrame.from_data(y.slice(0, 128)))
    warmup.predict(PTFrame.from_data(x.slice(0, 20)))
    samples = {"construct": [], "fit": [], "construct_and_fit": [], "predict": []}
    for _ in range(4):
        model = PyPartitionForest(**options)
        start = clock()
        features, target = PTFrame.from_data(x), PTFrame.from_data(y)
        prepared = clock()
        model.fit(features, target)
        fitted = clock()
        result = model.predict(features)
        predicted = clock()
        samples["construct"].append(prepared - start)
        samples["fit"].append(fitted - prepared)
        samples["construct_and_fit"].append(fitted - start)
        samples["predict"].append(predicted - fitted)
    for _ in range(8):
        start = clock()
        result = model.predict(features)
        samples["predict"].append(clock() - start)
    metrics = {
        key: dict(zip(("wall_ms", "cpu_ms"), (1000 * median(t) for t in zip(*values))))
        for key, values in samples.items()
    }
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(case=case, workers=workers, **metrics,
                peak_mib=rss / (1024**2 if sys.platform == "darwin" else 1024),
                prediction_sum=float(result.to_arrow().column(0).to_numpy().sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["f32", "f64", "mixed", "strings", "wide"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.case, args.workers)))
