"""Time estimator fits and 100-row probability predictions on nested datasets."""

import argparse
import csv

import numpy as np
import pandas as pd
from estimator_release import FAMILIES, SEED, estimator, timed

ROWS = (100, 1_000, 10_000)
FEATURES = (1, 10, 100, 1_000)


def data(rows, features, seed):
    # Separate streams keep every smaller dataset a prefix of each larger one.
    X = pd.DataFrame(
        {
            f"x{i}": np.random.default_rng([seed, i + 1]).random(rows)
            for i in range(features)
        }
    )
    x = X.x0
    noise = np.random.default_rng([seed, 0]).standard_normal(rows)
    y = 3 * x + 2 * (x >= 0.5) + (0.1 + 0.2 * x) * noise
    return X, y.to_frame("y")


def measure(family, rows, features):
    X, y = data(rows, features, SEED)
    query, _ = data(100, features, SEED + 1)
    target = y.y if family == "flow" else y

    def fit():
        model = estimator(family, "default")
        if family == "flow":
            # Allow splits within the two signal groups even at 100 training rows.
            model.set_params(min_samples_split=10)
        return model.fit(X, target)

    fit().predict_proba(query)
    fit_ms, model = timed(fit, 3)
    predict_ms, law = timed(lambda: model.predict_proba(query), 3)
    means = (
        np.array([row.mean()["y"][0] for row in law])
        if isinstance(law, list)
        else law.mean().y.to_numpy()
    )
    high = query.x0 >= 0.5
    contrast = means[high].mean() - means[~high].mean()
    if not np.isfinite(means).all() or contrast <= 1:
        raise ValueError(
            f"{family} ({rows} × {features}) expected a finite mean difference "
            f"above 1 across the signal jump, got {contrast}"
        )
    return np.array([fit_ms, predict_ms])


def extrapolate(measured):
    """Extend the last tenfold growth ratio on each axis, combining both at the corner."""
    for rows in (*ROWS, 10 * ROWS[-1]):
        for features in (*FEATURES, 10 * FEATURES[-1]):
            if (rows, features) in measured:
                continue
            n, p = min(rows, ROWS[-1]), min(features, FEATURES[-1])
            base = measured[n, p]
            estimate = base.copy()
            if rows > n:
                estimate *= base / measured[n // 10, p]
            if features > p:
                estimate *= base / measured[n, p // 10]
            yield rows, features, *estimate


def run(output):
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["family", "rows", "features", "kind", "fit_ms", "predict_ms"])
    for family in FAMILIES:
        measured = {}
        for rows in ROWS:
            for features in FEATURES:
                times = measure(family, rows, features)
                measured[rows, features] = times
                writer.writerow([family, rows, features, "measured", *times])
                output.flush()
        for rows, features, *times in extrapolate(measured):
            writer.writerow([family, rows, features, "extrapolated", *times])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.output, "w", newline="") as output:
        run(output)
