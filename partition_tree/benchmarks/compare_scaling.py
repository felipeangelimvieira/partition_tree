"""Compare two full scaling runs made on the same machine."""

import argparse

import numpy as np
import pandas as pd
from scaling import FAMILIES, FEATURES, ROWS, measure


def measurements(path):
    results = pd.read_csv(path)
    keys = ["family", "rows", "features"]
    expected = pd.MultiIndex.from_product([FAMILIES, ROWS, FEATURES], names=keys)
    times = results.loc[results.kind == "measured"].set_index(
        keys, verify_integrity=True
    )
    times = times[["fit_ms", "predict_ms"]].reindex(expected)
    if not (np.isfinite(times) & (times > 0)).all().all():
        raise ValueError(
            f"{path} must contain positive finite timings for the full grid"
        )
    return times


def slowdowns(base, candidate):
    ratios = candidate / base
    typical = ratios.groupby("family").median()
    print("Median candidate/base time ratios")
    print(typical.round(3))
    spikes = (ratios > 1.5) & (candidate - base > 10)
    if spikes.any().any():
        print("Large individual slowdowns (candidate/base)")
        print(ratios[spikes].dropna(how="all").round(3))
    return typical > 1.25, spikes


def compare(base, candidate, *, confirm=False):
    broad, spikes = slowdowns(base, candidate)
    if confirm and (broad.any().any() or spikes.any().any()):
        families = broad.index[broad.any(axis=1)]
        retry = spikes.any(axis=1) | spikes.index.isin(families, level="family")
        repeated = candidate.copy()
        for case in candidate.index[retry]:
            repeated.loc[case] = measure(*case)
            print(
                f"Rechecked {case} (fit, prediction) in ms: {repeated.loc[case].values}"
            )
        repeated_broad, repeated_spikes = slowdowns(base, repeated)
        broad &= repeated_broad
        spikes &= repeated_spikes
    if broad.any().any() or spikes.any().any():
        raise SystemExit("Estimator scaling regression")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("candidate")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Remeasure slowdowns using the installed candidate on this runner",
    )
    args = parser.parse_args()
    compare(measurements(args.base), measurements(args.candidate), confirm=args.confirm)
