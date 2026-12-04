#!/usr/bin/env python
"""Reproduce the quantized Flow projected-mass failure from the kin8nm notebook."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGE = ROOT / "partition_tree" / "src"
if str(LOCAL_PACKAGE) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE))

from partition_tree import Domain  # noqa: E402
from partition_tree.skpro import FlowPartitionTreeRegressor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--n-members", type=int, default=9)
    return parser.parse_args()


def load_training_split():
    dataset = fetch_openml("kin8nm", version=1, as_frame=True, parser="auto")
    x = dataset.data
    y = dataset.target.to_frame()
    sampled_index = x.sample(n=min(100_000, len(x)), random_state=42).index
    x = x.loc[sampled_index].copy()
    y = y.loc[sampled_index].copy()
    y = y * 1000 // 1 / 1000
    x_train, _, y_train, _ = train_test_split(
        x, y, test_size=0.25, random_state=42
    )
    return x_train, y_train


def main() -> None:
    args = parse_args()
    x_train, y_train = load_training_split()
    target = str(y_train.columns[0])
    model = FlowPartitionTreeRegressor(
        n_rounds=args.rounds,
        learning_rate=0.2,
        max_depth=1_000_000,
        max_leaves=64,
        min_samples_xy=0.0,
        min_samples_x=2.0,
        min_samples_y=0.0,
        min_samples_split=2.0,
        leaf_smoothing_lambda=0.0,
        min_gain=1e-9,
        base_cdf="affine",
        boundaries_expansion_factor=0.1,
        min_volume_fraction=0.05,
        base_cdf_knots=64,
        random_state=42,
        x_split_backend="histogram",
        n_members=args.n_members,
        row_subsampling_per_tree=0.8,
        col_subsample_per_node=0.8,
        validation_fraction=0.2,
        early_stopping_rounds=30,
        dtype_overrides={target: Domain.quantized_continuous(0.001)},
    )
    print(
        f"Fitting kin8nm rows={len(x_train):,}, rounds={args.rounds}, "
        f"members={args.n_members}",
        flush=True,
    )
    model.fit(x_train, y_train)
    print(f"Fit succeeded: member layers={model.member_layer_counts_}")


if __name__ == "__main__":
    main()
