"""Route synthetic tickets using their channel, refund amount and failed login count."""

import pickle
import platform
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, log_loss

from partition_tree.sklearn import PartitionTreeClassifier

SEED = 70221
TEAMS = np.array(["technical", "accounts", "billing"])
CHANNELS = ["email", "self_service", "partner_portal"]


def tickets(rng, n):
    channel = rng.choice(CHANNELS, n, p=[0.5, 0.3, 0.2])
    refunds = np.round(rng.exponential(63, n), 2)
    logins = rng.poisson(1.6, n)
    x = pd.DataFrame(
        {
            "channel": pd.Categorical(channel),
            "refund_amount": refunds,
            "failed_logins": logins,
        }
    )
    likely_team = np.where(
        refunds >= 74, 2, np.where((logins >= 3) | (channel == "partner_portal"), 1, 0)
    )
    offset = rng.choice(3, n, p=[0.88, 0.06, 0.06])
    return x, TEAMS[(likely_team + offset) % 3], TEAMS[likely_team]


def measure(model, x, y):
    raw = model.predict_proba(x)
    named = pd.DataFrame(raw, columns=model.classes_, index=x.index)
    predicted = np.asarray(model.predict(x)).reshape(-1)
    assert named.shape == (len(x), 3)
    assert np.isfinite(raw).all() and (raw >= 0).all()
    np.testing.assert_allclose(raw.sum(axis=1), 1.0, atol=1e-8)
    assert np.array_equal(predicted, named.idxmax(axis=1))
    alphabetic = sorted(named.columns)
    print(
        type(model).__name__,
        "classes",
        model.classes_,
        "accuracy",
        accuracy_score(y, predicted),
        "log_loss",
        log_loss(y, named[alphabetic], labels=alphabetic),
    )
    return named


def main():
    print("python", platform.python_version())
    for dist in [
        "partition-tree",
        "pyo3-partition-tree",
        "numpy",
        "pandas",
        "polars",
        "scikit-learn",
    ]:
        try:
            print(dist, version(dist))
        except PackageNotFoundError:
            print(dist, "unknown distribution version")

    rng = np.random.default_rng(SEED)
    x, y, _ = tickets(rng, 900)
    holdout, truth, dominant = tickets(rng, 300)
    print("seed", SEED, "train", len(x), "holdout", len(holdout))
    print("train frequencies", pd.Series(y).value_counts().to_dict())
    print("oracle top-1 accuracy", accuracy_score(truth, dominant))
    model = PartitionTreeClassifier(max_leaves=20, random_state=SEED)
    print("configuration", model.get_params())
    model.fit(x, y)
    result = measure(model, holdout, truth)
    measure(DummyClassifier(strategy="prior").fit(x, y), holdout, truth)
    print(
        "first ticket",
        holdout.iloc[0].to_dict(),
        "probabilities",
        result.iloc[0].to_dict(),
    )

    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.classes_, model.classes_)
    np.testing.assert_allclose(restored.predict_proba(holdout), result, rtol=0, atol=0)
    print("pickle round-trip", len(holdout), "identical probability rows")

    rollout = holdout.iloc[:9].copy()
    rollout["channel"] = rollout["channel"].cat.add_categories(["messaging"])
    rollout.loc[rollout.index[0], "channel"] = "messaging"
    print("scoring batch with one new channel")
    new_probs = pd.DataFrame(model.predict_proba(rollout), columns=model.classes_)
    np.testing.assert_allclose(new_probs.iloc[1:], result.iloc[1 : len(rollout)])
    np.testing.assert_allclose(new_probs.sum(axis=1), 1.0)
    print("first ticket with messaging", new_probs.iloc[0].to_dict())

    for description, batch in (
        (
            "renamed refund amount",
            holdout.rename(columns={"refund_amount": "refund_total"}),
        ),
        ("dropped refund amount", holdout.drop(columns="refund_amount")),
        ("renamed channel", holdout.rename(columns={"channel": "source"})),
    ):
        try:
            probabilities = measure(model, batch, truth)
        except ValueError as exc:
            print(description, type(exc).__name__, str(exc))
        else:
            changed = (probabilities.idxmax(axis=1) != result.idxmax(axis=1)).sum()
            print(description, "routing changes", changed, "of", len(holdout))

    export = pd.DataFrame(
        [[0, 3, "accounts"], [1, 2, "accounts"], [2, 1, "billing"], [3, 0, "billing"]]
    )
    for target in (export[[2]], export[2], export[[2]].rename(columns={2: "team"})):
        try:
            fitted = PartitionTreeClassifier(random_state=SEED).fit(
                export[[0, 1]], target
            )
            print("headerless export", type(target).__name__, fitted.classes_)
        except (ValueError, KeyError) as exc:
            print(
                "headerless export", type(target).__name__, type(exc).__name__, str(exc)
            )


if __name__ == "__main__":
    main()
