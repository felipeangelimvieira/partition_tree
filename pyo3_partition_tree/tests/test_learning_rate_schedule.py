"""Direct PyO3 tests for polymorphic learning-rate schedules."""


import numpy as np
import polars as pl
import pytest

from pyo3_partition_tree import PyFlowPartitionTree


@pytest.mark.parametrize(
    "constructor",
    [PyFlowPartitionTree],
    ids=["flow"],
)
@pytest.mark.parametrize(
    "schedule",
    [
        0.3,
        {"kind": "cosine", "initial": 0.3, "final": 0.03},
        {"kind": "exponential", "initial": 0.3, "decay": 0.95},
    ],
    ids=["fixed", "cosine", "exponential"],
)
def test_pyo3_accepts_learning_rate_schedules(constructor, schedule):
    kwargs = {"learning_rate": schedule}
    if constructor is PyFlowPartitionTree:
        kwargs["leaf_smoothing_lambda"] = 0.1

    constructor(**kwargs)


@pytest.mark.parametrize(
    "constructor",
    [PyFlowPartitionTree],
    ids=["flow"],
)
@pytest.mark.parametrize(
    "schedule",
    [
        np.float64(0.3),
        {
            "kind": "cosine",
            "initial": np.float32(0.3),
            "final": np.float64(0.03),
        },
        {
            "kind": "exponential",
            "initial": np.int64(1),
            "decay": np.float32(0.9),
        },
    ],
    ids=["numpy-fixed", "numpy-cosine", "numpy-exponential"],
)
def test_pyo3_accepts_numpy_numeric_learning_rate_values(constructor, schedule):
    kwargs = {"learning_rate": schedule}
    if constructor is PyFlowPartitionTree:
        kwargs["leaf_smoothing_lambda"] = 0.1

    constructor(**kwargs)


@pytest.mark.parametrize(
    "constructor",
    [PyFlowPartitionTree],
    ids=["flow"],
)
def test_pyo3_rejects_numpy_bool_learning_rate_scalar(constructor):
    kwargs = {"learning_rate": np.bool_(True)}
    if constructor is PyFlowPartitionTree:
        kwargs["leaf_smoothing_lambda"] = 0.1

    with pytest.raises(TypeError, match=r"learning_rate.*number.*dictionary"):
        constructor(**kwargs)


@pytest.mark.parametrize(
    "constructor",
    [PyFlowPartitionTree],
    ids=["flow"],
)
@pytest.mark.parametrize(
    "schedule",
    [
        {"kind": "cosine", "initial": np.bool_(True), "final": 0.03},
        {"kind": "cosine", "initial": 0.3, "final": np.bool_(True)},
        {"kind": "exponential", "initial": np.bool_(True), "decay": 0.9},
        {"kind": "exponential", "initial": 0.3, "decay": np.bool_(True)},
    ],
    ids=[
        "cosine-initial",
        "cosine-final",
        "exponential-initial",
        "exponential-decay",
    ],
)
def test_pyo3_rejects_numpy_bool_learning_rate_schedule_fields(
    constructor, schedule
):
    kwargs = {"learning_rate": schedule}
    if constructor is PyFlowPartitionTree:
        kwargs["leaf_smoothing_lambda"] = 0.1

    with pytest.raises(TypeError, match=r"learning_rate.*must be a number"):
        constructor(**kwargs)


@pytest.mark.parametrize(
    "constructor",
    [PyFlowPartitionTree],
    ids=["flow"],
)
@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf], ids=["nan", "posinf", "neginf"]
)
def test_pyo3_rejects_nonfinite_fixed_learning_rates(constructor, value):
    kwargs = {"learning_rate": value}
    if constructor is PyFlowPartitionTree:
        kwargs["leaf_smoothing_lambda"] = 0.1

    with pytest.raises(ValueError, match=r"learning_rate.*positive finite"):
        constructor(**kwargs)


@pytest.mark.parametrize(
    "constructor",
    [PyFlowPartitionTree],
    ids=["flow"],
)
@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf], ids=["nan", "posinf", "neginf"]
)
@pytest.mark.parametrize(
    ("schedule", "field"),
    [
        ({"kind": "cosine", "initial": 0.3, "final": 0.03}, "initial"),
        ({"kind": "cosine", "initial": 0.3, "final": 0.03}, "final"),
        ({"kind": "exponential", "initial": 0.3, "decay": 0.9}, "initial"),
        ({"kind": "exponential", "initial": 0.3, "decay": 0.9}, "decay"),
    ],
    ids=[
        "cosine-initial",
        "cosine-final",
        "exponential-initial",
        "exponential-decay",
    ],
)
def test_pyo3_rejects_nonfinite_learning_rate_schedule_fields(
    constructor, value, schedule, field
):
    schedule = {**schedule, field: value}
    kwargs = {"learning_rate": schedule}
    if constructor is PyFlowPartitionTree:
        kwargs["leaf_smoothing_lambda"] = 0.1

    with pytest.raises(ValueError, match=rf"learning_rate.*{field}.*positive finite"):
        constructor(**kwargs)


@pytest.mark.parametrize(
    "constructor",
    [PyFlowPartitionTree],
    ids=["flow"],
)
@pytest.mark.parametrize(
    ("schedule", "error", "message"),
    [
        (True, TypeError, r"learning_rate.*bool"),
        ("cosine", TypeError, r"learning_rate.*number.*dictionary"),
        (
            {"kind": "cosine", "final": 0.03},
            ValueError,
            r"learning_rate.*initial",
        ),
        (
            {"kind": "cosine", "initial": 0.3, "final": 0.03, "extra": 1},
            ValueError,
            r"learning_rate.*extra",
        ),
        (
            {"kind": "linear", "initial": 0.3, "final": 0.03},
            ValueError,
            r"learning_rate.*kind.*linear",
        ),
        (
            {"kind": "cosine", "initial": "fast", "final": 0.03},
            TypeError,
            r"learning_rate.*initial.*number",
        ),
        (
            {"kind": "cosine", "initial": True, "final": 0.03},
            TypeError,
            r"learning_rate.*initial.*bool",
        ),
        (
            {"kind": "cosine", "initial": 0.3, "final": 0.4},
            ValueError,
            r"learning_rate.*final.*not exceed initial",
        ),
        (
            {"kind": "exponential", "initial": 0.3, "decay": 0.0},
            ValueError,
            r"learning_rate.*decay.*positive",
        ),
        (
            {"kind": "exponential", "initial": 0.3, "decay": 1.1},
            ValueError,
            r"learning_rate.*decay.*at most 1",
        ),
    ],
    ids=[
        "bool",
        "string",
        "missing-initial",
        "extra-key",
        "unknown-kind",
        "nonnumeric-initial",
        "bool-initial",
        "cosine-final-above-initial",
        "zero-decay",
        "decay-above-one",
    ],
)
def test_pyo3_rejects_invalid_learning_rate_schedules(
    constructor, schedule, error, message
):
    kwargs = {"learning_rate": schedule}
    if constructor is PyFlowPartitionTree:
        kwargs["leaf_smoothing_lambda"] = 0.1

    with pytest.raises(error, match=message):
        constructor(**kwargs)


def test_pyo3_flow_rejects_schedule_initial_above_one():
    with pytest.raises(ValueError, match=r"learning_rate.*at most 1.*flow"):
        PyFlowPartitionTree(
            learning_rate={"kind": "exponential", "initial": 1.1, "decay": 0.9},
            leaf_smoothing_lambda=0.1,
        )


def test_pyo3_flow_rejects_rate_one_without_a_positivity_source():
    with pytest.raises(
        ValueError,
        match=(
            r"learning_rate equal to 1.*positive leaf_smoothing_lambda"
            r".*positive leaf_density_floor.*min_samples_xy >= 1.*flow"
        ),
    ):
        PyFlowPartitionTree(
            learning_rate=1.0,
            leaf_smoothing_lambda=0.0,
            leaf_density_floor=0.0,
            min_samples_xy=0.5,
        )


@pytest.mark.parametrize(
    "positivity_source",
    [
        {"leaf_smoothing_lambda": 0.1, "min_samples_xy": 0.0},
        {"leaf_density_floor": 0.1, "min_samples_xy": 0.0},
        {"min_samples_xy": 1.0},
    ],
    ids=["smoothing", "density-floor", "minimum-joint-mass"],
)
def test_pyo3_flow_accepts_rate_one_with_each_positivity_source(
    positivity_source,
):
    PyFlowPartitionTree(learning_rate=1.0, **positivity_source)


@pytest.mark.parametrize("min_gain", [-0.1, np.nan, np.inf, -np.inf])
def test_pyo3_flow_rejects_nonfinite_or_negative_min_gain(min_gain):
    with pytest.raises(ValueError, match=r"min_gain.*finite and non-negative"):
        PyFlowPartitionTree(min_gain=min_gain)


def test_pyo3_flow_exposes_member_major_fitted_exponential_learning_rates():
    x = pl.DataFrame({"x": np.linspace(0.0, 1.0, 40)})
    y = pl.DataFrame({"y": np.linspace(-1.0, 1.0, 40) ** 3})
    model = PyFlowPartitionTree(
        n_rounds=3,
        learning_rate={"kind": "exponential", "initial": 0.4, "decay": 0.5},
        leaf_smoothing_lambda=0.1,
        max_depth=1,
        max_leaves=2,
        seed=7,
    )

    model.fit(x, y, None)

    assert model.fitted_learning_rates()[0] == pytest.approx([0.4, 0.2, 0.1])
