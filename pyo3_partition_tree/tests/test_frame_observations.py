import pyarrow as pa
import polars as pl
import pytest

from pyo3_partition_tree import Domain, PTFrame, PyFlowPartitionTree, PyPartitionTree


def test_ranges_retain_large_integer_bounds_and_endpoint_closure():
    low = 2**53 + 1
    rows = [None, dict(low=low, high=low + 1, lower_closed=False, upper_closed=True)]
    frame = PTFrame.from_observations("exposure", "range", rows)
    assert frame.select(["exposure"]).observations("exposure") == rows


@pytest.mark.parametrize("low,high", [(0, 1.5), (0.5, 2)])
def test_ranges_accept_mixed_numeric_bounds(low, high):
    rows = [None, dict(low=low, high=high, lower_closed=True, upper_closed=False)]
    frame = PTFrame.from_observations("exposure", "range", rows)
    assert frame.observations("exposure") == rows


def test_ranges_reject_inexact_endpoint_conversion():
    rows = [dict(low=2**53 + 1, high=float(2**53 + 2),
                 lower_closed=True, upper_closed=False)]
    with pytest.raises(ValueError, match="exposure"):
        PTFrame.from_observations("exposure", "range", rows)


def test_class_sets_preserve_order_missing_weights_and_zero_mass():
    rows = [
        {"labels": ["red", "blue"], "weights": None},
        None,
        {"labels": ["blue", "red"], "weights": [0.0, 1.0]},
    ]
    frame = PTFrame.from_observations("class", "class_set", rows)
    assert frame.observations("class") == rows


def test_integer_class_labels_retain_their_identity():
    rows = [{"labels": [2**53 + 1, 2**53 + 2], "weights": None}]
    frame = PTFrame.from_observations("class", "class_set", rows)
    assert frame.observations("class") == rows


@pytest.mark.parametrize("kind,row", [
    ("range", dict(low=2.0, high=1.0, lower_closed=True, upper_closed=False)),
    ("range", dict(low=1.0, high=1.0, lower_closed=True, upper_closed=False)),
    ("range", dict(low=float("nan"), high=1.0, lower_closed=True, upper_closed=True)),
    ("class_set", dict(labels=["a", "a"], weights=None)),
    ("class_set", dict(labels=["a"], weights=[0.1])),
    ("class_set", dict(labels=["a", "b"], weights=[float("nan"), 1.0])),
    ("class_set", dict(labels=["a", "b"], weights=[1.0])),
])
def test_invalid_observations_identify_the_field(kind, row):
    with pytest.raises(ValueError, match="outcome"):
        PTFrame.from_observations("outcome", kind, [row])


@pytest.mark.parametrize("quantized", [True, False])
def test_stored_native_predictions_outlive_the_model(quantized):
    x = pl.DataFrame({"x": [float(i) for i in range(12)]})
    y = pl.DataFrame({"y": [-0.5, 0.0, 0.5] * 4})
    model = (PyFlowPartitionTree(n_rounds=2, seed=13,
                                 dtype_overrides={"y": Domain.quantized_continuous(0.5)})
             if quantized else PyPartitionTree())
    model.fit(x, y)
    source = model.predict_proba(x.head(1))[0]
    segments = source.quantized_mass_segments() if quantized else source.pdf_segments()
    mean, mass = source.mean(), source.total_mass()
    frame = PTFrame.from_observations("law", "piecewise", [None, source])
    del source, model
    batch = frame.to_arrow().take(pa.array([1, 0]))
    restored, missing = PTFrame.from_data(batch).observations("law")
    assert missing is None
    assert (restored.quantized_mass_segments() if quantized else restored.pdf_segments()) == segments
    assert restored.mean() == mean
    assert restored.total_mass() == mass


def test_malformed_piecewise_bytes_raise_field_error():
    field = pa.field("law", pa.large_binary(), metadata={b"pt.observation": b"piecewise"})
    payloads = pa.array([b"bad"], type=pa.large_binary())
    frame = PTFrame.from_data(pa.record_batch([payloads], schema=pa.schema([field])))
    with pytest.raises(ValueError, match="law"):
        frame.observations("law")
