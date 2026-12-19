import pyarrow as pa
import polars as pl
import pytest

from pyo3_partition_tree import Domain, Interval, PTFrame, PyFlowPartitionTree, PyPartitionTree


def test_ranges_retain_large_integer_bounds_and_endpoint_closure():
    low = 2**53 + 1
    rows = [None, dict(low=low, high=low + 1, lower_closed=False, upper_closed=True)]
    frame = PTFrame({"exposure": Interval(pa.array(rows))})
    assert frame.select(["exposure"]).observations("exposure") == rows


@pytest.mark.parametrize("low,high", [(0, 1.5), (0.5, 2)])
def test_ranges_accept_mixed_numeric_bounds(low, high):
    rows = [None, dict(low=low, high=high, lower_closed=True, upper_closed=False)]
    frame = PTFrame({"exposure": Interval(pa.array(rows))})
    assert frame.observations("exposure") == rows


def test_ranges_reject_inexact_endpoint_conversion():
    rows = [dict(low=2**53 + 1, high=float(2**53 + 2),
                 lower_closed=True, upper_closed=False)]
    with pytest.raises(ValueError, match="exposure"):
        PTFrame({"exposure": Interval(pa.array(rows))})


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
        if kind == "range":
            PTFrame({"outcome": Interval(pa.array([row]))})
        else:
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
    restored, missing = PTFrame(batch).observations("law")
    assert missing is None
    assert (restored.quantized_mass_segments() if quantized else restored.pdf_segments()) == segments
    assert restored.mean() == mean
    assert restored.total_mass() == mass


def test_malformed_piecewise_bytes_raise_field_error():
    field = pa.field("law", pa.large_binary(), metadata={b"pt.observation": b"piecewise"})
    payloads = pa.array([b"bad"], type=pa.large_binary())
    frame = PTFrame(pa.record_batch([payloads], schema=pa.schema([field])))
    with pytest.raises(ValueError, match="law"):
        frame.observations("law")


def test_interval_arrow_imports_validate_values_and_preserve_storage():
    values = pa.array([dict(low=1., high=2., lower_closed=False, upper_closed=False), None])
    field = pa.field('t', values.type, metadata={b'pt.observation': b'range'})
    frame = PTFrame(pa.record_batch([values], schema=pa.schema([field])))
    assert frame.intervals('t').equals(values)
    assert frame.schema['t'].observation == 'interval'
    field = field.with_metadata({b'pt.observation': b'range', b'pt.logical_dtype': b'integer'})
    with pytest.raises(ValueError, match='t.*row 0'):
        PTFrame(pa.record_batch([values], schema=pa.schema([field])))


@pytest.mark.parametrize('row', [
    dict(low=1., high=None, lower_closed=True, upper_closed=False),
    dict(low=1., high=2., lower_closed=None, upper_closed=False),
    dict(low=1., high=float('inf'), lower_closed=False, upper_closed=True),
])
def test_interval_structs_validate_complete_rows(row):
    values = pa.array([row])
    with pytest.raises(ValueError, match='t.*row 0'):
        PTFrame({'t': Interval(values)})


def test_interval_struct_fields_and_declared_domains():
    for values in [pa.array([dict(low=1., high=2.)]),
                   pa.array([dict(low=1., high=2., lower_closed=True, upper_closed=False, extra=1)])]:
        with pytest.raises(ValueError):
            Interval(values)
    for domain in [Domain.categorical(), Domain.quantized_continuous(1.)]:
        with pytest.raises(ValueError, match='t'):
            PTFrame({'t': Interval([1], [2])}, schema={'t': domain})
    frame = PTFrame({'t': Interval([1], [2])})
    restored = PTFrame({'t': Interval(frame.intervals('t'))}, schema=frame.schema)
    assert restored.schema['t'].domain.kind == 'continuous'
    assert restored.intervals('t').equals(frame.intervals('t'))


@pytest.mark.parametrize('values', [pa.array([1.]), pa.array([dict(low=1., high=2., lower_closed=True, upper_closed=False)])])
def test_interval_arrow_metadata_requires_an_explicit_range_domain(values):
    field = pa.field('t', values.type, metadata={b'pt.observation': b'range',
        b'pt.logical_dtype': b'quantized_continuous', b'pt.resolution': b'1'})
    with pytest.raises(ValueError, match='t'):
        PTFrame(pa.record_batch([values], schema=pa.schema([field])))
