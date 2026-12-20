import gc

import numpy as np
import pyarrow as pa
import pytest

from pyo3_partition_tree import PTFrame


@pytest.mark.parametrize("rows", [0, 2, 12])
def test_html_preview_is_a_bounded_table(rows):
    frame = PTFrame({
        "<label>": pa.array(["<script>", None] * (rows // 2), type=pa.string()),
    })
    html = frame._repr_html_()
    assert '<table class="dataframe">' in html
    assert html.count("<tr>") == min(rows, 10) + 1
    assert "&lt;label&gt;" in html
    assert f"{rows} rows × 1 columns" in html
    if rows:
        assert "<td>&lt;script&gt;</td>" in html
        assert "<td>None</td>" in html


def test_display_publishes_html_preview():
    pytest.importorskip("IPython")
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    frame = PTFrame({"value": [1.0, None, 3.0]})
    InteractiveShell.instance()
    try:
        with capture_output() as captured:
            result = frame.display()
    finally:
        InteractiveShell.clear_instance()

    assert result is None
    assert len(captured.outputs) == 1
    assert captured.outputs[0].data["text/html"] == frame._repr_html_()


@pytest.mark.parametrize("indices", [[], [0, 1, 0]])
@pytest.mark.parametrize("container", ["batch", "table", "pandas"])
@pytest.mark.parametrize("ordered", [False, True])
def test_dictionary_schema_roundtrip(indices, container, ordered):
    values = pa.DictionaryArray.from_arrays(
        pa.array(indices, type=pa.int8()), pa.array(["medium", "low"]), ordered=ordered
    )
    source = pa.record_batch({"level": values})
    data = source
    if container == "table":
        data = pa.Table.from_batches([source])
    elif container == "pandas":
        data = source.to_pandas()
        source = pa.Table.from_pandas(data, preserve_index=False)
    frame = PTFrame(data).rename("level", "rank").select(["rank"])
    result = frame.to_arrow()
    assert result.schema == pa.schema([source.schema.field("level").with_name("rank")])
    assert frame.schema["rank"].dtype == source.schema.field("level").type
    assert result.column(0).dictionary.to_pylist() == ["medium", "low"]


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_sliced_nullable_float_preserves_bits_and_owns_values(dtype):
    values = np.array([3, 5, np.nan, -0.0, np.inf, 8], dtype=dtype)
    source = pa.array(values, mask=np.array([0, 1, 0, 0, 0, 0], dtype=bool)).slice(1, 4)
    frame = PTFrame(pa.record_batch({"value": source}))
    values.view()[:] = 11
    del values, source
    gc.collect()
    result = frame.to_arrow().column("value")
    assert result.type == pa.from_numpy_dtype(dtype)
    assert result.is_valid().to_pylist() == [False, True, True, True]
    assert np.isnan(result[1].as_py())
    assert np.signbit(result[2].as_py())
    assert result[3].as_py() == np.inf


def test_chunk_dictionaries_preserve_labels_and_unused_levels():
    first = pa.DictionaryArray.from_arrays([0, 1], ["red", "blue", "unused"])
    second = pa.DictionaryArray.from_arrays([0, None], ["blue", "red"])
    table = pa.table({"label": pa.chunked_array([first, second])})
    frame = PTFrame(table)
    labels = frame.to_arrow().column("label")
    assert labels.to_pylist() == ["red", "blue", "blue", None]
    assert "unused" in labels.dictionary.to_pylist()


@pytest.mark.parametrize("chunk_count", [1, 2])
def test_empty_dictionary_table_preserves_levels_metadata_and_owns_values(chunk_count):
    levels = np.array([3, 5], dtype="i8")
    column = pa.DictionaryArray.from_arrays(pa.array([], type=pa.int8()), pa.array(levels))
    schema = pa.schema(
        [pa.field("label", column.type, metadata={b"kind": b"category"})],
        metadata={b"source": b"example"},
    )
    table = pa.Table.from_arrays([pa.chunked_array([column] * chunk_count)], schema=schema)
    frame = PTFrame(table)
    levels[:] = 9
    result = frame.to_arrow()
    assert frame.shape == (0, 1)
    assert result.schema.equals(schema, check_metadata=True)
    assert result.column("label").dictionary.to_pylist() == [3, 5]


def test_empty_pandas_categorical_preserves_unused_levels():
    pd = pytest.importorskip("pandas")
    source = pd.DataFrame({"label": pd.Categorical([], categories=["red", "blue"])})
    result = PTFrame(source).to_arrow()
    assert result.column("label").dictionary.to_pylist() == ["red", "blue"]


def test_empty_dictionary_without_chunks_preserves_schema():
    schema = pa.schema([pa.field("label", pa.dictionary(pa.int8(), pa.string()))])
    table = pa.Table.from_arrays([pa.chunked_array([], type=schema.field("label").type)], schema=schema)
    result = PTFrame(table).to_arrow()
    assert result.schema.equals(schema)
    assert result.column("label").dictionary.to_pylist() == []


def test_projection_and_reuse_preserve_shape_and_metadata():
    frame = PTFrame({"a": np.array([2**53, 2**53 + 1], dtype="i8")})
    described = frame.with_field("a", logical_dtype="integer", reference_measure="counting")
    reused = PTFrame(described)
    assert reused.to_arrow().column("a").to_pylist() == [2**53, 2**53 + 1]
    metadata = reused.select(["a"]).to_arrow().schema.field("a").metadata
    assert metadata[b"pt.reference_measure"] == b"counting"
    assert frame.to_arrow().schema.field("a").metadata is None
    assert reused.select([]).shape == (2, 0)


def test_numpy_matrix_columns_and_external_mutation():
    values = np.arange(12.0).reshape(4, 3)[:, ::-1]
    frame = PTFrame(values)
    values[0, 0] = 100
    assert frame.column_names == ["0", "1", "2"]
    assert frame.to_arrow().column("0").to_pylist() == [2, 5, 8, 11]
    assert PTFrame(np.empty((4, 0))).shape == (4, 0)
    assert PTFrame(pa.table({"a": range(4)}).select([])).shape == (4, 0)


def test_ambiguous_names_and_invalid_measures_report_field():
    duplicate = pa.RecordBatch.from_arrays([pa.array([1]), pa.array([2])], names=["a", "a"])
    with pytest.raises(ValueError, match="a"):
        PTFrame(duplicate)
    frame = PTFrame({"value": [1.0, 2.0]})
    with pytest.raises(ValueError, match="value"):
        frame.with_field("value", reference_measure="lebesgue_plus_zero_atom", atom_weight=-1)


def test_numpy_byte_order_and_long_double():
    swapped = np.array([1.5, -0.0], dtype=">f4")
    wide = np.array([np.longdouble(1), np.nextafter(np.longdouble(1), np.longdouble(2))])
    batch = PTFrame({"swapped": swapped, "wide": wide}).to_arrow()
    assert batch.column("swapped").to_pylist() == [1.5, -0.0]
    assert np.signbit(batch.column("swapped")[1].as_py())
    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        assert batch.column("wide").to_pylist() == wide.tolist()
    else:
        stored = batch.column("wide").field("raw").to_pylist()
        assert np.frombuffer(b"".join(stored), dtype=wide.dtype).tolist() == wide.tolist()
        assert batch.schema.field("wide").metadata[b"pt.numpy_dtype"] == wide.dtype.str.encode()


def test_pandas_extended_float_and_index():
    pd = pytest.importorskip("pandas")
    source = pd.DataFrame({"value": np.array([1.5, np.nan], dtype=np.longdouble)}, index=[3, 5])
    result = PTFrame(source).to_arrow()
    assert result.schema.names == ["value"]
    assert result.column("value").is_valid().to_pylist() == [True, False]


def test_named_and_unnamed_arrow_strings():
    values = pa.array(["", None, "漢字"], type=pa.large_utf8())
    assert PTFrame(values).to_arrow().column("0").equals(values)
    assert PTFrame({"name": values}).to_arrow().column("name").equals(values)


@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.longdouble])
def test_mapping_columns_require_one_dimensional_arrays(dtype):
    with pytest.raises(ValueError, match="one-dimensional"):
        PTFrame({"value": np.ones((3, 2), dtype=dtype)})


def test_gather_and_rename_preserve_values_nulls_and_metadata():
    frame = PTFrame({"a": [1, None, 3]}).with_field("a", logical_dtype="integer")
    sample = frame.rename("a", "sample").take([2, 1, 2]).to_arrow()
    assert sample.column("sample").to_pylist() == [3, None, 3]
    assert sample.schema.field("sample").metadata[b"pt.logical_dtype"] == b"integer"
    assert frame.take([]).shape == (0, 1)
    with pytest.raises(ValueError):
        frame.take([3])

def test_extended_float_fits_with_its_exact_numeric_values():
    from pyo3_partition_tree import PyPartitionTree

    values = np.ma.array(np.arange(32, dtype=np.longdouble), mask=np.arange(32) % 4 == 0)
    y = PTFrame({"y": np.arange(32, dtype=np.float64)})
    model = PyPartitionTree(max_leaves=3)
    x = PTFrame({"x": values})
    model.fit(x, y)
    expected = PTFrame({"x": values.astype(np.float64)})
    assert model.predict(x).to_arrow().equals(model.predict(expected).to_arrow())


def test_extended_projection_reports_original_row_on_loss():
    from pyo3_partition_tree import PyPartitionTree

    numeric = pa.array([1.0, None, None, 2.0], type=pa.float64())
    source = pa.StructArray.from_arrays(
        [pa.array([b"ab"] * 4, type=pa.binary(2)), numeric],
        names=["raw", "numeric"], mask=pa.array([False, True, False, False])
    )
    schema = pa.schema([pa.field("reading", source.type, metadata={b"pt.numpy_dtype": b"<V2"})])
    x = PTFrame(pa.record_batch([source], schema=schema))
    with pytest.raises(ValueError, match=r"reading.*row 2.*exactly representable"):
        PyPartitionTree().fit(x, PTFrame({"y": [0., 1., 2., 3.]}))


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float8_e4m3fn"])
def test_nonstandard_float_bits_validity_and_exact_numeric_projection(dtype_name):
    from pyo3_partition_tree import PyPartitionTree

    dtype = getattr(pytest.importorskip("ml_dtypes"), dtype_name)
    raw = np.array([0., -0., 1.5, 2., np.nan, 3.], dtype=dtype)
    values = np.ma.array(raw, mask=[False, False, False, True, False, False])
    x = PTFrame({"x": values})
    col = x.to_arrow().column("x")
    assert b"".join(col.field("raw").to_pylist()) == raw.tobytes()
    assert col.is_null().to_pylist() == [False, False, False, True, False, False]
    numeric = col.field("numeric").to_numpy()
    np.testing.assert_array_equal(numeric, raw.astype(np.float64))
    assert np.signbit(numeric[1])
    y = PTFrame({"y": np.arange(len(raw), dtype=np.float64)})
    model = PyPartitionTree(max_leaves=2)
    model.fit(x, y)
    expected = PTFrame({"x": values.astype(np.float64)})
    assert model.predict(x).to_arrow().equals(model.predict(expected).to_arrow())


def test_extended_float_marginal_reference_and_target_queries():
    from pyo3_partition_tree import PyPartitionTree

    dtype = pytest.importorskip("ml_dtypes").bfloat16
    x = PTFrame({"a": np.array([0, 0, 1, 1] * 8, dtype=dtype),
                           "b": np.tile([0., 1.], 16)})
    y = PTFrame({"y": np.array([1., 2., 3., 4.] * 8, dtype=dtype)})
    model = PyPartitionTree(max_leaves=3)
    model.fit(x, y)
    laws = model.predict_marginal(x.select(["a"]), over=["b"], reference=x)
    y64 = PTFrame({"y": np.tile([1., 2., 3., 4.], 8)})
    np.testing.assert_array_equal(laws.cdf(y), laws.cdf(y64))
    np.testing.assert_array_equal(model.predict_density(x, y), model.predict_density(x, y64))


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason="NumPy longdouble uses binary64")
def test_longdouble_preserves_sub_binary64_increments_until_fitting():
    from pyo3_partition_tree import PyPartitionTree

    next_value = np.nextafter(np.longdouble(1), np.longdouble(2))
    values = np.array([0, next_value, 2], dtype=np.longdouble)
    x = PTFrame({"reading": values})
    col = x.to_arrow().column("reading")
    assert b"".join(col.field("raw").to_pylist()) == values.tobytes()
    assert col.field("numeric").to_pylist() == [0., None, 2.]
    with pytest.raises(ValueError, match=r"reading.*row 1.*exactly representable"):
        PyPartitionTree().fit(x, PTFrame({"y": [2., 1., 0.]}))


def test_frame_schema_and_ownership():
    import pyo3_partition_tree as pt

    a = np.array([20, 21, 22], dtype=np.int64)
    f = pt.PTFrame({"t": a, "code": [1, 2, 1]},
                   schema={"t": pt.Domain.continuous(), "code": pt.Domain.categorical()})
    a[0] = 99
    assert f.schema["t"].domain.kind == "continuous"
    assert f.schema["t"].dtype == pa.int64()
    assert f.take([1, 0, 1]).to_arrow().column("t").to_pylist() == [21, 20, 21]
    assert pt.PTFrame(f.to_arrow()).schema == f.schema
    assert pt.PTFrame(f.to_arrow(), schema=f.schema).schema == f.schema
    assert f.select([]).shape == (3, 0)
    with pytest.raises((AttributeError, TypeError)):
        f.schema["t"].observation = "interval"
    with pytest.raises(TypeError):
        f.schema["t"] = f.schema["code"]
    partial = pt.PTFrame({"x": [1], "s": ["a"]}, schema={"x": pt.Domain.continuous()})
    assert partial.schema["s"].domain.kind == "categorical"
    assert partial.schema["x"].domain.kind == "continuous"
    with pytest.raises(ValueError, match="unknown|missing"):
        pt.PTFrame({"x": [1]}, schema={"missing": pt.Domain.integer()})
    with pytest.raises((ValueError, pa.ArrowInvalid)):
        pt.PTFrame({"x": [1], "y": [1, 2]})
    with pytest.raises(ValueError, match="duplicate"):
        pt.PTFrame(pa.record_batch([pa.array([1]), pa.array([2])], names=["x", "x"]))


def test_empty_frame_keeps_field_contract():
    import pyo3_partition_tree as pt

    f = pt.PTFrame({"t": pa.array([], type=pa.int64())},
                   schema={"t": pt.Domain.continuous()})
    assert f.shape == (0, 1)
    assert f.schema["t"].dtype == pa.int64()
    assert f.schema["t"].observation == "point"
    assert pt.PTFrame(f.to_arrow()).schema == f.schema
    assert pt.PTFrame(f.to_arrow(), schema=f.schema).schema == f.schema
    assert pt.PTFrame(np.empty((3, 0))).shape == (3, 0)


def test_declared_domain_conflicts_are_reported():
    import pyo3_partition_tree as pt
    f = pt.PTFrame({"reading": [20]}, schema={"reading": pt.Domain.continuous()})
    with pytest.raises(ValueError, match="conflicting"):
        pt.PTFrame(f, schema={"reading": pt.Domain.integer()})


def test_categorical_reference_measure_requires_counting():
    f = PTFrame({"class": ["a", "b"]})
    with pytest.raises(ValueError, match="reference measure"):
        f.with_field("class", reference_measure="lebesgue_plus_zero_atom", atom_weight=0.25)


def test_saved_schema_rejects_conflicting_semantics():
    import pyo3_partition_tree as pt

    inferred = pt.PTFrame({"x": [1, 2]}).schema
    continuous = pt.PTFrame({"x": [1, 2]}, schema={"x": pt.Domain.continuous()})
    with pytest.raises(ValueError, match="x.*conflict"):
        pt.PTFrame(continuous, schema=inferred)
    mixed = continuous.with_field("x", reference_measure="lebesgue_plus_zero_atom", atom_weight=1.)
    with pytest.raises(ValueError, match="x.*conflict"):
        pt.PTFrame(mixed, schema=continuous.schema)


def test_saved_schema_restores_contract_and_preserves_source_metadata():
    import pyo3_partition_tree as pt

    saved = pt.PTFrame({"x": [1, 2]}, schema={"x": pt.Domain.continuous()}).schema
    source = pa.record_batch([pa.array([1, 2])], schema=pa.schema([
        pa.field("x", pa.int64(), metadata={"source": "sensor"})]))
    restored = pt.PTFrame(source, schema=saved)
    assert restored.schema == saved
    assert restored.to_arrow().schema.field("x").metadata[b"source"] == b"sensor"


def test_constructor_rejects_conflicting_quantization_resolution():
    import pyo3_partition_tree as pt

    frame = pt.PTFrame({"x": [1, 2]}, schema={"x": pt.Domain.quantized_continuous(1.)})
    with pytest.raises(ValueError, match="x.*conflict"):
        pt.PTFrame(frame, schema={"x": pt.Domain.quantized_continuous(2.)})
    with pytest.raises(ValueError, match="x.*conflict"):
        pt.PTFrame(frame, schema=pt.PTFrame({"x": [1, 2]}).schema)


def test_saved_schema_checks_dtype_and_dictionary_ordering():
    dictionary = pa.DictionaryArray.from_arrays(pa.array([0, 1]), pa.array(["a", "b"]), ordered=True)
    saved = PTFrame({"x": dictionary}).schema
    unordered = pa.DictionaryArray.from_arrays(dictionary.indices, dictionary.dictionary, ordered=False)
    with pytest.raises(ValueError, match="x.*dtype"):
        PTFrame({"x": unordered}, schema=saved)
    with pytest.raises(ValueError, match="x.*dtype"):
        PTFrame({"x": [1., 2.]}, schema=PTFrame({"x": [1, 2]}).schema)


def test_saved_schema_restores_compatible_semantic_metadata_exactly():
    saved = PTFrame({"x": [1, 2]}).schema
    source = pa.record_batch([pa.array([1, 2])], schema=pa.schema([
        pa.field("x", pa.int64(), metadata={"pt.observation": "point", "source": "sensor"})]))
    restored = PTFrame(source, schema=saved)
    assert restored.schema == saved
    assert restored.to_arrow().schema.field("x").metadata == {b"source": b"sensor"}
