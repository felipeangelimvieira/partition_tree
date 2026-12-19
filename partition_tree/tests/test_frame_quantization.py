import numpy as np
import pytest
import pyarrow as pa
import partitiontree as pt


def test_reading_bin_and_representative():
    raw = pt.PTFrame({'t': [-1.5, -0.5, 0.5, 19.8, 20.3, None]})
    q = raw.quantize('t', resolution=1.)
    assert q.representatives('t').to_pylist() == [-1., 0., 1., 20., 20., None]
    assert q.intervals('t').field('low')[4].as_py() == 19.5
    assert q.observations('t')[4] == dict(low=19.5, high=20.5, lower_closed=True, upper_closed=False)
    assert q.to_arrow().column('t').equals(raw.to_arrow().column('t'))
    assert q.schema['t'].resolution == 1.
    assert raw.schema['t'].resolution is None
    assert pt.PTFrame(q.to_arrow()).schema == q.schema
    assert q.quantize({'t': 1.}).schema == q.schema
    assert 'representative' in q._repr_html_()


@pytest.mark.parametrize('step', [True, np.bool_(True), 0., -1., float('nan'), float('inf')])
def test_resolution_validation(step):
    with pytest.raises((ValueError, TypeError)):
        pt.PTFrame({'t': [1.]}).quantize('t', resolution=step)


@pytest.mark.parametrize('values', [[], [None, None]])
def test_empty_grid(values):
    q = pt.PTFrame({'t': pa.array(values, type=pa.float64())}).quantize('t', resolution=.1)
    assert q.representatives('t').to_pylist() == values
    assert q.observations('t') == values


def test_saved_grid_schema():
    q = pt.PTFrame({'t': [0.1, None]}).quantize('t', resolution=.1)
    import pandas as pd
    import polars as pl
    for data in [q.to_arrow().to_pandas(), pl.from_arrow(q.to_arrow())]:
        restored = pt.PTFrame(data, schema=q.schema)
        assert restored.schema == q.schema
        assert restored.observations('t') == q.observations('t')


def test_preview_limits_inspection_and_escapes_names():
    q = pt.PTFrame({'<t>': [0.] * 10 + [1e308]}).quantize('<t>', resolution=1e308)
    html = q._repr_html_()
    assert '&lt;t&gt;' in html
    assert 'raw readings' in html
    assert 'representatives' in html
    assert 'grid resolution' in html


def test_atomic_multiple_measurements():
    raw = pt.PTFrame({'a': [0.1], 'b': [0.2]})
    q = raw.quantize({'a': .1, 'b': .5})
    assert q.schema['a'].resolution == .1
    assert q.schema['b'].resolution == .5
    with pytest.raises(ValueError):
        raw.quantize({'a': .1, 'b': -1.})
    assert raw.schema['a'].resolution is None
    with pytest.raises(ValueError):
        q.quantize('a', resolution=.2)


def test_rejected_grid_inputs():
    for raw in [
        pt.PTFrame({'t': [1]}, schema={'t': pt.Domain.integer()}),
        pt.PTFrame({'t': pt.Interval([0.], [1.])}),
        pt.PTFrame({'t': [1e308]}),
    ]:
        with pytest.raises(ValueError, match='t'):
            raw.quantize('t', resolution=1.)


def test_grid_field_contract_and_updates():
    raw = pt.PTFrame({'t': [0.1, None]})
    q = raw.quantize('t', resolution=.1)
    for frame in [q, pt.PTFrame(q.to_arrow())]:
        assert frame.schema['t'].domain.kind == 'continuous'
        assert frame.schema['t'].observation == 'interval'
    assert q.with_field('t', resolution=.1).schema == q.schema
    assert q.with_field('t', reference_measure='lebesgue').schema['t'].reference_measure == 'lebesgue'
    with pytest.raises(ValueError, match='t'):
        q.with_field('t', logical_dtype='quantized_continuous', resolution=.2)
    html = q._repr_html_()
    assert '[0.05, 0.15000000000000002), None' in html
    assert html.count('raw readings') == 1
    assert 'lower_closed' not in html
