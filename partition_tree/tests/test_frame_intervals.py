import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import partitiontree as pt


def test_same_bounds_across_sources():
    expected = None
    for low, high in [([4., 6., None], [4., 8., None]),
                      (np.array([4., 6., np.nan]), np.array([4., 8., np.nan])),
                      (pa.array([4., 6., None]), pa.array([4., 8., None])),
                      (pd.Series([4., 6., None], index=[1, 2, 3]), pd.Series([4., 8., None], index=[3, 2, 1])),
                      (pl.Series([4., 6., None]), pl.Series([4., 8., None]))]:
        # NaN is a value, while missing endpoints represent a missing observation.
        if isinstance(low, np.ndarray):
            low, high = np.ma.masked_invalid(low), np.ma.masked_invalid(high)
        f = pt.PTFrame({'t': pt.Interval(low, high, closed=['both', 'right', 'left'])})
        v = f.intervals('t')
        assert v.is_null().to_pylist() == [False, False, True]
        assert f.observations('t')[0] == dict(low=4., high=4., lower_closed=True, upper_closed=True)
        assert pt.PTFrame({'t': pt.Interval(v)}).intervals('t').equals(v)
        assert f.schema['t'].observation == 'interval'
        assert expected is None or v.equals(expected)
        expected = v


def test_struct_validity_and_closure():
    v = pa.StructArray.from_arrays([pa.array([False, True]), pa.array([2., 1.]),
                                   pa.array([True, False]), pa.array([1., 9.])],
                                  names=['upper_closed', 'high', 'lower_closed', 'low'],
                                  mask=pa.array([False, True]))
    f = pt.PTFrame({'t': pt.Interval(v)})
    assert f.observations('t') == [dict(low=1., high=2., lower_closed=True, upper_closed=False), None]
    assert f.take([1, 0]).rename('t', 'u').intervals('u').to_pylist() == [None, f.observations('t')[0]]
    with pytest.raises(ValueError):
        pt.Interval(v, closed='left')


@pytest.mark.parametrize('low,high,closed', [(float('nan'), 2., 'left'), (2., 1., 'left'),
                                             (1., 1., 'left'), (None, 2., 'left'),
                                             (-float('inf'), 2., 'both'), (1., float('inf'), 'both')])
def test_invalid_interval_values(low, high, closed):
    with pytest.raises(ValueError, match='t.*row 0'):
        pt.PTFrame({'t': pt.Interval([low], [high], closed=closed)})


def test_integer_intervals_and_exact_bounds():
    n = 2**53 + 1
    f = pt.PTFrame({'t': pt.Interval([n], [n + 1], closed='right')}, schema={'t': pt.Domain.integer()})
    assert f.observations('t')[0]['low'] == n
    with pytest.raises(ValueError, match='t.*row 0'):
        pt.PTFrame({'t': pt.Interval([1], [2], closed='neither')}, schema={'t': pt.Domain.integer()})
    with pytest.raises(ValueError, match='t'):
        pt.PTFrame({'t': pt.Interval([n], [float(n + 1)])})


def test_empty_unbounded_and_plain_struct():
    empty = pt.PTFrame({'t': pt.Interval(pa.array([], type=pa.float32()), pa.array([], type=pa.float32()))})
    assert empty.intervals('t').field('low').type == pa.float32()
    f = pt.PTFrame({'t': pt.Interval([-float('inf')], [float('inf')], closed='neither')})
    assert pt.PTFrame(f.to_arrow()).intervals('t').equals(f.intervals('t'))
    raw = pt.PTFrame({'t': f.intervals('t')})
    assert raw.schema['t'].observation == 'point'
    with pytest.raises(ValueError):
        pt.Interval([1], [2, 3])


@pytest.mark.parametrize('closed', ['bogus', ['left']])
def test_empty_intervals_validate_closures(closed):
    with pytest.raises(ValueError):
        pt.Interval([], [], closed=closed)


@pytest.mark.parametrize('closed', [pd.Series(['left', 'right'], index=[11, 12]),
                                  pa.array(['left', 'right']), pl.Series(['left', 'right'])])
def test_closures_pair_by_position(closed):
    f = pt.PTFrame({'t': pt.Interval([1, 2], [2, 3], closed=closed)})
    assert [row['lower_closed'] for row in f.observations('t')] == [True, False]


@pytest.mark.parametrize('low,high', [(pa.array([1], type=pa.int32()), pa.array([2], type=pa.int64())),
                                    (pa.array([2**63], type=pa.uint64()), pa.array([2**63 + 1], type=pa.uint64())),
                                    (pa.array([1], type=pa.int32()), pa.array([2**63 + 1], type=pa.uint64()))])
def test_integer_storage_is_exact(low, high):
    f = pt.PTFrame({'t': pt.Interval(low, high)})
    assert pa.types.is_integer(f.intervals('t').field('low').type)
    assert f.observations('t')[0]['low'] == low[0].as_py()
    assert f.observations('t')[0]['high'] == high[0].as_py()


def test_packed_parent_null_masks_mixed_endpoint_conversion():
    values = pa.StructArray.from_arrays([pa.array([1, 2**53 + 1]), pa.array([1.5, 1.5]),
                                        pa.array([True, True]), pa.array([False, False])],
                                       names=['low', 'high', 'lower_closed', 'upper_closed'],
                                       mask=pa.array([False, True]))
    f = pt.PTFrame({'t': pt.Interval(values)})
    assert f.observations('t') == [dict(low=1., high=1.5, lower_closed=True, upper_closed=False), None]


def test_packed_struct_requires_each_interval_field():
    values = pa.StructArray.from_arrays([pa.array([1.]), pa.array([1.]),
                                        pa.array([2.]), pa.array([True])],
                                       names=['low', 'low', 'high', 'lower_closed'])
    with pytest.raises(ValueError, match='upper_closed'):
        pt.Interval(values)
