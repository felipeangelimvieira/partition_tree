import numpy as np
import pytest
import pyo3_partition_tree as pt


@pytest.mark.parametrize('bounded_training', [False, True])
def test_flow_interval_validation_and_continuous_prediction(bounded_training):
    values = np.linspace(1., 2., 24)
    x = pt.PTFrame({'x': values})
    exact = pt.PTFrame({'y': values})
    high = values.copy()
    high[::2] += .1
    bounded = pt.PTFrame({'y': pt.Interval(values, high, closed='both')})
    train, validation = (bounded, exact) if bounded_training else (exact, bounded)
    model = pt.PyFlowPartitionTree(n_rounds=1, n_members=1, validation_criterion='nll')
    model.fit(x, train, X_val=x, y_val=validation)
    laws = model.predict_proba(x)
    assert len(laws) == len(x)
    for law in laws:
        (mean,) = law.mean().values()
        assert np.isfinite(mean).all()
    invalid = pt.PTFrame({'y': pt.Interval(values, np.full(len(values), np.inf))})
    before = laws[0].mean()
    with pytest.raises(ValueError):
        model.fit(x, invalid)
    assert model.predict_proba(x)[0].mean() == pytest.approx(before)
