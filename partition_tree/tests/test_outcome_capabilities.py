import numpy as np
import pytest
import partitiontree as pt
import pyo3_partition_tree as native
from partitiontree import sklearn, skpro, skcausal


CASES = [
    (sklearn.PartitionTreeClassifier, native.PyPartitionTree),
    (sklearn.PartitionForestClassifier, native.PyPartitionForest),
    (sklearn.PartitionTreeRegressor, native.PyPartitionTree),
    (sklearn.PartitionForestRegressor, native.PyPartitionForest),
    (sklearn.FlowPartitionTreeRegressor, native.PyFlowPartitionTree),
    (skpro.PartitionTreeRegressor, native.PyPartitionTree),
    (skpro.PartitionForestRegressor, native.PyPartitionForest),
    (skpro.FlowPartitionTreeRegressor, native.PyFlowPartitionTree),
    (skcausal.PartitionTreeDensity, native.PyPartitionTree),
    (skcausal.PartitionForestDensity, native.PyPartitionForest),
    (skcausal.FlowPartitionTreeDensity, native.PyFlowPartitionTree),
    (skcausal.BalancingPartitionTreeDensity, native.PyBalancingPartitionTree),
    (skcausal.BalancingPartitionForestDensity, native.PyBalancingPartitionForest),
]

@pytest.mark.parametrize('adapter,backend', CASES)
@pytest.mark.parametrize('form,second', [('interval', False), ('interval', True), ('class_set', False)])
def test_public_fit_uses_native_capability_error(adapter, backend, form, second):
    z = np.arange(8, dtype=float)
    X = pt.PTFrame({'x': z})
    columns = {'target_a': z} if second else {}
    columns['target_ab'] = pt.Interval(z, z + 1)
    y = (pt.PTFrame(columns) if form == 'interval' else
         pt.PTFrame.from_observations('target_ab', 'class_set',
             [dict(labels=['blue', 'red'], weights=None)] * len(z)))
    role = 'treatment' if adapter.__module__.startswith('partitiontree.skcausal') else 'target'
    if backend is native.PyFlowPartitionTree and role == 'target' and form == 'interval':
        backend._validate_outcomes(y, role=role)
        if second:
            with pytest.raises(ValueError, match='exactly one target'):
                adapter().fit(X, y)
        return
    with pytest.raises(ValueError) as expected:
        backend._validate_outcomes(y, role=role)
    model = adapter()
    with pytest.raises(ValueError) as actual:
        model.fit(X, y)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize('module', [sklearn, skpro])
def test_flow_bounded_observations_and_validation(module):
    z = np.linspace(0, 1, 16)
    X = pt.PTFrame({'x': z})
    exact = pt.PTFrame({'temperature': z})
    bounded = pt.PTFrame({'temperature': pt.Interval(z, z + .1)})
    model = module.FlowPartitionTreeRegressor(
        n_rounds=1, max_depth=1, validation_criterion='nll',
    ).fit(X, bounded, X_val=X, y_val=exact)
    assert np.isfinite(np.asarray(model.predict(X))).all()
    model.fit(X, exact, X_val=X, y_val=bounded)
    assert np.isfinite(np.asarray(model.predict(X))).all()


def test_capabilities_public_forms():
    model = native.PyPartitionTree()
    assert model.supports(pt.OutcomeForm.QUANTIZED_INTERVAL)
    assert not model.supports(pt.OutcomeForm.EXPLICIT_INTERVAL)


@pytest.mark.parametrize('module', [sklearn, skpro])
def test_failed_refit_preserves_predictions(module):
    z = np.arange(16, dtype=float)
    X = pt.PTFrame({'x': z})
    model = module.PartitionTreeRegressor().fit(X, pt.PTFrame({'temperature': z}))
    before = np.asarray(model.predict(X)).copy()
    names = getattr(model, "feature_names_in_", None)
    with pytest.raises(ValueError, match='explicit interval'):
        model.fit(pt.PTFrame({'different': z}), pt.PTFrame({'temperature': pt.Interval(z, z + 1)}))
    np.testing.assert_array_equal(getattr(model, "feature_names_in_", None), names)
    np.testing.assert_array_equal(np.asarray(model.predict(X)), before)


def test_flow_interval_discovery():
    from partitiontree.core import FlowPartitionTree, all_estimators

    bounded = pt.PTFrame({'temperature': pt.Interval([0., 1.], [1., 2.])})
    assert all_estimators(bounded) == [FlowPartitionTree]


@pytest.mark.parametrize('module', [sklearn, skpro])
def test_flow_mixed_interval_observations_failed_refit(module):
    z = np.linspace(0., 1., 16)
    X = pt.PTFrame({'x': z})
    upper = z.copy()
    upper[::2] += .1
    y = pt.PTFrame({'temperature': pt.Interval(z, upper, closed="both")})
    model = module.FlowPartitionTreeRegressor(
        n_rounds=1, max_depth=1, validation_fraction=0, early_stopping_rounds=None,
    ).fit(X, y)
    before = np.asarray(model.predict(X)).copy()
    assert np.isfinite(before).all()
    invalid = pt.PTFrame({'temperature': pt.Interval(z, np.full(len(z), np.inf))})
    with pytest.raises(ValueError):
        model.fit(X, invalid)
    np.testing.assert_array_equal(np.asarray(model.predict(X)), before)


@pytest.mark.parametrize('module', [sklearn, skpro])
def test_flow_validation_preserves_declared_grid(module):
    z = np.linspace(0., 1., 24)
    X = pt.PTFrame({'x': z})
    exact = pt.PTFrame({'temperature': [1., 2.] * 12})
    grid = exact.quantize({'temperature': 1.})
    model = module.FlowPartitionTreeRegressor(n_rounds=1, n_members=1)
    model.fit(X, grid, X_val=X, y_val=exact)
    with pytest.raises(ValueError, match='incompatible grid'):
        model.fit(X, grid, X_val=X, y_val=exact.quantize({'temperature': .5}))
