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
    with pytest.raises(ValueError) as expected:
        backend._validate_outcomes(y, role=role)
    model = adapter()
    with pytest.raises(ValueError) as actual:
        model.fit(X, y)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize('module', [sklearn, skpro])
def test_flow_validation_outcome_error(module):
    z = np.arange(8, dtype=float)
    X = pt.PTFrame({'x': z})
    y = pt.PTFrame({'temperature': z})
    validation = pt.PTFrame({'temperature': pt.Interval(z, z + 1)})
    model = module.FlowPartitionTreeRegressor()
    with pytest.raises(ValueError) as expected:
        native.PyFlowPartitionTree._validate_outcomes(validation, role='validation target')
    with pytest.raises(ValueError) as actual:
        model.fit(X, y, X_val=X, y_val=validation)
    assert str(actual.value) == str(expected.value)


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
