import pytest
import pyo3_partition_tree as pt


BINDINGS = (
    pt.PyPartitionTree,
    pt.PyPartitionForest,
    pt.PyBalancingPartitionTree,
    pt.PyBalancingPartitionForest,
    pt.PyFlowPartitionTree,
)


@pytest.mark.parametrize('cls', BINDINGS)
def test_binding_capabilities_match_fit(cls):
    model = cls(**({'n_rounds': 2, 'n_members': 1, 'seed': 7}
                   if cls is pt.PyFlowPartitionTree else {}))
    forms = frozenset({pt.OutcomeForm.POINT, pt.OutcomeForm.QUANTIZED_INTERVAL})
    if cls is pt.PyFlowPartitionTree:
        forms |= {pt.OutcomeForm.EXPLICIT_INTERVAL}
    domains = frozenset({'continuous'} if cls is pt.PyFlowPartitionTree
                        else {'continuous', 'integer', 'categorical'})
    assert isinstance(cls.capabilities.target_domains, frozenset)
    assert cls.capabilities.target_domains == model.capabilities.target_domains == domains
    with pytest.raises(AttributeError):
        model.capabilities.target_domains = frozenset()
    assert isinstance(model.capabilities.outcomes, frozenset)
    assert cls.capabilities.outcomes == model.capabilities.outcomes == forms
    for form in (pt.OutcomeForm.POINT, pt.OutcomeForm.QUANTIZED_INTERVAL,
                 pt.OutcomeForm.EXPLICIT_INTERVAL, pt.OutcomeForm.CLASS_SET,
                 pt.OutcomeForm.DISTRIBUTION):
        assert cls.supports(form) == model.supports(form) == (form in forms)
    with pytest.raises(AttributeError):
        model.capabilities.outcomes = frozenset()
    frame = pt.PTFrame({'temperature': pt.Interval([19., 20.], [20., 21.])})
    for role in ('target', 'validation target', 'treatment'):
        if cls is pt.PyFlowPartitionTree and role != 'treatment':
            cls._validate_outcomes(frame, role=role)
            continue
        with pytest.raises(ValueError, match=role + ".*temperature.*explicit interval"):
            cls._validate_outcomes(frame, role=role)
    x = pt.PTFrame({'x': [float(i) for i in range(24)]})
    y = pt.PTFrame({'temperature': [0., 1., 2.] * 8})
    assert y.schema['temperature'].outcome_form == pt.OutcomeForm.POINT
    grid = y.quantize({'temperature': 1.})
    assert grid.schema['temperature'].outcome_form == pt.OutcomeForm.QUANTIZED_INTERVAL
    assert frame.schema['temperature'].outcome_form == pt.OutcomeForm.EXPLICIT_INTERVAL
    model.fit(x, grid)
    assert model.capabilities.outcomes == forms
    before = model.predict_proba(x)[0].mean()
    bad = pt.PTFrame({'temperature': [0.] * 24,
                      'temperature_extra': pt.Interval([0.] * 24, [1.] * 24)})
    message = ('exactly one target' if cls is pt.PyFlowPartitionTree
               else 'temperature_extra.*explicit interval')
    with pytest.raises(ValueError, match=message):
        model.fit(x, bad)
    assert model.predict_proba(x)[0].mean() == pytest.approx(before)
    class_set = pt.PTFrame.from_observations('classes', 'class_set', [{'labels': ['a'], 'weights': None}] * 24)
    with pytest.raises(ValueError, match='classes.*class set'):
        model.fit(x, class_set)
    if cls is pt.PyFlowPartitionTree:
        with pytest.raises(ValueError, match='validation columns must match'):
            model.fit(x, y, X_val=x, y_val=bad)


@pytest.mark.parametrize('quantized', [False, True])
def test_stored_distribution_is_rejected_through_fit(quantized):
    x = pt.PTFrame({'x': [float(i) for i in range(24)]})
    y = pt.PTFrame({'y': [0., 1., 2.] * 8})
    source = pt.PyFlowPartitionTree(n_rounds=2, n_members=1, seed=7) if quantized else pt.PyPartitionTree()
    source.fit(x, y.quantize({'y': 1.}) if quantized else y)
    law = source.predict_proba(x)[0]
    stored = pt.PTFrame.from_observations('law', 'piecewise', [law] * 24)
    for cls in BINDINGS:
        with pytest.raises(ValueError, match='law.*distribution'):
            cls().fit(x, stored)


@pytest.mark.parametrize('name', ['point', 'quantized_interval', 'explicit_interval',
                                  'class_set', 'distribution'])
def test_outcome_form_value(name):
    assert getattr(pt.OutcomeForm, name.upper()).value == name
