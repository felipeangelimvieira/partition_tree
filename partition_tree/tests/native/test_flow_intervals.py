import numpy as np
import pytest
import partitiontree as pt


@pytest.mark.parametrize('bounded_training', [False, True])
def test_continuous_validation_evidence(bounded_training):
    x = pt.PTFrame({'x': np.linspace(0., 1., 24)})
    values = np.linspace(1., 2., 24)
    exact = pt.PTFrame({'y': values})
    bounded = pt.PTFrame({'y': pt.Interval(values, values + .1)})
    train, holdout = (bounded, exact) if bounded_training else (exact, bounded)
    model = pt.FlowPartitionTree(n_rounds=1, n_members=1, validation_criterion='nll')
    prediction = model.fit(x, train, X_val=x, Y_val=holdout).predict(x)
    assert prediction.schema['y'].reference_measure == 'lebesgue'
    assert prediction.schema['y'].resolution is None
    assert np.isfinite(prediction.mean().to_arrow().column('y').to_numpy()).all()


def test_validation_grid_alignment():
    x = pt.PTFrame({'x': np.linspace(0., 1., 24)})
    exact = pt.PTFrame({'y': [1., 2.] * 12})
    grid = exact.quantize({'y': 1.})
    model = pt.FlowPartitionTree(n_rounds=1, n_members=1)
    model.fit(x, grid, X_val=x, Y_val=exact)
    incompatible = exact.quantize({'y': .5})
    with pytest.raises(ValueError):
        model.fit(x, grid, X_val=x, Y_val=incompatible)


def test_bounded_fit_predicts_continuous_events_and_keyed_draws(readings):
    X, _, query = readings
    Y = pt.PTFrame({"time": pt.Interval([0., 1., 2.] * 16, [2., 3., 4.] * 16)})
    validation = pt.PTFrame({
        "time": pt.Interval([2., 1.], [2., 3.], closed=["both", "left"]),
    })
    model = pt.FlowPartitionTree(
        n_rounds=1, n_members=1, max_leaves=1, boundaries_expansion_factor=0.,
        validation_criterion="nll", early_stopping_rounds=None, seed=7,
    )
    model.fit(X, Y, X_val=query.select(["hour"]), Y_val=validation)
    prediction = model.predict(query)
    time = pt.field("time")
    event = (time >= 1.) & (time < 3.)
    for dist in (prediction, prediction.materialize()):
        assert dist.probability(event).to_arrow()["probability"].to_pylist() == pytest.approx([.5, .5])
        assert dist.probability(time == 2.).to_arrow()["probability"].to_pylist() == [0., 0.]
        draws = dist.sample(n=8, seed=11).to_arrow()
        assert draws["query_id"].to_pylist() == ["B"] * 8 + ["A"] * 8
        assert all(0. <= value <= 4. for value in draws["time"].to_pylist())


@pytest.mark.parametrize("low, high, message", [
    ([0., None], [1., None], "row 1: missing interval"),
    ([0., 1.], [1., np.inf], "row 1: non-finite endpoint"),
    ([1, 2**53 + 1], [2, 2**53 + 2], "row 1: inexact endpoint"),
    ([0., 1.], [1.e300, np.nextafter(1., 2.)], "row 1: interval has zero projected probability"),
])
def test_invalid_interval_reports_source_row(low, high, message):
    X = pt.PTFrame({"x": [1., 2.]})
    Y = pt.PTFrame({"y": pt.Interval(low, high)})
    model = pt.FlowPartitionTree(n_rounds=1, n_members=1)
    with pytest.raises(ValueError, match=message):
        model.fit(X, Y)


def test_explicit_ranges_require_a_continuous_affine_base():
    X = pt.PTFrame({"x": [1., 2.]})
    data = {"y": pt.Interval([1, 2], [2, 3])}
    integer = pt.PTFrame(data, schema={"y": pt.Domain.integer()})
    assert pt.all_estimators(integer) == []
    model = pt.FlowPartitionTree(n_rounds=1, n_members=1)
    with pytest.raises(ValueError, match="continuous"):
        model.fit(X, integer)
    constant = pt.PTFrame({"y": pt.Interval([1., 1.], [1., 1.], closed="both")})
    with pytest.raises(ValueError, match="constant"):
        model.fit(X, constant)
    with pytest.raises(ValueError, match="affine"):
        model.set_params(base_cdf="marginal").fit(X, pt.PTFrame(data))


@pytest.mark.parametrize("criterion", ["nll", "mae", "crps"])
def test_grid_validation_requires_a_bin_in_fitted_support(criterion):
    X = pt.PTFrame({"x": [1., 2.] * 12})
    Y = pt.PTFrame({"y": [1., 2.] * 12}).quantize({"y": 1.})
    outside = pt.PTFrame({"y": [100.] * len(X)})
    model = pt.FlowPartitionTree(n_rounds=1, n_members=1, validation_criterion=criterion)
    with pytest.raises(ValueError, match="outside the shared fitted domain"):
        model.fit(X, Y, X_val=X, Y_val=outside)


@pytest.mark.parametrize("seed", [0, 1])
def test_transport_errors_identify_input_row_across_holdout_split(seed):
    X = pt.PTFrame({"x": [0.] * 100})
    Y = pt.PTFrame({
        "y": pt.Interval(
            [0.] * 97 + [.3, .8, 1.],
            [.25] * 97 + [.5, np.nextafter(.8, 1.), 1.],
            closed="both",
        )
    })
    model = pt.FlowPartitionTree(
        n_members=1, n_rounds=2, validation_fraction=.4, validation_criterion="nll",
        max_leaves=2, boundaries_expansion_factor=0., seed=seed, learning_rate=.95,
    )
    with pytest.raises(ValueError, match="row 98"):
        model.fit(X, Y)


def test_refit_combines_point_and_interval_evidence():
    x = pt.PTFrame({"x": [0., 1.] * 24})
    low = np.tile([0., 1., 2., 3.], 12)
    high = low.copy()
    high[32:] = np.minimum(high[32:] + .5, 3.)
    y = pt.PTFrame({"y": pt.Interval(low, high, closed="both")})
    train = pt.PTFrame({"y": low[:32]})
    params = dict(n_members=1, n_rounds=1, max_leaves=4, seed=7, validation_criterion="nll")
    refitted = pt.FlowPartitionTree(**params, refit=True).fit(
        x.take(list(range(32))), train, X_val=x.take(list(range(32, 48))),
        Y_val=y.take(list(range(32, 48))),
    )
    direct = pt.FlowPartitionTree(**params, validation_fraction=0., early_stopping_rounds=None).fit(x, y)
    assert refitted.predict(x).mean().to_arrow().equals(direct.predict(x).mean().to_arrow())
