import numpy as np
import pandas as pd
import polars as pl
import pytest
from pyo3_partition_tree import PyBalancingPartitionForest, PyBalancingPartitionTree
from sklearn.exceptions import NotFittedError

from partitiontree.skcausal import (
    FlowPartitionTreeDensity,
    BalancingPartitionForestDensity,
    BalancingPartitionTreeDensity,
)


@pytest.fixture(
    params=[
        (BalancingPartitionTreeDensity, PyBalancingPartitionTree, {}),
        (BalancingPartitionForestDensity, PyBalancingPartitionForest, {"n_estimators": 2}),
    ],
    ids=["tree", "forest"],
)
def estimators(request):
    adapter, native, options = request.param
    return (
        adapter(random_state=2, max_leaves=6, max_x_splits=None, max_y_splits=None, **options),
        native(seed=2, max_leaves=6, **options),
    )


@pytest.mark.parametrize("fit_backend", ["pandas", "polars"])
@pytest.mark.parametrize("treatment_dtype", ["Int64", "category"])
def test_heterogeneous_inputs_match_native_across_backends(
    estimators, fit_backend, treatment_dtype
):
    model, native = estimators
    large = 2**54
    X = pd.DataFrame({
        "identifier": pd.array([large] * 6 + [large + 1] * 6 + [None] * 6, dtype="Int64"),
        "site": pd.Series(["east", "west", None] * 6, dtype=object),
        "status": pd.Series(["open", "closed", None] * 6, dtype="string"),
        "group": pd.Categorical(["b", "a", None] * 6, categories=["b", "a"]),
        "score": [0.25, None, 1.5] * 6,
    })
    low, high = (large, large + 1) if treatment_dtype == "Int64" else ("u", "v")
    t = pd.DataFrame({"dose": pd.array(
        [low] * 5 + [high, low] + [high] * 5 + [low, low, high, high, None, None],
        dtype=treatment_dtype,
    )})
    rows = [6, 0, 12, 8, 2, 14]
    query = X.iloc[rows].assign(
        group=X["group"].iloc[rows].cat.reorder_categories(["a", "b"])
    )
    doses = pd.array([low, low, low, high, high, None], dtype=treatment_dtype)
    if treatment_dtype == "category":
        doses = doses.reorder_categories(["v", "u"])
    paired = pd.DataFrame({"dose": doses})

    X_pol, t_pol = pl.from_pandas(X), pl.from_pandas(t)
    native_X = X_pol.with_columns(pl.col("site", "status").cast(pl.Categorical))
    native_query, paired_pol = native_X[rows], pl.from_pandas(paired)
    native.fit(native_X, t_pol)
    if fit_backend == "pandas":
        model.fit(X, t)
        query, paired = pl.from_pandas(query), paired_pol
        reference = X
    else:
        model.fit(X_pol, t_pol)
        reference = X_pol

    ratios = model.predict_density(query, paired)
    expected = native.predict_density_ratio(native_query, paired_pol)
    assert ratios.shape == (len(rows), 1)
    assert expected[0] != pytest.approx(expected[1])
    np.testing.assert_allclose(ratios.ravel(), expected)

    def cell_ratios(laws):
        return [sorted(cell["normalized_ratio"] for cell in law.cells()) for law in laws]

    laws = model.predict_proba(query)
    assert [law.reference_integral() for law in laws] == pytest.approx([1.0] * len(rows))
    native_laws = native.predict_proba(native_query)
    for actual, expected in zip(cell_ratios(laws), cell_ratios(native_laws), strict=True):
        assert actual == pytest.approx(expected)

    keys, over = ["identifier", "group"], ["site", "status", "score"]
    marginal = model.predict_marginal(query[keys], over=over, reference=reference)
    native_marginal = native.predict_marginal(native_query.select(keys), over=over, reference=native_X)
    np.testing.assert_allclose(
        marginal.probability_mass(paired_pol), native_marginal.probability_mass(paired_pol)
    )


@pytest.mark.parametrize("fit_with_null", [False, True])
@pytest.mark.parametrize(
    "dtype, low, high",
    [(pl.Categorical, "u", "v"), (pl.Int64, 2**54, 2**54 + 1), (pl.Float64, 0.25, 1.5)],
    ids=["categorical", "integer", "continuous"],
)
def test_null_treatment_matches_native(estimators, fit_with_null, dtype, low, high):
    model, native = estimators
    X = pl.DataFrame({"x": ["a"] * 6 + ["b"] * 6}, schema={"x": pl.Categorical})
    t = pl.DataFrame(
        {"dose": [low] * 5 + [None if fit_with_null else high, low] + [high] * 5},
        schema={"dose": dtype},
    )
    query = X[[0, 1, 2]]
    paired = pl.DataFrame({"dose": [low, high, None]}, schema={"dose": dtype})

    native.fit(X, t)
    ratios = model.fit(X, t).predict_density(query, paired)
    assert ratios.shape == (3, 1)
    assert np.all(np.isfinite(ratios) & (ratios >= 0))
    expected = native.predict_density_ratio(query, paired)
    np.testing.assert_allclose(ratios.ravel(), expected)
    np.testing.assert_allclose(model.predict_density(query.tail(1), paired.tail(1)), [[expected[-1]]])


def test_treatment_schema_checks_survive_conversion(estimators):
    model, _ = estimators
    X = pl.DataFrame({"site": ["a", "b"]})
    t = pl.DataFrame({"dose": ["u", "v"]}, schema={"dose": pl.Categorical})
    model.fit(X, t)

    with pytest.raises(ValueError, match="Treatment data schema.*dose"):
        model.predict_density(X, t.rename({"dose": "different"}))
    with pytest.raises(ValueError, match="Treatment data schema"):
        model.predict_density(X, pl.DataFrame({"dose": [0.0, 1.0]}))
    with pytest.raises(ValueError, match="does not match any registered column type"):
        model.predict_density(X, pl.DataFrame({"dose": [0, 1]}).cast({"dose": pl.Datetime}))


def test_nullable_unsigned_integer_inputs_match_signed_inputs(estimators):
    model, _ = estimators
    unsigned = pl.DataFrame({"id": [2**54, 2**54 + 1, None]}, schema={"id": pl.UInt64})
    signed = unsigned.cast(pl.Int64)
    t = pl.DataFrame({"dose": [0.0, 1.0, 0.0]})
    expected = model.fit(signed, t).predict_density(signed, t)
    np.testing.assert_allclose(model.fit(unsigned, t).predict_density(unsigned, t), expected)


def test_predictions_require_fitted_estimator(estimators):
    model, _ = estimators
    X = pd.DataFrame({"site": ["a"]})
    t = pd.DataFrame({"dose": ["u"]})
    with pytest.raises(NotFittedError):
        model.predict_density(X, t)
    with pytest.raises(NotFittedError):
        model.predict_proba(X)
    with pytest.raises(NotFittedError):
        model.predict_marginal(X, over=[], reference=X)


@pytest.mark.parametrize("dtype", ["bool", "boolean", "category"])
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_boolean_treatments_match_string_categories(estimators, dtype, backend):
    model, _ = estimators
    X = pd.DataFrame({"x": [0.0] * 6 + [1.0] * 6})
    values = [False] * 5 + [True, False] + [True] * 5
    if dtype == "boolean":
        values[-1] = None
    treatment = pd.DataFrame({"treated": pd.Series(values, dtype=dtype)})
    original = treatment.copy(deep=True)
    labels = pd.DataFrame({
        "treated": pd.Categorical(treatment["treated"]).rename_categories(str)
    })
    expected = type(model)(**model.get_params()).fit(X, labels).predict_density(X, labels)
    supplied = pl.from_pandas(treatment) if backend == "polars" else treatment

    actual = model.fit(X, supplied).predict_density(X, supplied)

    assert np.isfinite(actual).all()
    assert not np.allclose(expected, 1.0)
    np.testing.assert_allclose(actual, expected)
    pd.testing.assert_frame_equal(treatment, original)


def test_treatment_probabilities_match_public_category_labels(estimators):
    model, _ = estimators
    X = pd.DataFrame({"x": np.zeros(40)})
    t = pd.DataFrame({"dose": pd.Categorical([2, 2, 2, 10] * 10, categories=[2, 10, 15])})
    model.set_params(max_leaves=1).fit(X, t)

    distribution = model.predict_proba(X.iloc[:1])[0]
    labels = distribution.categorical_domain_names("dose")
    probabilities = distribution.category_probabilities()["dose"]
    assert dict(zip(labels, probabilities, strict=True)) == pytest.approx({2: 0.75, 10: 0.25, 15: 0.0})


@pytest.mark.parametrize("dtype", ["bool", "boolean", "category"])
def test_public_treatment_laws_preserve_boolean_names_and_values(estimators, dtype):
    model, _ = estimators
    X = pd.DataFrame({"x": [0.0] * 6 + [1.0] * 6})
    treatment = pd.DataFrame({"treated": pd.Series([False] * 6 + [True] * 6, dtype=dtype)})
    model.fit(X, treatment)

    for law in model.predict_proba(X):
        assert set(law.category_probabilities()) == {"treated"}
        assert law.categorical_domain_names("treated") == [False, True]
        categories = []
        for cell in law.cells():
            assert set(cell["partitions"]) == {"treated"}
            categories.extend(cell["partitions"]["treated"]["categories"])
        assert categories
        assert all(isinstance(value, (bool, np.bool_)) for value in categories)


@pytest.mark.parametrize("dtype", ["bool", "boolean", "category"])
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_marginal_treatment_laws_accept_original_boolean_queries(estimators, dtype, backend):
    model, _ = estimators
    X = pd.DataFrame({"x": np.zeros(4)})
    values = [False, True, True, None if dtype == "boolean" else True]
    treatment = pd.DataFrame({"treated": pd.Series(values, dtype=dtype)})
    model.set_params(max_leaves=1).fit(X, treatment)
    law = model.predict_marginal(X, over=[], reference=X)
    query = pl.from_pandas(treatment) if backend == "polars" else treatment
    mass = [0.25, 0.5, 0.5, 0.25] if dtype == "boolean" else [0.25, 0.75, 0.75, 0.75]
    np.testing.assert_allclose(law.density(query), [1.0] * 4)
    np.testing.assert_allclose(law.probability_mass(query), mass)
    taken = law.take([3, 0])
    selected = query[[3, 0]] if backend == "polars" else query.iloc[[3, 0]]
    np.testing.assert_allclose(taken.probability_mass(selected), np.asarray(mass)[[3, 0]])
    mixture = law.weighted_mixture([[(0, 0.5), (1, 0.5)]], [0, 0])
    selected = query[[0, 1]] if backend == "polars" else query.iloc[[0, 1]]
    np.testing.assert_allclose(mixture.density(selected), [1.0, 1.0])
    np.testing.assert_allclose(mixture.probability_mass(selected), mass[:2])


def test_native_frames_retain_treatment_resolution_and_reference_metadata(estimators):
    from partitiontree import PTFrame

    model, native = estimators
    x = PTFrame({"x": [0.0, 0.0, 1.0, 1.0] * 4})
    y = PTFrame({"dose": [0.1, 0.4, 1.0, 1.3] * 4}).with_field(
        "dose", logical_dtype="quantized_continuous", resolution=0.5
    )
    native.fit(x, y)
    model.fit(x, y)
    np.testing.assert_allclose(model.predict_density(x, y).ravel(), native.predict_density_ratio(x, y))
    law = model.predict_marginal(x.select([]), over=["x"], reference=x)
    queries = PTFrame({"dose": [0.0, 0.5, 1.0, 1.5] * 4})
    expected = native.predict_marginal(x.select([]), over=["x"], reference=x).probability_mass(queries)
    np.testing.assert_allclose(law.probability_mass(queries), expected)
    assert np.all(np.asarray(expected) > 0)
    unsupported = x.with_field("x", reference_measure="lebesgue_plus_zero_atom", atom_weight=0.5)
    with pytest.raises(ValueError, match="reference"):
        model.predict_proba(unsupported)


@pytest.mark.parametrize("native_fit", [False, True])
def test_boolean_treatment_atoms_match_across_frame_types(estimators, native_fit):
    from partitiontree import PTFrame

    model, _ = estimators
    x = pd.DataFrame({"x": [1.0] * 4})
    y = pd.DataFrame({"treated": pd.array([False, True, True, None], dtype="boolean")})
    native_y = PTFrame(y)
    model.set_params(max_leaves=1).fit(x, native_y if native_fit else y)
    law = model.predict_marginal(x, over=[], reference=x)
    np.testing.assert_allclose(law.probability_mass(y if native_fit else native_y), [.25, .5, .5, .25])


@pytest.mark.parametrize("classifier", [False, True])
def test_class_label_extraction_checks_declared_reference_measure(classifier):
    from partitiontree import PTFrame, skcausal, sklearn

    x = PTFrame({"x": [1., 2., 3., 4.]})
    t = PTFrame({"class": [1., 2., 1., 2.]}).with_field(
        "class", reference_measure="lebesgue_plus_zero_atom", atom_weight=0.25
    )
    model = sklearn.PartitionTreeClassifier() if classifier else skcausal.PartitionTreeDensity()
    with pytest.raises(ValueError, match="reference"):
        model.fit(x, t)


@pytest.mark.parametrize("estimator", [BalancingPartitionTreeDensity, BalancingPartitionForestDensity, FlowPartitionTreeDensity])
def test_treatment_role_rejects_ranges(estimator):
    from partitiontree import Interval, PTFrame

    X = PTFrame({"hour": [8., 9., 10., 11.] * 12})
    treatment = PTFrame({"dose": Interval([0.] * len(X), [1.] * len(X))})
    with pytest.raises(ValueError, match=r"treatment.*dose"):
        estimator().fit(X, treatment)
