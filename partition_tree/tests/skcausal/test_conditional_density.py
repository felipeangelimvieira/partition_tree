import numpy as np
import pandas as pd
import pytest

from partition_tree import Domain, skcausal, sklearn, skpro


REGRESSORS = [
    ("PartitionTree", {"max_leaves": 3}),
    ("PartitionForest", {"n_estimators": 2}),
    ("FlowPartitionTree", {"n_rounds": 2, "random_state": 0}),
]


@pytest.mark.parametrize("family,params", REGRESSORS)
def test_continuous_treatment_uses_paired_conditional_pdf(family, params):
    X = pd.DataFrame({"x": np.linspace(0, 1, 48)})
    t = pd.DataFrame({"dose": np.sin(4 * X.x)})
    model = getattr(skpro, family + "Regressor")(**params)
    adapter = getattr(skcausal, family + "Density")(estimator=model)
    fitted = adapter.clone().fit(X, t)
    query = X.iloc[[3, 30, 3]]
    doses = t.iloc[[3, 30, 4]].set_axis(query.index)

    assert fitted.get_tag("density_kind") == "conditional"
    assert not model.is_fitted
    expected = model.clone().fit(X, t).predict_proba(query).pdf(doses)
    np.testing.assert_allclose(
        fitted.predict_density(query, doses.reset_index(drop=True)), expected
    )


@pytest.mark.parametrize(
    "family,params", REGRESSORS[:-1] + [
    ]
)
def test_categorical_treatment_uses_observed_class_probability(family, params):
    X = pd.DataFrame({"x": np.linspace(0, 1, 48)})
    t = pd.DataFrame({"dose": pd.Categorical(np.where(X.x < 0.5, "a", "b"))})
    model = getattr(sklearn, family + "Classifier")(**params)
    fitted = getattr(skcausal, family + "Density")(estimator=model).fit(X, t)
    query = X.iloc[[3, 30, 3]]
    doses = t.iloc[[3, 30, 30]]
    classifier = fitted.estimator_.classifier_
    columns = pd.Index(classifier.classes_).get_indexer(doses.dose)
    expected = classifier.predict_proba(query)[np.arange(len(query)), columns]
    np.testing.assert_allclose(fitted.predict_density(query, doses).ravel(), expected)


@pytest.mark.parametrize("family", ["PartitionTree", "PartitionForest", ])
@pytest.mark.parametrize("categorical", [True, False])
def test_joint_treatment_density(family, categorical):
    X = pd.DataFrame({"x": np.zeros(8)})
    t = pd.DataFrame({"dose": [0., 2.] * 4, "group": [0., 0., 4., 4.] * 2})
    if categorical:
        t["group"] = pd.Categorical(t["group"].map({0.: "a", 4.: "b"}))
    params = {"max_leaves": 1}
    if family == "PartitionForest":
        params.update(n_estimators=2, row_subsampling_per_tree=1.0,
                      row_subsampling_per_tree_with_replacement=False)
    estimator = getattr(skpro, family + "Regressor")(**params)
    model = getattr(skcausal, family + "Density")(estimator=estimator).fit(X, t)
    query = X.iloc[[2, 0, 2]]
    paired = t.iloc[[0, 2, 1]].copy()
    paired["dose"] = [1., 1., 999.]
    values = model.predict_density(query, paired)
    assert values.shape == (3, 1)
    assert values[0, 0] > 0
    np.testing.assert_allclose(values[1:, 0], [values[0, 0], 0.])


@pytest.mark.parametrize("family", ["PartitionTree", "PartitionForest", ])
def test_joint_treatment_density_integrates_over_recording_cells(family):
    X = pd.DataFrame({"x": np.zeros(6)})
    t = pd.DataFrame({
        "dose": [0., 0.25, 0.5] * 2,
        "group": pd.Categorical(["a"] * 3 + ["b"] * 3),
    })
    params = {"dtype_overrides": {"dose": Domain.quantized_continuous(0.25)}}
    if family == "PartitionForest":
        params["n_estimators"] = 2
    estimator = getattr(skpro, family + "Regressor")(**params)
    model = getattr(skcausal, family + "Density")(estimator=estimator).fit(X, t)
    assert model.predict_density(X, t).sum() * 0.25 == pytest.approx(1.)


@pytest.mark.parametrize("family", ["PartitionTree", "PartitionForest"])
@pytest.mark.parametrize("resolution", [0.25, 0.5, 2.0])
@pytest.mark.parametrize("quantization", ["auto", "explicit", None])
@pytest.mark.parametrize("constant_columns", [1, 2])
def test_treatment_density_preserves_measure_under_constant_categories(
    family, resolution, quantization, constant_columns
):
    X = pd.DataFrame({"x": np.zeros(40)})
    t = pd.DataFrame({"dose": np.tile(np.arange(5) * resolution, 8)})
    joint = t.assign(**{
        f"category_{i}": pd.Categorical([f"level_{i}"] * len(t))
        for i in range(constant_columns)
    })
    overrides = (
        {"dose": Domain.quantized_continuous(resolution)}
        if quantization == "explicit" else quantization
    )
    params = {"max_leaves": 1, "dtype_overrides": overrides,
              "boundaries_expansion_factor": 0.0}
    if family == "PartitionForest":
        params.update(n_estimators=2, row_subsampling_per_tree=1.,
                      row_subsampling_per_tree_with_replacement=False)
    estimator = getattr(skpro, family + "Regressor")
    adapter = getattr(skcausal, family + "Density")
    scalar_model = adapter(estimator=estimator(**params)).fit(X, t)
    joint_model = adapter(estimator=estimator(**params)).fit(X, joint)
    query = X.iloc[[0, 2, 4]]
    expected = 1 / ((4 if quantization is None else 5) * resolution)

    np.testing.assert_allclose(scalar_model.predict_density(query, t.iloc[[0, 2, 4]]), expected)
    np.testing.assert_allclose(joint_model.predict_density(query, joint.iloc[[0, 2, 4]]), expected)


@pytest.mark.parametrize("family,params", [
    ("PartitionTree", {"max_leaves": 2}),
    ("PartitionForest", {"n_estimators": 2, "max_leaves": 2}),
    ("FlowPartitionTree", {"n_rounds": 2, "max_leaves": 2}),
])
def test_native_conditional_predictions_keep_treatment_resolution(family, params):
    from partition_tree import PTFrame

    features = PTFrame.from_data({"x": [0., 1., 2., 3.] * 8})
    targets = PTFrame.from_data({"dose": [0., .5, 1., 1.5] * 8}).with_field(
        "dose", logical_dtype="quantized_continuous", resolution=.5
    )
    regressor = getattr(skpro, family + "Regressor")(**params, random_state=5)
    fitted = getattr(skcausal, family + "Density")(estimator=regressor).fit(features, targets)
    law = regressor.clone().fit(features, targets).predict_proba(features)
    doses = targets.to_arrow().to_pandas()
    expected = law.pdf(doses) if law.get_tag("distr:measuretype") == "continuous" else law.pmf(doses)
    np.testing.assert_allclose(fitted.predict_density(features, targets), expected)
