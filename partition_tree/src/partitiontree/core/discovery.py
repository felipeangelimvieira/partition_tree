"""Discover native estimator classes by target schema and capabilities."""

from collections.abc import Iterable
from typing import Literal

from pyo3_partition_tree import OutcomeForm, PTFrame
from skbase.lookup import all_objects

from .base import BasePartitionEstimator, _require_frame


def _requirements(values, name):
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, Iterable):
        raise TypeError(f"{name} must be a string or an iterable of strings")
    required = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{name} must contain strings")
        required.add(value)
    return required


def all_estimators(
    Y: PTFrame | None = None,
    *,
    target_domains: str | Iterable[str] = (),
    outcome_forms: str | Iterable[str] = (),
    multioutput: bool | None = None,
    sample_weights: bool | None = None,
    external_validation: bool | None = None,
    unconditional: bool | None = None,
    missing_features: bool | None = None,
    reference: Literal["product", "empirical"] | None = None,
) -> list[type[BasePartitionEstimator]]:
    """Return native estimator classes matching every requested capability.

    Each column of Y adds a required domain and observation form. Multiple
    columns also require multioutput support. Explicit domain and form filters
    accept a string or a collection of strings, all of which must match.
    Boolean filters select an exact tag value. Omit a filter to allow either.

    Discovery inspects the schema only. Fit validates the observations.
    """
    filters = {}
    for key, value in (
        ("multioutput", multioutput),
        ("sample_weights", sample_weights),
        ("external_validation", external_validation),
        ("unconditional", unconditional),
        ("missing_features", missing_features),
    ):
        if value is not None:
            if not isinstance(value, bool):
                raise TypeError(f"{key} must be a boolean or None")
            filters[f"capability:{key}"] = value
    if reference is not None:
        if reference not in ("product", "empirical"):
            raise ValueError("reference must be 'product' or 'empirical'")
        filters["distribution:reference"] = reference

    domains = _requirements(target_domains, "target_domains")
    forms = _requirements(outcome_forms, "outcome_forms")
    if Y is not None:
        _require_frame(Y, "Y")
        fields = Y.schema
        if not fields:
            raise ValueError("Y must have at least one target column")
        if len(fields) > 1:
            if multioutput is False:
                return []
            filters["capability:multioutput"] = True
        scalar_forms = {OutcomeForm.POINT, OutcomeForm.QUANTIZED_INTERVAL}
        if all(field.outcome_form in scalar_forms for field in fields.values()):
            try:
                Y._validate_scalar_schema()
            except ValueError:
                return []
        for field in fields.values():
            if field.domain is None:
                return []
            domains.add(field.domain.kind)
            forms.add(field.outcome_form.value)

    classes = all_objects(
        package_name="partitiontree.core",
        object_types=BasePartitionEstimator,
        filter_tags=filters,
        return_names=False,
    )
    # skbase matches any item in a list. Every requested domain and form must match.
    return [
        cls for cls in classes
        if domains.issubset(cls.get_class_tag("capability:target_domains"))
        and forms.issubset(cls.get_class_tag("capability:outcome_forms"))
    ]
