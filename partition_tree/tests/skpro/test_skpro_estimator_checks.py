"""Run skpro's check_estimator suite on all custom estimators and distributions."""

import inspect

import pytest
from skpro.regression.base import BaseProbaRegressor
from skpro.utils.estimator_checks import check_estimator

from partitiontree import skpro
from partitiontree.skpro.distribution import IntervalDistribution


@pytest.mark.parametrize(
    "estimator",
    [
        cls
        for name, cls in inspect.getmembers(skpro, inspect.isclass)
        if not name.startswith("_")
        and issubclass(cls, BaseProbaRegressor)
        and cls.__module__.startswith("partitiontree.skpro.")
    ],
    ids=lambda cls: cls.__name__,
)
def test_check_estimator(estimator):
    results = check_estimator(
        estimator,
        raise_exceptions=True,
    )
    failed = {k: v for k, v in results.items() if v != "PASSED"}
    assert not failed, f"check_estimator failures: {failed}"


def test_check_interval_distribution():
    results = check_estimator(
        IntervalDistribution,
        raise_exceptions=True,
    )
    failed = {k: v for k, v in results.items() if v != "PASSED"}
    assert not failed, f"check_estimator failures: {failed}"
