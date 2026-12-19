"""Scalar comparisons and intersections of events on named outputs."""

from dataclasses import dataclass
from math import isnan
from numbers import Integral, Real

import pyarrow as pa
from pyo3_partition_tree import PTFrame


def _category(name, dtype, value):
    """Pass a typed scalar through the same Arrow label conversion used at fit."""
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    if pa.types.is_boolean(dtype):
        valid = isinstance(value, bool)
    elif pa.types.is_integer(dtype):
        valid = type(value) is int
    elif pa.types.is_floating(dtype):
        valid = type(value) in (int, float)
    else:
        valid = isinstance(value, str)
    if not valid:
        raise ValueError(f"Invalid category for {name!r}, expected {dtype}")
    return PTFrame({name: pa.array([value], type=dtype)})


@dataclass(frozen=True, slots=True)
class _Event:
    terms: tuple

    def __bool__(self):
        raise TypeError("Use & between parenthesized comparisons")

    def __and__(self, other):
        if not isinstance(other, _Event):
            return NotImplemented
        return _Event(self.terms + other.terms)

    def resolve(self, schema):
        resolved = []
        for name, op, value in self.terms:
            if name not in schema:
                raise ValueError(f"Unknown output {name!r}")
            if isinstance(value, float) and isnan(value):
                raise ValueError(f"NaN is undefined in a comparison for {name!r}")
            if schema[name].domain.kind == "categorical":
                if op != "==":
                    raise ValueError(f"Categorical output {name!r} has no ordering")
                value = _category(name, schema[name].dtype, value)
            elif isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"Expected a numeric comparison for {name!r}")
            resolved.append((name, op, value))
        return resolved


@dataclass(frozen=True, eq=False, slots=True)
class _Field:
    name: str

    def _compare(self, op, value):
        if isinstance(value, Integral) and not isinstance(value, bool):
            value = int(value)
        elif isinstance(value, Real) and not isinstance(value, bool):
            value = float(value)
        elif not isinstance(value, (str, bool)):
            raise TypeError("Compare an output with a scalar number or label")
        return _Event(((self.name, op, value),))

    def __eq__(self, value):
        return self._compare("==", value)

    def __lt__(self, value):
        return self._compare("<", value)

    def __le__(self, value):
        return self._compare("<=", value)

    def __gt__(self, value):
        return self._compare(">", value)

    def __ge__(self, value):
        return self._compare(">=", value)


def field(name: str) -> _Field:
    """Refer to a named outcome when constructing a probability event."""
    if not isinstance(name, str):
        raise TypeError("Expected an output name")
    return _Field(name)
