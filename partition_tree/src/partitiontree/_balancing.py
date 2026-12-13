"""Shared domain declarations for empirical-reference estimators."""

from collections.abc import Mapping

_DOMAIN_KINDS = {"continuous", "categorical", "integer", "quantized_continuous"}


def _canonicalize_dtype_overrides(dtype_overrides):
    """Store PyO3 domains as clone-safe, serializable declarations."""
    if dtype_overrides is None or (
        isinstance(dtype_overrides, str) and dtype_overrides == "auto"
    ):
        return dtype_overrides
    if not isinstance(dtype_overrides, Mapping):
        raise ValueError("dtype_overrides must be None, a mapping, or 'auto'")

    canonical = {}
    for column, domain in dtype_overrides.items():
        if domain == "auto" or (
            isinstance(domain, tuple) and len(domain) == 2 and domain[0] in _DOMAIN_KINDS
        ):
            canonical[str(column)] = domain
            continue
        try:
            kind, resolution = domain.kind, domain.resolution
        except AttributeError as error:
            raise ValueError(
                "dtype_overrides values must be pyo3_partition_tree.Domain objects or 'auto'"
            ) from error
        if kind not in _DOMAIN_KINDS:
            raise ValueError(f"Unsupported density dtype override kind: {kind!r}")
        canonical[str(column)] = (kind, resolution)
    return dtype_overrides if canonical == dtype_overrides else canonical


def _materialize_dtype_overrides(dtype_overrides):
    """Build PyO3 Domain objects only at the Rust backend boundary."""
    if dtype_overrides is None:
        return None

    from pyo3_partition_tree import Domain

    domains = {}
    for column, domain in dtype_overrides.items():
        if isinstance(domain, Domain):
            domains[column] = domain
            continue
        kind, resolution = domain
        if kind == "continuous":
            domains[column] = Domain.continuous()
        elif kind == "categorical":
            domains[column] = Domain.categorical()
        elif kind == "integer":
            domains[column] = Domain.integer()
        else:
            domains[column] = Domain.quantized_continuous(resolution)
    return domains
