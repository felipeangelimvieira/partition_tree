"""Resolve data-dependent sample sizes at the Python fit boundary."""

import math


_SAMPLE_SIZE_RULES = {
    "sqrt": math.sqrt,
    "sqrt2": math.sqrt,
    "sqrt4": lambda n: math.sqrt(math.sqrt(n)),
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
}


def resolve_sample_size(value, n_samples, name, *, fraction=False, integer=False):
    """Translate a named count, preserving the native meaning of numeric inputs."""
    if not isinstance(value, str):
        return value
    if value not in _SAMPLE_SIZE_RULES:
        choices = ", ".join(_SAMPLE_SIZE_RULES)
        raise ValueError(f"{name} must be numeric or one of {choices}")
    if n_samples is None or not math.isfinite(n_samples) or n_samples < 0:
        raise ValueError(f"{name} requires a finite, non-negative training sample size")
    count = _SAMPLE_SIZE_RULES[value](max(1, n_samples)) if n_samples else 0.0
    if fraction:
        if n_samples == 0:
            raise ValueError(f"{name} requires at least one training sample")
        count = min(n_samples, max(1, count))
        ratio = count / n_samples
        # Native samplers multiply by the row count before rounding.
        return math.nextafter(ratio, 1.0) if ratio * n_samples < count else ratio
    return math.ceil(count) if integer else count


def resolve_split_limit(value, n_samples, name):
    """Resolve a split budget against the fitting sample size."""
    if isinstance(value, str):
        return math.floor(resolve_sample_size(value, n_samples, name))
    return value
