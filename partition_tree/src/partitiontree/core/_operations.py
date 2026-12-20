"""Native operations for framework results with specialized representations."""
from pyo3_partition_tree import TARGET_PREFIX


def _is_pyo3_panic_exception(exc: BaseException) -> bool:
    exc_type = type(exc)
    return (
        exc_type.__module__ == "pyo3_runtime"
        and exc_type.__name__ == "PanicException"
    )


def _call_with_pyo3_panic_translation(callable_, *args, **kwargs):
    try:
        return callable_(*args, **kwargs)
    except BaseException as exc:
        if _is_pyo3_panic_exception(exc):
            raise ValueError(f"Rust backend panicked: {exc}") from exc
        raise


def conditional_batch(core, X):
    return core.predict(X).materialize()._source


def marginal_batch(core, X, *, over):
    core.check_is_fitted()
    return core._snapshot.backend.predict_marginal(X, over=over)


def row_distributions(core, X, *, over=()):
    core.check_is_fitted()
    backend = core._snapshot.backend
    return (_call_with_pyo3_panic_translation(backend._predict_proba_marginal, X, over=over)
            if over else _call_with_pyo3_panic_translation(backend.predict_proba, X))


def apply_x(core, X):
    core.check_is_fitted()
    return _call_with_pyo3_panic_translation(core._snapshot.backend.apply_x, X)


def apply_xy(core, X, Y):
    core.check_is_fitted()
    for name in Y.columns:
        Y = Y.rename(name, TARGET_PREFIX + name)
    return _call_with_pyo3_panic_translation(core._snapshot.backend.apply_xy, X, Y)


def leaf_info(core):
    core.check_is_fitted()
    return _call_with_pyo3_panic_translation(core._snapshot.backend.get_leaves_info)
