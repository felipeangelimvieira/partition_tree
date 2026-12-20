"""Native operations for framework results with specialized representations."""
import numpy as np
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


def interval_batch(core, X, *, over=()):
    core.check_is_fitted()
    backend = core._snapshot.backend
    return (_call_with_pyo3_panic_translation(backend._predict_marginal_interval_batch, X, over=over)
            if over else _call_with_pyo3_panic_translation(backend.predict_interval_batch, X))


def feature_importances(core, *, normalize=True):
    core.check_is_fitted()
    values = _call_with_pyo3_panic_translation(core._snapshot.backend.get_feature_importances, normalize)
    return dict(sorted(values.items(), key=lambda item: item[1], reverse=True))


def treatment_density(core, X, t):
    """Evaluate density per unit treatment volume, including recording cells."""
    core.check_is_fitted()
    return _call_with_pyo3_panic_translation(core._snapshot.backend.predict_density, X, t)


def artifact_size(core) -> int:
    core.check_is_fitted()
    return len(core._snapshot.backend.to_bytes())


def flow_diagnostics(core):
    core.check_is_fitted()
    backend = core._snapshot.backend
    result = dict(
        n_members_=backend.n_members,
        member_layer_counts_=list(backend.member_layer_counts),
        learning_rates_=backend.fitted_learning_rates(),
        split_counts_=backend.fitted_split_counts(),
        validation_losses_=backend.validation_losses,
        target_kind_=backend.target_kind,
    )
    if backend.target_kind == "quantized_continuous":
        result.update(quantized_resolution_=backend.quantized_resolution,
                      quantized_domain_indices_=tuple(backend.quantized_domain_indices),
                      domain_=tuple(backend.quantized_domain))
    return result


def flow_cdf(core, X, values):
    core.check_is_fitted()
    return np.asarray(_call_with_pyo3_panic_translation(
        core._snapshot.backend.predict_cdf, X, values
    ), dtype=np.float64)


def flow_pdf(core, X, values):
    core.check_is_fitted()
    return np.asarray(_call_with_pyo3_panic_translation(
        core._snapshot.backend.predict_pdf, X, values
    ), dtype=np.float64)


def flow_pmf(core, X, values):
    core.check_is_fitted()
    return np.asarray(_call_with_pyo3_panic_translation(
        core._snapshot.backend.predict_pmf, X, values
    ), dtype=np.float64)


def flow_log_prob(core, X, values):
    core.check_is_fitted()
    return np.asarray(_call_with_pyo3_panic_translation(
        core._snapshot.backend.predict_log_prob, X, values
    ), dtype=np.float64)


def flow_quantiles(core, X, levels):
    core.check_is_fitted()
    return np.asarray(_call_with_pyo3_panic_translation(
        core._snapshot.backend.predict_quantiles, X, levels
    ), dtype=np.float64)


def quantized_batch(core, X):
    core.check_is_fitted()
    return _call_with_pyo3_panic_translation(
        core._snapshot.backend.predict_quantized_proba_packed, X
    )


def density_ratio(core, X, t):
    core.check_is_fitted()
    return _call_with_pyo3_panic_translation(core._snapshot.backend.predict_density_ratio, X, t)
