"""Native operations for framework results with specialized representations."""


def conditional_batch(core, X):
    return core.predict(X).materialize()._source


def marginal_batch(core, X, *, over):
    core.check_is_fitted()
    return core._snapshot.backend.predict_marginal(X, over=over)
