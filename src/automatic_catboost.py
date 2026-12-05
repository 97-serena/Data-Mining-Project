"""Use CatBoost's automatic CPU Logloss schedule across the L2 grid."""

from functools import lru_cache

import numpy as np
from catboost import CatBoostClassifier
from sklearn.base import clone


class _FirstTree:
    def after_iteration(self, info):
        return False


@lru_cache(maxsize=32)
def _native_rate(rows, iterations):
    # In CPU Logloss with the project defaults and no evaluation set, the schedule
    # depends on the number of training rows and requested iterations. A small
    # one-feature fit lets the pinned library resolve the rate directly.
    index = np.arange(rows)
    probe = CatBoostClassifier(
        iterations=iterations, depth=1, loss_function="Logloss",
        thread_count=1, verbose=False, allow_writing_files=False,
    )
    probe.fit(index.reshape(-1, 1), index % 2, callbacks=[_FirstTree()])
    return probe.learning_rate_


class AutomaticallyRatedCatBoost(CatBoostClassifier):
    """Resolve the native rate on the training data before applying the L2 override."""

    def fit(self, X, y=None, **kwargs):
        self.set_params(learning_rate=_native_rate(len(X), self.get_param("iterations")))
        try:
            return super().fit(X, y, **kwargs)
        finally:
            self._init_params.pop("learning_rate", None)


def with_automatic_rate(estimator, params):
    settings = {key: value for key, value in params.items() if key != "learning_rate"}
    # Leaving default L2 unset lets CatBoost enable its built-in automatic rate.
    if settings["l2_leaf_reg"] == 3:
        settings.pop("l2_leaf_reg")
        return clone(estimator).set_params(**settings)
    return AutomaticallyRatedCatBoost(**(estimator.get_params() | settings))
