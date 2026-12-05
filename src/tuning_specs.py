"""Development search grids and the preprocessing fixed before tuning."""

from itertools import product

from catboost import CatBoostClassifier
from sklearn import compose, ensemble, linear_model, naive_bayes, pipeline, tree
from sklearn import preprocessing as sk_preprocessing

from . import data, preprocessing
from .features import CATEGORICAL_COLUMNS, SERVICE_AREA


AUTOMATIC = "automatic"


class _StopAfterFirstIteration:
    def after_iteration(self, info):
        return False


class AutoRateCatBoostClassifier(CatBoostClassifier):
    """CatBoost that can pair its automatic learning rate with an explicit L2 penalty.

    CatBoost chooses a learning rate from the training data and round count
    only while both the rate and the L2 penalty are unset. With
    ``learning_rate="automatic"``, ``fit`` first reads that rate from a
    one-round fit with the default L2 penalty and the same training rows. It
    then trains with that rate and the requested penalty.
    """

    def fit(self, X, y=None, **kwargs):
        if self.get_params().get("learning_rate") != AUTOMATIC:
            return super().fit(X, y, **kwargs)
        settings = {
            key: value for key, value in self.get_params().items()
            if key not in ("learning_rate", "l2_leaf_reg")
        }
        probe = CatBoostClassifier(**settings).fit(X, y, callbacks=[_StopAfterFirstIteration()])
        rate = probe.get_all_params()["learning_rate"]
        # CatBoost rejects set_params on a fitted model, so update the stored
        # value directly. Restoring "automatic" lets clones resolve the rate
        # again on their own training rows.
        self._init_params["learning_rate"] = rate
        try:
            super().fit(X, y, **kwargs)
        finally:
            self._init_params["learning_rate"] = AUTOMATIC
        self.automatic_learning_rate_ = rate
        return self


MODEL_NAMES = (
    "Logistic regression",
    "Gaussian naive Bayes",
    "Decision tree",
    "Random forest",
    "Histogram gradient boosting",
    "CatBoost",
    "XGBoost",
)

# Effective parameters of the base pipelines. CatBoost and XGBoost resolve
# some unset parameters while fitting. The logistic pipeline has a higher
# solver cap so the regularization trials can converge.
DEFAULT_SEARCH_SETTINGS = {
    "Logistic regression": {"C": 1.0, "class_weight": None, "max_iter": 2000},
    "Gaussian naive Bayes": {"var_smoothing": 1e-9},
    "Decision tree": {"max_depth": None, "min_samples_leaf": 1, "class_weight": None},
    "Random forest": {"n_estimators": 100, "max_features": "sqrt", "min_samples_leaf": 1},
    "Histogram gradient boosting": {
        "learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "early_stopping": "auto",
    },
    "CatBoost": {"learning_rate": AUTOMATIC, "iterations": 1000, "depth": 6, "l2_leaf_reg": 3},
    "XGBoost": {"learning_rate": 0.3, "n_estimators": 100, "max_depth": 6},
}

_LIBRARY_DEFAULT_OVERRIDES = {"Logistic regression": {"max_iter": 100}}


def library_defaults(model_name):
    """Return the effective library defaults for the parameters under study."""
    return DEFAULT_SEARCH_SETTINGS[model_name] | _LIBRARY_DEFAULT_OVERRIDES.get(model_name, {})


def make_pipeline(model_name):
    """Build the default estimator with the previously chosen preprocessing.

    Each model uses the preprocessing option with the highest unrounded mean
    validation AP in its notebook comparison.
    """
    if model_name == "CatBoost":
        transformer = compose.ColumnTransformer(
            [("service_area", "passthrough", [SERVICE_AREA])],
            remainder="passthrough",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        return pipeline.make_pipeline(
            transformer,
            AutoRateCatBoostClassifier(
                cat_features=(*CATEGORICAL_COLUMNS, SERVICE_AREA),
                random_seed=data.RANDOM_STATE,
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
            ),
        )

    area = preprocessing.ServiceAreaFrequencyEncoder()
    dense = True
    if model_name == "Logistic regression":
        numeric = pipeline.make_pipeline(
            preprocessing.LogSkewedNumeric(),
            preprocessing.numeric_zero_imputer(),
            sk_preprocessing.StandardScaler(),
        )
        area = preprocessing.target_encode_service_area()
        model = linear_model.LogisticRegression(max_iter=2000)
        dense = False
    elif model_name == "Gaussian naive Bayes":
        numeric = pipeline.make_pipeline(
            preprocessing.LogSkewedNumeric(), preprocessing.numeric_median_imputer(),
        )
        model = naive_bayes.GaussianNB()
    elif model_name == "Decision tree":
        numeric = preprocessing.numeric_zero_imputer()
        area = sk_preprocessing.OneHotEncoder(handle_unknown="ignore")
        model = tree.DecisionTreeClassifier(random_state=data.RANDOM_STATE)
        dense = False
    elif model_name == "Random forest":
        numeric = preprocessing.numeric_median_imputer()
        model = ensemble.RandomForestClassifier(random_state=data.RANDOM_STATE, n_jobs=1)
    elif model_name == "Histogram gradient boosting":
        numeric = preprocessing.numeric_zero_imputer()
        model = ensemble.HistGradientBoostingClassifier(random_state=data.RANDOM_STATE)
    elif model_name == "XGBoost":
        from xgboost import XGBClassifier

        numeric = preprocessing.numeric_zero_imputer()
        area = preprocessing.target_encode_service_area()
        model = XGBClassifier(random_state=data.RANDOM_STATE, n_jobs=1)
    else:
        raise KeyError(model_name)

    transformer = preprocessing.combine_feature_steps(numeric=numeric, service_area=area)
    if dense:
        transformer.set_params(sparse_threshold=0.0)
    return pipeline.make_pipeline(transformer, model)


def _combinations(**options):
    return [dict(zip(options, values, strict=True)) for values in product(*options.values())]


def parameter_grid(model_name):
    """Return the default and every candidate, in stable order without duplicates."""
    class_weights = (None, "balanced")
    if model_name == "Logistic regression":
        candidates = _combinations(
            C=(0.001, 0.0015, 0.002, 0.003, 0.005, 0.01, 0.03, 0.1, 0.3,
               0.5, 1.0, 2.0, 3.0, 10.0, 30.0, 100.0),
            class_weight=class_weights,
        )
    elif model_name == "Gaussian naive Bayes":
        candidates = _combinations(
            var_smoothing=(1e-12, 1e-11, 1e-10, 5e-10, 1e-9, 2e-9, 5e-9,
                           1e-8, 2e-8, 3e-8, 5e-8, 7e-8, 1e-7, 1.5e-7,
                           2e-7, 3e-7, 4e-7, 5e-7, 1e-6, 1e-5, 1e-4, 1e-3,
                           1e-2, 1e-1, 1.0),
        )
    elif model_name == "Decision tree":
        candidates = _combinations(
            max_depth=(2, 3, 4, 5, 6, 8, 10, 12, 15),
            min_samples_leaf=(25, 100, 250, 500), class_weight=class_weights,
        ) + _combinations(
            max_depth=(None, 6, 15), min_samples_leaf=(1, 2, 5), class_weight=class_weights,
        ) + _combinations(max_depth=(20,), min_samples_leaf=(1,), class_weight=class_weights)
    elif model_name == "Random forest":
        candidates = _combinations(
            max_features=("sqrt", 0.2, 0.33, 0.5, "log2"), min_samples_leaf=(1, 5, 10, 20, 50),
        ) + [{"max_features": "sqrt", "min_samples_leaf": 2}] + _combinations(
            max_features=("sqrt",), min_samples_leaf=(1, 10), n_estimators=(75, 125),
        )
    elif model_name == "Histogram gradient boosting":
        candidates = _combinations(
            learning_rate=(0.05, 0.075, 0.10, 0.125, 0.20),
            max_iter=(50, 75, 100, 125, 200, 400),
            max_leaf_nodes=(15, 23, 31, 39, 63), early_stopping=(False,),
        )
    elif model_name == "CatBoost":
        # The automatic rate depends on the training rows and round count.
        # AutoRateCatBoostClassifier reuses it for explicit L2 penalties.
        candidates = _combinations(
            depth=(3, 4, 6), iterations=(500, 1000, 1500),
            learning_rate=(AUTOMATIC, 0.02, 0.05, 0.10), l2_leaf_reg=(1, 3, 10),
        )
    elif model_name == "XGBoost":
        candidates = _combinations(
            learning_rate=(0.05, 0.10, 0.20, 0.30, 0.40),
            n_estimators=(75, 100, 125, 150, 300, 600, 900), max_depth=(3, 4, 5, 6, 7),
        )
    else:
        raise KeyError(model_name)

    base = DEFAULT_SEARCH_SETTINGS[model_name]
    reference = [{}]
    if model_name in _LIBRARY_DEFAULT_OVERRIDES:
        reference.insert(0, _LIBRARY_DEFAULT_OVERRIDES[model_name].copy())
    return reference + [params for params in candidates if (base | params) != base]
