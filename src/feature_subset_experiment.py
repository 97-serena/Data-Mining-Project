"""Reproduce the report's feature subset comparisons on the ten development folds.

Within each training fold, we fit the model on all 53 predictors, rank the
predictors, refit on the top 30 and top 15, and score the validation fold.
Logistic regression ranks each predictor by the largest absolute coefficient
among its encoded columns. CatBoost ranks predictors by its feature importance.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score

from src import data, preprocessing, tuning
from src.binning_experiment import MODEL_NAMES, RAW, catboost_pipeline, logistic_pipeline
from src.features import CATEGORICAL_COLUMNS, PREDICTOR_COLUMNS, SERVICE_AREA

SUBSET_SIZES = (30, 15)
ALL = len(PREDICTOR_COLUMNS)
INDICATOR_PREFIX = "missingindicator_"


def source_predictor(name):
    """Map an encoded column name back to the predictor it came from."""
    name = name.removeprefix(INDICATOR_PREFIX)
    if name in PREDICTOR_COLUMNS:
        return name
    for column in CATEGORICAL_COLUMNS:
        if name.startswith(f"{column}_"):
            return column
    raise ValueError(f"Cannot map encoded column {name!r} to a predictor")


def rank_predictors(model, fitted):
    """Order predictors from most to least important, breaking ties by schema order."""
    if model == "logistic":
        names = fitted[0].get_feature_names_out()
        weights = pd.Series(np.abs(fitted[-1].coef_[0]), index=[source_predictor(n) for n in names])
        scores = weights.groupby(level=0).max()
    else:
        estimator = fitted[-1]
        scores = pd.Series(estimator.get_feature_importance(), index=estimator.feature_names_)
    scores = scores.reindex(PREDICTOR_COLUMNS).fillna(0.0)
    order = np.lexsort((np.arange(ALL), -scores.to_numpy()))
    return [PREDICTOR_COLUMNS[i] for i in order]


def logistic_subset(columns):
    """Restrict each step of the logistic pipeline to the selected predictors."""
    pipeline = logistic_pipeline(RAW, ())
    transformer = pipeline[0]
    transformer.transformers = [
        (name, step, [column for column in step_columns if column in columns])
        for name, step, step_columns in transformer.transformers
    ]
    return pipeline


def catboost_subset(columns):
    """Fit CatBoost on the selected predictors only, keeping ServiceArea first."""
    pipeline = catboost_pipeline()
    if SERVICE_AREA not in columns:
        pipeline.steps[0] = (pipeline.steps[0][0], ColumnTransformer(
            [], remainder="passthrough", verbose_feature_names_out=False,
        ).set_output(transform="pandas"))
    categories = tuple(c for c in (*CATEGORICAL_COLUMNS, SERVICE_AREA) if c in columns)
    name, estimator = pipeline.steps[-1]
    pipeline.steps[-1] = (name, type(estimator)(**(estimator.get_params() | {"cat_features": categories})))
    return pipeline


def score_fold(model, X, y, training, validation, fold):
    fit_X, fit_y = X.iloc[training], y.iloc[training]
    valid_X, valid_y = X.iloc[validation], y.iloc[validation]
    full = logistic_pipeline(RAW, ()) if model == "logistic" else catboost_pipeline()
    fitted = clone(full).fit(fit_X, fit_y)
    rows = [{
        "Model": MODEL_NAMES[model], "Fold": fold, "Predictors": ALL,
        "AP": average_precision_score(valid_y, fitted.predict_proba(valid_X)[:, 1]),
    }]
    ranking = rank_predictors(model, fitted)
    for size in SUBSET_SIZES:
        columns = [c for c in PREDICTOR_COLUMNS if c in ranking[:size]]
        if model == "logistic":
            subset = clone(logistic_subset(columns)).fit(fit_X, fit_y)
            probability = subset.predict_proba(valid_X)[:, 1]
        else:
            subset = clone(catboost_subset(columns)).fit(fit_X[columns], fit_y)
            probability = subset.predict_proba(valid_X[columns])[:, 1]
        rows.append({
            "Model": MODEL_NAMES[model], "Fold": fold, "Predictors": size,
            "AP": average_precision_score(valid_y, probability),
        })
    return rows


def summarize(results):
    paired = results.pivot_table(index=["Model", "Fold"], columns="Predictors", values="AP")
    difference = paired.sub(paired[ALL], axis="index")
    summary = paired.groupby(level="Model", sort=False).mean().stack().rename("Mean AP").to_frame()
    summary["Mean AP difference"] = difference.groupby(level="Model", sort=False).mean().stack()
    summary["Folds above all predictors"] = difference.gt(0).groupby(level="Model", sort=False).sum().stack()
    return summary.sort_index(level=["Model", "Predictors"], ascending=[True, False])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_NAMES), help="Run only the selected model.")
    parser.add_argument("--jobs", type=int, default=4, help="Number of folds to fit in parallel.")
    parser.add_argument("--output", type=Path, help="Optional CSV path for the fold scores.")
    args = parser.parse_args()

    train = data.load_train()
    X, y = preprocessing.prepare_predictors(train), train["churn"]
    splits = list(tuning.development_splitter().split(X, y))
    models = (args.model,) if args.model else tuple(MODEL_NAMES)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=args.jobs)(
            delayed(score_fold)(model, X, y, training, validation, fold)
            for model in models
            for fold, (training, validation) in enumerate(splits, start=1)
        )
    results = pd.DataFrame([row for fold in rows for row in fold])
    print(summarize(results).to_string(float_format=lambda value: f"{value:.6f}"))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
