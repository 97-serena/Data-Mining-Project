"""Reproduce the report's binning comparisons on the ten development folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from src import data, evaluation, preprocessing, tuning, tuning_specs
from src.automatic_catboost import with_automatic_rate


TENURE = "MonthsInService"
MINUTES = "MonthlyMinutes"
BAND_CUTOFFS = {TENURE: (10, 12, 24), MINUTES: (0, 100, 800)}
RAW = "Raw"
ADD_TENURE = "Add tenure bins"
ADD_BOTH = "Add tenure and usage bins"
REPLACE_BOTH = "Replace tenure and usage with bins"
LOGISTIC_VARIANTS = {
    RAW: (),
    ADD_TENURE: (TENURE,),
    ADD_BOTH: (TENURE, MINUTES),
    REPLACE_BOTH: (TENURE, MINUTES),
}
MODEL_NAMES = {"logistic": "Logistic regression", "catboost": "CatBoost"}


def bands(values, cutoffs):
    """Assign fixed bands, including each cutoff in its lower band."""
    return pd.cut(values, bins=[-np.inf, *cutoffs, np.inf], labels=False)


def logistic_pipeline(variant, columns):
    pipeline = tuning_specs.make_pipeline("Logistic regression")
    pipeline[-1].set_params(C=0.005)
    if columns:
        transformer = pipeline[0]
        if variant == REPLACE_BOTH:
            name, numeric, raw_columns = transformer.transformers[0]
            transformer.transformers[0] = (
                name, numeric, [column for column in raw_columns if column not in columns],
            )
        transformer.transformers.append((
            "bands", OneHotEncoder(handle_unknown="ignore"), [f"{column}Band" for column in columns],
        ))
    return pipeline


def catboost_pipeline():
    pipeline = tuning_specs.make_pipeline("CatBoost")
    name, estimator = pipeline.steps[-1]
    pipeline.steps[-1] = (name, with_automatic_rate(estimator, {
        "depth": 6, "iterations": 300, "l2_leaf_reg": 10,
    }))
    return pipeline


def score_variants(model, variants, y, training, validation, fold):
    fit_y, valid_y = y.iloc[training], y.iloc[validation]
    results = []
    for variant, pipeline, inputs in variants:
        fitted = clone(pipeline).fit(inputs.iloc[training], fit_y)
        probability = fitted.predict_proba(inputs.iloc[validation])[:, 1]
        results.append({
            "Model": MODEL_NAMES[model],
            "Fold": fold,
            "Variant": variant,
            "AP": average_precision_score(valid_y, probability),
            "ROC AUC": roc_auc_score(valid_y, probability),
            "Precision at 10%": evaluation.outreach_scores(valid_y, probability, 0.10)["Precision"],
        })
    return results


def run_experiment(model, X, y, splits, jobs):
    binned = {column: bands(X[column], edges) for column, edges in BAND_CUTOFFS.items()}
    with_bands = X.assign(**{f"{column}Band": values for column, values in binned.items()})
    if model == "logistic":
        variants = [
            (variant, logistic_pipeline(variant, columns), with_bands if columns else X)
            for variant, columns in LOGISTIC_VARIANTS.items()
        ]
    else:
        # CatBoost receives the band numbers directly as numeric features.
        pipeline = catboost_pipeline()
        variants = [
            (RAW, pipeline, X),
            (ADD_BOTH, pipeline, with_bands),
            (REPLACE_BOTH, pipeline, X.assign(**binned)),
        ]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=jobs)(
            delayed(score_variants)(model, variants, y, training, validation, fold)
            for fold, (training, validation) in enumerate(splits, start=1)
        )
    return pd.DataFrame([row for fold in rows for row in fold])


def summarize(results):
    metrics = ["AP", "ROC AUC", "Precision at 10%"]
    means = results.groupby("Variant", sort=False)[metrics].mean()
    paired = results.pivot(index="Fold", columns="Variant", values="AP")
    difference = paired.sub(paired[RAW], axis="index")
    means["Mean AP difference"] = difference.mean()
    means["Folds above raw"] = difference.gt(0).sum()
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_NAMES), help="Run only the selected model.")
    parser.add_argument("--jobs", type=int, default=4, help="Number of folds to fit in parallel.")
    parser.add_argument("--output", type=Path, help="Optional CSV path for the fold scores.")
    args = parser.parse_args()

    train = data.load_train()
    X, y = preprocessing.prepare_predictors(train), train["churn"]
    splits = list(tuning.development_splitter().split(X, y))
    tables = []
    models = (args.model,) if args.model else MODEL_NAMES
    for model in models:
        results = run_experiment(model, X, y, splits, args.jobs)
        print(f"\n{MODEL_NAMES[model]}")
        print(summarize(results).to_string(float_format=lambda value: f"{value:.6f}"))
        tables.append(results)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(tables, ignore_index=True).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
