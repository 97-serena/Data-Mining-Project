"""Tune the project pipelines on development folds and retain reusable scores."""

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, hash as joblib_hash, parallel_config
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

from src import data, preprocessing, tuning_specs


ARCHIVE = Path(__file__).resolve().parents[1] / "dataset" / "validation_archive.json"


def development_splitter():
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=data.RANDOM_STATE)


def _configuration_id(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]


def _pipeline_with(pipeline, params):
    configured = clone(pipeline)
    name, estimator = configured.steps[-1]
    configured.steps[-1] = (name, _estimator_with(estimator, params))
    return configured


def _estimator_with(estimator, params):
    if params.get("learning_rate") == "automatic":
        from src.automatic_catboost import with_automatic_rate

        return with_automatic_rate(estimator, params)
    return clone(estimator).set_params(**params)


def _signature(pipeline, X, y, splits):
    versions = tuple(version(name) for name in ("catboost", "scikit-learn", "xgboost", "pandas", "numpy"))
    sources = tuple(Path(preprocessing.__file__).with_name(name).read_bytes() for name in ("preprocessing.py", "features.py"))
    return joblib_hash((pipeline, X, y, splits, versions, sources))


def archive_fingerprints(X, y, splitter):
    """Bind imported scores to the verified input data, splits and pipelines."""
    splits = list(splitter.split(X, y))
    return {name: _signature(tuning_specs.make_pipeline(name), X, y, splits) for name in tuning_specs.MODEL_NAMES}


def _archived_records(model_name, signature, folds):
    if not ARCHIVE.is_file():
        return {}
    with ARCHIVE.open() as handle:
        archive = json.load(handle)
    if archive.get("fingerprints", {}).get(model_name) != signature:
        return {}
    return {
        _configuration_id(record["parameters"]): record
        for record in archive["models"].get(model_name, [])
        if len(record["fold_ap"]) == folds
    }


def _save_scores(path, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        np.save(handle, scores, allow_pickle=False)
    temporary.replace(path)


_BOOSTING_ROUNDS = {"CatBoost": "iterations", "XGBoost": "n_estimators", "Histogram gradient boosting": "max_iter"}


def _boosting_groups(model_name, rounds_key, pending):
    """Group fixed schedules whose rounds can be scored from one fitted sequence."""
    groups = {}
    for key, params, path in pending:
        if (
            rounds_key not in params
            or (model_name == "CatBoost" and params.get("learning_rate") == "automatic")
            or (model_name == "Histogram gradient boosting" and params.get("early_stopping") is not False)
        ):
            groups["default", key] = [(params, path)]
            continue
        shared = tuple(sorted((k, v) for k, v in params.items() if k != rounds_key))
        groups.setdefault(shared, []).append((params, path))
    return groups.values()


def _fit_fold(model_name, pipeline, X, y, split, fold, candidates, folder):
    pending = []
    for key, params in candidates:
        path = folder / f"fold-{fold}" / f"{key}.npy"
        if not path.is_file():
            pending.append((key, params, path))
    if not pending:
        return

    fit_rows, valid_rows = split
    encoder = clone(pipeline[:-1])
    fit_features = encoder.fit_transform(X.iloc[fit_rows], y.iloc[fit_rows])
    valid_features = encoder.transform(X.iloc[valid_rows])
    fit_labels = y.iloc[fit_rows]
    estimator = pipeline[-1]

    rounds_key = _BOOSTING_ROUNDS.get(model_name)
    if rounds_key is not None:
        for group in _boosting_groups(model_name, rounds_key, pending):
            params, path = max(group, key=lambda run: run[0].get(rounds_key, 0))
            fitted = _estimator_with(estimator, params).fit(fit_features, fit_labels)
            if len(group) == 1:
                _save_scores(path, fitted.predict_proba(valid_features)[:, 1])
            elif model_name == "CatBoost":
                for settings, path in group:
                    scores = fitted.predict_proba(valid_features, ntree_end=settings["iterations"])[:, 1]
                    _save_scores(path, scores)
            elif model_name == "XGBoost":
                for settings, path in group:
                    scores = fitted.predict_proba(valid_features, iteration_range=(0, settings["n_estimators"]))[:, 1]
                    _save_scores(path, scores)
            else:
                paths = {settings[rounds_key]: path for settings, path in group}
                for rounds, scores in enumerate(fitted.staged_predict_proba(valid_features), 1):
                    if rounds in paths:
                        _save_scores(paths[rounds], scores[:, 1])
        return

    for _, params, path in pending:
        fitted = clone(estimator).set_params(**params).fit(fit_features, fit_labels)
        _save_scores(path, fitted.predict_proba(valid_features)[:, 1])


def fold_predictions(record, cache_dir):
    """Return validation score arrays when available for this run."""
    files = record.get("prediction_files")
    if not files:
        return None
    paths = [Path(cache_dir) / file for file in files]
    if not all(path.is_file() for path in paths):
        return None
    return [np.load(path, allow_pickle=False) for path in paths]


@dataclass
class SearchResult:
    table: pd.DataFrame
    best_params: dict
    best_pipeline: Pipeline
    best_ap: float
    default_ap: float
    best_record: dict
    default_record: dict
    records: list


def run_search(model_name, X, y, splitter, *, cache_dir, n_jobs=None, archive_only=False):
    """Compare defaults and candidate settings, selecting by mean validation AP."""
    cache_dir = Path(cache_dir)
    n_jobs = n_jobs if n_jobs is not None else int(os.environ.get("TUNING_JOBS", 4))
    pipeline = tuning_specs.make_pipeline(model_name)
    splits = list(splitter.split(X, y))
    signature = _signature(pipeline, X, y, splits)
    folder = cache_dir / signature / model_name.lower().replace(" ", "-")
    archive = _archived_records(model_name, signature, len(splits))
    candidates = {_configuration_id(params): params for params in tuning_specs.parameter_grid(model_name)}
    missing = [(key, params) for key, params in candidates.items() if key not in archive]
    if archive_only and missing:
        raise ValueError(f"{model_name} has {len(missing)} candidates without compatible archived scores")

    if missing:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            Parallel(n_jobs=n_jobs, verbose=5)(
                delayed(_fit_fold)(model_name, pipeline, X, y, split, fold, missing, folder)
                for fold, split in enumerate(splits)
            )

    records = []
    for key, params in candidates.items():
        if key in archive:
            records.append(archive[key])
            continue
        paths = [folder / f"fold-{fold}" / f"{key}.npy" for fold in range(len(splits))]
        scores = [np.load(path, allow_pickle=False) for path in paths]
        labels = [y.iloc[valid] for _, valid in splits]
        records.append({
            "parameters": params,
            "fold_ap": [float(average_precision_score(label, score)) for label, score in zip(labels, scores)],
            "fold_auc": [float(roc_auc_score(label, score)) for label, score in zip(labels, scores)],
            "source": "Development fold predictions",
            "prediction_files": [path.relative_to(cache_dir).as_posix() for path in paths],
        })

    def mean_ap(record):
        return float(np.mean(record["fold_ap"]))

    def report_row(record):
        params = record["parameters"]
        auc = record.get("fold_auc")
        settings = tuning_specs.DEFAULT_SEARCH_SETTINGS[model_name] | params
        description = ", ".join(f"{name}={value}" for name, value in (params or settings).items())
        return {
            "Configuration": "Defaults" if record is default_record else description,
            "AP mean": mean_ap(record),
            "AP SD": np.std(record["fold_ap"], ddof=1),
            "ROC AUC mean": np.mean(auc) if auc is not None else record.get("mean_roc_auc"),
            **{name: value if value is not None else "None" for name, value in settings.items()},
            "Source": record["source"],
        }

    # Defaults appear first and retain precedence for exact ties.
    default_record = records[0]
    best_record = max(records, key=mean_ap)
    best_params = best_record["parameters"]
    table = pd.DataFrame(map(report_row, records)).sort_values("AP mean", ascending=False, kind="stable")
    return SearchResult(table, best_params, _pipeline_with(pipeline, best_params),
                        mean_ap(best_record), mean_ap(default_record), best_record, default_record, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuning_specs.MODEL_NAMES, action="append")
    parser.add_argument("--cache-dir", type=Path, default=data.ROOT / "tuning-results")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    train = data.load_train()
    X = preprocessing.prepare_predictors(train)
    y = train["churn"]
    summary = []
    for name in args.model or tuning_specs.MODEL_NAMES:
        print(f"Tuning {name}", flush=True)
        result = run_search(name, X, y, development_splitter(), cache_dir=args.cache_dir, n_jobs=args.jobs)
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        result.table.to_csv(args.cache_dir / f"{name.lower().replace(' ', '-')}.csv", index=False)
        summary.append({"Model": name, "Library default AP": result.default_ap, "Best AP": result.best_ap,
                        "Settings": result.best_params, "Candidates": len(result.records)})
        print(summary[-1], flush=True)
    print(pd.DataFrame(summary).sort_values("Best AP", ascending=False).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
