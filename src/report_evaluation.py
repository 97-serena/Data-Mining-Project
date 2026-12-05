"""Reproduce the report's fixed-budget development and held-out comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump, parallel_config
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from src import baselines, data, evaluation, preprocessing, tuning, tuning_specs


BUDGET = 0.10
CONTACT_COST = 20
RETENTION = 0.20
TENURE = "Tenure rule"
RANDOM = "Random contact"
SOURCE = data.ROOT / "tuning-results"
OUTPUT = SOURCE / "report-evaluation"


def reference_scores(features):
    return {
        TENURE: baselines.TenureRule().fit(features).decision_function(features),
        RANDOM: np.zeros(len(features)),
    }


def bootstrap_gap(labels, model, tenure, n_resamples=2000):
    """Resample customers in pairs and reallocate both fixed-share budgets."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(data.RANDOM_STATE)
    gaps = []
    for _ in range(n_resamples):
        sample = rng.integers(len(labels), size=len(labels))
        modeled = evaluation.outreach_scores(labels[sample], model[sample], BUDGET, random_ties=True)
        rule = evaluation.outreach_scores(labels[sample], tenure[sample], BUDGET, random_ties=True)
        gaps.append(modeled["Precision"] - rule["Precision"])
    return np.quantile(gaps, [0.025, 0.975]).tolist()


def held_out(features, labels, annual_value, searches):
    winner = max(searches, key=lambda name: searches[name].best_ap)
    selected = searches[winner]
    pipeline = clone(selected.best_pipeline).fit(features, labels)
    test = data.load_test()
    test_features = preprocessing.prepare_predictors(test)
    test_labels = test["churn"]
    scores = pipeline.predict_proba(test_features)[:, 1]
    references = reference_scores(test_features)
    costs = evaluation.cost_matrix(CONTACT_COST, annual_value, RETENTION)
    outreach = pd.DataFrame([
        {"Strategy": name, **evaluation.outreach_scores(
            test_labels, ranking, BUDGET, random_ties=True,
        )}
        for name, ranking in {winner: scores, **references}.items()
    ]).set_index("Strategy")
    outreach["Savings per 1,000"] = evaluation.savings_per_1000(outreach, costs)
    outreach.to_csv(OUTPUT / "test-outreach.csv")
    costs.to_csv(OUTPUT / "test-cost-matrix.csv")

    scenarios = [
        ("Base", RETENTION, CONTACT_COST, 1.0),
        ("10% retention", 0.10, CONTACT_COST, 1.0),
        ("5% retention", 0.05, CONTACT_COST, 1.0),
        ("$30 per contact", RETENTION, 30, 1.0),
        ("50% contribution margin", RETENTION, CONTACT_COST, 0.50),
    ]
    sensitivity = []
    for name, rate, cost, margin in scenarios:
        scenario_costs = evaluation.cost_matrix(cost, annual_value * margin, rate)
        savings = evaluation.savings_per_1000(outreach.loc[winner], scenario_costs)
        sensitivity.append({
            "Scenario": name, "Retention": rate, "Contact cost": cost, "Margin": margin,
            "Savings per 1,000": savings,
        })
    pd.DataFrame(sensitivity).to_csv(OUTPUT / "test-sensitivity.csv", index=False)

    estimator = pipeline[-1]
    resolved_settings = estimator.get_all_params() if hasattr(estimator, "get_all_params") else estimator.get_params()
    summary = {
        "model": winner,
        "params": selected.best_params,
        "resolved_model_settings": resolved_settings,
        "test_customers": len(test_labels),
        "test_churners": int(test_labels.sum()),
        "contacts": round(len(test_labels) * BUDGET),
        "test_ap": average_precision_score(test_labels, scores),
        "test_roc_auc": roc_auc_score(test_labels, scores),
        "precision_gap_ci": bootstrap_gap(test_labels, scores, references[TENURE]),
        "tenure_window_customers": int(references[TENURE].sum()),
        "tenure_window_churners": int(references[TENURE] @ test_labels),
        "annual_value": annual_value,
    }
    (OUTPUT / "test-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    name = winner.lower().replace(" ", "-")
    dump(pipeline, OUTPUT / f"final-{name}.joblib")
    pd.DataFrame({"CustomerID": test["CustomerID"], f"{winner} score": scores}).to_csv(
        OUTPUT / "test-predictions.csv", index=False,
    )
    print(outreach.to_string(), flush=True)


def monthly_minutes_shuffle_hits(fitted, features, labels, seed):
    """Measure early churners reached after shuffling monthly minutes ten times."""
    early_churners = features["MonthsInService"].between(6, 10).to_numpy() & labels.eq(1).to_numpy()
    rng = np.random.default_rng(seed)
    shuffled = features.copy()
    hits = []
    for _ in range(10):
        shuffled["MonthlyMinutes"] = rng.permutation(features["MonthlyMinutes"])
        scores = fitted.predict_proba(shuffled)[:, 1]
        hits.append(float(evaluation.expected_contacts(scores, BUDGET)[early_churners].sum()))
    return hits


def validate_fold(pipeline, features, labels, fit, valid, saved, archived_ap, shuffle_seed):
    x_valid = features.iloc[valid]
    y_valid = labels.iloc[valid]
    if saved is None or shuffle_seed is not None:
        fitted = clone(pipeline).fit(features.iloc[fit], labels.iloc[fit])
        scores = fitted.predict_proba(x_valid)[:, 1]
    else:
        scores = saved
    if not np.isclose(average_precision_score(y_valid, scores), archived_ap, rtol=0, atol=1e-10):
        raise ValueError(f"{pipeline[-1].__class__.__name__} failed to reproduce its archived AP")
    if saved is not None and not np.allclose(scores, saved, rtol=0, atol=1e-10):
        raise ValueError("Archived and recovered validation rankings disagree")

    shuffled_hits = [] if shuffle_seed is None else monthly_minutes_shuffle_hits(
        fitted, x_valid, y_valid, shuffle_seed,
    )
    return scores, shuffled_hits


def development(features, labels, splitter, searches, jobs, *, reuse_metrics=()):
    winner = max(searches, key=lambda name: searches[name].best_ap)
    splits = list(splitter.split(features, labels))
    fold_metrics, outreach, tenure_results, shuffle = [], [], [], []
    if reuse_metrics:
        prior_folds = pd.read_csv(SOURCE / "validation-folds.csv")
        prior_outreach = pd.read_csv(OUTPUT / "validation-outreach.csv")
        existing_strategies = set(reuse_metrics)
        if winner in reuse_metrics:
            existing_strategies.update((TENURE, RANDOM))
        for model in reuse_metrics:
            archived = searches[model].best_record
            measured = prior_folds.loc[prior_folds.Model.eq(model)].sort_values("Fold")
            np.testing.assert_allclose(measured.AP, archived["fold_ap"], rtol=0, atol=1e-10)
            if archived["fold_auc"] is not None:
                np.testing.assert_allclose(measured["ROC AUC"], archived["fold_auc"], rtol=0, atol=1e-10)
            fold_metrics.extend(measured.to_dict("records"))
        retained = prior_outreach.Strategy.isin(existing_strategies)
        if winner not in reuse_metrics:
            retained &= prior_outreach.Budget.eq(BUDGET)
        outreach.extend(prior_outreach.loc[retained].to_dict("records"))

    if winner in reuse_metrics:
        previous = json.loads((OUTPUT / "test-summary.json").read_text())
        if (previous["model"] != winner or previous["params"] != searches[winner].best_params
                or not (OUTPUT / "validation-monthly-minutes.csv").is_file()
                or not (OUTPUT / "validation-tenure.csv").is_file()):
            raise ValueError("Saved diagnostics do not match the selected pipeline")

    cache = {name: tuning.fold_predictions(result.best_record, SOURCE)
             for name, result in searches.items() if name not in reuse_metrics}
    tasks = [(name, fold, fit, valid) for fold, (fit, valid) in enumerate(splits) for name in cache]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, verbose=10)(
            delayed(validate_fold)(
                searches[name].best_pipeline, features, labels, fit, valid,
                cache[name][fold] if cache[name] is not None else None,
                searches[name].best_record["fold_ap"][fold],
                data.RANDOM_STATE + fold if name == winner and fold < 5 else None,
            )
            for name, fold, fit, valid in tasks
        )

    for (name, fold, _, valid), (scores, shuffled_hits) in zip(tasks, results, strict=True):
        x_valid = features.iloc[valid]
        y_valid = labels.iloc[valid]
        churned = y_valid.eq(1).to_numpy()
        fold_metrics.append({
            "Model": name,
            "Fold": fold + 1,
            "AP": average_precision_score(y_valid, scores),
            "ROC AUC": roc_auc_score(y_valid, scores),
        })
        rankings = {name: scores}
        if name == winner:
            rankings.update(reference_scores(x_valid))
            shuffle.extend(
                {"Fold": fold + 1, "Shuffle": repeat, "Early churners reached": hits}
                for repeat, hits in enumerate(shuffled_hits, start=1)
            )
        for strategy, ranking in rankings.items():
            shares = (0.05, BUDGET, 0.20) if name == winner else (BUDGET,)
            for share in shares:
                outreach.append({
                    "Strategy": strategy, "Fold": fold + 1, "Budget": share,
                    **evaluation.outreach_scores(y_valid, ranking, share, random_ties=True),
                })
            if name == winner and fold < 5:
                contacted = evaluation.expected_contacts(ranking, BUDGET)
                groups = pd.cut(x_valid["MonthsInService"], [-np.inf, 5, 10, 12, 24, np.inf],
                                labels=["0–5", "6–10", "11–12", "13–24", "25+"])
                # Keep any missing tenures visible and included in the audited cohort totals.
                groups = groups.cat.add_categories("Missing").fillna("Missing")
                for group in groups.unique():
                    members = groups.eq(group).to_numpy()
                    tenure_results.append({
                        "Strategy": strategy, "Tenure": group, "Customers": int(members.sum()),
                        "Contacts": contacted[members].sum(),
                        "Churners": int((members & churned).sum()),
                        "Churners reached": contacted[members & churned].sum(),
                    })
    pd.DataFrame(fold_metrics).sort_values(["Model", "Fold"]).to_csv(SOURCE / "validation-folds.csv", index=False)
    pd.DataFrame(outreach).to_csv(OUTPUT / "validation-outreach.csv", index=False)
    if winner not in reuse_metrics:
        pd.DataFrame(tenure_results).groupby(["Strategy", "Tenure"]).sum().to_csv(OUTPUT / "validation-tenure.csv")
        pd.DataFrame(shuffle).to_csv(OUTPUT / "validation-monthly-minutes.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["test", "validation"], required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reuse-metrics", choices=tuning_specs.MODEL_NAMES, action="append", default=[],
                        help="Retain existing validation metrics for an unchanged model.")
    args = parser.parse_args()
    train = data.load_train()
    features, labels = preprocessing.prepare_predictors(train), train["churn"]
    splitter = tuning.development_splitter()
    searches = {
        name: tuning.run_search(name, features, labels, splitter, cache_dir=SOURCE, n_jobs=args.jobs,
                                archive_only=name in args.reuse_metrics)
        for name in tuning_specs.MODEL_NAMES
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.part == "test":
        held_out(features, labels, 12 * train["MonthlyRevenue"].median(), searches)
    else:
        development(features, labels, splitter, searches, args.jobs, reuse_metrics=args.reuse_metrics)


if __name__ == "__main__":
    main()
