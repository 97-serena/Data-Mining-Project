"""Reproduce the report's fixed-budget development and held-out comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump, parallel_config
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from src import data, evaluation, preprocessing, tuning, tuning_specs
from src.baselines import RANDOM, TENURE, reference_scores


BUDGET = 0.10
CONTACT_COST = 20
RETENTION = 0.20
FIRST_REPEAT_FOLDS = 5
SOURCE = data.ROOT / "tuning-results"
OUTPUT = SOURCE / "report-evaluation"


def score_validation_fold(strategy, fold, labels, scores, shares=(BUDGET,)):
    """Return ranking metrics and fixed-budget outreach rows for a validation fold."""
    metrics = {
        "Model": strategy,
        "Fold": fold,
        "AP": average_precision_score(labels, scores),
        "ROC AUC": roc_auc_score(labels, scores),
    }
    outreach = [
        {"Strategy": strategy, "Fold": fold, "Budget": share,
         **evaluation.outreach_scores(labels, scores, share)}
        for share in shares
    ]
    return metrics, outreach


def validation_summary(fold_metrics, outreach):
    """Summarize fold scores and precision at the report's contact budget."""
    summary = fold_metrics.groupby("Model", sort=False).agg(
        AP=("AP", "mean"), **{"AP SD": ("AP", "std"), "ROC AUC": ("ROC AUC", "mean")},
    )
    budget_rows = outreach.loc[outreach["Budget"].eq(BUDGET)]
    summary["Precision at 10%"] = budget_rows.groupby("Strategy")["Precision"].mean()
    return summary


def tenure_coverage(tenure, labels, contacts):
    """Summarize expected contacts and churners reached in the report's tenure bands."""
    bands = pd.cut(
        tenure, [-np.inf, 5, 10, 12, 24, np.inf],
        labels=["0–5", "6–10", "11–12", "13–24", "25+"],
    ).cat.add_categories("Missing").fillna("Missing")
    cohorts = pd.DataFrame({
        "Tenure": bands, "Churned": labels, "Contacted": contacts, "Reached": contacts * labels,
    })
    return cohorts.groupby("Tenure", observed=True).agg(
        Customers=("Churned", "size"), Contacts=("Contacted", "sum"),
        Churners=("Churned", "sum"), **{"Churners reached": ("Reached", "sum")},
    )


def first_repeat_contacts(features, labels, folds, predictions):
    """Compare the overall ranking with places reserved for newer customers."""
    ranked = np.zeros(len(labels))
    reserved = np.zeros(len(labels))
    newer = features["MonthsInService"].between(6, 10).to_numpy()
    for (_, valid), scores in zip(
        folds[:FIRST_REPEAT_FOLDS], predictions[:FIRST_REPEAT_FOLDS], strict=True,
    ):
        ranked[valid] = evaluation.expected_contacts(scores, BUDGET)
        early_rows = newer[valid]
        budget = round(len(valid) * BUDGET)
        early_budget = round(early_rows.sum() * BUDGET)
        for group, slots in ((early_rows, early_budget), (~early_rows, budget - early_budget)):
            if slots:
                reserved[valid[group]] = evaluation.expected_contacts(scores[group], slots / group.sum())
    np.testing.assert_allclose(ranked.sum(), reserved.sum())
    return ranked, reserved, newer


def allocation_summary(labels, newer, ranked, reserved):
    """Measure who is reached under the two allocations of the same contact budget."""
    rows = []
    for name, contacts in [("Overall ranking", ranked), ("Places reserved for newer customers", reserved)]:
        early_hits = contacts[newer] @ labels[newer]
        rows.append({
            "Allocation": name,
            "Contacts": contacts.sum(),
            "Churners reached": contacts @ labels,
            "Early contacts": contacts[newer].sum(),
            "Early churners reached": early_hits,
            "Early recall": early_hits / labels[newer].sum(),
        })
    return pd.DataFrame(rows).set_index("Allocation")


def equipment_coverage(features, labels, contacts):
    """Summarize observed churn and outreach coverage by equipment age."""
    age = pd.cut(
        features["CurrentEquipmentDays"], [-np.inf, 180, 365, np.inf],
        labels=["0–180", "181–365", "366+"],
    ).cat.add_categories("Missing").fillna("Missing")
    cohorts = pd.DataFrame({
        "Equipment age": age, "Churn": labels, "Churners reached": contacts * labels,
    })
    return cohorts.groupby("Equipment age", observed=True).agg(
        Customers=("Churn", "size"), Churners=("Churn", "sum"),
        Reached=("Churners reached", "sum"),
    )


def break_even_retention(precision, annual_value):
    """Return the retention rate required to cover the contact cost."""
    full_revenue = CONTACT_COST / (precision * annual_value)
    return pd.DataFrame({"Full revenue": full_revenue, "50% contribution margin": 2 * full_revenue})


def bootstrap_gap(labels, model, tenure, n_resamples=2000):
    """Resample customers in pairs and reallocate both fixed-share budgets."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(data.RANDOM_STATE)
    gaps = []
    for _ in range(n_resamples):
        sample = rng.integers(len(labels), size=len(labels))
        modeled = evaluation.outreach_scores(labels[sample], model[sample], BUDGET)
        rule = evaluation.outreach_scores(labels[sample], tenure[sample], BUDGET)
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
        {"Strategy": name, **evaluation.outreach_scores(test_labels, ranking, BUDGET)}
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
                data.RANDOM_STATE + fold if name == winner and fold < FIRST_REPEAT_FOLDS else None,
            )
            for name, fold, fit, valid in tasks
        )

    for (name, fold, _, valid), (scores, shuffled_hits) in zip(tasks, results, strict=True):
        x_valid = features.iloc[valid]
        y_valid = labels.iloc[valid]
        rankings = {name: scores}
        if name == winner:
            rankings.update(reference_scores(x_valid))
            shuffle.extend(
                {"Fold": fold + 1, "Shuffle": repeat, "Early churners reached": hits}
                for repeat, hits in enumerate(shuffled_hits, start=1)
            )
        for strategy, ranking in rankings.items():
            shares = (0.05, BUDGET, 0.20) if name == winner else (BUDGET,)
            metrics, outreach_rows = score_validation_fold(strategy, fold + 1, y_valid, ranking, shares)
            if strategy == name:
                fold_metrics.append(metrics)
            outreach.extend(outreach_rows)
            if name == winner and fold < FIRST_REPEAT_FOLDS:
                contacted = evaluation.expected_contacts(ranking, BUDGET)
                coverage = tenure_coverage(x_valid["MonthsInService"], y_valid, contacted)
                tenure_results.extend(
                    {"Strategy": strategy, **row} for row in coverage.reset_index().to_dict("records")
                )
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
