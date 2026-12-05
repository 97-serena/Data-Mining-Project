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
CATBOOST = "CatBoost"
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
        modeled = evaluation.outreach_scores(labels[sample], model[sample], BUDGET)
        rule = evaluation.outreach_scores(labels[sample], tenure[sample], BUDGET, random_ties=True)
        gaps.append(modeled["Precision"] - rule["Precision"])
    return np.quantile(gaps, [0.025, 0.975]).tolist()


def held_out(features, labels, annual_value, searches):
    winner = max(searches, key=lambda name: searches[name].best_ap)
    selected = searches[winner]
    frozen = {"depth": 6, "iterations": 1500, "learning_rate": tuning_specs.AUTOMATIC, "l2_leaf_reg": 1}
    if winner != CATBOOST or selected.best_params != frozen:
        raise ValueError("The archive does not select the CatBoost configuration frozen for the report.")
    pipeline = clone(selected.best_pipeline).fit(features, labels)
    test = data.load_test()
    test_features = preprocessing.prepare_predictors(test)
    test_labels = test["churn"]
    scores = pipeline.predict_proba(test_features)[:, 1]
    references = reference_scores(test_features)
    costs = evaluation.cost_matrix(CONTACT_COST, annual_value, RETENTION)
    outreach = pd.DataFrame([
        {"Strategy": name, **evaluation.outreach_scores(
            test_labels, ranking, BUDGET, random_ties=name in references,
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

    summary = {
        "model": winner,
        "params": selected.best_params,
        "resolved_model_settings": pipeline[-1].get_all_params(),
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
    dump(pipeline, OUTPUT / "final-catboost.joblib")
    pd.DataFrame({"CustomerID": test["CustomerID"], "CatBoost score": scores}).to_csv(
        OUTPUT / "test-predictions.csv", index=False,
    )
    print(outreach.to_string(), flush=True)


def reserve_early_slots(scores, early, share=BUDGET):
    """Contact the top share of early customers, then fill the budget by score.

    The total number of contacts matches the overall ranking at the same share.
    """
    scores = np.asarray(scores)
    early = np.asarray(early, dtype=bool)
    contacts = round(share * len(scores))
    early_rows = np.flatnonzero(early)
    other_rows = np.flatnonzero(~early)
    early_contacts = early_rows[evaluation.contact_top(scores[early_rows], share)]
    remaining = contacts - len(early_contacts)
    other_contacts = other_rows[np.argsort(-scores[other_rows], kind="stable")[:remaining]]
    contacted = np.zeros(len(scores), dtype=bool)
    contacted[early_contacts] = True
    contacted[other_contacts] = True
    return contacted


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

    early_churners = x_valid["MonthsInService"].le(10).to_numpy() & y_valid.eq(1).to_numpy()
    shuffled_hits = []
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        shuffled = x_valid.copy()
        for _ in range(10):
            shuffled["MonthlyMinutes"] = rng.permutation(x_valid["MonthlyMinutes"])
            ranks = fitted.predict_proba(shuffled)[:, 1]
            shuffled_hits.append(int(evaluation.contact_top(ranks, BUDGET) @ early_churners.astype(int)))
    return scores, shuffled_hits


def development(features, labels, splitter, searches, jobs):
    splits = list(splitter.split(features, labels))
    cache = {name: tuning.fold_predictions(result.best_record, SOURCE) for name, result in searches.items()}
    tasks = [(name, fold, fit, valid) for fold, (fit, valid) in enumerate(splits) for name in searches]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, verbose=10)(
            delayed(validate_fold)(
                searches[name].best_pipeline, features, labels, fit, valid,
                cache[name][fold] if cache[name] is not None else None,
                searches[name].best_record["fold_ap"][fold],
                data.RANDOM_STATE + fold if name == CATBOOST and fold < 5 else None,
            )
            for name, fold, fit, valid in tasks
        )

    outreach, tenure_results, shuffle, reserved = [], [], [], []
    for (name, fold, _, valid), (scores, shuffled_hits) in zip(tasks, results, strict=True):
        x_valid = features.iloc[valid]
        y_valid = labels.iloc[valid]
        churned = y_valid.eq(1).to_numpy()
        rankings = {name: scores}
        if name == CATBOOST:
            rankings.update(reference_scores(x_valid))
            shuffle.extend(
                {"Fold": fold + 1, "Shuffle": repeat, "Early churners reached": hits}
                for repeat, hits in enumerate(shuffled_hits, start=1)
            )
        for strategy, ranking in rankings.items():
            is_reference = strategy != name
            shares = (0.05, BUDGET, 0.20) if name == CATBOOST else (BUDGET,)
            for share in shares:
                outreach.append({
                    "Strategy": strategy, "Fold": fold + 1, "Budget": share,
                    **evaluation.outreach_scores(y_valid, ranking, share, random_ties=is_reference),
                })
            if name == CATBOOST and fold < 5:
                contacted = (
                    evaluation.expected_contacts(ranking, BUDGET) if is_reference
                    else evaluation.contact_top(ranking, BUDGET).astype(float)
                )
                # The earliest observed tenure is six months.
                groups = pd.cut(x_valid["MonthsInService"], [-np.inf, 10, 12, 24, np.inf],
                                labels=["6–10", "11–12", "13–24", "25+"])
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
        if name == CATBOOST and fold < 5:
            early = x_valid["MonthsInService"].le(10).to_numpy()
            allocations = {
                "Overall ranking": evaluation.contact_top(scores, BUDGET),
                "Reserved early slots": reserve_early_slots(scores, early),
            }
            for allocation, contacted in allocations.items():
                reserved.append({
                    "Allocation": allocation, "Fold": fold + 1, "Contacts": int(contacted.sum()),
                    "Churners reached": int((contacted & churned).sum()),
                    "Early contacts": int((contacted & early).sum()),
                    "Early churners": int((early & churned).sum()),
                    "Early churners reached": int((contacted & early & churned).sum()),
                })
    pd.DataFrame(outreach).to_csv(OUTPUT / "validation-outreach.csv", index=False)
    pd.DataFrame(reserved).to_csv(OUTPUT / "validation-reserved-slots.csv", index=False)
    pd.DataFrame(tenure_results).groupby(["Strategy", "Tenure"]).sum().to_csv(OUTPUT / "validation-tenure.csv")
    pd.DataFrame(shuffle).to_csv(OUTPUT / "validation-monthly-minutes.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["test", "validation"], required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    train = data.load_train()
    features, labels = preprocessing.prepare_predictors(train), train["churn"]
    splitter = tuning.development_splitter()
    searches = {
        name: tuning.run_search(name, features, labels, splitter, cache_dir=SOURCE, n_jobs=args.jobs)
        for name in tuning_specs.MODEL_NAMES
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.part == "test":
        held_out(features, labels, 12 * train["MonthlyRevenue"].median(), searches)
    else:
        development(features, labels, splitter, searches, args.jobs)


if __name__ == "__main__":
    main()
