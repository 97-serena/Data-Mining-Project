# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Model Comparison
#
# The report compares seven churn models on two repeats of five stratified
# development folds. Mean validation average precision (AP) selects the model
# for held-out evaluation. All outreach strategies use the same contact budget
# and average uniformly over tied scores at the cutoff.
#
# | Model | Service-area encoding | Numeric steps |
# | --- | --- | --- |
# | [Logistic regression](logistic_regression.py) | Target | Log, zero fill, scaling |
# | [Gaussian naive Bayes](gaussian_naive_bayes.py) | Frequency | Log, median fill |
# | [Decision tree](decision_tree.py) | Target | Zero fill |
# | [Random forest](random_forest.py) | Target | Median fill |
# | [Histogram gradient boosting](histogram_gradient_boosting.py) | Frequency | Zero fill |
# | [CatBoost](catboost_classifier.py) | Native | Native missing values |
# | [XGBoost](xgboost_classifier.py) | Target | Zero fill |
#
# Each model uses the preprocessing with the highest unrounded mean validation
# AP, then selects the hyperparameters with the highest mean AP on the same
# folds. The library default takes precedence on an exact tuning tie.

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display
from joblib import Parallel, delayed, parallel_config
from sklearn import base as sk_base
from sklearn import inspection as sk_inspection
from sklearn import metrics as sk_metrics

project_root = Path.cwd()
if not (project_root / "src" / "data.py").is_file():
    project_root = project_root.parent
sys.path.insert(0, str(project_root))

from src import data, evaluation, preprocessing, report_evaluation, tuning, tuning_specs
from src.render_outreach_supplement import equipment_coverage, first_repeat_contacts

train = data.load_train()
X = preprocessing.prepare_predictors(train)
y = train["churn"]
splitter = tuning.development_splitter()
folds = list(splitter.split(X, y))
results_dir = project_root / "tuning-results"
report_dir = results_dir / "report-evaluation"
CONTACT_SHARE = report_evaluation.BUDGET
CONTACT_SHARES = (0.05, CONTACT_SHARE, 0.20)
FIRST_REPEAT_FOLDS = 5
N_JOBS = 4

# Matching saved results are displayed on a normal run. Enable these switches
# to refit the selected model for its diagnostics or its held-out evaluation.
RECOMPUTE_DIAGNOSTICS = False
RUN_TEST_EVALUATION = False

# %% [markdown]
# ## Model selection
#
# The shared tuning code rebuilds all seven searches and reuses trials only
# when the input data, pipeline, and folds match.

# %%
search_results = {
    name: tuning.run_search(name, X, y, splitter, cache_dir=results_dir, n_jobs=N_JOBS)
    for name in tuning_specs.MODEL_NAMES
}
selected_settings = pd.DataFrame([
    {
        "Model": name,
        "Default AP": result.default_ap,
        "Selected AP": result.best_ap,
        "Configurations": len(result.records),
        "Settings": tuning_specs.DEFAULT_SEARCH_SETTINGS[name] | result.best_params,
    }
    for name, result in search_results.items()
]).set_index("Model").sort_values("Selected AP", ascending=False, kind="stable")
display(selected_settings.round(5))
preferred_model, runner_up = selected_settings.index[:2]
selected = search_results[preferred_model]

# %% [markdown]
# ## Validation scores and outreach
#
# AP summarizes churn ranking over the full range of cutoffs. The fixed 10%
# outreach budget gives a comparable precision for each strategy. The AP
# standard deviation describes the ten fold scores, whose samples overlap.

# %%
def selected_predictions(result):
    scores = tuning.fold_predictions(result.best_record, results_dir)
    if scores is None:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            recovered = Parallel(n_jobs=N_JOBS)(
                delayed(report_evaluation.validate_fold)(
                    result.best_pipeline, X, y, fit, valid, None, archived_ap, None,
                )
                for (fit, valid), archived_ap in zip(folds, result.best_record["fold_ap"], strict=True)
            )
        scores = [fold_scores for fold_scores, _ in recovered]
    return scores


predictions = {name: selected_predictions(result) for name, result in search_results.items()}
validation_rows, outreach_rows = [], []
reference_names = (report_evaluation.TENURE, report_evaluation.RANDOM)
for fold, (_, valid) in enumerate(folds):
    labels = y.iloc[valid]
    rankings = {
        **{name: scores[fold] for name, scores in predictions.items()},
        **report_evaluation.reference_scores(X.iloc[valid]),
    }
    for name, scores in rankings.items():
        validation_rows.append({
            "Model": name,
            "Fold": fold + 1,
            "AP": sk_metrics.average_precision_score(labels, scores),
            "ROC AUC": sk_metrics.roc_auc_score(labels, scores),
        })
        shares = CONTACT_SHARES if name in (preferred_model, *reference_names) else (CONTACT_SHARE,)
        outreach_rows.extend(
            {
                "Model": name,
                "Fold": fold + 1,
                "Contact share": share,
                **evaluation.outreach_scores(labels, scores, share, random_ties=True),
            }
            for share in shares
        )

validation_folds = pd.DataFrame(validation_rows)
for name, result in search_results.items():
    by_model = validation_folds[validation_folds["Model"].eq(name)]
    np.testing.assert_allclose(by_model["AP"], result.best_record["fold_ap"], rtol=0, atol=1e-10)
    archived_auc = result.best_record.get("fold_auc")
    if archived_auc is not None:
        np.testing.assert_allclose(by_model["ROC AUC"], archived_auc, rtol=0, atol=1e-10)

validation_outreach = pd.DataFrame(outreach_rows)
outreach_at_budget = validation_outreach[validation_outreach["Contact share"].eq(CONTACT_SHARE)]
validation = validation_folds.groupby("Model").agg(
    AP=("AP", "mean"), **{"AP SD": ("AP", "std"), "ROC AUC": ("ROC AUC", "mean")},
)
validation["Precision at 10%"] = outreach_at_budget.groupby("Model")["Precision"].mean()
validation = validation.sort_values("AP", ascending=False, kind="stable")
display(validation.style.format({
    "AP": "{:.5f}", "AP SD": "{:.4f}", "ROC AUC": "{:.4f}", "Precision at 10%": "{:.2%}",
}))

ap_by_fold = validation_folds.pivot(index="Fold", columns="Model", values="AP")
paired_ap = ap_by_fold[preferred_model] - ap_by_fold[runner_up]
mean_reached = outreach_at_budget.groupby("Model")["Churners contacted"].mean()
print(
    f"{preferred_model} leads {runner_up} by {paired_ap.mean():.5f} mean AP "
    f"and scores higher on {paired_ap.gt(0).sum()} of {len(paired_ap)} folds."
)
print(
    f"Mean churners reached per fold at {CONTACT_SHARE:.0%} outreach: "
    f"{preferred_model} {mean_reached[preferred_model]:.1f}, {runner_up} {mean_reached[runner_up]:.1f}."
)
precision_gain = (
    validation.at[preferred_model, "Precision at 10%"]
    - validation.at[report_evaluation.TENURE, "Precision at 10%"]
)
print(f"Mean precision gain over the tenure rule: {100 * precision_gain:.1f} points.")

# %%
comparison_strategies = [preferred_model, *reference_names]
precision_by_share = validation_outreach.pivot_table(
    index="Model", columns="Contact share", values="Precision", aggfunc="mean",
).loc[comparison_strategies]
display(precision_by_share.style.format("{:.2%}"))

# %% [markdown]
# ## Which churners does the selected model miss?
#
# The first repeat covers each development customer once. A second allocation
# keeps the contact budget fixed and reserves places for the highest-scoring
# 10% of customers with 6–10 months of service in each fold.

# %%
ranked, reserved, newer = first_repeat_contacts(X, y, predictions[preferred_model])
allocation = pd.DataFrame([
    {
        "Allocation": name,
        "Contacts": contacts.sum(),
        "Churners reached": contacts @ y,
        "Early churners reached": contacts[newer] @ y[newer],
        "Early recall": (contacts[newer] @ y[newer]) / y[newer].sum(),
    }
    for name, contacts in [("Overall ranking", ranked), ("Places reserved for newer customers", reserved)]
]).set_index("Allocation")
display(allocation.style.format({
    "Contacts": "{:,.0f}", "Churners reached": "{:,.0f}", "Early churners reached": "{:,.0f}",
    "Early recall": "{:.1%}",
}))

tenure_bands = pd.cut(
    X["MonthsInService"], [-np.inf, 5, 10, 12, 24, np.inf],
    labels=["0–5", "6–10", "11–12", "13–24", "25+"],
).cat.add_categories("Missing").fillna("Missing")
tenure = pd.DataFrame({
    "Tenure": tenure_bands, "Churned": y, "Contacted": ranked, "Reached": ranked * y,
}).groupby("Tenure", observed=True).agg(
    Customers=("Churned", "size"), Churners=("Churned", "sum"),
    Contacts=("Contacted", "sum"), Reached=("Reached", "sum"),
)
tenure["Contact rate"] = tenure["Contacts"] / tenure["Customers"]
tenure[preferred_model + " recall"] = tenure["Reached"] / tenure["Churners"]

reference_contacts = {name: np.zeros(len(y)) for name in reference_names}
for _, valid in folds[:FIRST_REPEAT_FOLDS]:
    for name, scores in report_evaluation.reference_scores(X.iloc[valid]).items():
        reference_contacts[name][valid] = evaluation.expected_contacts(scores, CONTACT_SHARE)
for name, contacts in reference_contacts.items():
    reached = pd.Series(contacts * y, index=y.index).groupby(tenure_bands, observed=True).sum()
    tenure[name + " recall"] = reached / tenure["Churners"]
display(tenure.style.format({
    "Contacts": "{:,.1f}", "Reached": "{:,.1f}", "Contact rate": "{:.1%}",
    **{name + " recall": "{:.1%}" for name in comparison_strategies},
}))

equipment = equipment_coverage(X, y, ranked)
equipment["Churn rate"] = equipment["Churners"] / equipment["Customers"]
equipment["Recall"] = equipment["Reached"] / equipment["Churners"]
display(equipment.style.format({"Reached": "{:,.1f}", "Churn rate": "{:.1%}", "Recall": "{:.1%}"}))

# %%
def weighted_median(values, weights):
    observed = values.notna().to_numpy() & (weights > 0)
    if not observed.any():
        return np.nan
    ordered = np.argsort(values.to_numpy()[observed])
    sorted_values = values.to_numpy()[observed][ordered]
    cumulative = weights[observed][ordered].cumsum()
    halfway = cumulative[-1] / 2
    lower = cumulative.searchsorted(halfway, side="left")
    upper = cumulative.searchsorted(halfway, side="right")
    return (sorted_values[lower] + sorted_values[upper]) / 2


early_churners = newer & y.eq(1).to_numpy()
early_minutes = X.loc[early_churners, "MonthlyMinutes"]
early_contacts = ranked[early_churners]
higher_usage = early_minutes.gt(800).to_numpy()
print(
    f"Among early churners, median monthly minutes are {weighted_median(early_minutes, early_contacts):g} "
    f"for contacts and {weighted_median(early_minutes, 1 - early_contacts):g} for those missed."
)
print(f"Reached {early_contacts[higher_usage].sum():.0f} of {higher_usage.sum()} early churners above 800 minutes.")

# %% [markdown]
# ## Monthly-minutes shuffle and permutation importance
#
# On the first repeat, we shuffle monthly minutes ten times within each
# validation fold and rebuild its contact list. The permutation-importance
# table gives the selected pipeline's mean AP drop when one original input
# is shuffled at a time, with five shuffles per input and fold.

# %%
test_summary_path = report_dir / "test-summary.json"
saved_summary = json.loads(test_summary_path.read_text()) if test_summary_path.is_file() else {}
saved_selection_matches = (
    saved_summary.get("model") == preferred_model
    and saved_summary.get("params") == selected.best_params
)
folds_path = results_dir / "validation-folds.csv"
saved_validation_matches = False
if saved_selection_matches and folds_path.is_file():
    saved_folds = pd.read_csv(folds_path)
    saved_ap = saved_folds.loc[saved_folds["Model"].eq(preferred_model)].sort_values("Fold")["AP"]
    saved_validation_matches = len(saved_ap) == len(folds) and np.allclose(
        saved_ap, selected.best_record["fold_ap"], rtol=0, atol=1e-10,
    )


def measure_diagnostics(fold, fit, valid):
    fitted = sk_base.clone(selected.best_pipeline).fit(X.iloc[fit], y.iloc[fit])
    valid_X, valid_y = X.iloc[valid], y.iloc[valid]
    np.testing.assert_allclose(
        fitted.predict_proba(valid_X)[:, 1], predictions[preferred_model][fold], rtol=0, atol=1e-10,
    )
    shuffles = report_evaluation.monthly_minutes_shuffle_hits(
        fitted, valid_X, valid_y, data.RANDOM_STATE + fold,
    )
    importance = sk_inspection.permutation_importance(
        fitted, valid_X, valid_y, scoring="average_precision",
        n_repeats=5, n_jobs=1, random_state=data.RANDOM_STATE,
    )
    return shuffles, importance.importances_mean


slug = preferred_model.lower().replace(" ", "-")
importance_path = results_dir / f"{slug}-permutation.csv"
shuffle_path = report_dir / "validation-monthly-minutes.csv"
if RECOMPUTE_DIAGNOSTICS:
    with parallel_config(backend="loky", inner_max_num_threads=1):
        diagnostics = Parallel(n_jobs=N_JOBS)(
            delayed(measure_diagnostics)(fold, fit, valid)
            for fold, (fit, valid) in enumerate(folds[:FIRST_REPEAT_FOLDS])
        )
    shuffles, importance_values = zip(*diagnostics, strict=True)
    shuffled_hits = np.asarray(shuffles).sum(axis=0).mean()
    mean_importance = pd.Series(np.mean(importance_values, axis=0), index=X.columns)
elif saved_validation_matches and shuffle_path.is_file() and importance_path.is_file():
    shuffles = pd.read_csv(shuffle_path)
    shuffled_hits = shuffles.groupby("Shuffle")["Early churners reached"].sum().mean()
    mean_importance = pd.read_csv(importance_path, index_col="Feature")["Mean AP drop"]
else:
    mean_importance = None
    print("Set RECOMPUTE_DIAGNOSTICS to run the selected model's shuffle and importance diagnostics.")

if mean_importance is not None:
    print(
        f"Mean early recall changes from {early_contacts.sum() / early_churners.sum():.1%} "
        f"to {shuffled_hits / early_churners.sum():.1%} after shuffling monthly minutes."
    )
    display((100 * mean_importance.nlargest(5)).round(2).to_frame("Mean AP drop (percentage points)"))

# %%
minutes = X["MonthlyMinutes"]
usage_bands = pd.cut(minutes, [-np.inf, 0, 100, 800, np.inf], labels=["Zero", "1–100", "101–800", "801+"])
usage = pd.DataFrame({"Churned": y, "Monthly minutes": usage_bands}).groupby(
    "Monthly minutes", observed=True,
).agg(Customers=("Churned", "size"), Churners=("Churned", "sum"), **{"Churn rate": ("Churned", "mean")})
display(usage.style.format({"Churn rate": "{:.1%}"}))
display(pd.Series({
    "Monthly minutes and tenure": minutes.corr(X["MonthsInService"]),
    "Monthly minutes and tenure at 6–10 months": minutes[newer].corr(X.loc[newer, "MonthsInService"]),
    "Monthly minutes and recurring charge": minutes.corr(X["TotalRecurringCharge"]),
    "Equipment age and tenure": X["CurrentEquipmentDays"].corr(X["MonthsInService"]),
}, name="Pearson r").round(3).to_frame())

# %% [markdown]
# ## Held-out outreach and costs
#
# The held-out comparison evaluates only the validation winner. Contacting a
# customer costs $20. The base scenario assumes a 20% retention effect and
# values a retained customer at twelve times the development median monthly
# revenue. Break-even retention is the contact cost divided by outreach
# precision and customer value.

# %%
costs_path = report_dir / "test-cost-matrix.csv"
outreach_path = report_dir / "test-outreach.csv"
sensitivity_path = report_dir / "test-sensitivity.csv"
if RUN_TEST_EVALUATION:
    report_dir.mkdir(parents=True, exist_ok=True)
    report_evaluation.held_out(
        X, y, 12 * train["MonthlyRevenue"].median(), search_results,
    )
    saved_summary = json.loads(test_summary_path.read_text())

if (RUN_TEST_EVALUATION or saved_validation_matches) and all(
    path.is_file() for path in (costs_path, outreach_path, sensitivity_path)
):
    test_outreach = pd.read_csv(outreach_path, index_col="Strategy")
    test_sensitivity = pd.read_csv(sensitivity_path, index_col="Scenario")
    test_costs = pd.read_csv(costs_path, index_col="Actual")
    gap = test_outreach.at[preferred_model, "Precision"] - test_outreach.at[report_evaluation.TENURE, "Precision"]
    lower, upper = saved_summary["precision_gap_ci"]
    print(f"Test AP {saved_summary['test_ap']:.5f} at {saved_summary['contacts']:,} contacts.")
    print(f"Precision gain over the tenure rule: {100 * gap:.1f} points (95% CI {100 * lower:.1f} to {100 * upper:.1f}).")
    display(test_outreach[["Churners contacted", "Precision", "Recall", "Lift", "Savings per 1,000"]].style.format({
        "Churners contacted": "{:,.1f}", "Precision": "{:.1%}", "Recall": "{:.1%}",
        "Lift": "{:.2f}", "Savings per 1,000": "${:,.0f}",
    }))
    display(test_costs.style.format("${:,.2f}"))
    display(test_sensitivity[["Savings per 1,000"]].style.format("${:,.0f}"))
    break_even = report_evaluation.CONTACT_COST / (test_outreach["Precision"] * saved_summary["annual_value"])
    display(pd.DataFrame({"Full revenue": break_even, "50% contribution margin": 2 * break_even}).style.format("{:.1%}"))
else:
    print("Set RUN_TEST_EVALUATION to score the validation winner on the reserved test set.")
