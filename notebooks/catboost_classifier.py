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
# # CatBoost
#
# We predict churn from information available when we decide whom to contact.
# CatBoost fits a sequence of trees and can use categorical inputs directly.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from IPython.display import display
from joblib import Parallel, delayed, parallel_config
from sklearn import base as sk_base
from sklearn import compose as sk_compose
from sklearn import inspection as sk_inspection
from sklearn import metrics as sk_metrics
from sklearn import model_selection as sk_selection
from sklearn import pipeline as sk_pipeline

project_root = Path.cwd()
if not (project_root / "src" / "data.py").is_file():
    project_root = project_root.parent
sys.path.insert(0, str(project_root))

from src import data, evaluation, preprocessing, tuning, tuning_specs
from src.features import CATEGORICAL_COLUMNS, SERVICE_AREA

train = data.load_train()
X = preprocessing.prepare_predictors(train)
y = train["churn"]

N_SPLITS = 5
splitter = tuning.development_splitter()
N_JOBS = 4

# %% [markdown]
# ## Preprocessing options
#
# We compare CatBoost's native handling of service area with frequency and
# target encoding. The other predictors pass through, with missing numeric
# values handled by CatBoost. Every option uses CatBoost's default training
# hyperparameters, including its automatic learning rate. We fix the seed
# for repeatability.

# %%
encoding_options = [
    ("Native", "passthrough"),
    ("Frequency", preprocessing.ServiceAreaFrequencyEncoder()),
    ("Target", preprocessing.target_encode_service_area()),
]

# %% [markdown]
# ## Performance before tuning
#
# We fit each pipeline inside the same ten training folds and use mean average
# precision (AP) to compare the preprocessing options. We also report ROC AUC
# and how much both scores vary across folds.

# %%
rows = []
ap_by_option = []

for encoding_name, encoder in encoding_options:
    # Preserve the other predictors and keep their column names
    feature_steps = sk_compose.ColumnTransformer(
        [("service_area", encoder, [SERVICE_AREA])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    cat_features = tuple(CATEGORICAL_COLUMNS)
    if encoding_name == "Native":
        cat_features += (SERVICE_AREA,)

    model = CatBoostClassifier(
        cat_features=cat_features,
        random_seed=data.RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=1,
    )
    pipeline = sk_pipeline.make_pipeline(feature_steps, model)

    with parallel_config(backend="loky", inner_max_num_threads=1):
        scores = sk_selection.cross_validate(
            pipeline,
            X,
            y,
            cv=splitter,
            scoring=["average_precision", "roc_auc"],
            n_jobs=N_JOBS,
            error_score="raise",
        )

    ap = scores["test_average_precision"]
    auc = scores["test_roc_auc"]
    ap_by_option.append(ap)
    rows.append([
        encoding_name,
        ap.mean(),
        ap.std(ddof=1),
        auc.mean(),
        auc.std(ddof=1),
    ])

results = pd.DataFrame(
    rows,
    columns=["Encoding", "AP mean", "AP SD", "ROC AUC mean", "ROC AUC SD"],
)

# %% [markdown]
# ## Preprocessing decision
#
# **We choose CatBoost's native handling of service area.** Each model keeps
# the preprocessing with the highest unrounded mean AP.
#
# On each fold we subtract our choice's AP from the alternative's AP. We show
# the mean and SD of those differences and count the folds where the alternative led.

# %%
chosen_row = results["AP mean"].idxmax()
paired_ap = pd.DataFrame(ap_by_option).sub(ap_by_option[chosen_row], axis="columns")
results["AP difference"] = paired_ap.mean(axis=1)
results["Difference SD"] = paired_ap.std(axis=1, ddof=1)
results["Folds ahead"] = paired_ap.gt(0).sum(axis=1)
print("Chosen preprocessing")
display(results.loc[[chosen_row]].round(5))
display(results.round(5))

# %% [markdown]
# ## Hyperparameter tuning
#
# The search holds preprocessing fixed at native categorical and numeric missing value handling.
# Preprocessing is fitted inside each training fold.
# The library default is the reference trial. The grid crosses depths 3, 4 and
# 6 with every learning rate, round count and L2 value shown below.
# The same ten development folds score every setting. The highest mean average
# precision (AP) determines the selected configuration.
#
# CatBoost chooses an automatic learning rate from the training rows and the
# round count, but only while both the rate and the L2 penalty are unset.
# Setting the L2 penalty alone gives a fixed rate of 0.03. For each training
# fold and round count, we therefore take the automatic rate with the default
# L2 penalty of 3 and apply that rate to penalties of 1 and 10. The grid
# compares 108 CatBoost configurations, including the library default.

# %%
model_name = "CatBoost"
library_settings = tuning_specs.library_defaults(model_name)
display(pd.DataFrame([library_settings], index=["Library defaults"]))

# %%
search_dir = project_root / "tuning-results"
search_result = tuning.run_search(model_name, X, y, splitter, cache_dir=search_dir)
# Tuning must start from the preprocessing chosen above.
base_ap = pd.Series(
    next(record["fold_ap"] for record in search_result.records if record["parameters"] == {})
).mean()
if abs(base_ap - results.loc[chosen_row, "AP mean"]) > 1e-10:
    raise ValueError("The tuning pipeline does not use the chosen preprocessing.")
tuning_results = search_result.table.copy()
tuning_results.at[tuning_results.index[0], "Configuration"] += " (selected)"
display(tuning_results)

# %% [markdown]
# ## Selected configuration
#
# The table below includes the selected value of each parameter shown in the grid.
# The AP comparison uses the same validation rows for both configurations.

# %%
default_name = "Library defaults"
default_is_selected = search_result.best_params == search_result.default_record["parameters"]
selected_name = default_name if default_is_selected else "Selected settings"
selected_pipeline = search_result.best_pipeline
selected_settings = tuning_specs.DEFAULT_SEARCH_SETTINGS[model_name] | search_result.best_params
display(pd.DataFrame([selected_settings], index=["Selected settings"]))

comparison = pd.Series(
    {default_name: search_result.default_ap, selected_name: search_result.best_ap},
    name="Mean validation AP",
)
display(comparison.to_frame().round(5))

if default_is_selected:
    print("The library defaults have the highest mean validation AP.")
else:
    default_ap_by_fold = pd.Series(search_result.default_record["fold_ap"], dtype=float)
    selected_ap_by_fold = pd.Series(search_result.best_record["fold_ap"], dtype=float)
    ap_gain = selected_ap_by_fold - default_ap_by_fold
    print(
        f"Mean AP change {ap_gain.mean():+.5f}. The selected settings lead on "
        f"{ap_gain.gt(0).sum()} of {len(ap_gain)} matched folds."
    )

default_pipeline = tuning_specs.make_pipeline(model_name)
default_pipeline[-1].set_params(**search_result.default_record["parameters"])
pipelines = {default_name: default_pipeline}
validation_predictions = {
    default_name: tuning.fold_predictions(search_result.default_record, search_dir),
}
if selected_name != default_name:
    pipelines[selected_name] = selected_pipeline
    validation_predictions[selected_name] = tuning.fold_predictions(
        search_result.best_record, search_dir
    )

# %% [markdown]
# ## Outreach at a fixed contact budget
#
# AP and ROC AUC do not need a cut-off. To describe a retention campaign, we
# rank each validation fold by predicted churn probability and contact the top
# 10% of customers. We also show 5% and 20% to see how results change with the
# budget. Precision is the share of contacted customers who churn, recall is
# the share of all churners we contact, and lift is precision divided by the
# fold's churn rate. Random contact gives a lift of 1.
#
# The budgets use the same validation folds. When stored predictions are
# available, this cell uses them directly. A historical score without saved
# predictions needs a fold refit to compute outreach counts.

# %%
CONTACT_SHARES = [0.05, 0.10, 0.20]
EVALUATION_SHARE = 0.10

outreach_rows = []
# Each customer appears once in the validation folds of the first repeat
contacted_first_repeat = pd.Series(False, index=X.index)

for fold, (fit_rows, valid_rows) in enumerate(splitter.split(X, y)):
    y_valid = y.iloc[valid_rows]
    for name, pipeline in pipelines.items():
        cached_scores = validation_predictions[name]
        if cached_scores is None:
            fold_pipeline = sk_base.clone(pipeline).fit(X.iloc[fit_rows], y.iloc[fit_rows])
            churn_probability = fold_pipeline.predict_proba(X.iloc[valid_rows])[:, 1]
        else:
            churn_probability = cached_scores[fold]
        for share in CONTACT_SHARES:
            outreach_rows.append(
                {
                    "Model": name,
                    "Contact share": share,
                    "Fold": fold,
                    **evaluation.outreach_scores(y_valid, churn_probability, share),
                }
            )
        if name == selected_name and fold < N_SPLITS:
            contacted_first_repeat.iloc[valid_rows] = evaluation.contact_top(
                churn_probability, EVALUATION_SHARE
            )

outreach = pd.DataFrame(outreach_rows)
display(
    outreach.groupby(["Contact share", "Model"])[["Precision", "Recall", "Lift"]]
    .agg(["mean", "std"])
    .round(4)
)

if selected_name != default_name:
    precision_by_fold = outreach.pivot_table(
        index=["Contact share", "Fold"], columns="Model", values="Precision"
    )
    precision_gain = precision_by_fold[selected_name] - precision_by_fold[default_name]
    print("Validation folds where the selected settings improve precision, by contact share:")
    print(precision_gain.gt(0).groupby(level="Contact share").sum().to_string())

# %%
confusion = pd.crosstab(
    y.map({1: "Churned", 0: "Stayed"}).rename("Actual"),
    contacted_first_repeat.map({True: "Contacted", False: "Not contacted"}).rename("Outreach"),
)
print(f"{selected_name}, top {EVALUATION_SHARE:.0%} of each validation fold in the first repeat")
display(confusion)

# %% [markdown]
# ## Cost of outreach
#
# We give each outcome a cost per customer. These amounts are assumptions for
# illustration and match those in the model comparison.
#
# - Each contact costs `CONTACT_COST`, for example a call and a discount.
# - A churner we do not keep costs `CHURN_LOSS`, set to 12 months of the
#   median monthly revenue in the training data.
# - A share `SAVE_RATE` of contacted churners stay because of the contact.
#
# We compare each contact budget with no campaign, where every churner leaves.
# Savings are shown per 1,000 customers and averaged over the ten validation folds.

# %%
CONTACT_COST = 20
CHURN_LOSS = 12 * train["MonthlyRevenue"].median()
SAVE_RATE = 0.20

cost_matrix = evaluation.cost_matrix(CONTACT_COST, CHURN_LOSS, SAVE_RATE)
print("Cost per customer")
display(cost_matrix.round(2))

outreach["Savings per 1,000 customers"] = evaluation.savings_per_1000(outreach, cost_matrix)
display(
    outreach.pivot_table(
        index="Contact share",
        columns="Model",
        values="Savings per 1,000 customers",
        aggfunc="mean",
    ).round(0)
)

# Contacting a customer pays off when precision exceeds this value
print(f"Break-even precision: {CONTACT_COST / (SAVE_RATE * CHURN_LOSS):.1%}")

# %% [markdown]
# ## Top 10 features by permutation importance
#
# Each fit uses the selected hyperparameters and the final native preprocessing.
# The first five validation folds cover every development customer once. The
# unshuffled AP on each fold must match the selected tuning trial before the
# analysis shuffles each raw input five times. Correlated inputs can carry
# similar information, which affects the AP drop for each input on its own.

# %%
def selected_fold_importance(pipeline, X_fit, y_fit, X_valid, y_valid, expected_ap):
    fitted = sk_base.clone(pipeline).fit(X_fit, y_fit)
    scores = fitted.predict_proba(X_valid)[:, 1]
    observed_ap = sk_metrics.average_precision_score(y_valid, scores)
    if not np.isclose(observed_ap, expected_ap, atol=1e-10, rtol=0):
        raise ValueError("The fitted pipeline did not reproduce the selected fold AP.")
    permutation = sk_inspection.permutation_importance(
        fitted, X_valid, y_valid, scoring="average_precision", n_repeats=5,
        n_jobs=1, random_state=data.RANDOM_STATE,
    )
    return permutation.importances_mean


first_repeat = list(splitter.split(X, y))[:N_SPLITS]
with parallel_config(backend="loky", inner_max_num_threads=1):
    permutation_rows = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(selected_fold_importance)(
            selected_pipeline, X.iloc[fit_rows], y.iloc[fit_rows], X.iloc[valid_rows],
            y.iloc[valid_rows], search_result.best_record["fold_ap"][fold],
        )
        for fold, (fit_rows, valid_rows) in enumerate(first_repeat)
    )

fold_permutation = pd.DataFrame(permutation_rows, columns=X.columns)
feature_importance = pd.DataFrame(
    {
        "Mean AP drop": fold_permutation.mean(),
        "AP drop SD": fold_permutation.std(ddof=1),
        "Folds with a drop": fold_permutation.gt(0).sum(),
    }
).sort_values("Mean AP drop", ascending=False)
feature_importance.index.name = "Feature"
search_dir.mkdir(parents=True, exist_ok=True)
fold_permutation.to_csv(search_dir / "catboost-permutation-folds.csv", index_label="Fold")
feature_importance.to_csv(search_dir / "catboost-permutation.csv")
top_features = feature_importance.head(10)
display(top_features.round(5))

# %%
ax = top_features["Mean AP drop"].iloc[::-1].plot.barh(figsize=(8, 4), color="#237E80")
ax.set_xlabel("Mean validation AP drop after shuffling")
ax.set_ylabel("")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Evaluation scope
#
# All scores here use development data. The shared
# [model comparison](model_comparison.py) ranks the selected pipelines.
# Its separate final test step applies to the validation winner.
