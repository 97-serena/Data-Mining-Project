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
# # Logistic Regression
#
# We predict churn from information available when we decide whom to contact.
# We use logistic regression to estimate each customer's probability of churning.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from joblib import parallel_config
from sklearn import base as sk_base
from sklearn import inspection as sk_inspection
from sklearn import linear_model as sk_linear
from sklearn import model_selection as sk_selection
from sklearn import pipeline as sk_pipeline
from sklearn import preprocessing as sk_preprocessing

project_root = Path.cwd()
if not (project_root / "src" / "data.py").is_file():
    project_root = project_root.parent
sys.path.insert(0, str(project_root))

from src import data, evaluation, preprocessing, tuning, tuning_specs

train = data.load_train()
X = preprocessing.prepare_predictors(train)
y = train["churn"]

N_SPLITS = 5
# Use four workers and limit each to one compute thread below.
N_JOBS = 4
SCORING = ["average_precision", "roc_auc"]

splitter = tuning.development_splitter()

# %% [markdown]
# ## Preprocessing options
#
# We compare target encoding (estimated churn rate by service area) with one-hot
# encoding (a 0/1 column per area). For each encoder, we try a log transform
# to compress large values. We fill missing numbers with training-fold
# medians or zero, then scale the numeric inputs.
#
# We give the default solver a fixed 2,000-iteration cap so it can reach
# convergence for every option. All other estimator settings use defaults.

# %%
model = sk_linear.LogisticRegression(max_iter=2000)

encoding_options = [
    ("Target", preprocessing.target_encode_service_area()),
    ("One-hot", sk_preprocessing.OneHotEncoder(handle_unknown="ignore")),
]

log_options = [
    ("No log", []),
    ("Log", [preprocessing.LogSkewedNumeric()]),
]

imputation_options = [
    ("Median", preprocessing.numeric_median_imputer()),
    ("Zero", preprocessing.numeric_zero_imputer()),
]

# %% [markdown]
# ## Performance before tuning
#
# We fit each pipeline on the same ten training folds. We compare mean
# validation average precision (AP) and report ROC AUC alongside it.

# %%
rows = []
ap_by_option = []

for encoding_name, encoder in encoding_options:
    for log_name, optional_log_steps in log_options:
        for imputation_name, imputer in imputation_options:
            numeric_steps = optional_log_steps + [
                imputer,
                sk_preprocessing.StandardScaler(),
            ]
            feature_steps = preprocessing.combine_feature_steps(
                numeric=sk_pipeline.make_pipeline(*numeric_steps),
                service_area=encoder,
            )
            pipeline = sk_pipeline.make_pipeline(feature_steps, model)

            with parallel_config(backend="loky", inner_max_num_threads=1):
                scores = sk_selection.cross_validate(
                    pipeline,
                    X,
                    y,
                    cv=splitter,
                    scoring=SCORING,
                    n_jobs=N_JOBS,
                    error_score="raise",
                )

            ap = scores["test_average_precision"]
            ap_by_option.append(ap)
            auc = scores["test_roc_auc"]
            rows.append(
                [
                    encoding_name,
                    log_name,
                    imputation_name,
                    ap.mean(),
                    ap.std(ddof=1),
                    auc.mean(),
                    auc.std(ddof=1),
                ]
            )

results = pd.DataFrame(
    rows,
    columns=[
        "Encoding",
        "Log",
        "Imputation",
        "AP mean",
        "AP SD",
        "ROC AUC mean",
        "ROC AUC SD",
    ],
)

# %% [markdown]
# ## Preprocessing decision
#
# We select the option with the highest unrounded mean validation AP. Target
# encoding with the log transform, zero imputation, and scaling leads with
# 0.39808 AP in the report. With median imputation and target encoding fixed,
# the log transform adds about 0.016 AP. With the log transform and median
# imputation fixed, target encoding adds about 0.010 AP over one-hot encoding.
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
# The search uses target encoding, a log transform, zero fill, and scaling.
# Preprocessing is fitted inside each training fold.
# The grid starts with the library defaults. The same ten development folds
# score every configuration. The highest mean average precision (AP) determines
# the selected configuration. The defaults take precedence on an exact tie.
#
# The library defaults use a 100-iteration solver cap. The other
# configurations retain the 2,000-iteration cap used in the earlier runs.

# %%
model_name = "Logistic regression"
library_settings = tuning_specs.library_defaults(model_name)
display(pd.DataFrame([library_settings], index=["Library defaults"]))

# %%
search_dir = project_root / "tuning-results"
search_result = tuning.run_search(model_name, X, y, splitter, cache_dir=search_dir)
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
# We average over uniform tie draws at the cutoff, as in the report.
# The budgets use the same validation folds. When stored predictions are
# available, this cell uses them directly. A historical score without saved
# predictions needs a fold refit to compute outreach counts.

# %%
CONTACT_SHARES = [0.05, 0.10, 0.20]
EVALUATION_SHARE = 0.10

outreach_rows = []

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
                    **evaluation.outreach_scores(
                        y_valid, churn_probability, share, random_ties=True,
                    ),
                }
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
first_repeat_outreach = outreach.loc[
    (outreach["Model"] == selected_name)
    & (outreach["Contact share"] == EVALUATION_SHARE)
    & (outreach["Fold"] < N_SPLITS)
]
counts = first_repeat_outreach[[
    "Churners contacted", "Stayers contacted", "Churners missed", "Customers",
]].sum()
stayers_missed = counts["Customers"] - (
    counts["Churners contacted"] + counts["Churners missed"] + counts["Stayers contacted"]
)
confusion = pd.DataFrame(
    {
        "Contacted": [counts["Churners contacted"], counts["Stayers contacted"]],
        "Not contacted": [counts["Churners missed"], stayers_missed],
    },
    index=pd.Index(["Churned", "Stayed"], name="Actual"),
)
print(f"Expected counts at {EVALUATION_SHARE:.0%} outreach in the first validation repeat")
display(confusion.round(1))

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
# We refit the selected pipeline on each training fold in the first repeat.
# On its validation fold, we shuffle each input five times before encoding
# and measure the AP drop. This gives each categorical input one score.

# %%
first_repeat = list(splitter.split(X, y))[:N_SPLITS]
permutation_rows = []
with parallel_config(backend="loky", inner_max_num_threads=1):
    for fit_rows, valid_rows in first_repeat:
        fold_pipeline = sk_base.clone(selected_pipeline).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        permutation = sk_inspection.permutation_importance(
            fold_pipeline,
            X.iloc[valid_rows],
            y.iloc[valid_rows],
            scoring="average_precision",
            n_repeats=5,
            n_jobs=N_JOBS,
            random_state=data.RANDOM_STATE,
        )
        permutation_rows.append(permutation.importances_mean)

fold_permutation = pd.DataFrame(permutation_rows, columns=X.columns)
feature_importance = pd.DataFrame(
    {
        "Mean AP drop": fold_permutation.mean(),
        "AP drop SD": fold_permutation.std(ddof=1),
        "Folds with a drop": fold_permutation.gt(0).sum(),
    }
).sort_values("Mean AP drop", ascending=False)
feature_importance.index.name = "Feature"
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
