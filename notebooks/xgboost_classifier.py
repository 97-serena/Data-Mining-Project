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
# # XGBoost
#
# We predict churn from information available when we decide whom to contact.
# XGBoost builds a sequence of trees that improve earlier predictions. We add
# it so we can compare our results with an external Cell2Cell project that
# selected a tuned XGBoost model
# ([Amukta2906/DATA-PROBLEMS-Tabular-project](https://github.com/Amukta2906/DATA-PROBLEMS-Tabular-project)).

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from joblib import parallel_config
from sklearn import base as sk_base
from sklearn import inspection as sk_inspection
from sklearn import metrics as sk_metrics
from sklearn import model_selection as sk_selection
from sklearn import pipeline as sk_pipeline
from xgboost import XGBClassifier

project_root = Path.cwd()
if not (project_root / "src" / "data.py").is_file():
    project_root = project_root.parent
sys.path.insert(0, str(project_root))

from src import data, evaluation, preprocessing

train = data.load_train()
X = preprocessing.prepare_predictors(train)
y = train["churn"]

N_SPLITS = 5
splitter = sk_selection.RepeatedStratifiedKFold(
    n_splits=N_SPLITS,
    n_repeats=2,
    random_state=data.RANDOM_STATE,
)
AP_TOLERANCE = 0.002
N_JOBS = -1  # folds run in parallel and each model uses one thread

# %% [markdown]
# ## Preprocessing options
#
# We compare target encoding (estimated churn rate by service area) with frequency
# encoding (how common each area is). For numeric inputs, we compare median
# and zero imputation with letting the trees learn how to route missing values.
#
# We fix the seed for repeatable results and use the other estimator defaults.

# %%
model = XGBClassifier(random_state=data.RANDOM_STATE, n_jobs=1)

# List the simpler choices first within each step for the AP near-tie rule.
encoding_options = [
    ("Frequency", preprocessing.ServiceAreaFrequencyEncoder()),
    ("Target", preprocessing.target_encode_service_area()),
]

imputation_options = [
    ("Native missing values", "passthrough"),
    ("Median", preprocessing.numeric_median_imputer()),
    ("Zero", preprocessing.numeric_zero_imputer()),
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
pipelines = []

for encoding_name, encoder in encoding_options:
    for imputation_name, imputer in imputation_options:
        # Keep the transformed features in a dense matrix.
        feature_steps = preprocessing.combine_feature_steps(
            numeric=imputer,
            service_area=encoder,
        ).set_params(sparse_threshold=0.0)
        pipeline = sk_pipeline.make_pipeline(feature_steps, model)
        pipelines.append(pipeline)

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
        ap_by_option.append(ap)
        auc = scores["test_roc_auc"]
        rows.append(
            [
                encoding_name,
                imputation_name,
                ap.mean(),
                ap.std(ddof=1),
                auc.mean(),
                auc.std(ddof=1),
            ]
        )


results = pd.DataFrame(
    rows,
    columns=["Encoding", "Numeric missing values", "AP mean", "AP SD", "ROC AUC mean", "ROC AUC SD"],
)

# %% [markdown]
# ## Preprocessing decision
#
# Among options within 0.002 AP of the best, we prefer frequency encoding
# because it uses area counts alone. For numeric missing values, we prefer
# native handling, followed by median fill and zero fill.
#
# On each fold we subtract our choice's AP from the alternative's AP. We show
# the mean and SD of those differences and count the folds where the alternative led.

# %%
near_tie = results["AP mean"] >= results["AP mean"].max() - AP_TOLERANCE
chosen_row = results.index[near_tie][0]
paired_ap = pd.DataFrame(ap_by_option).sub(ap_by_option[chosen_row], axis="columns")
results["AP difference"] = paired_ap.mean(axis=1)
results["Difference SD"] = paired_ap.std(axis=1, ddof=1)
results["Folds ahead"] = paired_ap.gt(0).sum(axis=1)
print("Chosen preprocessing")
display(results.loc[[chosen_row]].round(5))
display(results.round(5))

# %%
chosen_pipeline = pipelines[chosen_row]

# %% [markdown]
# **We choose service-area frequency encoding with zero fill for missing
# numeric values.** With the default estimator, this option reached 0.43581
# mean AP. Target encoding with zero fill reached 0.43679, a difference of
# 0.00098 within our 0.002 threshold. Native missing-value handling reached
# 0.43463, 0.00216 below the best, just outside the threshold.

# %% [markdown]
# ## Hyperparameter tuning
#
# We refit the chosen preprocessing on each fold's training rows. We tune
# `learning_rate` (each tree's contribution), `n_estimators` (the number of
# trees) and `max_depth` (the depth of each tree). Smaller learning rates get
# more rounds so they can accumulate comparable updates. Each of the four rate
# and round pairs is tested with three tree depths.
#
# We compare the grid with the default model on the same ten validation folds.
# To carry a grid candidate forward, its mean AP must be within 0.002 of the
# highest score across both. Among eligible grid candidates, we prefer
# shallower trees, then fewer rounds. If every grid candidate falls outside
# that range, we carry the default model forward.

# %%
model_step = chosen_pipeline.steps[-1][0]
rate_and_rounds = [(0.05, [300, 600]), (0.10, [150, 300])]
param_grid = [
    {
        f"{model_step}__learning_rate": [learning_rate],
        f"{model_step}__n_estimators": rounds,
        f"{model_step}__max_depth": [3, 4, 6],
    }
    for learning_rate, rounds in rate_and_rounds
]

search = sk_selection.GridSearchCV(
    estimator=chosen_pipeline,
    param_grid=param_grid,
    scoring=["average_precision", "roc_auc"],
    cv=splitter,
    refit=False,
    n_jobs=N_JOBS,
    error_score="raise",
)
with parallel_config(backend="loky", inner_max_num_threads=1):
    _ = search.fit(X, y)

# %%
cv_results = pd.DataFrame(search.cv_results_)
n_folds = splitter.get_n_splits()
fold_ap = cv_results[[f"split{i}_test_average_precision" for i in range(n_folds)]]
tuning = pd.DataFrame(
    {
        "Learning rate": cv_results[f"param_{model_step}__learning_rate"],
        "Boosting rounds": cv_results[f"param_{model_step}__n_estimators"],
        "Max depth": cv_results[f"param_{model_step}__max_depth"],
        "AP mean": cv_results["mean_test_average_precision"],
        "AP SD": fold_ap.std(axis=1, ddof=1),
        "ROC AUC mean": cv_results["mean_test_roc_auc"],
    }
)
default_ap = results.loc[chosen_row, "AP mean"]
best_ap = max(default_ap, tuning["AP mean"].max())
tuning["Near tie"] = tuning["AP mean"] >= best_ap - AP_TOLERANCE
eligible = tuning.loc[tuning["Near tie"]]
if eligible.empty:
    chosen_setting = tuning["AP mean"].idxmax()
else:
    chosen_setting = eligible.sort_values(
        ["Max depth", "Boosting rounds", "AP mean"], ascending=[True, True, False]
    ).index[0]

tuning["AP difference"] = fold_ap.sub(fold_ap.loc[chosen_setting], axis="columns").mean(axis=1)
print(f"Default mean AP {default_ap:.5f} and highest grid mean AP {tuning['AP mean'].max():.5f}")
print("Chosen grid candidate")
display(tuning.loc[[chosen_setting]].round(5))
display(tuning.sort_values("AP mean", ascending=False).round(5))

# %% [markdown]
# ## Tuning decision
#
# **We choose `learning_rate=0.10`, `n_estimators=300` and `max_depth=3`.**
# It reached 0.46125 mean AP, compared with 0.43581 for the default model.
# The best grid result used 600 rounds at a learning rate of 0.05 and a depth
# of 4. Its mean AP was 0.00150 higher, within our near-tie range, so we
# choose the shallower model with fewer rounds. Depth 6 scored lowest at the
# larger number of rounds for both learning rates.

# %%
tuned_pipeline = sk_base.clone(chosen_pipeline).set_params(
    **cv_results.loc[chosen_setting, "params"]
)

# %% [markdown]
# ## The external project's settings on our folds
#
# The external project tuned XGBoost with a random search over six settings
# and also reweighted churners. We fit its reported settings with our inputs
# and preprocessing on the same ten folds. This shows whether its settings
# would rank our customers better than our own tuning. It does not reproduce
# the project's inputs, which include retention fields we exclude and 13
# engineered features.

# %%
external_settings = {
    "n_estimators": 600,
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_child_weight": 10,
    "subsample": 1.0,
    "colsample_bytree": 0.7,
    "scale_pos_weight": (y == 0).sum() / (y == 1).sum(),
}
external_pipeline = sk_base.clone(chosen_pipeline).set_params(
    **{f"{model_step}__{name}": value for name, value in external_settings.items()}
)
with parallel_config(backend="loky", inner_max_num_threads=1):
    external_scores = sk_selection.cross_validate(
        external_pipeline,
        X,
        y,
        cv=splitter,
        scoring=["average_precision", "roc_auc"],
        n_jobs=N_JOBS,
        error_score="raise",
    )
external_ap = external_scores["test_average_precision"]

# %% [markdown]
# ## Model evaluation
#
# We compare the default and tuned estimators with the chosen preprocessing,
# and add the external settings for reference. These development scores use
# the ten validation folds that informed tuning.

# %%
metrics = ["AP mean", "AP SD", "ROC AUC mean"]
comparison = pd.DataFrame(
    [results.loc[chosen_row, metrics], tuning.loc[chosen_setting, metrics]],
    index=["Default XGBoost", "Tuned XGBoost"],
)
default_name, tuned_name = comparison.index
comparison.loc["External project's settings"] = [
    external_ap.mean(),
    external_ap.std(ddof=1),
    external_scores["test_roc_auc"].mean(),
]
pipelines = {default_name: chosen_pipeline, tuned_name: tuned_pipeline}
selected_name = tuned_name if tuning.loc[chosen_setting, "Near tie"] else default_name
selected_pipeline = pipelines[selected_name]
display(comparison.round(5))
print(f"Carry forward {selected_name} to the model comparison.")

ap_gain = fold_ap.loc[chosen_setting].to_numpy() - ap_by_option[chosen_row]
print(f"The tuned model leads the default on {(ap_gain > 0).sum()} of {n_folds} folds by AP.")
external_gap = external_ap - fold_ap.loc[chosen_setting].to_numpy()
print(
    f"The external settings change mean AP by {external_gap.mean():+.5f} from the tuned "
    f"model and score higher on {(external_gap > 0).sum()} of {n_folds} folds."
)
_ = selected_pipeline.fit(X, y)

# %% [markdown]
# The tuned model leads the default on all ten folds, with mean AP 0.46125
# against 0.43581. The external project's settings reached 0.46071 on our
# inputs, 0.00053 lower than our tuned model, and scored higher on 4 of 10
# folds. With our inputs, the two sets of settings rank customers about
# equally well.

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
# We refit the default and tuned models on the same ten training folds and
# calculate these outreach metrics on the corresponding validation rows.

# %%
CONTACT_SHARES = [0.05, 0.10, 0.20]
EVALUATION_SHARE = 0.10

outreach_rows = []
# Each customer appears once in the validation folds of the first repeat
contacted_first_repeat = pd.Series(False, index=X.index)

for fold, (fit_rows, valid_rows) in enumerate(splitter.split(X, y)):
    y_valid = y.iloc[valid_rows]
    for name, pipeline in pipelines.items():
        fold_pipeline = sk_base.clone(pipeline).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        churn_probability = fold_pipeline.predict_proba(X.iloc[valid_rows])[:, 1]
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
    outreach.groupby(["Contact share", "Model"])[["Precision", "Recall", "F1", "Lift"]]
    .agg(["mean", "std"])
    .round(4)
)

precision_by_fold = outreach.pivot_table(
    index=["Contact share", "Fold"], columns="Model", values="Precision"
)
precision_gain = precision_by_fold[tuned_name] - precision_by_fold[default_name]
print("Tuned model folds ahead on precision, by contact share:")
print(precision_gain.gt(0).groupby(level="Contact share").sum().to_string())

# %%
confusion = pd.crosstab(
    y.map({1: "Churned", 0: "Stayed"}).rename("Actual"),
    contacted_first_repeat.map({True: "Contacted", False: "Not contacted"}).rename("Outreach"),
)
print(f"{selected_name}, top {EVALUATION_SHARE:.0%} of each validation fold in the first repeat")
display(confusion)

# %% [markdown]
# ## Outreach results
#
# **Contacting the top 10%, 54.9% of contacted customers churn with the tuned
# model (SD 1.3 points), compared with 28.8% for random contact (lift 1.90).**
# This reaches 19.1% of all churners. The default model reached 50.9%. The
# tuned model had higher precision on all ten folds at every contact share.
# A smaller budget raises precision but reaches fewer churners: 61.5%
# precision and 10.7% recall at 5%, and 48.5% and 33.7% at 20%.
#
# In the first repeat, the top 10% contained 2,263 churners and 1,822
# customers who stayed. The other 9,506 churners were missed.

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
# ## Cost results
#
# **With these assumptions, contacting the top 10% chosen by the tuned model
# saves about $4,390 per 1,000 customers compared with no campaign.** The
# default model saves about $3,920. Savings are about $2,570 at 5% and $7,280
# at 20%, and the tuned model saves more at every budget. A contact pays off
# when precision exceeds 17.2%.

# %% [markdown]
# ## Top 10 features by permutation importance
#
# We refit the selected pipeline on each training fold in the first repeat. Its
# five validation folds cover every training customer once. On each validation
# fold, we shuffle each input five times and measure how much AP drops. We
# shuffle before feature encoding so that a categorical input and all its
# encoded columns count as one feature. We rank inputs by mean AP drop over
# the five folds. Correlated inputs can substitute for each other and share
# importance.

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
# `MonthlyMinutes` and `PercChangeMinutes` rank highest. Shuffling them lowers
# AP by 0.07787 and 0.06348 on average. `MonthsInService` and
# `CurrentEquipmentDays` follow. Each of the top 10 inputs lowers AP on all
# five folds when shuffled.

# %% [markdown]
# ## Test set evaluation
#
# We score the selected pipeline, fitted above on the full training
# partition, on the reserved test customers. The model settings, contact
# shares and cost assumptions come from the validation analysis. We compare
# the resulting test scores with the means across the ten validation folds.

# %%
test = data.load_test()
X_test = preprocessing.prepare_predictors(test)
y_test = test["churn"]
test_probability = selected_pipeline.predict_proba(X_test)[:, 1]
print(f"{len(y_test):,} test customers, churn rate {y_test.mean():.1%}")

test_outreach = pd.DataFrame(
    [
        {
            "Contact share": share,
            **evaluation.outreach_scores(y_test, test_probability, share),
        }
        for share in CONTACT_SHARES
    ]
).set_index("Contact share")
test_outreach["Savings per 1,000 customers"] = evaluation.savings_per_1000(
    test_outreach, cost_matrix
)
validation_outreach = (
    outreach.loc[outreach["Model"].eq(selected_name)]
    .groupby("Contact share")
    .mean(numeric_only=True)
)
selected_validation = comparison.loc[selected_name]

test_ap = sk_metrics.average_precision_score(y_test, test_probability)
test_auc = sk_metrics.roc_auc_score(y_test, test_probability)
test_scores = {
    "AP": (selected_validation["AP mean"], test_ap),
    "ROC AUC": (selected_validation["ROC AUC mean"], test_auc),
}
for share in CONTACT_SHARES:
    for metric in ["Precision", "Recall", "F1", "Lift", "Savings per 1,000 customers"]:
        test_scores[f"{metric}, top {share:.0%}"] = (
            validation_outreach.loc[share, metric],
            test_outreach.loc[share, metric],
        )

test_comparison = pd.DataFrame(test_scores, index=["Validation", "Test"]).T
test_comparison["Test − validation"] = test_comparison["Test"] - test_comparison["Validation"]
display(test_comparison.round(4))

# %%
test_confusion = pd.crosstab(
    y_test.map({1: "Churned", 0: "Stayed"}).rename("Actual"),
    pd.Series(evaluation.contact_top(test_probability, EVALUATION_SHARE), index=y_test.index)
    .map({True: "Contacted", False: "Not contacted"})
    .rename("Outreach"),
)
print(f"{selected_name}, top {EVALUATION_SHARE:.0%} of test customers")
display(test_confusion)

# %% [markdown]
# ## Test set results
#
# On 10,210 test customers, the tuned model reached AP 0.4577 and ROC AUC
# 0.6763. The validation means were 0.4612 and 0.6805, respectively.
#
# At the 10% contact budget, test precision was 55.1%, recall was 19.1%,
# F1 was 0.2841, and lift was 1.91. The contact list included 563 churners
# and 458 customers who stayed. The other 2,379 churners were missed. Under
# the stated cost assumptions, this list saves about $4,415 per 1,000 test
# customers compared with no outreach. Precision was 62.2% at the 5%
# budget and 48.9% at the 20% budget.

# %% [markdown]
# ## Comparison with the external project
#
# The external project also split the 51,047 labelled customers with
# scikit-learn's `train_test_split`, using a stratified 20% test share and
# seed 42. Our split file uses the same call on customer IDs, so both
# projects score the same test customers. We check this below, then place
# our test scores next to the scores the project reports.
#
# Both AP and ROC AUC rank all test customers and need no cut-off, so they
# compare directly. The project reports precision, recall and F1 at its own
# cut-off instead of a fixed contact share, so we do not compare those.

# %%
raw = data.load_raw()
_, external_test = sk_selection.train_test_split(
    raw, test_size=0.2, stratify=raw["Churn"], random_state=42
)
same_customers = set(external_test["CustomerID"]) == set(test["CustomerID"])
print(f"Same test customers as the external project: {same_customers}")

external_reported = {"AP": 0.464, "ROC AUC": 0.684}  # from the project's final test result
external_comparison = pd.DataFrame(
    {
        f"Our {selected_name}": [test_ap, test_auc],
        "External tuned XGBoost (reported)": list(external_reported.values()),
    },
    index=list(external_reported),
)
display(external_comparison.round(4))

# %% [markdown]
# On the same test customers, the external project reports AP 0.464 and
# ROC AUC 0.684, compared with 0.4577 and 0.6763 for our tuned XGBoost.
# With our inputs, its settings scored about the same as ours on the
# validation folds, so the gap is unlikely to come from the hyperparameters.
# The projects differ in their inputs. The external project uses the
# retention fields we exclude because their timing relative to scoring is
# uncertain, adds 13 engineered features and groups service areas into
# markets. These differences may explain part of the gap. We have only the
# reported scores, not the project's predictions, so we cannot test whether
# the gap is larger than chance on these customers.
