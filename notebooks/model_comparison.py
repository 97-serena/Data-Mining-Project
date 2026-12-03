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
# We want to find customers at risk of churning before deciding whom to contact.
# We also compare feature importance across models to identify
# the strongest predictors of churn.
# We choose the preprocessing first and tune the models afterward. Both decisions
# use the training partition.

# %% [markdown]
# ## Why we use average precision
#
# About 28.8% of our training customers churn. As we move down a ranked outreach
# list, precision is the share of flagged customers who churn and recall is
# the share of all churners we flag. Average precision (AP) summarizes how well
# we maintain precision as recall increases. The constant-score reference gives
# AP of about 0.288. We rank options by mean validation AP and report ROC AUC
# alongside it to show how well churners rank above customers who stay.

# %% [markdown]
# ## Lock preprocessing, then tune the models
#
# We use the same five stratified folds and two repeats to compare preprocessing
# using each estimator's default training hyperparameters, with a higher
# iteration cap for logistic regression. We fix random seeds where applicable
# and fit each option inside each fold.
#
# We look at the mean AP and subtract scores on matching folds to see how often
# and by how much one option leads. A mean gap of at most 0.002 AP (0.2
# percentage points) is a practical near-tie for this project. We favor a
# simpler choice when scores are this close. The paired standard deviation
# shows how much the differences vary across overlapping folds, so we use it
# descriptively.
#
# We fixed these choices from the development comparisons. Each model
# notebook records its paired AP differences and defines its chosen pipeline.
#
# | Model | Service-area encoding | Numeric steps |
# | --- | --- | --- |
# | [Logistic regression](logistic_regression.py) | Target | Log, median fill, scaling |
# | [Gaussian naive Bayes](gaussian_naive_bayes.py) | Frequency | Log, median fill |
# | [Decision tree](decision_tree.py) | Frequency | Median fill |
# | [Random forest](random_forest.py) | Frequency | Median fill |
# | [Histogram gradient boosting](histogram_gradient_boosting.py) | Frequency | Native missing values |
# | [CatBoost](catboost_classifier.py) | Native | Native missing values |
# | [XGBoost](xgboost_classifier.py) | Frequency | Zero fill |
#
# We use the settings selected in the individual notebooks. Each pipeline
# fits its preprocessing inside each training fold. The model with the
# highest mean validation AP is carried forward to the final evaluation.

# %% [markdown]
# ## Evaluate the final choices
#
# We compare seven pipelines and three
# [reference baselines](baselines.py) on the same validation folds. For this
# comparison, we use the proposal's top-10% contact share and treat the cost
# inputs as illustrative assumptions. For final evaluation, we fit the models
# and baselines on the full training partition and score them on the same
# reserved test customers.
# We report AP and ROC AUC, and precision, recall, F1, lift, the confusion
# matrix and the savings from outreach at our contact budget.
#
# The settings below must be fixed from training results only. The test cells
# stop with an error until we set `RUN_TEST_EVALUATION = True`, so nobody
# opens the test set by accident. Model choices and settings come from the
# validation folds.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from IPython.display import display
from joblib import Parallel, delayed, parallel_config
from sklearn import base as sk_base
from sklearn import compose as sk_compose
from sklearn import dummy as sk_dummy
from sklearn import ensemble as sk_ensemble
from sklearn import inspection as sk_inspection
from sklearn import linear_model as sk_linear
from sklearn import metrics as sk_metrics
from sklearn import model_selection as sk_selection
from sklearn import naive_bayes as sk_naive_bayes
from sklearn import pipeline as sk_pipeline
from sklearn import preprocessing as sk_preprocessing
from sklearn import tree as sk_tree
from xgboost import XGBClassifier

project_root = Path.cwd()
if not (project_root / "src" / "data.py").is_file():
    project_root = project_root.parent
sys.path.insert(0, str(project_root))

from src import baselines, data, evaluation, preprocessing
from src.features import CATEGORICAL_COLUMNS, SERVICE_AREA

train = data.load_train()
X = preprocessing.prepare_predictors(train)
y = train["churn"]
N_JOBS = 4
N_SPLITS = 5

splitter = sk_selection.RepeatedStratifiedKFold(
    n_splits=N_SPLITS,
    n_repeats=2,
    random_state=data.RANDOM_STATE,
)

# %% [markdown]
# ## Decisions fixed before the test set
#
# The primary contact share follows the proposal. The cost assumptions
# illustrate a retention scenario and were fixed before the final run. They
# are our own assumptions and do not come from the data.
# The validation table determines the preferred model.

# %%
CONTACT_SHARE = 0.10
CONTACT_SHARES = [0.05, 0.10, 0.20]  # smaller and larger budgets for comparison
CONTACT_COST = 20  # assumed cost of one contact
CHURN_LOSS = 12 * train["MonthlyRevenue"].median()  # assumed loss per churner: one year of revenue
SAVE_RATE = 0.20  # assumed share of contacted churners who stay
SENSITIVITY_FACTORS = [0.5, 1.5]  # each cost input at half and 1.5 times its value
RUN_TEST_EVALUATION = True

# %% [markdown]
# ## Final pipelines
#
# Each pipeline uses the preprocessing and hyperparameters chosen in its model
# notebook. CatBoost carries forward its default training settings after
# comparing them with the tuning grid. Before test evaluation, we fit the pipelines on the full training partition.

# %%
final_pipelines = {
    "Logistic regression": sk_pipeline.make_pipeline(
        preprocessing.combine_feature_steps(
            numeric=sk_pipeline.make_pipeline(
                preprocessing.LogSkewedNumeric(),
                preprocessing.numeric_median_imputer(),
                sk_preprocessing.StandardScaler(),
            ),
            service_area=preprocessing.target_encode_service_area(),
        ),
        sk_linear.LogisticRegression(max_iter=2000, C=0.0015),
    ),
    "Gaussian naive Bayes": sk_pipeline.make_pipeline(
        preprocessing.combine_feature_steps(
            numeric=sk_pipeline.make_pipeline(
                preprocessing.LogSkewedNumeric(),
                preprocessing.numeric_median_imputer(),
            ),
            service_area=preprocessing.ServiceAreaFrequencyEncoder(),
        ).set_params(sparse_threshold=0.0),
        sk_naive_bayes.GaussianNB(var_smoothing=5e-7),
    ),
    "Decision tree": sk_pipeline.make_pipeline(
        preprocessing.combine_feature_steps(
            numeric=preprocessing.numeric_median_imputer(),
            service_area=preprocessing.ServiceAreaFrequencyEncoder(),
        ),
        sk_tree.DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=250, random_state=data.RANDOM_STATE
        ),
    ),
    "Random forest": sk_pipeline.make_pipeline(
        preprocessing.combine_feature_steps(
            numeric=preprocessing.numeric_median_imputer(),
            service_area=preprocessing.ServiceAreaFrequencyEncoder(),
        ).set_params(sparse_threshold=0.0),
        sk_ensemble.RandomForestClassifier(
            max_features=0.2,
            min_samples_leaf=20,
            random_state=data.RANDOM_STATE,
            n_jobs=N_JOBS,
        ),
    ),
    "Histogram gradient boosting": sk_pipeline.make_pipeline(
        preprocessing.combine_feature_steps(
            numeric="passthrough",
            service_area=preprocessing.ServiceAreaFrequencyEncoder(),
        ).set_params(sparse_threshold=0.0),
        sk_ensemble.HistGradientBoostingClassifier(
            learning_rate=0.10,
            max_iter=200,
            max_leaf_nodes=15,
            early_stopping=False,
            random_state=data.RANDOM_STATE,
        ),
    ),
    "CatBoost": sk_pipeline.make_pipeline(
        # Match the CatBoost notebook's feature order and keep column names.
        sk_compose.ColumnTransformer(
            [("service_area", "passthrough", [SERVICE_AREA])],
            remainder="passthrough",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas"),
        CatBoostClassifier(
            cat_features=(*CATEGORICAL_COLUMNS, SERVICE_AREA),
            random_seed=data.RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,  # as in the CatBoost notebook, because it changes results
        ),
    ),
    "XGBoost": sk_pipeline.make_pipeline(
        preprocessing.combine_feature_steps(
            numeric=preprocessing.numeric_zero_imputer(),
            service_area=preprocessing.ServiceAreaFrequencyEncoder(),
        ).set_params(sparse_threshold=0.0),
        XGBClassifier(
            learning_rate=0.10,
            n_estimators=300,
            max_depth=3,
            random_state=data.RANDOM_STATE,
            n_jobs=1,
        ),
    ),
}
reference_baselines = {
    "Constant churn rate": sk_dummy.DummyClassifier(strategy="prior"),
    "Stratified random": sk_dummy.DummyClassifier(
        strategy="stratified", random_state=data.RANDOM_STATE,
    ),
    "Fixed tenure (11–12 months)": baselines.TenureRule(),
}
estimators = {**final_pipelines, **reference_baselines}


def churn_scores(estimator, features):
    """Return scores that rank customers by churn risk."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(features)[:, 1]
    return estimator.decision_function(features)


def score_customers(y_true, scores):
    """Return the ranking and outreach scores we compare across data sets."""
    outreach_at_budget = evaluation.outreach_scores(y_true, scores, CONTACT_SHARE)
    return {
        "AP": sk_metrics.average_precision_score(y_true, scores),
        "ROC AUC": sk_metrics.roc_auc_score(y_true, scores),
        "Precision": outreach_at_budget["Precision"],
        "Recall": outreach_at_budget["Recall"],
        "F1": outreach_at_budget["F1"],
        "Lift": outreach_at_budget["Lift"],
        "Savings per 1,000 customers": evaluation.savings_per_1000(
            outreach_at_budget, cost_matrix
        ),
    }


cost_matrix = evaluation.cost_matrix(CONTACT_COST, CHURN_LOSS, SAVE_RATE)


def cost_scenarios():
    """Return the base cost inputs and variants that change one input at a time."""
    base = {"contact_cost": CONTACT_COST, "churn_loss": CHURN_LOSS, "save_rate": SAVE_RATE}
    scenarios = {"Base": base}
    for label, key in [
        ("Contact cost", "contact_cost"),
        ("Churn loss", "churn_loss"),
        ("Save rate", "save_rate"),
    ]:
        for factor in SENSITIVITY_FACTORS:
            scenarios[f"{label} × {factor:g}"] = {**base, key: base[key] * factor}
    return scenarios


def savings_by_scenario(counts):
    """Return savings per 1,000 customers and the break-even save rate.

    Outreach saves money when the save rate exceeds the contact cost divided
    by precision times the loss per churner.
    """
    table = pd.DataFrame(
        {
            name: evaluation.savings_per_1000(counts, evaluation.cost_matrix(**settings))
            for name, settings in cost_scenarios().items()
        }
    )
    precision = counts["Churners contacted"] / (
        counts["Churners contacted"] + counts["Stayers contacted"]
    )
    table["Break-even save rate"] = CONTACT_COST / (precision * CHURN_LOSS)
    return table


def show_savings(table):
    """Display savings in whole currency units and the break-even rate as a share."""
    display(table.round(0).assign(**{"Break-even save rate": table["Break-even save rate"].round(3)}))

# %% [markdown]
# ## Validation scores
#
# We score every final pipeline and baseline on the same ten validation folds.
# AP selects the preferred model among the seven classifiers. Precision, recall,
# F1, lift and savings use the fixed contact budget. We average each metric
# across folds and report the sample SD of AP. Fold SD is descriptive because
# the folds overlap. The fixed tenure rule is exploratory, and tied scores at
# the contact boundary are resolved by original row order.

# %%
def validate_estimator(estimator, X_fit, y_fit, X_valid, y_valid, measure_importance):
    fitted = sk_base.clone(estimator).fit(X_fit, y_fit)
    scores = churn_scores(fitted, X_valid)
    importance = None
    if measure_importance:
        importance = sk_inspection.permutation_importance(
            fitted, X_valid, y_valid, scoring="average_precision", n_repeats=5,
            random_state=data.RANDOM_STATE, n_jobs=1,
        ).importances_mean
    return scores, importance


validation_splits = list(splitter.split(X, y))
validation_tasks = [
    (fold, fit_rows, valid_rows, name)
    for fold, (fit_rows, valid_rows) in enumerate(validation_splits)
    for name in estimators
]
with parallel_config(backend="loky", inner_max_num_threads=1):
    fold_results = Parallel(n_jobs=N_JOBS, verbose=10)(
        delayed(validate_estimator)(
            estimators[name], X.iloc[fit_rows], y.iloc[fit_rows],
            X.iloc[valid_rows], y.iloc[valid_rows],
            fold < N_SPLITS and name in final_pipelines,
        )
        for fold, fit_rows, valid_rows, name in validation_tasks
    )

validation_rows = [
    {"Model": name, "Fold": fold, **score_customers(y.iloc[valid_rows], scores)}
    for (fold, _, valid_rows, name), (scores, _) in zip(validation_tasks, fold_results)
]
validation_folds = pd.DataFrame(validation_rows)
validation = validation_folds.drop(columns="Fold").groupby("Model", sort=False).mean()
validation.insert(1, "AP SD", validation_folds.groupby("Model")["AP"].std())
print(f"Mean over ten validation folds, contacting the top {CONTACT_SHARE:.0%}")
display(validation.sort_values("AP", ascending=False).round(4))

model_order = validation.loc[list(final_pipelines), "AP"].sort_values(
    ascending=False, kind="stable"
).index
PREFERRED_MODEL, runner_up = model_order[:2]
print(f"Selected by mean validation AP: {PREFERRED_MODEL}")
ap_by_fold = validation_folds.pivot(index="Fold", columns="Model", values="AP")
paired_ap = ap_by_fold[PREFERRED_MODEL] - ap_by_fold[runner_up]
print(
    f"AP lead over {runner_up}: {paired_ap.mean():.5f} "
    f"(paired SD {paired_ap.std():.5f}; wins {paired_ap.gt(0).sum()}/{len(paired_ap)} folds)."
)
preferred_fold_scores = [
    (y.iloc[valid_rows], scores)
    for (_, _, valid_rows, name), (scores, _) in zip(validation_tasks, fold_results)
    if name == PREFERRED_MODEL
]

# %% [markdown]
# ## How savings depend on the cost inputs
#
# The contact cost, loss per churner and save rate are assumptions. We change
# one at a time to half and 1.5 times its value and keep the other two at
# their base values. Savings depend on the loss per churner and the save rate
# only through their product, so changing either by the same factor gives the
# same savings. The break-even save rate is the lowest save rate at which
# outreach still saves money under the base contact cost and loss.

# %%
validation_counts = pd.DataFrame(
    [
        {"Model": name, **evaluation.outreach_scores(y.iloc[valid_rows], scores, CONTACT_SHARE)}
        for (_, _, valid_rows, name), (scores, _) in zip(validation_tasks, fold_results)
    ]
)
validation_savings = (
    savings_by_scenario(validation_counts)
    .groupby(validation_counts["Model"], sort=False)
    .mean()
    .loc[validation.sort_values("AP", ascending=False).index]
)
print(f"Mean validation savings per 1,000 customers, contacting the top {CONTACT_SHARE:.0%}")
show_savings(validation_savings)

# %% [markdown]
# ## The threshold that maximizes F1
#
# For the model selected above, we find the score threshold
# that maximizes F1 separately on each validation fold. We flag customers at
# or above the threshold and choose the highest threshold if F1 ties. We
# compare the resulting contact share with the fixed budget above.
# The same fold supplies the threshold and its score, so this exploratory
# F1 may be optimistic. Test outreach uses the fixed contact budget.

# %%
f1_threshold_rows = []
for y_valid, scores in preferred_fold_scores:
    precision, recall, thresholds = sk_metrics.precision_recall_curve(y_valid, scores)
    # The last precision and recall pair has no corresponding threshold.
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best = len(thresholds) - 1 - f1[::-1].argmax()
    threshold = thresholds[best]
    f1_threshold_rows.append(
        {
            "Threshold": threshold,
            "Share flagged": (scores >= threshold).mean(),
            "Precision": precision[best],
            "Recall": recall[best],
            "F1": f1[best],
        }
    )

f1_threshold_results = pd.DataFrame(f1_threshold_rows)
print(f"{PREFERRED_MODEL}, F1-maximizing threshold across validation folds")
display(f1_threshold_results.agg(["mean", "std"]).round(4))

# %% [markdown]
# ## Which inputs help rank customers?
#
# For each model, we shuffle one original input at a time on each validation
# fold of the first repeat. The table gives the mean AP drop over those five
# folds, and how often each input ranks in a model's top ten. Individual
# inputs can have different ranks across models. Related inputs may
# substitute for one another, and importance does not establish causation.

# %%
importance_rows = [
    pd.Series(importance, index=X.columns, name=name)
    for (_, _, _, name), (_, importance) in zip(validation_tasks, fold_results)
    if importance is not None
]
importance_by_model = pd.DataFrame(importance_rows).groupby(level=0).mean().T
importance_by_model = importance_by_model.loc[:, model_order]
top_counts = (
    importance_by_model.rank(ascending=False, method="first").le(10)
    & importance_by_model.gt(0)
).sum(axis=1)
importance_comparison = importance_by_model.assign(**{"Models in top 10": top_counts})
display(importance_comparison.sort_values(
    ["Models in top 10", PREFERRED_MODEL], ascending=False
).head(10).round(5))
print(f"Five largest validation AP drops for {PREFERRED_MODEL}")
display(importance_by_model[PREFERRED_MODEL].nlargest(5).round(5).to_frame("Mean AP drop"))

# %% [markdown]
# The logistic regression coefficients and the upper splits of the decision
# tree illustrate directions and combinations of associations. Coefficients
# refer to transformed inputs and depend on their scale and encoding.

# %%
logistic = sk_base.clone(final_pipelines["Logistic regression"]).fit(X, y)
coefficients = pd.Series(
    logistic[-1].coef_[0], index=logistic[0].get_feature_names_out()
)
largest_coefficients = coefficients.abs().nlargest(10).index
display(coefficients.loc[largest_coefficients].round(4).to_frame("Log-odds coefficient"))

decision_tree = sk_base.clone(final_pipelines["Decision tree"]).fit(X, y)
print(sk_tree.export_text(
    decision_tree[-1], feature_names=list(decision_tree[0].get_feature_names_out()), max_depth=2
))

# %% [markdown]
# ## High-risk profiles and missed churners
#
# We use the preferred model's first validation repeat so each customer
# contributes once. We compare medians for the whole population and the
# contact list, and show how much higher the observed churn rate is in that
# list. The cohort tables count actual churners who fell outside the list.
# The missed rate uses actual churners within each cohort as its denominator.
# Missing values are kept as a separate cohort.

# %%
def show_customer_analysis(features, labels, contacted):
    profile_inputs = features[
        ["MonthsInService", "CurrentEquipmentDays", "MonthlyMinutes", "PercChangeMinutes"]
    ]
    profile = pd.DataFrame({
        "All customers": profile_inputs.median(),
        "Contacted": profile_inputs.loc[contacted].median(),
    })
    profile.loc["Observed churn rate"] = [
        labels.mean(), labels.loc[contacted].mean(),
    ]
    profile.loc["Customers"] = [len(labels), contacted.sum()]
    display(profile.round(3))

    churned = labels.eq(1)
    segments = {
        "Service tenure (months)": pd.cut(
            features["MonthsInService"], [-np.inf, 10, 12, 24, np.inf],
            labels=["10 or less", "11–12", "13–24", "25 or more"],
        ),
        "Equipment age (days)": pd.cut(
            features["CurrentEquipmentDays"], [-np.inf, 180, 365, np.inf],
            labels=["180 or less", "181–365", "366 or more"],
        ),
    }
    cohort_tables = {}
    for name, bands in segments.items():
        totals = (
            pd.DataFrame({
                "Cohort": bands.cat.add_categories(["Missing"]).fillna("Missing"),
                "Churned": churned,
                "Missed": churned & ~contacted,
            })
            .groupby("Cohort", observed=True)
            .agg(Customers=("Churned", "size"), Churners=("Churned", "sum"),
                 Missed=("Missed", "sum"))
        )
        totals["Missed rate"] = totals["Missed"] / totals["Churners"].replace(0, np.nan)
        cohort_tables[name] = totals
    display(pd.concat(cohort_tables, names=["Characteristic"]).round(4))


validation_contacted = pd.Series(False, index=X.index)
for (_, valid_rows), (_, scores) in zip(validation_splits[:N_SPLITS], preferred_fold_scores):
    validation_contacted.iloc[valid_rows] = evaluation.contact_top(scores, CONTACT_SHARE)
print(f"{PREFERRED_MODEL}, top {CONTACT_SHARE:.0%} of each fold in the first validation repeat")
show_customer_analysis(X, y, validation_contacted)

# %% [markdown]
# ## Validation results for the report
#
# The model comparison, input importance and customer profiles above address
# three different questions: who ranks best, which inputs drive that ranking,
# and which customers the contact list reaches or misses.

# %%
preferred_validation = validation.loc[PREFERRED_MODEL]
baseline_ap = validation.loc["Constant churn rate", "AP"]
print(
    f"{PREFERRED_MODEL} leads the classifiers with mean validation AP "
    f"{preferred_validation['AP']:.4f}, compared with {validation.loc[runner_up, 'AP']:.4f} "
    f"for {runner_up} and {baseline_ap:.4f} for the constant-score baseline."
)
print(
    f"At the {CONTACT_SHARE:.0%} contact budget, mean validation precision is "
    f"{preferred_validation['Precision']:.1%}, recall is "
    f"{preferred_validation['Recall']:.1%}, F1 is {preferred_validation['F1']:.4f}, "
    f"and lift is {preferred_validation['Lift']:.2f}."
)

# %% [markdown]
# In the shared validation run, CatBoost led with mean AP of 0.4650,
# compared with 0.4612 for XGBoost and 0.2882 for the constant-score
# reference. It led XGBoost by 0.0038 on average and on 8 of 10 matched folds.
# At the 10% budget, CatBoost had 55.5% precision and 19.3% recall.
#
# Monthly minutes, change in minutes and equipment age ranked among the
# ten most important inputs for all seven models. In the first repeat, the
# median equipment age was 371 days among contacted customers and 330 days
# overall. Median monthly minutes were 256 and 367, respectively.
# The list missed 95.4% of actual churners with up to ten months of service
# (1,364 of 1,430), compared with 59.9% at 11–12 months (1,294 of 2,161).
# The 13–24 month cohort accounted for the most missed churners among the
# tenure bands (4,419 of 5,251). These patterns describe the model's ranking
# under the fixed contact budget.

# %% [markdown]
# ## Test set

# %%
if not RUN_TEST_EVALUATION:
    raise RuntimeError(
        "Confirm the decisions above, then set RUN_TEST_EVALUATION = True to use the test set."
    )

for estimator in estimators.values():
    estimator.fit(X, y)

test = data.load_test()
X_test = preprocessing.prepare_predictors(test)
y_test = test["churn"]
test_scores = {
    name: churn_scores(estimator, X_test)
    for name, estimator in estimators.items()
}
print(f"{len(y_test):,} test customers, churn rate {y_test.mean():.1%}")

# %% [markdown]
# ### Ranking quality

# %%
ranking = pd.DataFrame(
    {
        name: {
            "AP": sk_metrics.average_precision_score(y_test, scores),
            "ROC AUC": sk_metrics.roc_auc_score(y_test, scores),
        }
        for name, scores in test_scores.items()
    }
).T
display(ranking.round(4))

# %% [markdown]
# ### Outreach at the contact budget
#
# We contact the given share of test customers with the highest scores.
# Random contact reaches the test churn rate as precision, so its lift is 1.

# %%
print("Cost per customer")
display(cost_matrix.round(2))

outreach = pd.DataFrame(
    [
        {
            "Model": name,
            "Contact share": share,
            **evaluation.outreach_scores(y_test, test_scores[name], share),
        }
        for name in estimators
        for share in sorted({*CONTACT_SHARES, CONTACT_SHARE})
    ]
)
outreach["Savings per 1,000 customers"] = evaluation.savings_per_1000(outreach, cost_matrix)

columns = ["Precision", "Recall", "F1", "Lift", "Savings per 1,000 customers"]
at_budget = outreach.loc[outreach["Contact share"].eq(CONTACT_SHARE)].set_index("Model")[columns]
random_precision = y_test.mean()
random_recall = round(CONTACT_SHARE * len(y_test)) / len(y_test)
random_f1 = 2 * random_precision * random_recall / (random_precision + random_recall)
at_budget.loc["Random contact"] = [random_precision, random_recall, random_f1, 1.0, None]
print(f"Contacting the top {CONTACT_SHARE:.0%}")
display(at_budget.round(4))

print("Precision by contact share")
display(outreach.pivot(index="Model", columns="Contact share", values="Precision").round(4))

print(f"Test savings per 1,000 customers by cost scenario, contacting the top {CONTACT_SHARE:.0%}")
show_savings(savings_by_scenario(
    outreach.loc[outreach["Contact share"].eq(CONTACT_SHARE)].set_index("Model")
))

# %%
contacted = evaluation.contact_top(test_scores[PREFERRED_MODEL], CONTACT_SHARE)
confusion = pd.crosstab(
    y_test.map({1: "Churned", 0: "Stayed"}).rename("Actual"),
    pd.Series(contacted, index=y_test.index)
    .map({True: "Contacted", False: "Not contacted"})
    .rename("Outreach"),
)
print(f"{PREFERRED_MODEL}, top {CONTACT_SHARE:.0%} of test customers")
display(confusion)
show_customer_analysis(X_test, y_test, pd.Series(contacted, index=y_test.index))

# %% [markdown]
# ### Validation and test scores
#
# We place each model's mean validation score next to its test score.
# The gaps describe how the estimates differ across the two evaluation sets.

# %%
test_results = pd.DataFrame(
    {name: score_customers(y_test, test_scores[name]) for name in estimators}
).T
comparison_metrics = ["AP", "ROC AUC", "Precision", "Recall", "F1"]
validation_test_comparison = pd.concat(
    {
        "Validation": validation[comparison_metrics],
        "Test": test_results[comparison_metrics],
        "Test − validation": test_results[comparison_metrics] - validation[comparison_metrics],
    },
    axis=1,
).loc[validation.sort_values("AP", ascending=False).index]
display(validation_test_comparison.round(4))

# %% [markdown]
# ## Test set results
#
# AP ranks the models, and metrics at the fixed contact share describe the
# campaign. Precision and recall explain the trade-off at that budget.
# Savings are expected under the specified cost and save-rate assumptions.
#
# %%
preferred_test = test_results.loc[PREFERRED_MODEL]
print(
    f"{PREFERRED_MODEL}: test AP {preferred_test['AP']:.4f}, "
    f"ROC AUC {preferred_test['ROC AUC']:.4f}; "
    f"AP difference from validation {preferred_test['AP'] - validation.loc[PREFERRED_MODEL, 'AP']:+.4f}."
)
print(
    f"Test AP difference from {runner_up}: {preferred_test['AP'] - test_results.loc[runner_up, 'AP']:+.4f}; "
    f"from the constant-score baseline: {preferred_test['AP'] - test_results.loc['Constant churn rate', 'AP']:+.4f}."
)
preferred_outreach = outreach.loc[
    outreach["Model"].eq(PREFERRED_MODEL) & outreach["Contact share"].eq(CONTACT_SHARE)
].iloc[0]
print(
    f"At the {CONTACT_SHARE:.0%} budget: precision {preferred_test['Precision']:.1%}, "
    f"recall {preferred_test['Recall']:.1%}, F1 {preferred_test['F1']:.4f}, "
    f"lift {preferred_test['Lift']:.2f}. The list includes "
    f"{preferred_outreach['Churners contacted']:,} churners and leaves "
    f"{preferred_outreach['Churners missed']:,} outside the list."
)
print(
    f"Expected savings under the stated assumptions: "
    f"${preferred_test['Savings per 1,000 customers']:,.0f} per 1,000 customers."
)

# %% [markdown]
# On 10,210 test customers, CatBoost reached AP 0.4624 and ROC AUC 0.6792,
# compared with 0.4577 and 0.6763 for XGBoost, the runner-up. The
# constant-score reference reached AP 0.2881. CatBoost's test AP is 0.0027
# below its validation mean.
#
# At the 10% contact budget, CatBoost had 56.3% precision, 19.5% recall, F1 of
# 0.2902 and lift of 1.95. The list included 575 churners and 446 customers who
# stayed, and left 2,367 churners outside. Expected savings were about $4,551
# per 1,000 customers. They stayed positive in every one-at-a-time cost
# scenario and ranged from about $1,276 to $7,827. At the 5% budget, XGBoost
# and histogram gradient boosting had slightly higher precision than CatBoost.

# %% [markdown]
# ## Scope and limitations for the report
#
# The importance and customer-profile tables address the expected results
# about predictive characteristics, behavior and high-risk customers. The
# cohort tables show who falls outside a fixed contact budget. The revised
# project scope uses individual input importance and omits feature-group
# ablation. The retention-interaction fields (`RetentionCalls`,
# `RetentionOffersAccepted`, and `MadeCallToRetentionTeam`) are excluded
# because their timing relative to scoring is uncertain, so the results
# cannot characterize how those interactions relate to churn. Some individual
# notebooks already report held-out results. The shared notebook selects its preferred model
# entirely from validation AP. We added XGBoost after seeing test results for
# the other models, to compare with an external project. Its settings come from
# the validation folds, and it did not become the preferred model.
#
# After the first shared test run, we set CatBoost to one thread to match its
# own notebook. The ranking by AP did not change. CatBoost keeps its default
# settings because the tuned candidate was 0.0023 AP lower, just outside our
# 0.002 near-tie range, so this choice is sensitive to small differences.
