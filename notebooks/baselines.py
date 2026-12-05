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
# # Reference Baselines
#
# The report uses two references for the 10% contact budget. Random contact
# gives every customer the same probability of selection. The tenure rule
# prioritizes customers with 11–12 months of service. For both references,
# customers who tie for the last contact slots have equal selection chances.

# %%
import sys
from pathlib import Path

import pandas as pd
from IPython.display import display
from sklearn.metrics import average_precision_score, roc_auc_score

project_root = Path.cwd()
if not (project_root / "src" / "data.py").is_file():
    project_root = project_root.parent
sys.path.insert(0, str(project_root))

from src import data, evaluation, preprocessing, report_evaluation, tuning

train = data.load_train()
X = preprocessing.prepare_predictors(train)
y = train["churn"]
splitter = tuning.development_splitter()

# %% [markdown]
# Both references use the same ten validation folds as the tuned models.
# We report mean average precision (AP), its sample standard deviation,
# mean ROC AUC, and mean precision among the top 10% of each fold.

# %%
fold_results = []
for _, valid in splitter.split(X, y):
    labels = y.iloc[valid]
    for name, scores in report_evaluation.reference_scores(X.iloc[valid]).items():
        outreach = evaluation.outreach_scores(labels, scores, report_evaluation.BUDGET, random_ties=True)
        fold_results.append({
            "Strategy": name,
            "AP": average_precision_score(labels, scores),
            "ROC AUC": roc_auc_score(labels, scores),
            "Precision at 10%": outreach["Precision"],
        })

results = pd.DataFrame(fold_results).groupby("Strategy", sort=False).agg(
    AP=("AP", "mean"),
    **{"AP SD": ("AP", "std"), "ROC AUC": ("ROC AUC", "mean"),
       "Precision at 10%": ("Precision at 10%", "mean")},
)
display(results.style.format({
    "AP": "{:.5f}", "AP SD": "{:.4f}", "ROC AUC": "{:.4f}", "Precision at 10%": "{:.2%}",
}))

# %% [markdown]
# With equal scores, random contact has the fold churn rate as both its AP
# and expected outreach precision. The tenure rule uses the 11–12 month
# window observed in development, so it serves as an exploratory reference.
