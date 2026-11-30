# Predicting telecom customer churn

We estimate which customers may leave so we can combine churn risk with customer value when deciding whom to contact. We use the Cell2Cell dataset, which contains 51,047 labelled customers. About 29% churned.

## Run the notebooks

From the repository root, we use [uv](https://docs.astral.sh/uv/getting-started/installation/) to set up the shared Python version and dependencies.

```bash
uv venv
uv pip sync requirements.txt
source .venv/bin/activate
jupyter lab
```

When `requirements.txt` changes after a pull, we run `uv pip sync requirements.txt` again.

On Windows PowerShell, we activate with `.\.venv\Scripts\Activate.ps1`. In JupyterLab, we open a `.py` file in `notebooks/` with **Open With → Notebook** (or **Jupytext Notebook**). In VS Code, we use the Python and Jupyter extensions, select the `.venv` kernel, and choose **Run All Cells**.

We use Jupytext’s `py:percent` format to store notebooks as plain Python files. `# %%` marks a code cell and `# %% [markdown]` marks a text cell. Running a model notebook recreates its results table.

## Notebook guide

- [Data exploration](notebooks/data_exploration.py) checks the prepared model inputs, duplicates and outliers, measures linear correlations, and compares simple tenure rules on the training data.
- [Reference baselines](notebooks/baselines.py) compares constant churn-rate scores, stratified random guesses, and a fixed tenure rule on our shared validation splits.
- [Logistic regression](notebooks/logistic_regression.py), [Gaussian naive Bayes](notebooks/gaussian_naive_bayes.py), [decision tree](notebooks/decision_tree.py), [random forest](notebooks/random_forest.py), [histogram gradient boosting](notebooks/histogram_gradient_boosting.py), [CatBoost](notebooks/catboost_classifier.py), and [XGBoost](notebooks/xgboost_classifier.py) each compare preprocessing options, tune a few hyperparameters, and describe outreach at a fixed contact budget. Except for CatBoost, each also scores its tuned model once on the test set. The XGBoost notebook also compares our results with an external Cell2Cell project that uses the same test customers.
- [Model comparison](notebooks/model_comparison.py) compares the tuned pipelines and baselines on the same validation folds, selects the preferred model by mean validation AP, checks how savings depend on the cost assumptions, and holds the shared test evaluation.

## How we choose a model

1. **Explore the training data.** We use `data.load_train()` and `preprocessing.prepare_predictors()` from our `src` package. Churn is the target. Customer IDs, both churn labels, and retention call and offer fields whose timing is unknown are excluded from the inputs.
2. **Compare preprocessing.** We use each estimator's default training hyperparameters, with fixed random seeds and a higher iteration cap for logistic regression to let the solver converge. We use `sk_selection.cross_validate()` with five stratified folds repeated twice. Each pipeline fits its preprocessing and model on the training rows of each fold, then scores the validation rows.
3. **Lock one preprocessing option per model.** We compare mean validation average precision (AP) and use ROC AUC as a secondary measure. If mean AP is within 0.002 of the best option (0.2 percentage points), we treat the options as practically close. We compare AP on matching folds to see how often and by how much one option leads, then favor a simpler choice when scores are close. Fold standard deviations describe variation across overlapping splits.
4. **Tune the models.** We keep each preprocessing choice fixed and compare a small grid of influential hyperparameters on the same folds. The preprocessing is fitted again inside each tuning fold. Within 0.002 AP of the best, we prefer the simpler setting.
5. **Compare the models.** We score every tuned pipeline and the baselines on the same validation folds and select the model with the highest mean AP. We contact the top 10% of customers and report precision, recall, F1, lift, and savings under stated cost assumptions, with a check of how savings change when each assumption changes.
6. **Evaluate on the test set.** We reserve the fixed 20% test split in `dataset/split.csv` and use it once, after the model settings, contact budget, and cost assumptions are fixed. We report test AP and ROC AUC and the outreach results at the same budget.

About 28.8% of the training customers churn. We use AP because outreach starts at the top of a ranked list. AP summarizes how well we keep the share of true churners among flagged customers high as we capture more of the churners. A constant score gives AP of about 0.288. We consider the contact budget and customer value separately when deciding whom to contact.
