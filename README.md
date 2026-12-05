# Predicting telecom customer churn

We estimate which customers may leave so we can contact those with the highest churn risk.

See the [project report](report/README.md) for LaTeX build instructions.

## Data sources

We use the labelled [Kaggle copy of Cell2Cell](https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom?select=cell2celltrain.csv). The [project CSV](dataset/cell2celltrain.csv) contains 51,047 customers and 58 columns. About 28.8% of customers churned. The [project split](dataset/split.csv) defines the development and test sets used in the notebooks.

The [Duke/Teradata Cell2Cell data dictionary (PDF)](https://github.com/leylatulu/Telecom-Churn-Analysis/blob/d430e7c3e5c293f1e3ba68edf2b8002ff2331fcf/Cell2Cell-Data-Documentation.pdf) describes the original teaching file. A [community mirror of that file (CSV)](https://raw.githubusercontent.com/sambuddhag/Proactive-Attrition-Management-Telecom-Churning_Logistic-Regression_SAS/d6277cea13c5daa0f581a52be739035f86dd731e/Sample%20Dataset.csv) contains 71,047 customers and the 78 columns listed in the dictionary, including the original calibration and validation split indicator. The Kaggle copy combines several groups of indicator fields into categorical columns and has a different split.

## Run the notebooks

From the repository root, we use [uv](https://docs.astral.sh/uv/getting-started/installation/) to set up the shared Python version and dependencies.

```bash
uv venv
uv pip sync requirements.txt
source .venv/bin/activate
jupyter lab
```

When `requirements.txt` changes after a pull, we run `uv pip sync requirements.txt` again.

On macOS, if XGBoost reports that `libomp.dylib` is missing, install the OpenMP runtime before launching Jupyter. [XGBoost build documentation](https://xgboost.readthedocs.io/en/stable/build.html#building-on-macos)

On Windows PowerShell, we activate with `.\.venv\Scripts\Activate.ps1`. In JupyterLab, we open a `.py` file in `notebooks/` with **Open With → Notebook** (or **Jupytext Notebook**). In VS Code, we use the Python and Jupyter extensions, select the `.venv` kernel, and choose **Run All Cells**.

We use Jupytext’s `py:percent` format to store notebooks as plain Python files. `# %%` marks a code cell and `# %% [markdown]` marks a text cell. Running a model notebook recreates its results table.

## Notebook guide

- [Data exploration](notebooks/data_exploration.py) examines blank patterns and unusual values in the original training fields, assesses which fields can be used before outreach, and explores relationships with churn.
- [Reference baselines](notebooks/baselines.py) compares constant churn-rate scores, stratified random guesses, and a fixed tenure rule on our shared validation splits.
- [Logistic regression](notebooks/logistic_regression.py), [Gaussian naive Bayes](notebooks/gaussian_naive_bayes.py), [decision tree](notebooks/decision_tree.py), [random forest](notebooks/random_forest.py), [histogram gradient boosting](notebooks/histogram_gradient_boosting.py), [CatBoost](notebooks/catboost_classifier.py), and [XGBoost](notebooks/xgboost_classifier.py) each compare preprocessing options, tune a few hyperparameters, and describe outreach at a fixed contact budget. These comparisons use the development partition. The XGBoost notebook includes an optional check of settings from an external Cell2Cell project on the same folds.
- [Model comparison](notebooks/model_comparison.py) compares the tuned pipelines and baselines on the same validation folds, selects the preferred model by mean validation AP, checks how savings depend on the cost assumptions, and can evaluate the validation winner on the reserved test split.

## Tune and compare the models

The seven model notebooks select preprocessing by the highest unrounded mean validation average precision (AP). Hyperparameter tuning then holds that preprocessing choice fixed and fits it inside each training fold. The highest unrounded mean AP also determines the chosen configuration for each model and the overall ranking. Logistic regression compares the library default iteration limit with the higher cap used for tuning.

To run the searches without the notebook plots and interpretation steps, run this from the repository root in the project environment.

```bash
python -m src.tuning --jobs 4
```

The search uses two repeats of five stratified folds from the development set. Compatible historical fold scores are reused from `dataset/validation_archive.json`. Predictions and result tables from new runs are saved in `tuning-results/` so rerunning the notebooks can resume from completed fits. The shared comparison uses the selected pipelines for ranking, outreach and cost analysis. Set `RECOMPUTE_DIAGNOSTICS` in that notebook to rerun the monthly-minutes shuffle and permutation analysis.

The search covers 614 configurations, including 108 for CatBoost. For CatBoost's automatic-rate settings, the training-fold size and number of rounds determine the rate. The search applies the resolved rate at each L2 value.

The 10% outreach budget is evaluated separately from AP. The comparison notebook displays the saved test results for the selected pipeline. Set `RUN_TEST_EVALUATION` to refit that pipeline and score the held-out customers again.

## Reproduce the report evaluation

Run either command below from the repository root in the pinned project environment. The first uses only development customers. The second explicitly scores the reserved test set once with the selected model.

```bash
python -m src.report_evaluation --part validation --jobs 4
python -m src.report_evaluation --part test
```

Both commands reuse compatible tuning results. The development command checks selected scores before computing precision at the contact budget, tenure group rates and the monthly minutes shuffle diagnostic. The test command fits the validation winner on all development customers, compares three strategies at the same budget, and writes the paired bootstrap interval, cost matrix and sensitivity analysis. Outreach metrics average uniformly over ties at the contact cutoff.

Outputs are in [tuning-results/report-evaluation](tuning-results/report-evaluation). [dataset/split.csv](dataset/split.csv) specifies the fixed assignments, and seed 42 identifies the repeated stratified folds. The full preprocessing and hyperparameter settings are in [src/preprocessing.py](src/preprocessing.py) and [src/tuning_specs.py](src/tuning_specs.py). The report's code and data bundle includes the archived fold scores and saved predictions used in the report.

Run the [binning comparison](src/binning_experiment.py) on the same ten development folds.

```bash
python -m src.binning_experiment --jobs 4 --output tuning-results/binning.csv
```

The command refits the raw, added-band and replacement variants, prints mean scores and paired AP differences, and saves the fold scores. Use `--model logistic` or `--model catboost` to run a single model.

The bundle includes the fitted CatBoost estimator and its resolved settings in `test-summary.json`. To score raw customers with `final-catboost.joblib`, apply `src.preprocessing.prepare_predictors` first, then take column 1 of `predict_proba`. Use the same package versions from [requirements.txt](requirements.txt) when loading the saved pipeline.
