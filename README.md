# 📱 Who is about to leave?

**Predicting telecom customer churn with Cell2Cell data**

A phone company can call only 1 in 10 of its customers. **Which ones should it call?**

| 🎲 Call customers at random | 🎯 Call the 10% our model ranks highest |
| :---: | :---: |
| about **29 in 100** would have left | about **56 in 100** would have left |

We compared seven models using 40,837 of the 51,047 labelled customers. The numbers above are from the 10,210 test customers, using CatBoost for the ranked list.

[Results](#results) · [What we learned](#what-we-learned) · [How it works](#how-it-works) · [Run it yourself](#run-it-yourself) · [Find your way around](#find-your-way-around)

## Results

Validation scores are means over the same 10 folds of the development set.

| | Model | Validation AP | Validation ROC AUC | Precision (top 10%) |
| :---: | --- | :---: | :---: | :---: |
| 🥇 | **CatBoost** | **0.46559** | **0.68346** | **55.8%** |
| 🥈 | XGBoost | 0.46219 | 0.68024 | 55.1% |
| 🥉 | Histogram gradient boosting | 0.46106 | 0.68105 | 54.3% |
| 4 | Random forest | 0.44748 | 0.67235 | 52.6% |
| 5 | Decision tree | 0.40040 | 0.63975 | 46.7% |
| 6 | Logistic regression | 0.39916 | 0.62764 | 47.0% |
| 7 | Gaussian naive Bayes | 0.36001 | 0.58416 | 41.3% |
| – | *Baseline: 11–12 months of service* | 0.31332 | 0.54143 | 42.5% |
| – | *Baseline: random contact* | 0.28819 | 0.50000 | 28.8% |

The top three are close. Models are ranked by validation average precision (AP).

CatBoost won on validation and scored 0.46238 AP on the test set. The test comparison uses 1,021 contacts (10% of test customers).

| Test set | Churners reached | Precision | Recall | Lift |
| --- | :---: | :---: | :---: | :---: |
| **CatBoost** | **576** | **56.4%** | **19.6%** | **1.96** |
| *Baseline: 11–12 months of service* | 445.8 | 43.7% | 15.2% | 1.52 |
| *Baseline: random contact* | 294.2 | 28.8% | 10.0% | 1.00 |

> **Why AP?** Outreach starts at the top of a ranked list. AP summarizes how many of the flagged customers really churn as we move down that list. Giving everyone the same score yields 0.28819 AP on these validation folds.

## What we learned

- **📉 Usage matters.** Shuffling monthly minutes or the change in monthly minutes caused the largest drops in CatBoost’s validation AP.
- **📅 Month 11 is special.** In the development set, 45.0% of customers in their 11th month churned, compared with 28.8% overall.
- **📱 Handset age matters.** Shuffling handset age caused the third-largest drop in CatBoost’s validation AP.
- **🙈 New customers are our blind spot.** In the first validation repeat, CatBoost's top 10% reached 58 of 1,430 churners with 6–10 months of service (4.1%).

These are patterns in the data and do not show what causes churn.

## How it works

```mermaid
flowchart TB
    A["51,047 customers"] --> B["80% development"]
    A --> C["20% test"]
    B --> D["Choose preprocessing"]
    D --> E["Tune 7 models"]
    E --> F["Pick best validation AP"]
    F --> G["Score on test once"]
    C --> G
```

1. **Split:** 80% for training and validation and 20% for testing, stratified by churn and stored in `dataset/split.csv`.
2. **Clean:** we leave out customer IDs, the churn labels, and the retention call and offer fields, whose timing is unknown.
3. **Validate:** stratified 5-fold cross-validation, repeated twice with seed 42. Preprocessing is fitted inside each fold.
4. **Choose:** for each model, we keep the preprocessing and then the settings with the highest mean validation AP. The search covers 614 configurations.
5. **Compare:** the model with the highest mean validation AP wins. Only that model is scored on the test set.
6. **Reach out:** we contact the top 10% and report precision, recall, F1, lift and savings. The cost inputs are our own assumptions, and we check how savings change when each one changes.

## Run it yourself

We use [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root:

```bash
uv venv
uv pip sync requirements.txt
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
jupyter lab
```

Then open a file in `notebooks/`:

- **JupyterLab:** **Open With → Notebook** (or **Jupytext Notebook**)
- **VS Code:** install the Python and Jupyter extensions, select the `.venv` kernel, and choose **Run All Cells**

The notebooks are plain Python files in Jupytext's `py:percent` format, and each one runs on its own. The validation scores behind the report are stored in `dataset/validation_archive.json`, so the notebooks reuse them instead of rerunning the search. New results are saved in `tuning-results/`.

> ☕ Without the archive, the CatBoost search is the slowest and can take about 2 hours.
>
> 🔄 Run `uv pip sync requirements.txt` again whenever `requirements.txt` changes.

<details>
<summary><b>Run without the notebooks</b></summary>

Run all searches without plots:

```bash
python -m src.tuning --jobs 4
```

Reproduce the report evaluation. The first command uses only development customers. The second scores the test set once with the selected model.

```bash
python -m src.report_evaluation --part validation --jobs 4
python -m src.report_evaluation --part test
```

The validation command checks the selected scores, then computes precision at the contact budget, tenure group rates and the monthly minutes shuffle check. The test command fits the winner on all development customers, compares three strategies at the same budget, and writes the bootstrap interval, cost matrix and sensitivity analysis. Outputs go to `tuning-results/report-evaluation/`.

Reproduce the logistic regression and CatBoost [binning comparison](src/binning_experiment.py) on the ten development folds.

```bash
python -m src.binning_experiment --jobs 4 --output tuning-results/binning.csv
```

Add `--model logistic` or `--model catboost` to run a single model.

To score raw customers with the saved `final-catboost.joblib`, apply `src.preprocessing.prepare_predictors` first, then take column 1 of `predict_proba`. Use the package versions in [requirements.txt](requirements.txt).

</details>

## Find your way around

| Start here | If you want to |
| --- | --- |
| 🔍 [Data exploration](notebooks/data_exploration.py) | get to know the data |
| 📏 [Reference baselines](notebooks/baselines.py) | see what the models have to beat |
| 🏁 [Model comparison](notebooks/model_comparison.py) | see all models side by side, with costs and test results |
| 📄 [Project report](https://github.com/97-serena/Data-Mining-Project/tree/project-report/report) | find the LaTeX source of our written report |

<details>
<summary><b>One notebook per model</b></summary>

- [Logistic regression](notebooks/logistic_regression.py)
- [Gaussian naive Bayes](notebooks/gaussian_naive_bayes.py)
- [Decision tree](notebooks/decision_tree.py)
- [Random forest](notebooks/random_forest.py)
- [Histogram gradient boosting](notebooks/histogram_gradient_boosting.py)
- [CatBoost](notebooks/catboost_classifier.py)
- [XGBoost](notebooks/xgboost_classifier.py), which also checks settings from an external Cell2Cell project on the same folds

Each one compares preprocessing options, tunes a few hyperparameters, and describes outreach at a fixed contact budget. They use only the development set.

</details>

<details>
<summary><b>Data sources</b></summary>

We use the labelled [Kaggle copy of Cell2Cell](https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom?select=cell2celltrain.csv): 51,047 customers and 58 columns, about 28.8% churned.

The [Duke/Teradata data dictionary (PDF)](https://github.com/leylatulu/Telecom-Churn-Analysis/blob/d430e7c3e5c293f1e3ba68edf2b8002ff2331fcf/Cell2Cell-Data-Documentation.pdf) describes the original teaching file. A [community mirror of that file (CSV)](https://raw.githubusercontent.com/sambuddhag/Proactive-Attrition-Management-Telecom-Churning_Logistic-Regression_SAS/d6277cea13c5daa0f581a52be739035f86dd731e/Sample%20Dataset.csv) has 71,047 customers and 78 columns. The Kaggle copy merges several indicator fields into categorical columns and uses a different split.

</details>

<details>
<summary><b>Folders</b></summary>

- `dataset/`: Cell2Cell data, the fixed train/test split and the archived validation scores
- `src/`: shared code for data loading, features, preprocessing, baselines, tuning and evaluation
- `notebooks/`: exploration, baselines, models and comparison

The report is kept on the `project-report` branch. Its [README](https://github.com/97-serena/Data-Mining-Project/blob/project-report/report/README.md) explains how to build the PDF.

</details>
