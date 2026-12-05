# 📱 Who is about to leave?

**Predicting telecom customer churn with Cell2Cell data**

A phone company can call only 1 in 10 of its customers. **Which ones should it call?**

| 🎲 Call customers at random | 🎯 Call the 10% our model ranks highest |
| :---: | :---: |
| about **29 in 100** would have left | about **56 in 100** would have left |

We trained seven models on 51,047 labelled customers to rank who is most likely to leave. The numbers above are for the test set, with CatBoost as the model.

[Results](#results) · [What we learned](#what-we-learned) · [How it works](#how-it-works) · [Run it yourself](#run-it-yourself) · [Find your way around](#find-your-way-around)

## Results

Validation scores are means over the same 10 folds of the development set.

| | Model | Validation AP | Validation ROC AUC | Precision (top 10%) |
| :---: | --- | :---: | :---: | :---: |
| 🥇 | **CatBoost** | **0.4658** | **0.6830** | **55.5%** |
| 🥈 | XGBoost | 0.4622 | 0.6802 | 55.1% |
| 🥉 | Histogram gradient boosting | 0.4611 | 0.6810 | 54.3% |
| 4 | Random forest | 0.4486 | 0.6728 | 53.1% |
| 5 | Decision tree | 0.4014 | 0.6404 | 47.0% |
| 6 | Logistic regression | 0.3992 | 0.6276 | 47.0% |
| 7 | Gaussian naive Bayes | 0.3600 | 0.5842 | 41.3% |
| – | *Baseline: 11–12 months of service* | 0.3133 | 0.5414 | 42.5% |
| – | *Baseline: random contact* | 0.2882 | 0.5000 | 28.8% |

The top three are close. CatBoost leads XGBoost in 8 of 10 folds. Models are ranked by validation average precision (AP).

Only CatBoost, the validation winner, was scored on the test set:

| Test set | AP | ROC AUC | Precision (top 10%) | Recall (top 10%) |
| --- | :---: | :---: | :---: | :---: |
| **CatBoost** | **0.4627** | **0.6797** | **55.6%** | **19.3%** |
| *Baseline: 11–12 months of service* | 0.3156 | 0.5442 | 43.7% | 15.2% |
| *Baseline: random contact* | 0.2881 | 0.5000 | 28.8% | 10.0% |

> **Why AP?** Outreach starts at the top of a ranked list. AP summarizes how many of the flagged customers really churn as we move down that list. Giving everyone the same score yields about 0.288.

## What we learned

- **📉 Usage matters.** Monthly minutes and the change in minutes are the two most important inputs for CatBoost.
- **📅 Month 11 is special.** 45% of training customers in their 11th month churned, compared with 29% overall.
- **📱 Old phones are a warning sign.** Phone age is the third most important input for CatBoost.
- **🙈 New customers are our blind spot.** In validation, CatBoost's top 10% reaches only 63 of the 1,430 churners with 6–10 months of service (4.4%).

These are patterns in the data and do not show what causes churn.

## How it works

```mermaid
flowchart TB
    A["51,047 customers"] --> B["80% training"]
    A --> C["20% test"]
    B --> D["Choose preprocessing"]
    D --> E["Tune 7 models"]
    E --> F["Pick best validation AP"]
    F --> G["Score on test once"]
    C --> G
```

1. **Split:** 80% training and 20% test, stratified by churn and stored in `dataset/split.csv`.
2. **Clean:** we leave out customer IDs, the churn labels, and the retention call and offer fields, whose timing is unknown.
3. **Validate:** stratified 5-fold cross-validation, repeated twice with seed 42. Preprocessing is fitted inside each fold.
4. **Choose:** for each model, we keep the preprocessing and then the settings with the highest mean validation AP. The search covers 614 configurations.
5. **Compare:** the model with the highest mean validation AP wins. Only that model is scored on the test set, once.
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

The notebooks are plain Python files in Jupytext's `py:percent` format, and each one runs on its own. Results are saved in `tuning-results/`, so a rerun resumes from completed fits.

> ☕ The CatBoost search is the slowest. With 10 jobs it took about 2 hours, and the other six models under an hour together.
>
> 🔄 Run `uv pip sync requirements.txt` again whenever `requirements.txt` changes.

<details>
<summary><b>Run without the notebooks</b></summary>

Run all searches without plots (more than 10 jobs do not help, because each model runs its 10 folds in parallel):

```bash
python -m src.tuning --jobs 4
```

Reproduce the report evaluation. The first command uses only development customers. The second scores the test set once with the selected model.

```bash
python -m src.report_evaluation --part validation --jobs 4
python -m src.report_evaluation --part test
```

The validation command checks the selected scores against the saved tuning results, then computes precision at the contact budget, tenure group rates, the monthly minutes shuffle check and the reserved early-tenure slots. The test command fits the winner on all development customers, compares three strategies at the same budget, and writes the bootstrap interval, cost matrix and sensitivity analysis. Outputs go to `tuning-results/report-evaluation/`, which is not tracked by Git.

To score raw customers with the saved `final-catboost.joblib`, apply `src.preprocessing.prepare_predictors` first, then take column 1 of `predict_proba`. Use the package versions in [requirements.txt](requirements.txt).

</details>

## Find your way around

| Start here | If you want to |
| --- | --- |
| 🔍 [Data exploration](notebooks/data_exploration.py) | get to know the data |
| 📏 [Reference baselines](notebooks/baselines.py) | see what the models have to beat |
| 🏁 [Model comparison](notebooks/model_comparison.py) | see all models side by side, with costs and test results |
| 📄 [Project report](report/README.md) | build the LaTeX source of our written report |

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

- `dataset/`: Cell2Cell data and the fixed train/test split
- `src/`: shared code for data loading, features, preprocessing, baselines, tuning and evaluation
- `notebooks/`: exploration, baselines, models and comparison
- `report/`: LaTeX source of the report

</details>
