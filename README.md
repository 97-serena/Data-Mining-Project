# 📱 Who is about to leave?

**Predicting telecom customer churn with Cell2Cell data**

A phone company can call only 1 in 10 of its customers. **Which ones should it call?**

| 🎲 Call customers at random | 🎯 Call the 10% our model ranks highest |
| :---: | :---: |
| about **29 in 100** would have left | about **56 in 100** would have left |

We trained seven models on 51,047 labelled customers to rank who is most likely to leave. The numbers above are for the test set, with CatBoost as the model.

[Results](#results) · [What we learned](#what-we-learned) · [How it works](#how-it-works) · [Run it yourself](#run-it-yourself) · [Find your way around](#find-your-way-around)

## Results

| | Model | Validation AP | Test AP | Test ROC AUC | Test precision (top 10%) |
| :---: | --- | :---: | :---: | :---: | :---: |
| 🥇 | **CatBoost** | **0.4650** | **0.4624** | **0.6792** | **56.3%** |
| 🥈 | XGBoost | 0.4612 | 0.4577 | 0.6763 | 55.1% |
| 🥉 | Histogram gradient boosting | 0.4570 | 0.4569 | 0.6739 | 54.8% |
| 4 | Random forest | 0.4468 | 0.4415 | 0.6672 | 52.8% |
| 5 | Decision tree | 0.3998 | 0.4038 | 0.6335 | 49.9% |
| 6 | Logistic regression | 0.3979 | 0.3919 | 0.6218 | 45.2% |
| 7 | Gaussian naive Bayes | 0.3587 | 0.3612 | 0.5913 | 41.8% |
| – | *Baseline: 11–12 months of service* | 0.3133 | 0.3156 | 0.5442 | 43.4% |
| – | *Baseline: constant churn rate* | 0.2882 | 0.2881 | 0.5000 | 28.2% |

The top three are close. Models are ranked by validation average precision (AP).

> **Why AP?** Outreach starts at the top of a ranked list. AP summarizes how many of the flagged customers really churn as we move down that list. Giving everyone the same score yields about 0.288.

## What we learned

- **📉 Usage matters.** Monthly minutes and the change in minutes are the two most important inputs for CatBoost.
- **📅 Month 11 is special.** 45% of training customers in their 11th month churned, compared with 29% overall.
- **📱 Old phones are a warning sign.** In the decision tree, customers whose phone is older than about 10 months churn at 35%. Others churn at 21%.
- **🙈 New customers are our blind spot.** CatBoost's top 10% misses 371 of the 385 test churners with up to 10 months of service.

These are patterns in the data and do not show what causes churn.

## How it works

```mermaid
flowchart TB
    A["51,047 customers"] --> B["80% training"]
    A --> C["20% test"]
    B --> D["Choose preprocessing"]
    D --> E["Tune 7 models"]
    E --> F["Pick best validation AP"]
    F --> G["Score on test"]
    C --> G
```

1. **Split:** 80% training and 20% test, stratified by churn and stored in `dataset/split.csv`.
2. **Clean:** we leave out customer IDs, the churn labels, and the retention call and offer fields, whose timing is unknown.
3. **Validate:** stratified 5-fold cross-validation, repeated twice. Preprocessing is fitted inside each fold.
4. **Choose:** when options are within 0.002 AP of the best, we prefer the simpler one.
5. **Compare:** the model with the highest mean validation AP wins. Model choices and settings come from the validation folds.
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

The notebooks are plain Python files in Jupytext's `py:percent` format, and each one runs on its own.

> ☕ The CatBoost notebook is the slowest and can take an hour or more.
>
> 🔄 Run `uv pip sync requirements.txt` again whenever `requirements.txt` changes.

## Find your way around

| Start here | If you want to |
| --- | --- |
| 🔍 [Data exploration](notebooks/data_exploration.py) | get to know the data |
| 📏 [Reference baselines](notebooks/baselines.py) | see what the models have to beat |
| 🏁 [Model comparison](notebooks/model_comparison.py) | see all models side by side, with costs, important inputs and test results |
| 📄 [Project report](https://github.com/97-serena/Data-Mining-Project/tree/project-report/report) | find the LaTeX source of our written report |

<details>
<summary><b>One notebook per model</b></summary>

- [Logistic regression](notebooks/logistic_regression.py)
- [Gaussian naive Bayes](notebooks/gaussian_naive_bayes.py)
- [Decision tree](notebooks/decision_tree.py)
- [Random forest](notebooks/random_forest.py)
- [Histogram gradient boosting](notebooks/histogram_gradient_boosting.py)
- [CatBoost](notebooks/catboost_classifier.py)
- [XGBoost](notebooks/xgboost_classifier.py), which also compares our results with an external project that uses the same test customers

Each one compares preprocessing options, tunes a few hyperparameters, describes outreach at a fixed contact budget, and scores the selected model on the test set.

</details>

<details>
<summary><b>Folders</b></summary>

- `dataset/`: Cell2Cell data and the fixed train/test split
- `src/`: shared code for data loading, features, preprocessing, baselines and evaluation
- `notebooks/`: exploration, baselines, models and comparison

The report is kept on the `project-report` branch. Its [README](https://github.com/97-serena/Data-Mining-Project/blob/project-report/report/README.md) explains how to build the PDF.

</details>
