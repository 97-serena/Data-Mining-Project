"""Reproduce the report's additional outreach analyses from saved results."""

import json
from itertools import islice

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter
from sklearn.metrics import average_precision_score

from src import data, evaluation, preprocessing, report_evaluation, tuning


ROOT = data.ROOT
RESULTS = ROOT / "tuning-results"
SHARE = report_evaluation.BUDGET


def first_repeat_contacts(features, labels, predictions):
    """Compare the overall ranking with a fixed contact share for newer customers."""
    ranked = np.zeros(len(labels))
    reserved = np.zeros(len(labels))
    newer = features["MonthsInService"].between(6, 10).to_numpy()
    folds = islice(tuning.development_splitter().split(features, labels), 5)
    for (_, valid), scores in zip(folds, predictions[:5], strict=True):
        ranked[valid] = evaluation.expected_contacts(scores, SHARE)
        early_rows = newer[valid]
        budget = round(len(valid) * SHARE)
        early_budget = round(early_rows.sum() * SHARE)
        reserved[valid[early_rows]] = evaluation.expected_contacts(
            scores[early_rows], early_budget / early_rows.sum()
        )
        reserved[valid[~early_rows]] = evaluation.expected_contacts(
            scores[~early_rows], (budget - early_budget) / (~early_rows).sum()
        )
    np.testing.assert_allclose(ranked.sum(), reserved.sum())
    return ranked, reserved, newer


def equipment_coverage(features, labels, contacts):
    """Summarise the equipment-age bands used in the model comparison notebook."""
    age = pd.cut(
        features["CurrentEquipmentDays"], [-np.inf, 180, 365, np.inf],
        labels=["0–180", "181–365", "366+"],
    ).cat.add_categories("Missing").fillna("Missing")
    cohorts = pd.DataFrame({
        "Equipment age": age, "Churn": labels, "Churners reached": contacts * labels,
    })
    return cohorts.groupby("Equipment age", observed=True).agg(
        Customers=("Churn", "size"), Churners=("Churn", "sum"),
        Reached=("Churners reached", "sum"),
    )


def render_equipment_figure(cohorts, *, model="CatBoost", destination=None):
    if destination is None:
        destination = ROOT / "report/figures/equipment-age-coverage.pdf"
    known = cohorts.drop(index="Missing", errors="ignore")
    style = {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": .6,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.35), sharey=True)
        fig.subplots_adjust(left=.085, right=.985, bottom=.28, top=.84, wspace=.23)
        panels = [
            ("Observed churn", known["Churners"], known["Customers"], "#8a8a8a"),
            (f"{model} recall at 10% outreach", known["Reached"], known["Churners"], "#343434"),
        ]
        for axis, (title, hits, population, color) in zip(axes, panels, strict=True):
            rates = hits / population
            bars = axis.bar(known.index, rates, width=.57, color=color)
            axis.bar_label(bars, labels=[f"{rate:.1%}" for rate in rates], padding=3)
            axis.set_title(title, pad=9)
            axis.set_ylim(0, .4)
            axis.yaxis.set_major_locator(MultipleLocator(.1))
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.set_xticks(
                np.arange(len(known)),
                [f"{age}\n$n$ = {count:,}" for age, count in zip(known.index, population, strict=True)],
            )
            axis.set_xlabel("Equipment age (days)", labelpad=5)
            axis.tick_params(axis="both", length=2.5, width=.6)
            axis.tick_params(axis="y", labelleft=True)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dddddd", linewidth=.55)
        fig.savefig(
            destination,
            metadata={"Title": "Observed churn and outreach coverage by equipment age", "CreationDate": None},
        )
        plt.close(fig)


def main():
    train = data.load_train()
    features, labels = preprocessing.prepare_predictors(train), train["churn"]
    ranking = pd.read_csv(RESULTS / "best-models.csv").set_index("Model")
    model = ranking["Best validation AP"].idxmax()
    params = json.loads(ranking.at[model, "Settings"])
    records = json.loads(tuning.ARCHIVE.read_text())["models"][model]
    record = next(entry for entry in records if entry["parameters"] == params)
    predictions = tuning.fold_predictions(record, RESULTS)
    if predictions is None:
        raise FileNotFoundError(f"The selected {model} validation predictions are missing.")
    folds = tuning.development_splitter().split(features, labels)
    ap = [average_precision_score(labels.iloc[valid], scores)
          for (_, valid), scores in zip(folds, predictions, strict=True)]
    np.testing.assert_allclose(ap, record["fold_ap"], rtol=0, atol=1e-10)

    ranked, reserved, newer = first_repeat_contacts(features, labels, predictions)
    for name, contacts in [("Overall ranking", ranked), ("Share reserved for newer customers", reserved)]:
        hits = contacts @ labels
        early_hits = contacts[newer] @ labels[newer]
        print(f"{name}: {contacts.sum():,.0f} contacts, {contacts[newer].sum():,.0f} to newer customers, "
              f"{hits:,.0f} total churners ({hits / contacts.sum():.2%} precision), "
              f"{early_hits:,.0f} early churners ({early_hits / labels[newer].sum():.2%} recall)")
    cohorts = equipment_coverage(features, labels, ranked)
    print(cohorts.to_string())
    render_equipment_figure(cohorts, model=model)

    test = pd.read_csv(RESULTS / "report-evaluation/test-outreach.csv").set_index("Strategy")
    value = 12 * train["MonthlyRevenue"].median()
    cost = report_evaluation.CONTACT_COST
    break_even = cost / (test["Precision"] * value)
    print(pd.DataFrame({"Full revenue": break_even, "50% margin": 2 * break_even}).to_string())
    print(f"Break-even precision at 20% retention: {cost / (report_evaluation.RETENTION * value):.2%}")


if __name__ == "__main__":
    main()
