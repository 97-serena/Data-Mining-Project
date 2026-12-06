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
# # Data Exploration
#
# Our goal is to rank customers by churn risk before choosing whom to contact.
# We start with the recorded training data and use each finding to decide
# what to check next. We reserve the test partition for final evaluation.
# [NIST on exploratory data analysis](https://www.itl.nist.gov/div898/handbook/eda/section1/eda11.htm)

# %%
import itertools
import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython import display as ipy
from sklearn import metrics as sk_metrics

project_root = pathlib.Path.cwd()
if not (project_root / "src" / "data.py").is_file():
    project_root = project_root.parent
sys.path.insert(0, str(project_root))

from src import data, preprocessing, render_tenure

train = data.load_train()
y = train["churn"]
raw = train.drop(columns="churn")

print(f"Training customers: {len(raw):,}   Source columns: {raw.shape[1]}   Churn: {y.mean():.1%}")

# %% [markdown]
# ## What is in the training data?
#
# We inventory every source column, including the identifier, outcome and
# retention fields. `Churn` is the recorded Yes/No outcome. The loader's binary
# version, `churn`, is used to calculate churn rates below.

# %%
blanks = raw.isna()
column_summary = pd.DataFrame({
    "Stored type": raw.dtypes.astype(str),
    "Distinct observed values": raw.nunique(),
    "Blanks": blanks.sum(),
})
with pd.option_context("display.max_rows", None):
    ipy.display(column_summary)

# %% [markdown]
# ## Which fields are blank, and do they go missing together?
#
# For each field with blanks, we compare churn among customers with and
# without a recorded value. Then we count which fields are blank on the same
# rows. Equal blank counts alone cannot tell us whether the same customers
# are affected. [Tierney and Cook on exploring missing data](https://www.jstatsoft.org/article/view/v105i07)

# %%
blank_fields = blanks.columns[blanks.any()]
blank_summary = pd.DataFrame({
    "Blanks": blanks[blank_fields].sum(),
    "Blank (%)": blanks[blank_fields].mean().mul(100),
    "Churn if blank (%)": [100 * y[blanks[field]].mean() for field in blank_fields],
    "Churn if recorded (%)": [100 * y[~blanks[field]].mean() for field in blank_fields],
})
ipy.display(blank_summary.sort_values("Blanks", ascending=False).round(2))

blank_sets = pd.Series([
    ", ".join(field for field, is_blank in zip(blanks.columns, row) if is_blank) or "None"
    for row in blanks.itertuples(index=False, name=None)
], index=raw.index, name="Fields blank together")
blank_patterns = y.groupby(blank_sets).agg(Customers="size").sort_values("Customers", ascending=False)
ipy.display(blank_patterns)

# %% [markdown]
# Fourteen fields contain blanks across 1,023 customers. Six billing and usage
# fields are blank for the same 120 customers. Both change fields are blank
# for 290 customers, including those 120. Churn is 56.9% when the change fields
# are blank and 28.6% when they are recorded. That makes missingness worth
# preserving and testing as a signal, though the extract gives no reason for
# the gaps. The handset counts and equipment days are blank together on one
# row. `ServiceArea` has 21 blanks and is a category, so we can count those
# customers as a group when comparing areas.

# %% [markdown]
# ## Are any records duplicated or inconsistent?
#
# A repeated customer ID or two customers with identical prepared inputs
# could land in different folds and inflate validation scores. We also check
# that no account has more active subscribers than unique subscribers.

# %%
prepared = preprocessing.prepare_predictors(train)
print(f"Repeated customer IDs: {train['CustomerID'].duplicated().sum()}")
print(f"Customers sharing every prepared input with another: {prepared.duplicated(keep=False).sum()}")
print(f"Accounts with more active than unique subscribers: {(raw['ActiveSubs'] > raw['UniqueSubs']).sum()}")

# %% [markdown]
# No customer ID repeats, no two customers share every prepared input, and no
# account has more active than unique subscribers, so we remove no records.

# %% [markdown]
# ## What values are recorded at the extremes?
#
# The blank count only finds values parsed as missing. We compare the raw
# ranges, quantiles and counts at or below zero to see which recorded values
# merit a closer look. [R for Data Science on unusual values](https://r4ds.hadley.nz/EDA#unusual-values)

# %%
raw_numbers = raw.select_dtypes(include="number").drop(columns="CustomerID")
numeric_ranges = raw_numbers.describe(percentiles=[0.01, 0.5, 0.99]).T
numeric_ranges = numeric_ranges[["min", "1%", "50%", "99%", "max"]]
numeric_ranges["Below zero"] = raw_numbers.lt(0).sum()
numeric_ranges["Zero"] = raw_numbers.eq(0).sum()
ipy.display(numeric_ranges.round(2))

# %% [markdown]
# Zeros are common in fields such as roaming calls, where zero is meaningful.
# Usage and revenue changes can go in either direction. A few negative values
# also occur in monthly revenue and recurring charge. We keep their signs
# because the extract gives no billing details to decide whether these are
# adjustments or errors. The ages stand out for a different reason. The
# household age zeros are frequent, and equipment days goes below zero.
# We look at the actual values before deciding how to interpret them.

# %%
household_ages = ["AgeHH1", "AgeHH2"]
age_fields = [*household_ages, "CurrentEquipmentDays"]
age_low_values = pd.concat({
    field: raw[field].value_counts().sort_index().head(7).rename("Customers")
    for field in age_fields
}, names=["Field", "Recorded value"])
ipy.display(age_low_values.to_frame())

fig, ax = plt.subplots(figsize=(8, 3.5))
for field in household_ages:
    shares = raw[field].value_counts(normalize=True).sort_index().mul(100)
    ax.scatter(shares.index, shares, label=field, s=22, alpha=0.75)
ax.set(xlabel="Recorded age (years)", ylabel="Share of recorded ages (%)", title="Raw household ages")
ax.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# The first positive household age is 18 in both fields. Age 0 occurs 11,180
# times in `AgeHH1` and 20,926 times in `AgeHH2`, with a gap between 0 and 18.
# We treat those zeros as unavailable ages. The extract cannot tell us whether
# a zero in `AgeHH2` means an unknown age or no second household member.
# Equipment days includes 55 values from −5 to −1. A negative elapsed time is
# invalid for this analysis. Day 0 can mean newly installed equipment, so we
# keep it. We count the effect of those decisions before using the valid ages
# in summaries and correlations.

# %%
invalid_ages = pd.DataFrame({
    "AgeHH1": raw["AgeHH1"].le(0),
    "AgeHH2": raw["AgeHH2"].le(0),
    "CurrentEquipmentDays": raw["CurrentEquipmentDays"].lt(0),
})
age_blanks = blanks[age_fields]
age_missing = age_blanks | invalid_ages
ipy.display(pd.DataFrame({
    "Raw blanks": age_blanks.sum(),
    "Recorded values treated as missing": invalid_ages.sum(),
    "Missing after recoding": age_missing.sum(),
    "Missing after recoding (%)": age_missing.mean().mul(100),
}).round(2))

# %% [markdown]
# The raw blanks alone would put both household ages below 2% missing. The
# zero codes bring them to 29.1% and 53.0%. The blank billing, usage and handset
# values are already missing, so they need no conversion before comparisons.
# The model notebooks still compare how to handle numeric missing values
# from both sources. For `ServiceArea`, the model can use a dedicated category.

# %% [markdown]
# ## Which fields could be used before outreach?
#
# Every training row has a distinct `CustomerID`, which identifies the record.
# `Churn` supplies the outcome we want to predict. The retention fields need a
# closer look because calls and accepted offers could reflect activity around
# the time a customer was identified as at risk.

# %%
retention_columns = ["RetentionCalls", "RetentionOffersAccepted", "MadeCallToRetentionTeam"]
retention_rates = {
    column: y.groupby(raw[column], dropna=False).agg(Customers="size", Churn="mean")
    for column in retention_columns
}
retention_summary = pd.concat(retention_rates, names=["Field", "Recorded value"])
retention_summary["Churn (%)"] = retention_summary.pop("Churn").mul(100)
ipy.display(retention_summary.round(1))

# %% [markdown]
# Observed churn rates describe the association with recorded retention activity.
# The dataset does not establish whether these events were recorded before a
# customer would be scored. We leave all three fields out of the candidate set
# unless their timing can be verified. The remaining fields describe usage,
# billing, tenure, equipment and customer attributes. We carry those forward
# as candidate predictors and use churn only as the outcome.

# %%
candidates = raw.drop(columns=["CustomerID", "Churn", *retention_columns])
print(f"Candidate predictors for pre-outreach scoring: {candidates.shape[1]}")

# %% [markdown]
# ## Distributions of the numeric and yes/no candidates
#
# We check the range and typical size of numeric values to see which ones have
# a long upper tail. The median describes a typical value, and the 99th
# percentile shows how large values get near the top. We omit invalid ages
# from these summaries. `IncomeGroup` is a category stored as a number, so we
# inspect it with the other categories. We encode Yes/No as 1/0 for the flag
# frequencies and correlations below.

# %%
numeric = candidates.select_dtypes(include="number").drop(columns="IncomeGroup")
numeric[invalid_ages.columns] = numeric[invalid_ages.columns].mask(invalid_ages)
numeric_summary = numeric.describe(percentiles=[0.5, 0.99]).T
numeric_summary["Missing"] = numeric.isna().sum()
ipy.display(numeric_summary[["min", "50%", "99%", "max", "Missing"]].round(2))

yes_no_columns = [
    column for column in candidates.select_dtypes(exclude="number")
    if set(candidates[column].dropna().unique()) == {"Yes", "No"}
]
binary = candidates[yes_no_columns].apply(lambda values: values.map({"Yes": 1.0, "No": 0.0}))
binary_summary = pd.concat([
    binary.mean().mul(100).rename("Yes among observed (%)"),
    binary.isna().sum().rename("Missing"),
], axis=1)
ipy.display(binary_summary.round(1))

# %% [markdown]
# Monthly minutes have a median of 367 and a 99th percentile of 2,450. This
# motivates testing a log transformation for nonnegative, right-skewed inputs
# in logistic regression and naive Bayes. Signed billing and usage changes
# keep their original values. The yes/no flags also vary widely in how often
# they occur. About 1.3% report owning a motorcycle, and 90.2% have a web-capable
# handset, so a rare flag can describe relatively few customers.

# %% [markdown]
# ## Linear relationships with churn
#
# We start with Pearson's r to see whether higher input values tend to go
# with higher or lower churn. It measures linear association on a scale
# from −1 to +1. We use observed, valid values and show the number of
# customers behind each result.

# %%
measurements = pd.concat([numeric, binary], axis=1)
churn_pearson = measurements.corrwith(y, method="pearson").rename("Pearson r")
churn_correlations = pd.concat([
    churn_pearson,
    measurements.count().rename("Customers"),
], axis=1)

ipy.display(churn_correlations.sort_values("Pearson r", key=abs, ascending=False).round(3))

# %% [markdown]
# Equipment age has the largest absolute correlation, about 0.106, and tenure
# has r of about 0.023. The linear signals are weak on their own. A local
# spike or an interaction can still carry useful information, so we keep the
# eligible inputs and compare how well the models use them.

# %% [markdown]
# ## Linear relationships between inputs
#
# We look for pairs of measurements that tell a similar story. Each pair
# uses customers with both values present. We show the strongest associations
# by absolute r and use the heatmap to see where they cluster.

# %%
pearson = measurements.corr(method="pearson")
rows = []

for first, second in itertools.combinations(measurements.columns, 2):
    rows.append([first, second, pearson.loc[first, second]])

pairs = pd.DataFrame(rows, columns=["First input", "Second input", "Pearson r"])
strongest = pairs.sort_values("Pearson r", key=abs, ascending=False).head(12).copy()
strongest["Customers"] = [
    measurements[[first, second]].dropna().shape[0]
    for first, second in strongest[["First input", "Second input"]].itertuples(index=False)
]
ipy.display(strongest.reset_index(drop=True).round(3))

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(
    pearson,
    vmin=-1,
    vmax=1,
    center=0,
    cmap="vlag",
    square=True,
    xticklabels=True,
    yticklabels=True,
    ax=ax,
)
ax.tick_params(labelsize=7)
ax.set_title("Pearson correlations between numeric and yes/no inputs")
fig.tight_layout()
plt.show()

# %% [markdown]
# Mail-order purchases and responses to mail offers have r of about 0.97.
# The counts of handsets and handset models have r of about 0.89. We keep
# these pairs in the model comparisons and account for their overlap when
# interpreting individual importance. Low correlations can hide nonlinear
# relationships and interactions that a tree-based model may use.

# %% [markdown]
# ## Categorical candidates
#
# We count the levels in each category and look at examples of observed churn
# rates. We show the customer count beside each rate because an unusually high
# or low rate is less informative for a small group. We count blanks as their
# own group and look for recorded codes that may also mean information is
# unavailable.

# %%
categories = candidates.drop(columns=[*numeric.columns, *binary.columns])
category_summary = pd.concat([
    categories.nunique(dropna=False).rename("Levels including blanks"),
    categories.isna().sum().rename("Blanks"),
], axis=1)
ipy.display(category_summary)

area_counts = categories["ServiceArea"].value_counts(dropna=False)
print(f"Service-area levels with fewer than 20 customers: {(area_counts < 20).sum()}")

uncertain_codes = pd.Series({
    "Homeownership = Unknown": categories["Homeownership"].eq("Unknown").sum(),
    "HandsetPrice = Unknown": categories["HandsetPrice"].eq("Unknown").sum(),
    "MaritalStatus = Unknown": categories["MaritalStatus"].eq("Unknown").sum(),
    "IncomeGroup = 0": categories["IncomeGroup"].eq(0).sum(),
}, name="Customers")
ipy.display(uncertain_codes.to_frame())

for column in ["ServiceArea", "Homeownership"]:
    category_rates = y.groupby(categories[column], dropna=False).agg(["size", "mean"])
    category_rates.columns = ["Customers", "Churn (%)"]
    category_rates["Churn (%)"] *= 100
    most_common = category_rates.sort_values("Customers", ascending=False).head(8)
    ipy.display(most_common.round(1))

# %% [markdown]
# `Unknown` appears as a recorded level in three fields. Income code 0 is also
# common, and the extract does not establish what it means. We keep it as a
# category alongside the other income codes. `ServiceArea` blanks already
# have a separate group.
#
# Service area has 730 levels including the blank group, and 434 levels
# have fewer than 20 customers. That motivates testing compact encodings:
# frequency uses how common each area is, and target encoding estimates its
# churn rate with smoothing so that small groups have less influence. We also
# try one-hot encoding in the model notebooks that can use it for service area.
# Category rates describe one input at a time and can hide interactions.

# %% [markdown]
# ## How does churn vary with tenure?
#
# We plot months 6–18 to see the local peak around the first year. The data
# contain no customers with fewer than six months of service. The dashed line
# shows the overall development churn rate, and the labels at months 11 and 12
# show the observed churn rates and group sizes.

# %%
tenure = numeric["MonthsInService"]
tenure_summary = render_tenure.summarize_tenure(train)
render_tenure.plot_tenure(tenure_summary, y.mean())
plt.show()

# %% [markdown]
# The curve rises sharply around the first year. We look at the counts in
# nearby months to see how many customers support the peak.

# %%
near_peak = tenure_summary.loc[8:17].copy()
near_peak["Churn (%)"] = 100 * near_peak.pop("Churn rate")
ipy.display(near_peak.round(1))

# %% [markdown]
# At months 11 and 12, observed churn is 45.0% and 39.2%, with more than
# 2,000 customers in each group. This is the local peak behind our fixed tenure
# rule. Contract dates are unavailable, so contract expiry remains a hypothesis.
# The peak is a concrete example of a pattern a model can use even though one
# linear correlation makes tenure look weak.

# %% [markdown]
# ### Could a simple rule do better?
#
# We compare how many customers each rule flags, how often they churn, and how
# many of all churners it catches. Average precision (AP) summarizes the
# ranking given by each rule's two scores, flagged and unflagged. We use the
# same labelled training data that suggested these rules, so the table is
# exploratory. The fixed rule in the baseline notebook uses months 11–12.

# %%
rules = [
    ("Month 11 only", tenure.eq(11)),
    ("Months 11–12", tenure.between(11, 12)),
    ("Months 11–14", tenure.between(11, 14)),
    ("Month 11 onward", tenure.ge(11)),
    ("Equipment age at least a year", numeric["CurrentEquipmentDays"].ge(365)),
]

rows = []

for name, flagged in rules:
    flagged = flagged.fillna(False)
    flagged_outcomes = y[flagged]
    rows.append([
        name,
        100 * flagged.mean(),
        100 * flagged_outcomes.mean(),
        100 * flagged_outcomes.sum() / y.sum(),
        sk_metrics.average_precision_score(y, flagged),
    ])

rule_results = pd.DataFrame(
    rows,
    columns=["Rule", "Flagged (%)", "Churn among flagged (%)", "Churners caught (%)", "AP"],
)
ipy.display(rule_results.round(3))

# %% [markdown]
# Month 11 alone gives us the most concentrated list (45.0% churn) and flags
# 7.0% of customers. Months 11–12 flag 12.5% at 42.5% churn. Extending through
# month 14 catches more churners and slightly raises AP, while flagging
# 22.2% of customers at 38.6% churn. We would compare rules at the outreach
# capacity we actually have before changing the baseline.

# %% [markdown]
# ## Why select by average precision?
#
# Churners make up about 28.8% of our training customers. For outreach, we want
# churners near the top of the ranking. Precision tells us what fraction of
# the customers we flag actually churn. Recall tells us what fraction of all
# churners we flag. Average precision (AP) summarizes the precision we achieve
# as we move down the ranking and capture more churners. Giving everyone the
# same score achieves AP of about 0.288, the observed churn rate.
#
# We use mean validation AP to select preprocessing and then tune model
# settings. We set the outreach budget and customer value criteria separately,
# and use precision and recall at that budget to interpret the final ranking.

# %% [markdown]
# ## How this carries into the model notebooks
#
# The model notebooks carry forward the 53 candidate predictors and apply
# these age rules. `ServiceArea` blanks get their own label. The numeric
# imputation options fill missing values with zero or the training-fold
# median and add indicators for fields with missing values during fitting.
# Histogram gradient boosting also tests handling numeric missing values
# directly. The training data has no blank yes/no flags. The shared pipeline
# can handle them using the most frequent training value and a missingness
# indicator. Categorical inputs other than `ServiceArea` use one-hot encoding.
# We fit learned preprocessing inside the training folds and use the same
# validation splits for every candidate.
#
# | Model | Service-area encoding | Numeric steps |
# | --- | --- | --- |
# | Logistic regression | Target or one-hot | Optional log, then zero or median, then scaling |
# | Gaussian naive Bayes | Target or frequency | Optional log, then zero or median |
# | Decision tree | Target, frequency, or one-hot | Zero or median |
# | Random forest | Target or frequency | Zero or median |
# | Histogram gradient boosting | Target or frequency | Zero, median, or native missing values |
#
# We compare these options at fixed starting model settings. We record which
# preprocessing goes into each later tuning search in the
# [model comparison notebook](model_comparison.py). We use the reserved test
# set after the final choices are locked.
