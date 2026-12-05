## Data Exploration

- 40'837 training rows, 58 original attributes, churn rate of 28.8%
- Investigated recorded values, missing values and which attributes are available at prediction time
- CustomerID identifies the record and Churn is the outcome
- Exclude RetentionCalls, RetentionOffersAccepted, and MadeCallToRetentionTeam because we cannot verify that they are available at prediction time
  => Left with 53 candidate features

### Missing values and records with special treatment

- 14 attributes have blanks across 1'023 customers
- Six billing and usage attributes are blank for the same 120 customers
- Both change fields are blank for 290 customers, Churn is 56.9% in this group vs. 28.6% when the changes are recorded
- Household ages jump from zero to age 18 => treat household ages zero as missing
- Treat the 55 negative equipment ages as missing,but Day zero is valid
- After recoding, AgeHH1 is 29.1% missing and AgeHH2 is 53.0% missing
- IncomeGroup 0 means missing income (according to documentation of dataset) and is represented as its own category
  => Compare zero replacement and training-fold median replacement, both with missing indicators

### Extreme and skewed values

- MonthlyMinutes has a median of 367 and a 99th percentile of 2'450
  => Test a log transformation for nonnegative, right-skewed features
- PercChangeMinutes and PercChangeRevenues behave like signed differences in minutes and revenue
  => Keep the recorded values
- Negative billing amounts reflect adjustments
- DroppedBlockedCalls includes both voice and data calls => values make sense

### Pearson correlation between inputs and churn

- CurrentEquipmentDays has the highest absolute Pearson correlation, with r = 0.106
- MonthsInService has r = 0.023, but churn rises to 45.0% at month 11 and 39.2% at month 12, with over 2'000 customers in each group
  => Individual linear signals are weak, Local patterns can still be useful, so we test a simple months 11–12 rule as a baseline
  -> choose Months 11-14 automatically flag as churn AP of 31.7% (highest for rule based)

### Linear correlation between inputs

- BuysViaMailOrder and RespondsToMailOffers are highly correlated, with r about 0.97
- Handsets and HandsetModels are also highly correlated, with r about 0.89
  => Keep both pairs for model comparison and account for their overlap when interpreting feature importance

### Encoding for categorical features

- ServiceArea has 730 levels including the missing group and 434 levels have fewer than 20 customers
  => Compare frequency encoding, smoothed target encoding and one-hot encoding where supported
- One-hot encode the other categorical features and fit learned encodings inside the training folds

### Evaluation

- Use average precision to compare how well models rank churners near the top
- Constant score gives an average precision of about 0.288
- Check precision and recall at the outreach budget and reserve the test split for final evaluation
