## Preprocessing

### Shared cleaning

- Keep 53 predictors and use Churn as the target
- Convert Yes and No to 1 and 0
- Treat household ages of zero or below and negative equipment ages as missing
- Keep equipment age of zero as valid
- Give blank categories their own label and keep recorded Unknown values
- Treat IncomeGroup 0 as a separate category for missing income
- Preserve signed billing adjustments and usage and revenue changes

### Preprocessing options

- Compare zero and training-fold median imputation for numeric values -> add missing indicators with both
- Test native handling of numeric blanks for histogram gradient boosting
- Fill missing binary values with the most frequent value in the training fold
- Test log1p for nonnegative, right-skewed numeric features
- Standardize numeric inputs for logistic regression
- Compare frequency encoding, smoothed target encoding, and one-hot encoding for ServiceArea
- One-hot encode the other categorical features

### Comparison and selection

- Use the same five stratified folds repeated twice with fixed model settings
- Fit learned preprocessing on each fold's training rows -> score its validation rows
- Compare mean validation AP -> prefer simpler options when the AP gap is within 0.002
- Fix preprocessing before hyperparameter tuning and reserve the test split for final evaluation

### Chosen preprocessing by model

- Logistic regression -> ServiceArea target encoding, log transform, median imputation, scaling
- Gaussian naive Bayes -> ServiceArea frequency encoding, log transform, median imputation
- Decision tree and random forest -> ServiceArea frequency encoding, median imputation
- Histogram gradient boosting -> ServiceArea frequency encoding, native handling of numeric blanks
