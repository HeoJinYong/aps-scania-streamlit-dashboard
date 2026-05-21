# APS Scania Data Audit Summary

## Source

- Kaggle dataset: `uciml/aps-failure-at-scania-trucks-data-set`
- Raw files are stored under `data/raw/`.
- Original `na` values are parsed as missing values.

## File Summary

- Train: 60,000 rows, 171 columns
- Test: 16,000 rows, 171 columns

## Label Distribution

- Train label counts: `{'neg': 59000, 'pos': 1000}`
- Train positive rate: `1.6667%`
- Test label counts: `{'neg': 15625, 'pos': 375}`
- Test positive rate: `2.3438%`
- Majority negative baseline accuracy on train: `98.3333%`

## Missing Value Summary

- Train columns with missing values: `169`
- Train columns with missing rate >= 70%: `7`
- Train columns with missing rate >= 80%: `2`
- Train columns with missing rate >= 90%: `0`
- Mean missing values per train row, neg: `13.91`
- Mean missing values per train row, pos: `29.15`

## Initial Modeling Implications

- Accuracy must not be the primary metric because the majority negative baseline is already high.
- Missing indicators should be tested because missingness differs by label.
- Threshold tuning and cost-based evaluation should be part of model selection.
- Kaggle test data should remain a final hold-out set; model selection should use CV/OOF predictions.