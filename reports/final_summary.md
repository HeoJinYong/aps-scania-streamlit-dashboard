# APS Scania Failure Prediction Final Summary

## Completed Scope

- Kaggle APS Scania raw data downloaded to `data/raw/`
- Initial data audit generated at `reports/data_audit_summary.md`
- EDA notebooks created under `notebooks/`
- Reusable preprocessing, evaluation, training, statistical validation, and error analysis scripts created under `src/`
- Phase 1 5-fold Stratified CV experiments completed with OOF predictions
- Bootstrap confidence intervals and paired fold tests generated
- Hold-out test predictions and error case tables generated
- Streamlit dashboard implemented at `app/streamlit_app.py`

## Data Audit Highlights

- Train rows: `60,000`
- Test rows: `16,000`
- Train positive failure rate: `1.67%`
- Test positive failure rate: `2.34%`
- Majority negative baseline train accuracy: `98.33%`
- Train columns with missing values: `169`
- Mean missing values per row: `13.91` for `neg`, `29.15` for `pos`

The high majority baseline confirms that accuracy is not a useful primary metric. The missingness gap between labels supports testing missing indicators.

## Best Phase 1 Model

Best OOF cost experiment: `xgboost_indicator_gpu`

Important caveat: XGBoost emitted warnings that no visible GPU was available and automatically ran on CPU. The experiment name is retained because it represents the GPU-attempt configuration.

OOF metrics:

- Threshold: `0.16`
- Precision: `0.3055`
- Recall: `0.9630`
- Macro F1: `0.7223`
- PR-AUC: `0.8561`
- False Negatives: `37`
- False Positives: `2,189`
- Cost: `40,390`

Hold-out test metrics:

- Precision: `0.3827`
- Recall: `0.9787`
- Macro F1: `0.7653`
- PR-AUC: `0.9031`
- False Negatives: `8`
- False Positives: `592`
- Cost: `9,920`

## Error Analysis

- Hold-out False Negative cases: `8`
- Hold-out False Positive cases: `592`
- Uncertain probability 0.45-0.55 cases: `71`

False Negative cases remain the highest-priority review target because they represent missed APS failures. False Positive cases represent unnecessary maintenance checks and should be balanced using the threshold simulator.

## Next Improvement Directions

- Review the 8 False Negative hold-out cases and compare their missingness patterns against true positives.
- Compare `xgboost_indicator_cpu` and `xgboost_indicator_gpu` naming/results carefully because GPU was not actually used.
- Run a smaller Optuna or RandomizedSearch tuning pass on the top 5 preprocessing/model combinations.
- Add SHAP sampling for the selected final model to explain which sensors and missing indicators drive predictions.
- If GPU acceleration is still desired, install a CUDA-compatible XGBoost build and rerun only the XGBoost candidate experiments.
