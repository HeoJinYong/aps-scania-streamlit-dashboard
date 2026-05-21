# Model Improvement Plan From Dashboard Insights

## Current Findings

- Missingness is predictive, so missing indicators should remain in the candidate pipelines.
- XGBoost and LightGBM dominate the linear baseline, indicating nonlinear sensor interactions matter.
- The tuned regularized LightGBM clipping model improved hold-out PR-AUC, while the earlier XGBoost threshold policy still has slightly lower cost.
- SMOTE improved recall less efficiently than threshold tuning and increased false positives.
- Clipping did not clearly dominate the non-clipping LightGBM pipeline, so it should remain optional.
- False negatives on hold-out: `9`.
- False positives on hold-out: `604`.

## Next Experiments

1. Continue from the renamed XGBoost CPU `hist` baseline and compare it against the tuned LightGBM clipping model.
2. If more time is available, run a small Optuna search around the two strongest families: XGBoost CPU hist and regularized LightGBM.
3. Build a separate high-recall threshold policy and compare it with the cost-minimizing threshold.
4. Review high-margin misses for possible label ambiguity before adding model complexity.
5. Add SHAP sampling for the final XGBoost model to validate whether top sensors align with feature importance.
6. Test missing-indicator-only ablation to quantify how much of the performance comes from missingness.