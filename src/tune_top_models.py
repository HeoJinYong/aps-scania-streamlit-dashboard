from __future__ import annotations

import json
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd

from config import METRICS_DIR, MODELS_DIR, TEST_FILE, TRAIN_FILE
from data_preprocessing import load_aps_csv, split_features_target
from evaluate import classification_metrics
from train import ExperimentConfig, make_pipeline, predict_positive_proba, run_cv


def get_tuning_experiments() -> list[ExperimentConfig]:
    """Small, time-bounded tuning pass over the top five phase-1 families."""
    return [
        ExperimentConfig(
            name="tuned_xgb_cpu_hist_conservative",
            model_name="xgboost",
            missing_threshold=0.90,
            missing_indicator="label_gap",
            model_params={
                "max_depth": 3,
                "min_child_weight": 3,
                "learning_rate": 0.04,
                "n_estimators": 320,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
            },
        ),
        ExperimentConfig(
            name="tuned_xgb_cpu_hist_recall",
            model_name="xgboost",
            missing_threshold=0.90,
            missing_indicator="label_gap",
            model_params={
                "max_depth": 4,
                "min_child_weight": 1,
                "learning_rate": 0.03,
                "n_estimators": 420,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
        ),
        ExperimentConfig(
            name="tuned_extra_trees_indicator_leaf4",
            model_name="extra_trees",
            missing_threshold=0.90,
            missing_indicator="label_gap",
            model_params={"n_estimators": 180, "min_samples_leaf": 4, "max_features": "sqrt"},
        ),
        ExperimentConfig(
            name="tuned_rf_median_leaf4",
            model_name="random_forest",
            missing_threshold=0.90,
            missing_indicator="none",
            model_params={"n_estimators": 180, "min_samples_leaf": 4, "max_features": "sqrt"},
        ),
        ExperimentConfig(
            name="tuned_lightgbm_clipping_regularized",
            model_name="lightgbm",
            missing_threshold=0.90,
            missing_indicator="label_gap",
            clipping=(0.01, 0.99),
            model_params={
                "num_leaves": 15,
                "min_child_samples": 50,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "n_estimators": 320,
            },
        ),
        ExperimentConfig(
            name="tuned_lightgbm_indicator_regularized",
            model_name="lightgbm",
            missing_threshold=0.90,
            missing_indicator="label_gap",
            model_params={
                "num_leaves": 15,
                "min_child_samples": 50,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "n_estimators": 320,
            },
        ),
    ]


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train = load_aps_csv(str(TRAIN_FILE))
    test = load_aps_csv(str(TEST_FILE))
    x, y = split_features_target(train)
    x_test, y_test = split_features_target(test)
    scale_pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))

    all_results = []
    for config in get_tuning_experiments():
        print(f"Running {config.name}", flush=True)
        result, oof = run_cv(config, x, y)
        all_results.append(result)
        np.save(METRICS_DIR / f"{config.name}_oof.npy", oof)
        (METRICS_DIR / f"{config.name}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )

    leaderboard_rows = []
    for result in all_results:
        row = {"experiment": result["config"]["name"], **result["oof_metrics"]}
        row["elapsed_seconds"] = result["elapsed_seconds"]
        leaderboard_rows.append(row)
    leaderboard = pd.DataFrame(leaderboard_rows).sort_values(
        ["cost", "pr_auc", "macro_f1"], ascending=[True, False, False]
    )
    leaderboard.to_csv(METRICS_DIR / "leaderboard_tuning.csv", index=False)

    best_name = str(leaderboard.iloc[0]["experiment"])
    best_config = next(config for config in get_tuning_experiments() if config.name == best_name)
    final_model = make_pipeline(best_config, scale_pos_weight)
    final_model.fit(x, y)
    test_proba = predict_positive_proba(final_model, x_test)
    threshold = float(leaderboard.iloc[0]["threshold"])
    test_pred = (test_proba >= threshold).astype(int)
    test_metrics = classification_metrics(y_test, test_proba, threshold=threshold)

    (METRICS_DIR / "holdout_tuned_metrics.json").write_text(
        json.dumps(
            {
                "best_experiment": best_name,
                "config": asdict(best_config),
                "metrics": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "row_id": np.arange(len(y_test)),
            "y_true": y_test.to_numpy(),
            "y_proba": test_proba,
            "y_pred": test_pred,
        }
    ).to_csv(METRICS_DIR / "holdout_tuned_predictions.csv", index=False)
    joblib.dump(final_model, MODELS_DIR / "best_tuned_model.joblib")
    print(leaderboard.to_string(index=False))
    print(f"Saved tuned model: {best_name}", flush=True)


if __name__ == "__main__":
    main()
