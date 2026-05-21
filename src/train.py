from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from config import METRICS_DIR, MODELS_DIR, N_SPLITS, RANDOM_STATE, TEST_FILE, TRAIN_FILE
from data_preprocessing import build_preprocessor, load_aps_csv, split_features_target
from evaluate import classification_metrics, find_best_threshold, summarize_fold_metrics


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    model_name: str
    missing_threshold: float | None = 0.90
    missing_indicator: str = "none"
    scaler: str = "none"
    impute_strategy: str = "median"
    clipping: tuple[float, float] | None = None
    sampler: str = "none"
    use_gpu: bool = False
    model_params: dict[str, object] = field(default_factory=dict)


def make_model(
    name: str,
    scale_pos_weight: float,
    use_gpu: bool = False,
    model_params: dict[str, object] | None = None,
):
    model_params = model_params or {}
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "logistic":
        params = {
            "max_iter": 300,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "random_state": RANDOM_STATE,
        }
        params.update(model_params)
        return LogisticRegression(**params)
    if name == "random_forest":
        params = {
            "n_estimators": 120,
            "min_samples_leaf": 2,
            "class_weight": "balanced_subsample",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        params.update(model_params)
        return RandomForestClassifier(**params)
    if name == "extra_trees":
        params = {
            "n_estimators": 120,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        params.update(model_params)
        return ExtraTreesClassifier(**params)
    if name == "lightgbm":
        params = {
            "n_estimators": 220,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": scale_pos_weight,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        params.update(model_params)
        return LGBMClassifier(**params)
    if name == "xgboost":
        params = {
            "n_estimators": 220,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "logloss",
            "random_state": RANDOM_STATE,
            "n_jobs": 1 if use_gpu else -1,
            "tree_method": "hist",
        }
        if use_gpu:
            params["device"] = "cuda"
        params.update(model_params)
        return XGBClassifier(**params)
    raise ValueError(f"Unknown model: {name}")


def make_pipeline(config: ExperimentConfig, scale_pos_weight: float):
    preprocessor = build_preprocessor(
        missing_threshold=config.missing_threshold,
        impute_strategy=config.impute_strategy,  # type: ignore[arg-type]
        missing_indicator=config.missing_indicator,  # type: ignore[arg-type]
        scaler=config.scaler,  # type: ignore[arg-type]
        clipping=config.clipping,
    )
    steps: list[tuple[str, object]] = list(preprocessor.steps)
    if config.sampler == "smote":
        steps.append(("sampler", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)))
    elif config.sampler == "under":
        steps.append(("sampler", RandomUnderSampler(random_state=RANDOM_STATE)))
    steps.append(
        (
            "model",
            make_model(config.model_name, scale_pos_weight, config.use_gpu, config.model_params),
        )
    )
    return ImbPipeline(steps)


def get_phase1_experiments() -> list[ExperimentConfig]:
    return [
        ExperimentConfig("dummy_baseline", "dummy", missing_threshold=0.90),
        ExperimentConfig("logistic_median_indicator", "logistic", 0.90, "label_gap", "robust"),
        ExperimentConfig("rf_median", "random_forest", 0.90, "none"),
        ExperimentConfig("extra_trees_indicator", "extra_trees", 0.90, "label_gap"),
        ExperimentConfig("lightgbm_indicator", "lightgbm", 0.90, "label_gap"),
        ExperimentConfig("xgboost_indicator_cpu_hist", "xgboost", 0.90, "label_gap"),
        ExperimentConfig("lightgbm_all_columns", "lightgbm", None, "label_gap"),
        ExperimentConfig("lightgbm_smote", "lightgbm", 0.90, "label_gap", sampler="smote"),
        ExperimentConfig("lightgbm_clipping", "lightgbm", 0.90, "label_gap", clipping=(0.01, 0.99)),
    ]


def predict_positive_proba(pipe, x: pd.DataFrame) -> np.ndarray:
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(x)
        return proba[:, 1] if proba.ndim == 2 else proba
    return pipe.predict(x)


def run_cv(config: ExperimentConfig, x: pd.DataFrame, y: pd.Series) -> tuple[dict, np.ndarray]:
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scale_pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    oof = np.zeros(len(y), dtype=float)
    fold_rows = []
    start = time.time()
    gpu_fallback = False

    for fold, (train_idx, valid_idx) in enumerate(cv.split(x, y), start=1):
        pipe = make_pipeline(config, scale_pos_weight)
        x_train, x_valid = x.iloc[train_idx], x.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
        try:
            pipe.fit(x_train, y_train)
        except Exception as exc:
            if not config.use_gpu:
                raise
            gpu_fallback = True
            print(f"GPU fit failed for {config.name} fold {fold}; falling back to CPU. {exc}")
            cpu_config = replace(config, use_gpu=False)
            pipe = make_pipeline(cpu_config, scale_pos_weight)
            pipe.fit(x_train, y_train)
        valid_proba = predict_positive_proba(pipe, x_valid)
        oof[valid_idx] = valid_proba
        row = classification_metrics(y_valid, valid_proba)
        row["fold"] = fold
        fold_rows.append(row)

    best_threshold, threshold_table = find_best_threshold(y, oof)
    oof_metrics = classification_metrics(y, oof, threshold=best_threshold)
    summary = summarize_fold_metrics(fold_rows)
    elapsed = time.time() - start

    result = {
        "config": asdict(config),
        "elapsed_seconds": elapsed,
        "gpu_fallback": gpu_fallback,
        "best_threshold": best_threshold,
        "oof_metrics": oof_metrics,
        "fold_metrics": fold_rows,
        "fold_summary": summary.to_dict(orient="records"),
    }
    threshold_table.to_csv(METRICS_DIR / f"{config.name}_thresholds.csv", index=False)
    return result, oof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["phase1"], default="phase1")
    parser.add_argument("--limit-experiments", type=int, default=None)
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train = load_aps_csv(str(TRAIN_FILE))
    test = load_aps_csv(str(TEST_FILE))
    x, y = split_features_target(train)
    x_test, y_test = split_features_target(test)
    experiments = get_phase1_experiments()
    if args.limit_experiments:
        experiments = experiments[: args.limit_experiments]

    all_results = []
    for config in experiments:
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
    leaderboard.to_csv(METRICS_DIR / "leaderboard_phase1.csv", index=False)

    best_name = leaderboard.iloc[0]["experiment"]
    best_config = next(config for config in experiments if config.name == best_name)
    final_model = make_pipeline(best_config, float((y == 0).sum() / max((y == 1).sum(), 1)))
    final_model.fit(x, y)
    test_proba = predict_positive_proba(final_model, x_test)
    best_threshold = float(leaderboard.iloc[0]["threshold"])
    test_pred = (test_proba >= best_threshold).astype(int)
    test_metrics = classification_metrics(y_test, test_proba, threshold=best_threshold)
    (METRICS_DIR / "holdout_test_metrics.json").write_text(
        json.dumps({"best_experiment": best_name, "metrics": test_metrics}, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "row_id": np.arange(len(y_test)),
            "y_true": y_test.to_numpy(),
            "y_proba": test_proba,
            "y_pred": test_pred,
        }
    ).to_csv(METRICS_DIR / "holdout_predictions.csv", index=False)
    joblib.dump(final_model, MODELS_DIR / "best_phase1_model.joblib")
    print(leaderboard.head(10).to_string(index=False))
    print(f"Saved best model: {best_name}")


if __name__ == "__main__":
    main()
