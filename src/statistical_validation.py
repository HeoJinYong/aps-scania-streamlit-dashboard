from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, f1_score, recall_score

from config import METRICS_DIR, RANDOM_STATE, TRAIN_FILE
from data_preprocessing import load_aps_csv, split_features_target
from evaluate import classification_metrics


KEY_METRICS = ["macro_f1", "recall", "pr_auc", "cost"]


def bootstrap_ci(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    n_bootstrap: int = 80,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        rows.append(classification_metrics(y_true[idx], y_proba[idx], threshold=threshold))
    df = pd.DataFrame(rows)
    return {
        metric: {
            "mean": float(df[metric].mean()),
            "ci_low": float(df[metric].quantile(0.025)),
            "ci_high": float(df[metric].quantile(0.975)),
        }
        for metric in KEY_METRICS
        if metric in df
    }


def load_fold_metric(path: Path, metric: str) -> np.ndarray:
    data = json.loads(path.read_text(encoding="utf-8"))
    return np.array([row[metric] for row in data["fold_metrics"]], dtype=float)


def paired_tests(metric_files: list[Path]) -> pd.DataFrame:
    rows = []
    for left, right in combinations(metric_files, 2):
        left_data = json.loads(left.read_text(encoding="utf-8"))
        right_data = json.loads(right.read_text(encoding="utf-8"))
        left_name = left_data["config"]["name"]
        right_name = right_data["config"]["name"]
        for metric in KEY_METRICS:
            left_values = load_fold_metric(left, metric)
            right_values = load_fold_metric(right, metric)
            diff = right_values - left_values
            try:
                wilcoxon_p = float(wilcoxon(diff).pvalue)
            except ValueError:
                wilcoxon_p = np.nan
            rows.append(
                {
                    "model_a": left_name,
                    "model_b": right_name,
                    "metric": metric,
                    "mean_a": float(left_values.mean()),
                    "mean_b": float(right_values.mean()),
                    "mean_diff_b_minus_a": float(diff.mean()),
                    "paired_ttest_p": float(ttest_rel(right_values, left_values).pvalue),
                    "wilcoxon_p": wilcoxon_p,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    train = load_aps_csv(str(TRAIN_FILE))
    _, y = split_features_target(train)
    y_np = y.to_numpy()

    metric_files = sorted(
        path
        for path in METRICS_DIR.glob("*.json")
        if path.name not in {"data_audit_summary.json", "holdout_test_metrics.json", "statistical_validation.json"}
    )
    metric_files = [path for path in metric_files if "config" in json.loads(path.read_text(encoding="utf-8"))]
    if not metric_files:
        raise FileNotFoundError("No experiment metric JSON files found.")

    ci_rows = []
    for path in metric_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        name = data["config"]["name"]
        oof_path = METRICS_DIR / f"{name}_oof.npy"
        if not oof_path.exists():
            continue
        y_proba = np.load(oof_path)
        threshold = float(data["best_threshold"])
        ci = bootstrap_ci(y_np, y_proba, threshold)
        for metric, values in ci.items():
            ci_rows.append({"experiment": name, "metric": metric, **values})

    ci_df = pd.DataFrame(ci_rows)
    paired_df = paired_tests(metric_files)
    ci_df.to_csv(METRICS_DIR / "bootstrap_confidence_intervals.csv", index=False)
    paired_df.to_csv(METRICS_DIR / "paired_statistical_tests.csv", index=False)

    summary = {
        "bootstrap_rows": int(len(ci_df)),
        "paired_test_rows": int(len(paired_df)),
        "note": "Wilcoxon p-values are prioritized because only five paired folds are available.",
    }
    (METRICS_DIR / "statistical_validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Wrote statistical validation outputs.")


if __name__ == "__main__":
    main()
