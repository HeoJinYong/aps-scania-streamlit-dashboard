from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    fp_cost: float = 10.0,
    fn_cost: float = 500.0,
) -> dict[str, float]:
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_precision": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "pr_auc": average_precision_score(y_true, y_proba),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
        "cost": float(fp_cost * fp + fn_cost * fn),
    }
    return metrics


def find_best_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    fp_cost: float = 10.0,
    fn_cost: float = 500.0,
    min_recall: float | None = None,
) -> tuple[float, pd.DataFrame]:
    rows = []
    for threshold in np.linspace(0.01, 0.99, 99):
        row = classification_metrics(y_true, y_proba, threshold, fp_cost, fn_cost)
        rows.append(row)
    result = pd.DataFrame(rows)
    candidates = result if min_recall is None else result[result["recall"] >= min_recall]
    if candidates.empty:
        candidates = result
    best = candidates.sort_values(["cost", "macro_f1"], ascending=[True, False]).iloc[0]
    return float(best["threshold"]), result


def summarize_fold_metrics(fold_rows: list[dict[str, float]]) -> pd.DataFrame:
    df = pd.DataFrame(fold_rows)
    summary = df.agg(["mean", "std"]).T.reset_index().rename(columns={"index": "metric"})
    return summary
