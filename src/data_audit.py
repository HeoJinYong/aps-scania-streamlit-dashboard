from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import METRICS_DIR, REPORTS_DIR, TEST_FILE, TRAIN_FILE
from data_preprocessing import load_aps_csv, split_features_target


def file_info(path: Path) -> dict[str, object]:
    return {
        "name": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
    }


def dataset_summary(df: pd.DataFrame) -> dict[str, object]:
    x, y = split_features_target(df)
    label_counts = y.value_counts().sort_index().to_dict()
    missing_rate = x.isna().mean()
    row_missing = x.isna().sum(axis=1)
    pos_missing = x[y == 1].isna().mean()
    neg_missing = x[y == 0].isna().mean()
    missing_gap = (pos_missing - neg_missing).abs().sort_values(ascending=False)
    majority_accuracy = float((y == 0).mean())

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "feature_columns": int(x.shape[1]),
        "label_counts": {"neg": int(label_counts.get(0, 0)), "pos": int(label_counts.get(1, 0))},
        "pos_rate": float(y.mean()),
        "majority_neg_accuracy": majority_accuracy,
        "columns_with_missing": int((missing_rate > 0).sum()),
        "columns_missing_ge_70pct": int((missing_rate >= 0.70).sum()),
        "columns_missing_ge_80pct": int((missing_rate >= 0.80).sum()),
        "columns_missing_ge_90pct": int((missing_rate >= 0.90).sum()),
        "mean_missing_per_row": float(row_missing.mean()),
        "mean_missing_per_row_neg": float(row_missing[y == 0].mean()),
        "mean_missing_per_row_pos": float(row_missing[y == 1].mean()),
        "top_missing_columns": missing_rate.sort_values(ascending=False).head(20).round(4).to_dict(),
        "top_label_missing_gap_columns": missing_gap.head(20).round(4).to_dict(),
    }


def write_markdown_report(train_summary: dict[str, object], test_summary: dict[str, object]) -> None:
    lines = [
        "# APS Scania Data Audit Summary",
        "",
        "## Source",
        "",
        "- Kaggle dataset: `uciml/aps-failure-at-scania-trucks-data-set`",
        "- Raw files are stored under `data/raw/`.",
        "- Original `na` values are parsed as missing values.",
        "",
        "## File Summary",
        "",
        f"- Train: {train_summary['rows']:,} rows, {train_summary['columns']:,} columns",
        f"- Test: {test_summary['rows']:,} rows, {test_summary['columns']:,} columns",
        "",
        "## Label Distribution",
        "",
        f"- Train label counts: `{train_summary['label_counts']}`",
        f"- Train positive rate: `{train_summary['pos_rate']:.4%}`",
        f"- Test label counts: `{test_summary['label_counts']}`",
        f"- Test positive rate: `{test_summary['pos_rate']:.4%}`",
        f"- Majority negative baseline accuracy on train: `{train_summary['majority_neg_accuracy']:.4%}`",
        "",
        "## Missing Value Summary",
        "",
        f"- Train columns with missing values: `{train_summary['columns_with_missing']}`",
        f"- Train columns with missing rate >= 70%: `{train_summary['columns_missing_ge_70pct']}`",
        f"- Train columns with missing rate >= 80%: `{train_summary['columns_missing_ge_80pct']}`",
        f"- Train columns with missing rate >= 90%: `{train_summary['columns_missing_ge_90pct']}`",
        f"- Mean missing values per train row, neg: `{train_summary['mean_missing_per_row_neg']:.2f}`",
        f"- Mean missing values per train row, pos: `{train_summary['mean_missing_per_row_pos']:.2f}`",
        "",
        "## Initial Modeling Implications",
        "",
        "- Accuracy must not be the primary metric because the majority negative baseline is already high.",
        "- Missing indicators should be tested because missingness differs by label.",
        "- Threshold tuning and cost-based evaluation should be part of model selection.",
        "- Kaggle test data should remain a final hold-out set; model selection should use CV/OOF predictions.",
    ]
    (REPORTS_DIR / "data_audit_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train = load_aps_csv(str(TRAIN_FILE))
    test = load_aps_csv(str(TEST_FILE))
    report = {
        "files": [file_info(TRAIN_FILE), file_info(TEST_FILE)],
        "train": dataset_summary(train),
        "test": dataset_summary(test),
    }
    (METRICS_DIR / "data_audit_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    write_markdown_report(report["train"], report["test"])
    print("Wrote reports/data_audit_summary.md")
    print("Wrote reports/metrics/data_audit_summary.json")


if __name__ == "__main__":
    main()
