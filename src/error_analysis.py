from __future__ import annotations

import json

import pandas as pd

from config import METRICS_DIR, REPORTS_DIR


def main() -> None:
    prediction_path = METRICS_DIR / "holdout_predictions.csv"
    if not prediction_path.exists():
        raise FileNotFoundError("Run training first to create holdout_predictions.csv")

    predictions = pd.read_csv(prediction_path)
    false_negative = predictions[(predictions["y_true"] == 1) & (predictions["y_pred"] == 0)]
    false_positive = predictions[(predictions["y_true"] == 0) & (predictions["y_pred"] == 1)]
    uncertain = predictions[(predictions["y_proba"] >= 0.45) & (predictions["y_proba"] <= 0.55)]

    false_negative.to_csv(METRICS_DIR / "false_negative_cases.csv", index=False)
    false_positive.to_csv(METRICS_DIR / "false_positive_cases.csv", index=False)
    uncertain.to_csv(METRICS_DIR / "uncertain_cases.csv", index=False)

    summary = {
        "n_predictions": int(len(predictions)),
        "false_negative_count": int(len(false_negative)),
        "false_positive_count": int(len(false_positive)),
        "uncertain_045_055_count": int(len(uncertain)),
        "false_negative_mean_probability": float(false_negative["y_proba"].mean())
        if len(false_negative)
        else None,
        "false_positive_mean_probability": float(false_positive["y_proba"].mean())
        if len(false_positive)
        else None,
    }
    (METRICS_DIR / "error_analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# Error Analysis Summary",
        "",
        f"- Total hold-out cases: `{summary['n_predictions']:,}`",
        f"- False Negative cases: `{summary['false_negative_count']:,}`",
        f"- False Positive cases: `{summary['false_positive_count']:,}`",
        f"- Uncertain probability 0.45-0.55 cases: `{summary['uncertain_045_055_count']:,}`",
        "",
        "## Interpretation",
        "",
        "- False Negative cases are the highest-priority review target because they represent missed APS failures.",
        "- False Positive cases represent unnecessary inspection alerts and should be balanced against missed-failure cost.",
        "- Uncertain cases are useful candidates for threshold and feature review.",
    ]
    (REPORTS_DIR / "error_analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote error analysis outputs.")


if __name__ == "__main__":
    main()
