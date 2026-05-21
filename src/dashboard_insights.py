from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from config import METRICS_DIR, MODELS_DIR, REPORTS_DIR, TEST_FILE, TRAIN_FILE
from data_preprocessing import load_aps_csv, split_features_target


def get_feature_names_from_pipeline(model) -> list[str]:
    columns_step = model.named_steps["columns"]
    indicator_step = model.named_steps["missing_indicators"]
    names = list(columns_step.columns_)
    names.extend([f"{col}_is_missing" for col in indicator_step.indicator_columns_])
    return names


def get_model_importances(model, feature_names: list[str]) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_).ravel()
    else:
        importance = np.zeros(len(feature_names))
    return (
        pd.DataFrame({"feature": feature_names, "importance": importance})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def base_feature_name(feature: str) -> str:
    return feature.removesuffix("_is_missing")


def feature_stats(x: pd.DataFrame, y: pd.Series, importance_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in importance_df.iterrows():
        feature = row["feature"]
        base = base_feature_name(feature)
        if feature.endswith("_is_missing"):
            values = x[base].isna().astype(int)
        elif base in x.columns:
            values = x[base]
        else:
            continue

        neg = values[y == 0]
        pos = values[y == 1]
        neg_non_null = neg.dropna()
        pos_non_null = pos.dropna()
        if len(neg_non_null) > 0 and len(pos_non_null) > 0:
            try:
                p_value = float(
                    mannwhitneyu(neg_non_null, pos_non_null, alternative="two-sided").pvalue
                )
            except ValueError:
                p_value = np.nan
        else:
            p_value = np.nan

        rows.append(
            {
                "feature": feature,
                "base_feature": base,
                "importance": float(row["importance"]),
                "neg_mean": float(neg.mean()),
                "pos_mean": float(pos.mean()),
                "abs_mean_gap": float(abs(pos.mean() - neg.mean())),
                "neg_missing_rate": float(x[base].isna().mean()) if base in x.columns else 0.0,
                "pos_missing_rate": float(x.loc[y == 1, base].isna().mean())
                if base in x.columns
                else 0.0,
                "missing_rate_gap": float(
                    abs(x.loc[y == 1, base].isna().mean() - x.loc[y == 0, base].isna().mean())
                )
                if base in x.columns
                else 0.0,
                "mannwhitney_p": p_value,
            }
        )
    return pd.DataFrame(rows)


def correlation_summary(x: pd.DataFrame, top_features: list[str]) -> pd.DataFrame:
    base_features = [base_feature_name(feature) for feature in top_features]
    base_features = [feature for feature in dict.fromkeys(base_features) if feature in x.columns]
    if len(base_features) < 2:
        return pd.DataFrame()
    corr = x[base_features].corr(method="spearman").abs()
    pairs = []
    for i, left in enumerate(base_features):
        for right in base_features[i + 1 :]:
            pairs.append({"feature_a": left, "feature_b": right, "abs_spearman_corr": corr.loc[left, right]})
    return pd.DataFrame(pairs).sort_values("abs_spearman_corr", ascending=False).head(30)


def error_case_analysis(test: pd.DataFrame, predictions: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, dict]:
    x_test, _ = split_features_target(test)
    merged = predictions.copy()
    merged["error_type"] = np.select(
        [
            (merged["y_true"] == 1) & (merged["y_pred"] == 0),
            (merged["y_true"] == 0) & (merged["y_pred"] == 1),
        ],
        ["false_negative", "false_positive"],
        default="correct",
    )
    merged["decision_margin"] = (merged["y_proba"] - threshold).abs()
    merged["miss_style"] = np.select(
        [
            (merged["error_type"] != "correct") & (merged["decision_margin"] <= 0.05),
            (merged["error_type"] != "correct") & (merged["decision_margin"] >= 0.30),
        ],
        ["near_threshold_miss", "high_margin_miss"],
        default="other",
    )
    merged["missing_count"] = x_test.isna().sum(axis=1).to_numpy()

    cases = merged[merged["error_type"] != "correct"].copy()
    sample = (
        cases.sort_values(["error_type", "miss_style", "decision_margin"], ascending=[True, True, False])
        .groupby(["error_type", "miss_style"], group_keys=False)
        .head(25)
    )

    summary = {
        "threshold": threshold,
        "false_negative_count": int((merged["error_type"] == "false_negative").sum()),
        "false_positive_count": int((merged["error_type"] == "false_positive").sum()),
        "near_threshold_miss_count": int((merged["miss_style"] == "near_threshold_miss").sum()),
        "high_margin_miss_count": int((merged["miss_style"] == "high_margin_miss").sum()),
        "false_negative_missing_mean": float(
            merged.loc[merged["error_type"] == "false_negative", "missing_count"].mean()
        ),
        "false_positive_missing_mean": float(
            merged.loc[merged["error_type"] == "false_positive", "missing_count"].mean()
        ),
        "correct_missing_mean": float(merged.loc[merged["error_type"] == "correct", "missing_count"].mean()),
        "label_noise_review_hint": (
            "High-margin false positives and high-margin false negatives should be reviewed first. "
            "They are cases where the model was confident against the given label, so sensor anomalies, "
            "missingness patterns, or potential label ambiguity may be present."
        ),
    }
    return sample, summary


def false_negative_deep_review(
    test: pd.DataFrame,
    train_x: pd.DataFrame,
    train_y: pd.Series,
    predictions: pd.DataFrame,
    importance_df: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x_test, _ = split_features_target(test)
    top_base_features = [
        base_feature_name(feature)
        for feature in importance_df["feature"].tolist()
        if base_feature_name(feature) in x_test.columns
    ]
    top_base_features = list(dict.fromkeys(top_base_features))[:15]

    enriched = predictions.copy()
    enriched["missing_count"] = x_test.isna().sum(axis=1).to_numpy()
    enriched["error_group"] = np.select(
        [
            (enriched["y_true"] == 1) & (enriched["y_pred"] == 0),
            (enriched["y_true"] == 1) & (enriched["y_pred"] == 1),
            (enriched["y_true"] == 0) & (enriched["y_pred"] == 1),
        ],
        ["false_negative", "true_positive", "false_positive"],
        default="true_negative",
    )

    false_negative = enriched[enriched["error_group"] == "false_negative"].copy()
    near_cutoff = threshold * 0.75
    high_confidence_cutoff = threshold * 0.25
    false_negative["fn_review_type"] = np.select(
        [
            false_negative["y_proba"] >= near_cutoff,
            false_negative["y_proba"] <= high_confidence_cutoff,
        ],
        ["near_threshold_fn", "high_confidence_normal_fn"],
        default="middle_confidence_fn",
    )
    false_negative["threshold_gap"] = threshold - false_negative["y_proba"]

    pos_missing_mean = float(x_test.loc[enriched["error_group"] == "true_positive"].isna().sum(axis=1).mean())
    neg_missing_mean = float(x_test.loc[enriched["error_group"] == "true_negative"].isna().sum(axis=1).mean())
    denom = abs(pos_missing_mean - neg_missing_mean) or 1.0
    false_negative["missing_pattern_closer_to"] = np.where(
        (false_negative["missing_count"] - pos_missing_mean).abs()
        <= (false_negative["missing_count"] - neg_missing_mean).abs(),
        "true_positive_missing_pattern",
        "true_negative_missing_pattern",
    )
    false_negative["label_review_priority"] = np.select(
        [
            (false_negative["fn_review_type"] == "high_confidence_normal_fn")
            & (false_negative["missing_pattern_closer_to"] == "true_negative_missing_pattern"),
            false_negative["fn_review_type"] == "near_threshold_fn",
        ],
        ["high", "medium"],
        default="review",
    )

    for feature in top_base_features[:8]:
        false_negative[feature] = x_test.loc[false_negative["row_id"], feature].to_numpy()

    group_rows = []
    for group_name, group_df in enriched.groupby("error_group"):
        idx = group_df["row_id"].to_numpy()
        row = {
            "group": group_name,
            "n": int(len(group_df)),
            "mean_proba": float(group_df["y_proba"].mean()),
            "mean_missing_count": float(group_df["missing_count"].mean()),
        }
        for feature in top_base_features[:8]:
            row[f"{feature}_mean"] = float(x_test.loc[idx, feature].mean())
            row[f"{feature}_missing_rate"] = float(x_test.loc[idx, feature].isna().mean())
        group_rows.append(row)
    group_comparison = pd.DataFrame(group_rows)

    pos_median = train_x.loc[train_y == 1, top_base_features].median()
    neg_median = train_x.loc[train_y == 0, top_base_features].median()
    deviation_rows = []
    for _, case in false_negative.iterrows():
        row_id = int(case["row_id"])
        for feature in top_base_features:
            value = x_test.loc[row_id, feature]
            pos_distance = abs(value - pos_median[feature]) if pd.notna(value) else np.nan
            neg_distance = abs(value - neg_median[feature]) if pd.notna(value) else np.nan
            deviation_rows.append(
                {
                    "row_id": row_id,
                    "feature": feature,
                    "value": value,
                    "is_missing": bool(pd.isna(value)),
                    "train_pos_median": pos_median[feature],
                    "train_neg_median": neg_median[feature],
                    "closer_to": "pos_median"
                    if pd.notna(pos_distance) and pos_distance <= neg_distance
                    else "neg_median"
                    if pd.notna(neg_distance)
                    else "missing",
                    "feature_importance_rank": int(
                        importance_df.assign(base=importance_df["feature"].map(base_feature_name))
                        .drop_duplicates("base")
                        .reset_index()
                        .query("base == @feature")
                        .index.min()
                    )
                    + 1,
                }
            )
    deviation = pd.DataFrame(deviation_rows)

    label_review = false_negative[
        [
            "row_id",
            "y_proba",
            "threshold_gap",
            "fn_review_type",
            "missing_count",
            "missing_pattern_closer_to",
            "label_review_priority",
        ]
    ].sort_values(["label_review_priority", "threshold_gap"], ascending=[True, False])

    return false_negative, group_comparison, deviation, label_review


def write_markdown_plan(summary: dict) -> None:
    lines = [
        "# Model Improvement Plan From Dashboard Insights",
        "",
        "## Current Findings",
        "",
        "- Missingness is predictive, so missing indicators should remain in the candidate pipelines.",
        "- XGBoost and LightGBM dominate the linear baseline, indicating nonlinear sensor interactions matter.",
        "- The tuned regularized LightGBM clipping model improved hold-out PR-AUC, while the earlier XGBoost threshold policy still has slightly lower cost.",
        "- SMOTE improved recall less efficiently than threshold tuning and increased false positives.",
        "- Clipping did not clearly dominate the non-clipping LightGBM pipeline, so it should remain optional.",
        f"- False negatives on hold-out: `{summary['false_negative_count']}`.",
        f"- False positives on hold-out: `{summary['false_positive_count']}`.",
        "",
        "## Next Experiments",
        "",
        "1. Continue from the renamed XGBoost CPU `hist` baseline and compare it against the tuned LightGBM clipping model.",
        "2. If more time is available, run a small Optuna search around the two strongest families: XGBoost CPU hist and regularized LightGBM.",
        "3. Build a separate high-recall threshold policy and compare it with the cost-minimizing threshold.",
        "4. Review high-margin misses for possible label ambiguity before adding model complexity.",
        "5. Add SHAP sampling for the final XGBoost model to validate whether top sensors align with feature importance.",
        "6. Test missing-indicator-only ablation to quantify how much of the performance comes from missingness.",
    ]
    (REPORTS_DIR / "model_improvement_plan.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    sys.path.append(str(Path(__file__).resolve().parent))
    model_path = MODELS_DIR / "best_tuned_model.joblib"
    if not model_path.exists():
        model_path = MODELS_DIR / "best_phase1_model.joblib"
    model = joblib.load(model_path)
    train = load_aps_csv(str(TRAIN_FILE))
    test = load_aps_csv(str(TEST_FILE))
    x_train, y_train = split_features_target(train)

    feature_names = get_feature_names_from_pipeline(model)
    importance = get_model_importances(model, feature_names)
    stats = feature_stats(x_train, y_train, importance)
    top_features = importance.head(30)["feature"].tolist()
    corr = correlation_summary(x_train, top_features)

    prediction_path = METRICS_DIR / "holdout_tuned_predictions.csv"
    holdout_path = METRICS_DIR / "holdout_tuned_metrics.json"
    if not prediction_path.exists():
        prediction_path = METRICS_DIR / "holdout_predictions.csv"
        holdout_path = METRICS_DIR / "holdout_test_metrics.json"
    predictions = pd.read_csv(prediction_path)
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    threshold = float(holdout["metrics"]["threshold"])
    error_sample, error_summary = error_case_analysis(test, predictions, threshold)
    fn_review, fn_group_comparison, fn_deviation, label_review = false_negative_deep_review(
        test, x_train, y_train, predictions, importance, threshold
    )

    important = stats.head(30)
    unimportant = stats.tail(30)
    group_summary = pd.DataFrame(
        [
            {
                "group": "top_30_importance",
                "mean_abs_label_gap": important["abs_mean_gap"].mean(),
                "mean_missing_gap": important["missing_rate_gap"].mean(),
                "median_mannwhitney_p": important["mannwhitney_p"].median(),
            },
            {
                "group": "bottom_30_importance",
                "mean_abs_label_gap": unimportant["abs_mean_gap"].mean(),
                "mean_missing_gap": unimportant["missing_rate_gap"].mean(),
                "median_mannwhitney_p": unimportant["mannwhitney_p"].median(),
            },
        ]
    )

    importance.to_csv(METRICS_DIR / "feature_importance.csv", index=False)
    stats.to_csv(METRICS_DIR / "feature_importance_stats.csv", index=False)
    group_summary.to_csv(METRICS_DIR / "feature_group_comparison.csv", index=False)
    corr.to_csv(METRICS_DIR / "top_feature_correlations.csv", index=False)
    error_sample.to_csv(METRICS_DIR / "error_case_review_samples.csv", index=False)
    fn_review.to_csv(METRICS_DIR / "false_negative_deep_review.csv", index=False)
    fn_group_comparison.to_csv(METRICS_DIR / "false_negative_group_comparison.csv", index=False)
    fn_deviation.to_csv(METRICS_DIR / "false_negative_top_feature_deviation.csv", index=False)
    label_review.to_csv(METRICS_DIR / "label_review_candidates.csv", index=False)
    (METRICS_DIR / "deep_error_analysis_summary.json").write_text(
        json.dumps(error_summary, indent=2), encoding="utf-8"
    )
    write_markdown_plan(error_summary)
    print("Wrote dashboard insight outputs.")


if __name__ == "__main__":
    main()
