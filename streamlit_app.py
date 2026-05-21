from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
METRICS_DIR = ROOT / "reports" / "metrics"


st.set_page_config(page_title="APS Scania Failure Prediction", layout="wide")
st.title("APS Scania Failure Prediction Dashboard")
st.caption("불균형 이진 분류, OOF 평가, threshold tuning, 오분류 분석을 위한 대시보드")


@st.cache_data(show_spinner=False)
def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def add_experiment_commentary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "experiment" not in df:
        return df

    def comment(row: pd.Series) -> str:
        name = str(row["experiment"])
        recall = float(row.get("recall", 0))
        precision = float(row.get("precision", 0))
        cost = float(row.get("cost", 0))
        pr_auc = float(row.get("pr_auc", 0))

        if "dummy" in name:
            return "정상만 예측하는 기준선으로, accuracy 착시를 보여주는 비교 기준입니다."
        if "logistic" in name:
            return "선형 baseline으로 recall은 확보했지만 false positive가 많아 운영 비용이 큽니다."
        if "smote" in name:
            return "SMOTE는 recall 유지에는 도움을 줬지만 precision과 비용 측면에서 최상위는 아니었습니다."
        if "clipping" in name and "tuned" in name:
            return "튜닝 후 PR-AUC가 가장 강해졌지만 비용 기준 최종 선택은 threshold 정책과 함께 봐야 합니다."
        if "clipping" in name:
            return "극단값 완화 효과는 있었지만, 고장 신호 훼손 가능성 때문에 보조 후보로 보는 편이 안전합니다."
        if "xgb" in name or "xgboost" in name:
            return "비용과 recall 균형이 가장 좋았던 계열로, 현재 운영형 후보에 가장 가깝습니다."
        if "lightgbm" in name:
            return "PR-AUC와 Macro F1이 강해 확률 순위 품질이 좋은 boosting 후보입니다."
        if "extra_trees" in name:
            return "recall은 높지만 false positive가 많아 고장 탐지 보조 모델로 적합합니다."
        if "rf" in name or "random_forest" in name:
            return "안정적인 tree baseline이며 XGBoost/LightGBM과 비교할 기준점입니다."
        if recall >= 0.95 and precision < 0.25:
            return "고장을 잘 잡지만 오경보가 많아 threshold 조정이 필요합니다."
        if pr_auc >= 0.85 and cost < 45000:
            return "성능과 비용 균형이 좋아 후속 튜닝 후보입니다."
        return "비교군으로 의미는 있으나 최종 후보 대비 개선 여지가 큽니다."

    out = df.copy()
    out["한줄평"] = out.apply(comment, axis=1)
    return out


def show_methodology_interpretation() -> None:
    st.subheader("시도한 방법론과 해석")
    st.markdown(
        """
        - **Missing indicator**: `pos`와 `neg`의 결측 패턴 차이가 커서 핵심 실험군으로 사용했습니다. XGBoost/LightGBM 계열에서 강한 성능을 보였습니다.
        - **Tree/Boosting 모델**: Logistic Regression보다 PR-AUC와 비용 기반 점수가 크게 개선되어 비선형 센서 상호작용이 중요하다는 힌트를 줍니다.
        - **SMOTE**: recall은 유지했지만 false positive가 증가해 비용 기준 최상위는 아니었습니다. 고차원 센서 데이터에서는 보조 실험으로 두는 편이 좋습니다.
        - **Clipping**: 극단값이 고장 신호일 가능성이 있어 기본 전처리로 넣지 않았고, 별도 실험군으로 비교했습니다. 비용 기준으로는 XGBoost 계열이 더 우수했습니다.
        - **GPU 시도**: `xgboost_indicator_gpu`는 GPU 설정을 시도한 실험명이지만 현재 XGBoost가 GPU를 인식하지 못해 CPU로 fallback되었습니다.
        - **추가 튜닝**: XGBoost CPU hist와 상위 모델군을 재튜닝했으며, regularized LightGBM clipping이 튜닝 리더보드의 OOF 비용 기준 최상위였습니다.
        """
    )


def show_next_actions() -> None:
    st.subheader("향후 시도해볼 추가 방안")
    st.markdown(
        """
        1. XGBoost CPU `hist` 기준으로 실험명을 정리하고 소규모 Optuna 탐색을 수행합니다.
        2. 상위 5개 전처리 조합에 대해 `scale_pos_weight`, `max_depth`, `min_child_weight`, `learning_rate`를 좁은 범위로 튜닝합니다.
        3. missing indicator-only ablation을 추가해 결측 패턴만으로 설명되는 성능 비중을 확인합니다.
        4. high-margin 오분류 케이스를 라벨 검토 후보로 분리합니다.
        5. 최종 XGBoost 모델에 SHAP sampling을 추가해 feature importance와 설명 일관성을 검증합니다.
        """
    )


audit = read_json(METRICS_DIR / "data_audit_summary.json")
holdout = read_json(METRICS_DIR / "holdout_test_metrics.json")
tuned_holdout = read_json(METRICS_DIR / "holdout_tuned_metrics.json")
deep_error_summary = read_json(METRICS_DIR / "deep_error_analysis_summary.json")

tab1, tab2, tab3 = st.tabs(["탭1: 실험 결과", "탭2: 입력 변수 분석", "탭3: 오분류 데이터 심화 분석"])

with tab1:
    st.header("실험 결과와 통계검증")

    if audit:
        train = audit["train"]
        cols = st.columns(4)
        cols[0].metric("Train Rows", f"{train['rows']:,}")
        cols[1].metric("Positive Rate", f"{train['pos_rate']:.2%}")
        cols[2].metric("Majority Accuracy", f"{train['majority_neg_accuracy']:.2%}")
        cols[3].metric("Missing Columns", f"{train['columns_with_missing']:,}")

    leaderboard = read_csv(METRICS_DIR / "leaderboard_phase1.csv")
    tuning_leaderboard = read_csv(METRICS_DIR / "leaderboard_tuning.csv")
    if not leaderboard.empty:
        st.subheader("전체 실험 리더보드")
        leaderboard_view = add_experiment_commentary(leaderboard)
        st.dataframe(leaderboard_view, use_container_width=True)

        metric = st.selectbox("비교 지표", ["cost", "pr_auc", "macro_f1", "recall", "precision"])
        fig = px.bar(
            leaderboard.sort_values(metric, ascending=(metric == "cost")),
            x="experiment",
            y=metric,
            title=f"Experiment comparison by {metric}",
        )
        st.plotly_chart(fig, use_container_width=True)

    if not tuning_leaderboard.empty:
        st.subheader("고도화 튜닝 리더보드")
        tuning_view = add_experiment_commentary(tuning_leaderboard)
        st.dataframe(tuning_view, use_container_width=True)
        fig = px.bar(
            tuning_leaderboard.sort_values("cost"),
            x="experiment",
            y="cost",
            title="Tuned top-model experiments by cost",
        )
        st.plotly_chart(fig, use_container_width=True)

    if holdout:
        st.subheader("Phase 1 최고 모델 Hold-out 성능")
        metrics = holdout["metrics"]
        cols = st.columns(5)
        cols[0].metric("Recall", f"{metrics['recall']:.4f}")
        cols[1].metric("Macro F1", f"{metrics['macro_f1']:.4f}")
        cols[2].metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
        cols[3].metric("False Negative", f"{metrics['fn']:.0f}")
        cols[4].metric("Cost", f"{metrics['cost']:.0f}")

    if tuned_holdout:
        st.subheader("튜닝 최고 모델 Hold-out 성능")
        metrics = tuned_holdout["metrics"]
        cols = st.columns(5)
        cols[0].metric("Recall", f"{metrics['recall']:.4f}")
        cols[1].metric("Macro F1", f"{metrics['macro_f1']:.4f}")
        cols[2].metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
        cols[3].metric("False Negative", f"{metrics['fn']:.0f}")
        cols[4].metric("Cost", f"{metrics['cost']:.0f}")
        st.caption(
            "튜닝 모델은 PR-AUC가 개선됐지만, 현재 비용 가정에서는 Phase 1 XGBoost threshold 정책의 비용이 조금 더 낮습니다."
        )

    ci_df = read_csv(METRICS_DIR / "bootstrap_confidence_intervals.csv")
    paired_df = read_csv(METRICS_DIR / "paired_statistical_tests.csv")
    if not ci_df.empty:
        st.subheader("Bootstrap 신뢰구간")
        st.dataframe(ci_df, use_container_width=True)
    if not paired_df.empty:
        st.subheader("Paired fold 통계검증")
        selected_metric = st.selectbox("통계검증 metric", sorted(paired_df["metric"].unique()))
        st.dataframe(paired_df[paired_df["metric"] == selected_metric], use_container_width=True)

    show_methodology_interpretation()
    show_next_actions()

with tab2:
    st.header("입력 변수 분석")

    importance = read_csv(METRICS_DIR / "feature_importance.csv")
    stats = read_csv(METRICS_DIR / "feature_importance_stats.csv")
    group_comparison = read_csv(METRICS_DIR / "feature_group_comparison.csv")
    correlations = read_csv(METRICS_DIR / "top_feature_correlations.csv")

    if not importance.empty:
        st.subheader("Feature Importance Top 30")
        top_n = st.slider("표시할 중요 변수 수", 10, 50, 30, 5)
        fig = px.bar(
            importance.head(top_n).sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            title="Top feature importances from final model",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(importance.head(top_n), use_container_width=True)

    if not group_comparison.empty:
        st.subheader("중요 변수 vs 중요하지 않은 변수의 통계적 차이")
        st.dataframe(group_comparison, use_container_width=True)
        st.markdown(
            """
            중요도 상위 변수 그룹은 라벨별 평균 차이와 결측률 차이가 더 큰지 확인하는 용도입니다.
            `median_mannwhitney_p`가 낮을수록 해당 그룹의 변수들이 `pos`/`neg` 분포 차이를 더 자주 보인다는 뜻입니다.
            """
        )

    if not stats.empty:
        st.subheader("변수별 라벨 차이와 결측률 차이")
        view = st.selectbox("정렬 기준", ["importance", "abs_mean_gap", "missing_rate_gap", "mannwhitney_p"])
        ascending = view == "mannwhitney_p"
        st.dataframe(stats.sort_values(view, ascending=ascending).head(50), use_container_width=True)

        fig = px.scatter(
            stats,
            x="missing_rate_gap",
            y="abs_mean_gap",
            size="importance",
            hover_name="feature",
            title="Missingness gap vs label mean gap",
        )
        st.plotly_chart(fig, use_container_width=True)

    if not correlations.empty:
        st.subheader("상위 중요 변수 간 Spearman 상관관계")
        st.dataframe(correlations, use_container_width=True)

    st.subheader("EDA에서 얻은 추가 힌트")
    st.markdown(
        """
        - 결측률 차이가 큰 변수는 단순 결측 대체보다 missing indicator로 보존하는 편이 유리합니다.
        - 중요도가 높은 변수 중 상관관계가 큰 묶음은 중복 센서 또는 같은 설비 상태를 반영할 수 있습니다.
        - 중요도가 낮지만 라벨별 결측률 차이가 큰 변수는 threshold 조정이나 feature ablation에서 다시 확인할 후보입니다.
        - 극단값이 큰 변수는 clipping을 기본값으로 넣기보다 오분류 케이스와 함께 검토하는 것이 안전합니다.
        """
    )

with tab3:
    st.header("오분류 데이터 심화 분석")

    if deep_error_summary:
        cols = st.columns(4)
        cols[0].metric("False Negative", f"{deep_error_summary['false_negative_count']:,}")
        cols[1].metric("False Positive", f"{deep_error_summary['false_positive_count']:,}")
        cols[2].metric("Near-threshold Miss", f"{deep_error_summary['near_threshold_miss_count']:,}")
        cols[3].metric("High-margin Miss", f"{deep_error_summary['high_margin_miss_count']:,}")

    samples = read_csv(METRICS_DIR / "error_case_review_samples.csv")
    fn_review = read_csv(METRICS_DIR / "false_negative_deep_review.csv")
    fn_group_comparison = read_csv(METRICS_DIR / "false_negative_group_comparison.csv")
    fn_deviation = read_csv(METRICS_DIR / "false_negative_top_feature_deviation.csv")
    label_review = read_csv(METRICS_DIR / "label_review_candidates.csv")
    if not samples.empty:
        st.subheader("직접 검토용 오분류 샘플")
        error_type = st.multiselect(
            "오분류 유형",
            sorted(samples["error_type"].unique()),
            default=sorted(samples["error_type"].unique()),
        )
        miss_style = st.multiselect(
            "마진 유형",
            sorted(samples["miss_style"].unique()),
            default=sorted(samples["miss_style"].unique()),
        )
        filtered = samples[samples["error_type"].isin(error_type) & samples["miss_style"].isin(miss_style)]
        st.dataframe(filtered, use_container_width=True)

        fig = px.scatter(
            samples,
            x="y_proba",
            y="missing_count",
            color="error_type",
            symbol="miss_style",
            hover_data=["row_id", "y_true", "y_pred", "decision_margin"],
            title="Error cases: predicted probability vs missing count",
        )
        st.plotly_chart(fig, use_container_width=True)

    if not fn_review.empty:
        st.subheader("False Negative 수동 검토 우선순위")
        st.markdown(
            """
            `high_confidence_normal_fn`은 실제 고장(`pos`)인데 모델 예측 확률이 threshold보다 훨씬 낮아
            강하게 정상으로 본 케이스입니다. 라벨 모호성, 특이한 고장 유형, 센서 누락 패턴을 먼저 검토할 후보입니다.
            """
        )
        st.dataframe(fn_review, use_container_width=True)
        fig = px.scatter(
            fn_review,
            x="y_proba",
            y="missing_count",
            color="fn_review_type",
            symbol="label_review_priority",
            hover_data=["row_id", "threshold_gap", "missing_pattern_closer_to"],
            title="False negative review: probability vs missing count",
        )
        st.plotly_chart(fig, use_container_width=True)

    if not label_review.empty:
        st.subheader("라벨 재검토 후보")
        st.dataframe(label_review, use_container_width=True)

    if not fn_group_comparison.empty:
        st.subheader("False Negative vs 다른 예측 그룹 비교")
        st.dataframe(fn_group_comparison, use_container_width=True)

    if not fn_deviation.empty:
        st.subheader("False Negative 중요 변수 편차")
        selected_row = st.selectbox(
            "검토할 false negative row_id",
            sorted(fn_deviation["row_id"].unique()),
        )
        row_deviation = fn_deviation[fn_deviation["row_id"] == selected_row]
        st.dataframe(row_deviation, use_container_width=True)
        fig = px.bar(
            row_deviation["closer_to"].value_counts().reset_index(),
            x="closer_to",
            y="count",
            title=f"Top feature proximity for row_id={selected_row}",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Near-threshold miss vs High-margin miss 해석")
    st.markdown(
        """
        - **Near-threshold miss**: 임계치 근처에서 틀린 케이스입니다. threshold 정책이나 비용 함수 조정으로 개선될 가능성이 큽니다.
        - **High-margin miss**: 모델이 강하게 확신했지만 라벨과 반대로 예측한 케이스입니다. 센서 이상, 특이 운행 조건, 라벨 모호성 가능성을 우선 검토해야 합니다.
        - **라벨 오류 가능성**: high-margin false positive/negative는 실제 라벨링이 잘못되었거나 APS 외 다른 고장 패턴이 섞였을 가능성이 있어 수동 검토 우선순위가 높습니다.
        - **False Negative 전용 기준**: threshold가 낮은 모델에서는 절대 margin보다 `예측확률 <= threshold * 0.25` 같은 상대 기준으로 “강하게 정상으로 본 고장 케이스”를 분리하는 것이 더 현실적입니다.
        """
    )

    st.subheader("오분류 기반 모델 고도화 계획")
    improvement_path = ROOT / "reports" / "model_improvement_plan.md"
    if improvement_path.exists():
        st.markdown(improvement_path.read_text(encoding="utf-8"))
    else:
        show_next_actions()
