# APS Scania Failure Prediction

Kaggle `uciml/aps-failure-at-scania-trucks-data-set` 데이터셋으로 트럭 공압 시스템(APS) 고장 여부를 예측하는 머신러닝 프로젝트입니다.

## 목표

- 데이터 EDA 및 결측치/불균형 문제 분석
- 전처리 pipeline 비교
- 5-fold Stratified CV와 OOF prediction 기반 모델 평가
- LightGBM/XGBoost 중심 모델링
- threshold tuning과 비용 기반 평가
- Streamlit 성능평가 대시보드 생성
- False Negative 중심 오분류 분석

## Streamlit Cloud 배포

이 저장소의 Streamlit Cloud 진입 파일은 루트의 `streamlit_app.py`입니다.
Streamlit Cloud에서 새 앱을 만들 때 main file path를 아래처럼 지정하면 됩니다.

```text
streamlit_app.py
```

대시보드는 `reports/metrics/`의 실험 결과 산출물을 읽어 시각화합니다.

## 프로젝트 구조

```text
data/raw/          Kaggle 원본 데이터
data/processed/    전처리 산출물
notebooks/         EDA, 모델링, 오분류 분석 노트북
src/               재사용 가능한 Python 코드
streamlit_app.py   Streamlit Cloud 배포용 대시보드
models/            학습된 모델 파일
reports/           데이터 감사, 지표, 시각화 결과
```

## 실행 순서

```powershell
python src/data_audit.py
python src/train.py --phase phase1
streamlit run streamlit_app.py
```

처음에는 전체 실험을 모두 돌리지 않고, phase 1 실험으로 baseline과 핵심 전처리 후보를 비교합니다.

```powershell
python src/train.py --phase phase1 --limit-experiments 2
```

위 명령은 smoke test용으로 앞의 두 실험만 실행합니다.

## 평가 기준

이 데이터는 클래스 불균형이 크므로 accuracy를 주요 지표로 사용하지 않습니다.

- `pos` recall
- Macro F1
- PR-AUC
- False Negative 개수
- 비용 기반 점수
- threshold별 precision/recall trade-off

## GPU 전략

현재 환경은 4GB VRAM급 NVIDIA GPU와 CUDA 11.7 드라이버 기준입니다. GPU는 XGBoost의 제한된 반복 실험에 우선 사용하고, 대규모 grid search나 fold 병렬 실행은 피합니다. GPU 오류가 발생하면 CPU `hist` 방식으로 전환합니다.

## 현재 Phase 1 결과

전체 1차 실험은 완료되었고 결과는 `reports/metrics/leaderboard_phase1.csv`에 저장되어 있습니다.

현재 비용 기준 최상위 실험은 `xgboost_indicator_gpu`입니다. 다만 실행 로그상 XGBoost가 GPU를 인식하지 못해 CPU로 자동 전환되었습니다.

Hold-out test 기준 주요 결과:

- Threshold: `0.16`
- Precision: `0.3827`
- Recall: `0.9787`
- Macro F1: `0.7653`
- PR-AUC: `0.9031`
- False Negative: `8`
- False Positive: `592`
- Cost: `9,920`

오분류 분석 결과는 `reports/error_analysis_summary.md`, 최종 요약은 `reports/final_summary.md`에서 확인할 수 있습니다.
