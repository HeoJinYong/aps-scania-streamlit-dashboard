from pathlib import Path

import nbformat as nbf


NOTEBOOKS = {
    "01_eda.ipynb": [
        (
            "markdown",
            "# 01 EDA\n"
            "APS Scania 데이터의 라벨 불균형, 결측 패턴, 단일 변수 분류력, "
            "train/test 안정성을 확인합니다.",
        ),
        (
            "code",
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.append(str(Path.cwd() / 'src'))\n\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "from config import TRAIN_FILE, TEST_FILE\n"
            "from data_preprocessing import load_aps_csv, split_features_target, label_missing_gap_columns",
        ),
        (
            "code",
            "train = load_aps_csv(str(TRAIN_FILE))\n"
            "test = load_aps_csv(str(TEST_FILE))\n"
            "X_train, y_train = split_features_target(train)\n"
            "X_test, y_test = split_features_target(test)\n"
            "train.shape, test.shape",
        ),
        (
            "code",
            "pd.DataFrame({\n"
            "    'train': y_train.value_counts().sort_index(),\n"
            "    'test': y_test.value_counts().sort_index(),\n"
            "}).rename(index={0: 'neg', 1: 'pos'})",
        ),
        (
            "code",
            "majority_accuracy = (y_train == 0).mean()\n"
            "print(f'Majority negative baseline accuracy: {majority_accuracy:.4%}')",
        ),
        (
            "code",
            "missing_by_label = pd.DataFrame({\n"
            "    'neg_missing_rate': X_train[y_train == 0].isna().mean(),\n"
            "    'pos_missing_rate': X_train[y_train == 1].isna().mean(),\n"
            "})\n"
            "missing_by_label['abs_gap'] = (\n"
            "    missing_by_label['pos_missing_rate'] - missing_by_label['neg_missing_rate']\n"
            ").abs()\n"
            "missing_by_label.sort_values('abs_gap', ascending=False).head(20)",
        ),
        (
            "code",
            "indicator_candidates = label_missing_gap_columns(\n"
            "    X_train, y_train, min_gap=0.10, min_missing_rate=0.01\n"
            ")\n"
            "len(indicator_candidates), indicator_candidates[:20]",
        ),
    ],
    "02_preprocessing_modeling.ipynb": [
        (
            "markdown",
            "# 02 Preprocessing and Modeling\n"
            "5-fold Stratified CV와 OOF prediction으로 baseline부터 boosting 모델까지 비교합니다.",
        ),
        (
            "code",
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.append(str(Path.cwd() / 'src'))\n\n"
            "from train import get_phase1_experiments, run_cv\n"
            "from config import TRAIN_FILE\n"
            "from data_preprocessing import load_aps_csv, split_features_target",
        ),
        (
            "code",
            "train = load_aps_csv(str(TRAIN_FILE))\n"
            "X, y = split_features_target(train)\n"
            "experiments = get_phase1_experiments()\n"
            "[e.name for e in experiments]",
        ),
        (
            "code",
            "# Smoke test example: run only the first lightweight experiment in notebook.\n"
            "# result, oof = run_cv(experiments[0], X, y)\n"
            "# result['oof_metrics']",
        ),
        (
            "markdown",
            "전체 phase 1 실험은 터미널에서 `python src/train.py --phase phase1`로 실행합니다.",
        ),
    ],
    "03_error_analysis.ipynb": [
        (
            "markdown",
            "# 03 Error Analysis\n"
            "최종 모델의 False Negative/False Positive 케이스와 threshold 영향을 분석합니다.",
        ),
        (
            "code",
            "from pathlib import Path\n"
            "import pandas as pd\n\n"
            "metrics_dir = Path('reports/metrics')\n"
            "leaderboard_path = metrics_dir / 'leaderboard_phase1.csv'\n"
            "leaderboard = pd.read_csv(leaderboard_path) if leaderboard_path.exists() else pd.DataFrame()\n"
            "leaderboard.head()",
        ),
        (
            "code",
            "# TODO: 최종 모델과 hold-out 예측 결과를 로드한 뒤 False Negative/False Positive 케이스를 비교합니다.",
        ),
        (
            "code",
            "# TODO: SHAP은 최종 모델 1개와 샘플 데이터에 제한해 계산합니다.",
        ),
    ],
}


def main() -> None:
    Path("notebooks").mkdir(exist_ok=True)
    for filename, cells in NOTEBOOKS.items():
        notebook = nbf.v4.new_notebook()
        notebook["cells"] = [
            nbf.v4.new_markdown_cell(text) if kind == "markdown" else nbf.v4.new_code_cell(text)
            for kind, text in cells
        ]
        nbf.write(notebook, Path("notebooks") / filename)
        print(f"wrote notebooks/{filename}")


if __name__ == "__main__":
    main()
