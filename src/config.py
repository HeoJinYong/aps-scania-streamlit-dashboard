from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

TRAIN_FILE = DATA_RAW_DIR / "aps_failure_training_set.csv"
TEST_FILE = DATA_RAW_DIR / "aps_failure_test_set.csv"
DESCRIPTION_FILE = DATA_RAW_DIR / "aps_failure_description.txt"

RANDOM_STATE = 42
N_SPLITS = 5
POS_LABEL = "pos"
NEG_LABEL = "neg"
