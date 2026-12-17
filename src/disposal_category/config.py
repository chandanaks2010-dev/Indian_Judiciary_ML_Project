from pathlib import Path

from delay_band.config import RANDOM_STATE as DELAY_RANDOM_STATE
from delay_band.prediction import (
    PREDICTION_CATEGORICAL_FEATURES,
    PREDICTION_FEATURE_COLUMNS,
    PREDICTION_NUMERIC_FEATURES,
)
from shared_features import FORBIDDEN_FEATURES  # noqa: F401  (re-exported for disposal modules)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "ni138_disposal.csv"
MODELS_DIR = PROJECT_ROOT / "models" / "joint"
REPORTS_DIR = PROJECT_ROOT / "reports" / "disposal"

RANDOM_STATE = DELAY_RANDOM_STATE
TARGET_COLUMN = "disp_name_s"
# Placeholder DDL uses for "no disposition recorded" (pending cases); not an outcome.
NO_DISPOSITION_LABEL = "disposition var missing"
# The 15 detailed labels are retained as a secondary outcome view.
MIN_CLASS_ROWS = 1

# Both tasks use the same filing-time feature matrix; case type is excluded.
CATEGORICAL_FEATURES = PREDICTION_CATEGORICAL_FEATURES
NUMERIC_FEATURES = PREDICTION_NUMERIC_FEATURES
FEATURES = PREDICTION_FEATURE_COLUMNS
