from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "ni138_disposal.csv"
MODELS_DIR = PROJECT_ROOT / "models" / "disposal"
REPORTS_DIR = PROJECT_ROOT / "reports" / "disposal"

RANDOM_STATE = 42
TARGET_COLUMN = "disp_name_s"
# Placeholder DDL uses for "no disposition recorded" (pending cases); not an outcome.
NO_DISPOSITION_LABEL = "disposition var missing"
# Labels with fewer eligible rows are dropped (not merged): too rare to learn or evaluate.
MIN_CLASS_ROWS = 500

# Prediction cutoff: the moment of filing. Only attributes known at filing are used.
CATEGORICAL_FEATURES = ("dist_code", "court_no", "judge_position", "type_name_s", "filing_month")
NUMERIC_FEATURES = ("filing_year",)
FEATURES = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)

# Columns that reveal or follow the outcome; must never become model inputs.
FORBIDDEN_FEATURES = (
    "disp_name", "disp_name_s", "date_of_decision", "delay_days", "band",
    "purpose_name", "date_first_list", "date_last_list", "date_next_list", "cino",
)

# Chronological protocol (filing years): fit <=2014 / validate 2015 to select,
# refit <=2015 / test 2016 for the reported holdout.
TRAIN_END_YEAR = 2014
VALIDATION_YEAR = 2015
TEST_YEAR = 2016
RANDOM_TEST_SIZE = 0.2
