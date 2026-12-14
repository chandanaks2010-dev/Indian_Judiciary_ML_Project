from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "ni138_karnataka.csv"
TRANSFER_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "transfer_evaluation.csv"
RANDOM_STATE = 42
BAND_LABELS = ("1: <=1y", "2: 1-2y", "3: 2-3y", "4: >3y")
CORE_FILING_YEARS = (2013, 2014, 2015, 2016)
TRAINING_YEARS = (2013, 2014)
VALIDATION_YEAR = 2015
TEST_YEAR = 2016
TRANSFER_CATEGORIES = ("IPC s.302", "IPC s.498A")
