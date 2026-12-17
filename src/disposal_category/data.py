import pandas as pd

from .config import DATA_PATH, MIN_CLASS_ROWS, NO_DISPOSITION_LABEL, TARGET_COLUMN
from shared_features import select_shared_cohort


def load_disposal_data(path=DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with scripts/export_ni138_disposal.py "
            "(needs the DDL labeled Parquet and disp_name_key.csv)."
        )
    return pd.read_csv(
        path,
        dtype={"dist_code": str, "court_no": str, "year": str, "disp_name": str},
        parse_dates=["date_of_filing"],
    )


def select_modelling_cohort(data: pd.DataFrame, min_rows: int = MIN_CLASS_ROWS):
    """Keep eligible cases with a recorded disposal and classes with enough rows.

    Returns (cohort, class_counts_before_filter, dropped_rare_labels). Rare labels are
    dropped, never merged into legally different categories.
    """
    shared = select_shared_cohort(data)
    recorded = shared.loc[
        shared[TARGET_COLUMN].notna()
        & shared[TARGET_COLUMN].ne(NO_DISPOSITION_LABEL)
    ]
    counts = recorded[TARGET_COLUMN].value_counts()
    kept = counts[counts >= min_rows].index
    cohort = recorded.loc[recorded[TARGET_COLUMN].isin(kept)].copy()
    return cohort, counts, sorted(counts.index.difference(kept))
