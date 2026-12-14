from pathlib import Path

import pandas as pd

from .config import (
    BAND_LABELS,
    CORE_FILING_YEARS,
    DATA_PATH,
    TRANSFER_CATEGORIES,
    TRANSFER_DATA_PATH,
)

STRING_COLUMNS = (
    "ddl_case_id",
    "dist_code",
    "district_name",
    "court_no",
    "judge_position",
    "type_name",
    "type_name_s",
    "band",
)
DATE_COLUMNS = ("date_of_filing", "date_of_decision")
TRANSFER_REQUIRED_COLUMNS = {
    "category",
    "dist_code",
    "type_name_s",
    "date_of_filing",
    "band",
}


def load_dataset(
    path: str | Path = DATA_PATH,
    *,
    eligible_only: bool = True,
) -> pd.DataFrame:
    """Load the project CSV with stable identifier types, optionally filtering labels."""
    df = pd.read_csv(
        path,
        dtype={column: "string" for column in STRING_COLUMNS},
        parse_dates=list(DATE_COLUMNS),
    )
    required = {*STRING_COLUMNS, *DATE_COLUMNS, "eligible"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df["eligible"].isna().any():
        raise ValueError("Dataset contains missing values in the eligible column")

    if eligible_only:
        return df.loc[df["eligible"]].copy()
    return df


def load_transfer_dataset(path: str | Path = TRANSFER_DATA_PATH) -> pd.DataFrame:
    """Load the anonymized, eligible transfer cohort for aggregate-only evaluation."""
    df = pd.read_csv(
        path,
        dtype={
            "category": "string",
            "dist_code": "string",
            "type_name_s": "string",
            "band": "string",
        },
        parse_dates=["date_of_filing"],
    )
    missing = TRANSFER_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Transfer dataset is missing required columns: {sorted(missing)}")
    unexpected = set(df.columns).difference(TRANSFER_REQUIRED_COLUMNS)
    if unexpected:
        raise ValueError(f"Transfer dataset contains unsupported columns: {sorted(unexpected)}")
    if df[list(TRANSFER_REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Transfer dataset contains missing required values")
    if not df["category"].isin(TRANSFER_CATEGORIES).all():
        raise ValueError("Transfer dataset contains an unsupported case category")
    if not df["band"].isin(BAND_LABELS).all():
        raise ValueError("Transfer dataset contains an unsupported delay band")
    if not df["date_of_filing"].dt.year.isin(CORE_FILING_YEARS).all():
        raise ValueError("Transfer dataset includes filings outside the 2013-2016 core period")

    return df
