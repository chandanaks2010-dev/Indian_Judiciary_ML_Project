import calendar
from pathlib import Path

import pandas as pd

from .config import BAND_LABELS, CORE_FILING_YEARS

MIN_GROUP_SUPPORT = 100
MIN_BAND_CELL_SUPPORT = 30


def find_missing_artifacts(paths: list[Path]) -> list[Path]:
    return [path for path in paths if not path.is_file()]


def build_safe_aggregate_counts(
    data: pd.DataFrame,
    *,
    min_group_support: int = MIN_GROUP_SUPPORT,
    min_band_cell_support: int = MIN_BAND_CELL_SUPPORT,
) -> pd.DataFrame:
    """Create disclosure-limited aggregate counts for the historical dashboard."""
    required = {"date_of_filing", "dist_code", "district_name", "band"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input data is missing aggregate columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Input data must not be empty")
    if min_group_support < 1 or min_band_cell_support < 1:
        raise ValueError("Support thresholds must be positive integers")
    if "eligible" in data and not data["eligible"].eq(True).all():
        raise ValueError("Aggregate input must contain eligible rows only")
    if data[list(required - {"date_of_filing"})].isna().any().any():
        raise ValueError("Aggregate grouping columns must not contain missing values")

    filing_dates = pd.to_datetime(data["date_of_filing"], errors="coerce")
    if filing_dates.isna().any():
        raise ValueError("Filing dates must be present and parseable")
    unknown_bands = set(data["band"].astype(str)).difference(BAND_LABELS)
    if unknown_bands:
        raise ValueError(f"Aggregate input contains unknown bands: {sorted(unknown_bands)}")

    core_mask = filing_dates.dt.year.isin(CORE_FILING_YEARS)
    frame = pd.DataFrame(
        {
            "dist_code": data.loc[core_mask, "dist_code"].astype(str).to_numpy(),
            "district_name": data.loc[core_mask, "district_name"].astype(str).to_numpy(),
            "filing_year": filing_dates.loc[core_mask].dt.year.to_numpy(dtype=int),
            "filing_month": filing_dates.loc[core_mask].dt.month.to_numpy(dtype=int),
            "band": data.loc[core_mask, "band"].astype(str).to_numpy(),
        },
        index=data.index[core_mask],
    )
    if frame.empty:
        raise ValueError("No eligible rows fall in the configured core filing years")

    dimension_values = {
        "overall": pd.Series("All core years and districts", index=frame.index),
        "district": (
            frame["district_name"] + " (" + frame["dist_code"] + ")"
        ),
        "filing_year": frame["filing_year"].astype(str),
        "filing_month": frame["filing_month"].map(
            lambda month: f"{month:02d} - {calendar.month_name[month]}"
        ),
    }

    rows = []
    for dimension, values in dimension_values.items():
        grouped = (
            pd.DataFrame({"group_value": values, "band": frame["band"]})
            .groupby(["group_value", "band"], sort=True)
            .size()
            .unstack(fill_value=0)
            .reindex(columns=list(BAND_LABELS), fill_value=0)
        )
        for group_value, band_counts in grouped.iterrows():
            total = int(band_counts.sum())
            if total < min_group_support:
                continue
            nonzero_counts = band_counts.loc[band_counts.gt(0)]
            if nonzero_counts.lt(min_band_cell_support).any():
                continue
            rows.extend(
                {
                    "dimension": dimension,
                    "group_value": str(group_value),
                    "band": band,
                    "case_count": int(band_counts[band]),
                    "total_cases": total,
                }
                for band in BAND_LABELS
            )

    if not rows:
        raise ValueError("No aggregate groups meet the configured support thresholds")
    return pd.DataFrame(
        rows,
        columns=("dimension", "group_value", "band", "case_count", "total_cases"),
    )


def build_demo_priors(
    training: pd.DataFrame,
    *,
    min_group_support: int = MIN_GROUP_SUPPORT,
    min_band_cell_support: int = MIN_BAND_CELL_SUPPORT,
) -> dict[str, object]:
    """Build training-only class priors, omitting small district cells."""
    required = {"dist_code", "district_name", "band"}
    missing = required.difference(training.columns)
    if missing:
        raise ValueError(f"Training data is missing prior columns: {sorted(missing)}")
    if training.empty:
        raise ValueError("Training data must not be empty")
    if training[list(required)].isna().any().any():
        raise ValueError("Training prior columns must not contain missing values")
    unknown_bands = set(training["band"].astype(str)).difference(BAND_LABELS)
    if unknown_bands:
        raise ValueError(f"Training data contains unknown bands: {sorted(unknown_bands)}")

    labels = training["band"].astype(str)
    global_prior = labels.value_counts(normalize=True).reindex(
        BAND_LABELS, fill_value=0
    )
    district_priors = {}
    district_names = {}
    for district_code, group in training.groupby("dist_code", sort=True):
        district_code = str(district_code)
        district_names[district_code] = str(group["district_name"].iloc[0])
        counts = group["band"].astype(str).value_counts().reindex(
            BAND_LABELS, fill_value=0
        )
        if len(group) < min_group_support:
            continue
        if counts.loc[counts.gt(0)].lt(min_band_cell_support).any():
            continue
        district_priors[district_code] = (
            (counts / counts.sum()).astype(float).to_dict()
        )

    return {
        "global_prior": global_prior.astype(float).to_dict(),
        "district_priors": district_priors,
        "district_names": district_names,
        "minimum_group_support": min_group_support,
        "minimum_band_cell_support": min_band_cell_support,
    }


def validate_demo_inputs(
    district_code: str,
    filing_year: int,
    filing_month: int,
    *,
    allowed_districts: set[str],
) -> None:
    """Reject demo inputs outside the historical data/model support."""
    if district_code not in allowed_districts:
        raise ValueError("District is not present in the model's training data")
    if filing_year not in CORE_FILING_YEARS:
        raise ValueError(
            f"Historical demo year must be one of {list(CORE_FILING_YEARS)}"
        )
    if filing_month not in range(1, 13):
        raise ValueError("Filing month must be between 1 and 12")
