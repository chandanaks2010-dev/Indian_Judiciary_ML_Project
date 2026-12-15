from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import (
    CORE_FILING_YEARS,
    RANDOM_STATE,
    TEST_YEAR,
    TRAINING_YEARS,
    VALIDATION_YEAR,
)


@dataclass(frozen=True)
class TemporalIndices:
    train: pd.Index
    validation: pd.Index
    test: pd.Index


@dataclass(frozen=True)
class GroupIndices:
    train: pd.Index
    test: pd.Index
    train_groups: tuple[str, ...]
    test_groups: tuple[str, ...]


def chronological_split(
    data: pd.DataFrame,
    *,
    train_years: tuple[int, ...] = TRAINING_YEARS,
    validation_year: int = VALIDATION_YEAR,
    test_year: int = TEST_YEAR,
) -> TemporalIndices:
    """Split eligible core-period rows by filing year without reading target labels."""
    required = {"date_of_filing"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input data is missing required split columns: {sorted(missing)}")
    if not data.index.is_unique:
        raise ValueError("Input index must be unique so split indices identify rows unambiguously")
    if "eligible" in data and not data["eligible"].eq(True).all():
        raise ValueError("Chronological split requires eligible rows only")
    if not train_years or tuple(sorted(set(train_years))) != train_years:
        raise ValueError("Training years must be unique and in ascending order")
    if train_years[-1] >= validation_year or validation_year >= test_year:
        raise ValueError("Training, validation, and test years must be strictly chronological")

    filing_dates = pd.to_datetime(data["date_of_filing"], errors="coerce")
    if filing_dates.isna().any():
        raise ValueError("Filing dates must be present and parseable to split rows")
    years = filing_dates.dt.year
    expected_years = {*train_years, validation_year, test_year}
    unexpected_years = set(years.unique()).difference(expected_years)
    if unexpected_years:
        raise ValueError(
            "Input must contain only configured core filing years; "
            f"unexpected years: {sorted(unexpected_years)}"
        )

    train = data.index[years.isin(train_years)]
    validation = data.index[years.eq(validation_year)]
    test = data.index[years.eq(test_year)]
    if any(len(indices) == 0 for indices in (train, validation, test)):
        raise ValueError("Train, validation, and test partitions must all be non-empty")
    if train.intersection(validation).size or train.intersection(test).size or validation.intersection(test).size:
        raise ValueError("Temporal partitions must not overlap")

    return TemporalIndices(train=train, validation=validation, test=test)


def expanding_quarter_splits(
    data: pd.DataFrame,
    *,
    date_column: str = "date_of_filing",
    min_training_quarters: int = 3,
    validation_quarters: tuple[str, ...] | None = None,
    allowed_years: tuple[int, ...] = TRAINING_YEARS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build expanding quarter folds using only the explicitly allowed years."""
    if date_column not in data.columns:
        raise ValueError(f"Input data is missing date column: {date_column}")
    if data.empty:
        raise ValueError("Input data must not be empty")
    if isinstance(min_training_quarters, bool) or min_training_quarters < 1:
        raise ValueError("min_training_quarters must be a positive integer")
    if not allowed_years or tuple(sorted(set(allowed_years))) != allowed_years:
        raise ValueError("allowed_years must be non-empty, unique, and ascending")
    if not data.index.is_unique:
        raise ValueError("Input index must be unique so folds identify rows unambiguously")

    filing_dates = pd.to_datetime(data[date_column], errors="coerce")
    if filing_dates.isna().any():
        raise ValueError("Filing dates must be present and parseable to build folds")
    years = set(filing_dates.dt.year.unique())
    unexpected_years = years.difference(allowed_years)
    if unexpected_years:
        raise ValueError(
            "Expanding folds may use allowed years only; "
            f"unexpected years: {sorted(unexpected_years)}"
        )

    quarters = filing_dates.dt.to_period("Q")
    available_quarters = tuple(sorted(quarters.unique()))
    if validation_quarters is None:
        if len(available_quarters) <= min_training_quarters:
            raise ValueError("Input must include quarters after the minimum training window")
        selected_quarters = available_quarters[min_training_quarters:]
    else:
        selected_quarters = tuple(
            pd.Period(quarter, freq="Q") for quarter in validation_quarters
        )
        if not selected_quarters:
            raise ValueError("At least one validation quarter is required")
        if tuple(sorted(set(selected_quarters))) != selected_quarters:
            raise ValueError("Validation quarters must be unique and chronological")
        if any(quarter not in available_quarters for quarter in selected_quarters):
            raise ValueError("Every validation quarter must be present in the input data")
        if any(
            available_quarters.index(quarter) < min_training_quarters
            for quarter in selected_quarters
        ):
            raise ValueError("Each validation quarter must follow the minimum training window")

    splits = []
    for quarter in selected_quarters:
        train_positions = np.flatnonzero(np.asarray(quarters < quarter))
        validation_positions = np.flatnonzero(np.asarray(quarters == quarter))
        if train_positions.size == 0 or validation_positions.size == 0:
            raise ValueError(f"Quarter {quarter} produced an empty fold partition")
        if filing_dates.iloc[train_positions].max() >= filing_dates.iloc[validation_positions].min():
            raise RuntimeError(f"Quarter {quarter} is not strictly after its training data")
        splits.append((train_positions, validation_positions))
    return splits


def held_out_group_split(
    data: pd.DataFrame,
    *,
    group_column: str = "dist_code",
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> GroupIndices:
    """Hold out complete districts; the default test size is 20% of unique districts."""
    if group_column not in data.columns:
        raise ValueError(f"Input data is missing group column: {group_column}")
    if not data.index.is_unique:
        raise ValueError("Input index must be unique so split indices identify rows unambiguously")
    if data[group_column].isna().any():
        raise ValueError(f"Group column contains missing values: {group_column}")
    if data[group_column].nunique() < 2:
        raise ValueError("At least two distinct groups are required")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if "eligible" in data and not data["eligible"].eq(True).all():
        raise ValueError("Held-out group split requires eligible rows only")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_positions, test_positions = next(
        splitter.split(data, groups=data[group_column])
    )
    train = data.index.take(train_positions)
    test = data.index.take(test_positions)
    train_groups = tuple(sorted(data.loc[train, group_column].astype(str).unique()))
    test_groups = tuple(sorted(data.loc[test, group_column].astype(str).unique()))

    if set(train_groups).intersection(test_groups):
        raise RuntimeError("Held-out groups leaked across train and test partitions")

    return GroupIndices(
        train=train,
        test=test,
        train_groups=train_groups,
        test_groups=test_groups,
    )


def core_cohort(data: pd.DataFrame) -> pd.DataFrame:
    """Return eligible rows in the configured 2013-2016 core period."""
    if "date_of_filing" not in data.columns:
        raise ValueError("Input data is missing date_of_filing")
    if "eligible" in data and not data["eligible"].eq(True).all():
        raise ValueError("Core cohort requires eligible rows only")
    filing_dates = pd.to_datetime(data["date_of_filing"], errors="coerce")
    if filing_dates.isna().any():
        raise ValueError("Filing dates must be present and parseable to build the core cohort")
    return data.loc[filing_dates.dt.year.isin(CORE_FILING_YEARS)].copy()
