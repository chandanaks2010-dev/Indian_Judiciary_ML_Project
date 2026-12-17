"""Shared filing-time cohort and feature construction for both model tasks."""
import re

import pandas as pd

from delay_band.prediction import (
    PREDICTION_FEATURE_COLUMNS,
    build_prediction_features,
    monthly_activity_table,
)

CORE_FILING_YEARS = (2013, 2014, 2015, 2016)
EXCLUDED_CASE_TYPES = frozenset({"mvc", "gwc", "gandwc", "os", "ex", "crla", "crlmisc", "cr", "cmc"})

DISPOSAL_GROUPS = {
    "Verdict": frozenset({"acquitted", "convicted"}),
    "Settled": frozenset({"compromise", "referred to lok adalat", "settled", "withdrawn"}),
    "Ended early": frozenset({"closed", "dismissed", "procedural", "reject"}),
    "Moved elsewhere": frozenset({"committed", "transferred"}),
    "Other": frozenset({"allowed", "disposed-otherwise", "other"}),
}
DISPOSAL_GROUP_LABELS = tuple(DISPOSAL_GROUPS)
DISPOSAL_GROUP_OF = {
    label: group
    for group, labels in DISPOSAL_GROUPS.items()
    for label in labels
}
EXCLUDED_DISPOSAL_LABELS = frozenset({
    "abated", "disposed", "compounded", "plea bargaining", "probation",
    "decided", "converted", "ex-parte", "plead guilty", "judgement",
    "bail refused", "partly decreed", "died", "quash", "fine", "remanded",
    "258 crpc",
})
FORBIDDEN_FEATURES = frozenset({
    "disp_name",
    "disp_name_s",
    "date_of_decision",
    "delay_days",
    "band",
    "purpose_name",
    "date_first_list",
    "date_last_list",
    "date_next_list",
    "cino",
    "type_name_s",
})


def _normalise_case_type(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def select_shared_cohort(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the same mature, valid, correctly tagged s.138 filing cohort for both tasks."""
    required = {"date_of_filing", "eligible", "bad_decision_date", "type_name_s"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input data is missing cohort columns: {sorted(missing)}")
    filing_dates = pd.to_datetime(data["date_of_filing"], errors="coerce")
    if filing_dates.isna().any():
        raise ValueError("Filing dates must be present and parseable")
    if data["eligible"].isna().any() or data["bad_decision_date"].isna().any():
        raise ValueError("Eligibility and decision-date flags must not be missing")
    excluded = data["type_name_s"].map(_normalise_case_type).isin(EXCLUDED_CASE_TYPES)
    keep = (
        data["eligible"].astype(bool)
        & ~data["bad_decision_date"].astype(bool)
        & filing_dates.dt.year.isin(CORE_FILING_YEARS)
        & ~excluded
    )
    return data.loc[keep].copy()


def build_shared_feature_frame(
    data: pd.DataFrame,
    activity: pd.DataFrame,
) -> pd.DataFrame:
    """Build the same filing-time, month-strict feature matrix for either target."""
    features = build_prediction_features(data, activity)
    if tuple(features.columns) != PREDICTION_FEATURE_COLUMNS:
        raise RuntimeError("Shared feature columns do not match the configured feature list")
    if FORBIDDEN_FEATURES.intersection(features.columns):
        raise RuntimeError("Shared features include a forbidden post-filing field")
    return features


def build_shared_activity(data: pd.DataFrame) -> pd.DataFrame:
    """Build full-history activity; each case's feature builder applies strict month cutoffs."""
    return monthly_activity_table(data)
