"""Landmark (early-stage) features: predict delay for cases still pending N days after filing.

Only information fixed by the landmark date is used: the first-listing date when it falls on or
before the landmark, and court activity in months strictly before the landmark month. Snapshot
fields recorded at extraction time (last/next listing date, current purpose) are never used.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .config import BAND_LABELS, RANDOM_STATE
from .prediction import (
    PREDICTION_CATEGORICAL_FEATURES,
    PREDICTION_FEATURE_COLUMNS,
    PREDICTION_NUMERIC_FEATURES,
    build_prediction_features,
    likely_band_range,
    median_band,
    merged_band_probabilities,
    most_likely_band,
)

LANDMARK_DAYS = 90
FIRST_LISTING_FEATURES = ("listed_by_landmark", "days_to_first_listing")
WORKLOAD_FEATURES = tuple(
    column
    for column in PREDICTION_NUMERIC_FEATURES
    if column not in {"filing_month", "filing_year"}
)
LANDMARK_WORKLOAD_FEATURES = tuple(f"{column}_at_landmark" for column in WORKLOAD_FEATURES)
SNAPSHOT_FIELDS = frozenset({"date_last_list", "date_next_list", "purpose_name"})
B_LANDMARK_CANDIDATE = "B_plus_first_listing"
C_LANDMARK_CANDIDATE = "C_plus_landmark_workload"
LANDMARK_CANDIDATE_FEATURES = {
    B_LANDMARK_CANDIDATE: (*PREDICTION_FEATURE_COLUMNS, *FIRST_LISTING_FEATURES),
    C_LANDMARK_CANDIDATE: (
        *PREDICTION_FEATURE_COLUMNS,
        *FIRST_LISTING_FEATURES,
        *LANDMARK_WORKLOAD_FEATURES,
    ),
}


def _validate_landmark_days(landmark_days: int) -> None:
    if isinstance(landmark_days, bool) or not isinstance(landmark_days, int) or landmark_days < 1:
        raise ValueError("landmark_days must be a positive integer")


def pending_at_landmark(data: pd.DataFrame, *, landmark_days: int = LANDMARK_DAYS) -> pd.Series:
    """True for cases with no valid decision on or before filing + landmark_days."""
    _validate_landmark_days(landmark_days)
    filing = pd.to_datetime(data["date_of_filing"], errors="coerce")
    if filing.isna().any():
        raise ValueError("Filing dates must be present and parseable")
    decision = pd.to_datetime(data["date_of_decision"], errors="coerce")
    decided_by_landmark = (
        decision.notna()
        & decision.ge(filing)
        & decision.le(filing + pd.Timedelta(days=landmark_days))
    )
    return ~decided_by_landmark


def first_listing_features(
    date_of_filing: pd.Series,
    date_first_list: pd.Series,
    *,
    landmark_days: int = LANDMARK_DAYS,
) -> pd.DataFrame:
    """Encode only what is known at the landmark about the first listing.

    A first listing after the landmark is reported as "not yet listed"; a listing dated before
    filing is a data error and is left missing rather than guessed.
    """
    _validate_landmark_days(landmark_days)
    filing = pd.to_datetime(date_of_filing, errors="coerce")
    first = pd.to_datetime(date_first_list, errors="coerce")
    gap = (first - filing).dt.days
    invalid = gap.lt(0)
    listed = gap.between(0, landmark_days)
    listed_flag = listed.astype(float).mask(invalid)
    return pd.DataFrame(
        {
            "listed_by_landmark": listed_flag,
            "days_to_first_listing": gap.where(listed).astype(float),
        },
        index=date_of_filing.index,
    )


def landmark_workload_features(
    data: pd.DataFrame,
    activity: pd.DataFrame,
    *,
    landmark_days: int = LANDMARK_DAYS,
) -> pd.DataFrame:
    """Court and district activity in the months strictly before the landmark month."""
    _validate_landmark_days(landmark_days)
    shifted = data.loc[:, ["dist_code", "court_no", "judge_position"]].copy()
    shifted["date_of_filing"] = pd.to_datetime(data["date_of_filing"]) + pd.Timedelta(
        days=landmark_days
    )
    workload = build_prediction_features(shifted, activity).loc[:, list(WORKLOAD_FEATURES)]
    return workload.rename(columns=lambda column: f"{column}_at_landmark")


def build_landmark_features(
    data: pd.DataFrame,
    activity: pd.DataFrame,
    filing_features: pd.DataFrame,
    *,
    landmark_days: int = LANDMARK_DAYS,
    include_workload: bool = True,
) -> pd.DataFrame:
    """Append landmark-time columns to the shared filing-time feature matrix."""
    used_snapshots = SNAPSHOT_FIELDS.intersection(filing_features.columns)
    if used_snapshots:
        raise ValueError(f"Snapshot fields are not landmark-safe: {sorted(used_snapshots)}")
    if "date_first_list" not in data:
        raise ValueError("Input data is missing date_first_list")
    parts = [
        filing_features.loc[:, list(PREDICTION_FEATURE_COLUMNS)],
        first_listing_features(
            data["date_of_filing"], data["date_first_list"], landmark_days=landmark_days
        ),
    ]
    if include_workload:
        parts.append(landmark_workload_features(data, activity, landmark_days=landmark_days))
    return pd.concat(parts, axis=1)


def predict_landmark_delay(
    model: Pipeline,
    data: pd.DataFrame,
    activity: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
    landmark_days: int = LANDMARK_DAYS,
    decoding: str = "median",
) -> dict[str, object]:
    """Predict one pending case using only features available at its landmark."""
    if decoding not in {"median", "most_likely"}:
        raise ValueError("decoding must be 'median' or 'most_likely'")
    filing_features = build_prediction_features(data, activity)
    features = build_landmark_features(
        data, activity, filing_features, landmark_days=landmark_days
    )
    probabilities = model.predict_proba(features.loc[:, list(feature_columns)])[0]
    classes = [str(label) for label in model.named_steps["classifier"].classes_]
    aligned = pd.Series(probabilities, index=classes).reindex(BAND_LABELS, fill_value=0.0)
    low, high = likely_band_range(aligned.to_numpy())
    median_prediction = str(median_band(aligned.to_numpy()[None, :])[0])
    most_likely_prediction = str(most_likely_band(aligned.to_numpy()[None, :])[0])
    selected_prediction = (
        most_likely_prediction if decoding == "most_likely" else median_prediction
    )
    secondary_prediction = (
        median_prediction if decoding == "most_likely" else most_likely_prediction
    )
    return {
        "probabilities": aligned,
        "predicted_band": median_prediction,
        "most_likely_band": most_likely_prediction,
        "selected_band": selected_prediction,
        "secondary_band": secondary_prediction,
        "likely_range": (low, high),
        "merged_band_probabilities": merged_band_probabilities(aligned.to_numpy()[None, :]),
        "long_delay_probability": float(aligned.loc[list(BAND_LABELS[2:])].sum()),
        "features": filing_features.iloc[0].to_dict(),
    }


def build_landmark_pipeline(
    feature_columns: tuple[str, ...],
    *,
    random_state: int = RANDOM_STATE,
    class_weight: str | None = "balanced",
    model_params: dict[str, object] | None = None,
) -> Pipeline:
    """Gradient boosting over any mix of shared categorical and numeric columns."""
    if len(set(feature_columns)) != len(feature_columns) or not feature_columns:
        raise ValueError("feature_columns must be non-empty and unique")
    categorical = [c for c in PREDICTION_CATEGORICAL_FEATURES if c in feature_columns]
    numeric = [c for c in feature_columns if c not in PREDICTION_CATEGORICAL_FEATURES]
    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                categorical,
            ),
            ("numeric", "passthrough", numeric),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
    parameters = {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "early_stopping": False,
        "class_weight": class_weight,
        "random_state": random_state,
    } | dict(model_params or {})
    classifier = HistGradientBoostingClassifier(
        categorical_features=list(range(len(categorical))),
        **parameters,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])
