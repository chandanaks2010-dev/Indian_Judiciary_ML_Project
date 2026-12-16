"""Filing-time delay-band prediction model with court and workload features."""
from functools import partial

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .config import BAND_LABELS, RANDOM_STATE
from .labels import OBSERVATION_CUTOFF
from .models import CumulativeOrdinalClassifier

PREDICTION_CATEGORICAL_FEATURES = ("dist_code", "court", "judge_position")
PREDICTION_NUMERIC_FEATURES = (
    "filing_month",
    "filing_year",
    "district_filings_prev_12m",
    "court_filings_prev_12m",
    "district_decisions_prev_12m",
    "court_decisions_prev_12m",
    "district_pending_at_filing",
    "court_pending_at_filing",
    "district_1y_disposal_rate",
    "court_1y_disposal_rate",
)
PREDICTION_FEATURE_COLUMNS = (
    *PREDICTION_CATEGORICAL_FEATURES,
    *PREDICTION_NUMERIC_FEATURES,
)
WORKLOAD_WINDOW_MONTHS = 12
DISPOSAL_RATE_WINDOW_MONTHS = 12
DISPOSAL_RATE_START_LAG = 13
COURT_RATE_SHRINKAGE = 20
MISSING_CATEGORY = "__missing__"
OVERALL_KEY = "__all__"


def court_key(dist_code: pd.Series, court_no: pd.Series) -> pd.Series:
    """Court numbers are only unique within a district."""
    return (
        dist_code.astype("string").fillna(MISSING_CATEGORY)
        + "-"
        + court_no.astype("string").fillna(MISSING_CATEGORY)
    ).astype(object)


def monthly_activity_table(
    data: pd.DataFrame,
    *,
    cutoff: pd.Timestamp = OBSERVATION_CUTOFF,
) -> pd.DataFrame:
    """Count filings and valid decisions per month for districts, courts, and overall."""
    required = {"dist_code", "court_no", "date_of_filing", "date_of_decision"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input data is missing activity columns: {sorted(missing)}")
    filing_dates = pd.to_datetime(data["date_of_filing"], errors="coerce")
    if filing_dates.isna().any():
        raise ValueError("Filing dates must be present and parseable")
    decision_dates = pd.to_datetime(data["date_of_decision"], errors="coerce")
    observation_cutoff = pd.Timestamp(cutoff)
    valid_decisions = (
        decision_dates.notna()
        & decision_dates.ge(filing_dates)
        & decision_dates.le(observation_cutoff)
    )
    decided_within_year = (
        valid_decisions
        & ((decision_dates - filing_dates).dt.days <= 365)
    )

    frames = []
    for level, keys in (
        ("district", data["dist_code"].astype("string").fillna(MISSING_CATEGORY).astype(object)),
        ("court", court_key(data["dist_code"], data["court_no"])),
        ("overall", pd.Series(OVERALL_KEY, index=data.index, dtype=object)),
    ):
        activity = {}
        for column, mask, event_dates in (
            ("filings", pd.Series(True, index=data.index), filing_dates),
            ("decisions", valid_decisions, decision_dates),
            ("decided_within_1y", decided_within_year, filing_dates),
        ):
            events = pd.DataFrame(
                {
                    "key": keys.loc[mask].to_numpy(),
                    "month": event_dates.loc[mask].dt.to_period("M").astype(str).to_numpy(),
                }
            )
            activity[column] = (
                events.groupby(["key", "month"], sort=True)
                .size()
                .rename(column)
            )
        counts = pd.concat(activity.values(), axis=1).fillna(0).astype("int64").reset_index()
        counts.insert(0, "level", level)
        frames.append(counts)
    return pd.concat(frames, ignore_index=True)


def monthly_filing_counts(data: pd.DataFrame) -> pd.DataFrame:
    """Compatibility alias returning the richer activity table used by old notebooks."""
    return monthly_activity_table(data)


def _activity_sum(
    counts: pd.DataFrame,
    level: str,
    keys: pd.Series,
    filing_dates: pd.Series,
    measure: str,
    *,
    first_lag: int,
    last_lag: int,
) -> pd.Series:
    """Sum a monthly activity measure over a lag window before each filing month."""
    if first_lag < 1 or last_lag < first_lag:
        raise ValueError("Activity lag window must use positive, ascending lags")
    if measure not in {"filings", "decisions", "decided_within_1y"}:
        raise ValueError(f"Unsupported activity measure: {measure}")
    selected = counts.loc[counts["level"].eq(level)]
    lookup = pd.Series(
        selected[measure].to_numpy(),
        index=pd.MultiIndex.from_arrays(
            [selected["key"].to_numpy(), pd.PeriodIndex(selected["month"], freq="M")]
        ),
    )
    filing_months = pd.to_datetime(filing_dates).dt.to_period("M")
    total = np.zeros(len(keys), dtype=float)
    for lag in range(first_lag, last_lag + 1):
        index = pd.MultiIndex.from_arrays(
            [keys.to_numpy(), pd.PeriodIndex(filing_months - lag, freq="M")]
        )
        total += lookup.reindex(index, fill_value=0).to_numpy(dtype=float)
    return pd.Series(total, index=keys.index)


def _previous_months_measure(
    counts: pd.DataFrame,
    level: str,
    keys: pd.Series,
    filing_dates: pd.Series,
    measure: str,
    window_months: int,
) -> pd.Series:
    return _activity_sum(
        counts,
        level,
        keys,
        filing_dates,
        measure,
        first_lag=1,
        last_lag=window_months,
    )


def previous_months_filings(
    counts: pd.DataFrame,
    level: str,
    keys: pd.Series,
    filing_dates: pd.Series,
    *,
    window_months: int = WORKLOAD_WINDOW_MONTHS,
) -> pd.Series:
    """Sum filings in the full calendar months before each filing month."""
    return _previous_months_measure(
        counts, level, keys, filing_dates, "filings", window_months
    )


def _pending_at_filing(
    counts: pd.DataFrame,
    level: str,
    keys: pd.Series,
    filing_dates: pd.Series,
) -> pd.Series:
    """Return all earlier filings minus all earlier valid decisions."""
    history_months = pd.PeriodIndex(counts["month"], freq="M")
    filing_months = pd.to_datetime(filing_dates).dt.to_period("M")
    max_lag = max(0, int((filing_months.max() - history_months.min()).n))
    filings = _activity_sum(
        counts,
        level,
        keys,
        filing_dates,
        "filings",
        first_lag=1,
        last_lag=max(1, max_lag),
    )
    decisions = _activity_sum(
        counts,
        level,
        keys,
        filing_dates,
        "decisions",
        first_lag=1,
        last_lag=max(1, max_lag),
    )
    return filings - decisions


def _one_year_disposal_rate(
    counts: pd.DataFrame,
    district_keys: pd.Series,
    court_keys: pd.Series,
    filing_dates: pd.Series,
    *,
    shrinkage: int = COURT_RATE_SHRINKAGE,
) -> tuple[pd.Series, pd.Series]:
    if isinstance(shrinkage, bool) or not isinstance(shrinkage, int) or shrinkage < 1:
        raise ValueError("shrinkage must be a positive integer")

    def cohort_measure(level: str, keys: pd.Series, measure: str) -> pd.Series:
        return _activity_sum(
            counts,
            level,
            keys,
            filing_dates,
            measure,
            first_lag=DISPOSAL_RATE_START_LAG,
            last_lag=DISPOSAL_RATE_START_LAG + DISPOSAL_RATE_WINDOW_MONTHS - 1,
        )

    overall_keys = pd.Series(OVERALL_KEY, index=filing_dates.index, dtype=object)
    overall_denominator = cohort_measure("overall", overall_keys, "filings")
    overall_numerator = cohort_measure("overall", overall_keys, "decided_within_1y")
    overall_rate = overall_numerator.div(overall_denominator.where(overall_denominator.ne(0)))
    overall_rate = overall_rate.fillna(0.5)

    district_denominator = cohort_measure("district", district_keys, "filings")
    district_numerator = cohort_measure("district", district_keys, "decided_within_1y")
    district_rate = (
        district_numerator + shrinkage * overall_rate
    ) / (district_denominator + shrinkage)

    court_denominator = cohort_measure("court", court_keys, "filings")
    court_numerator = cohort_measure("court", court_keys, "decided_within_1y")
    court_rate = (
        court_numerator + shrinkage * district_rate
    ) / (court_denominator + shrinkage)
    return district_rate, court_rate


def build_prediction_features(data: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Derive filing-time features using only activity from strictly earlier months."""
    required = {"dist_code", "court_no", "judge_position", "date_of_filing"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input data is missing prediction columns: {sorted(missing)}")
    filing_dates = pd.to_datetime(data["date_of_filing"], errors="coerce")
    if filing_dates.isna().any():
        raise ValueError("Filing dates must be present and parseable")

    district = data["dist_code"].astype("string").fillna(MISSING_CATEGORY).astype(object)
    court = court_key(data["dist_code"], data["court_no"])
    district_disposal_rate, court_disposal_rate = _one_year_disposal_rate(
        counts,
        district,
        court,
        filing_dates,
    )
    features = pd.DataFrame(
        {
            "dist_code": district,
            "court": court,
            "judge_position": (
                data["judge_position"].astype("string").fillna(MISSING_CATEGORY).astype(object)
            ),
            "filing_month": filing_dates.dt.month.astype(float),
            "filing_year": filing_dates.dt.year.astype(float),
            "district_filings_prev_12m": previous_months_filings(
                counts, "district", district, filing_dates
            ),
            "court_filings_prev_12m": previous_months_filings(
                counts, "court", court, filing_dates
            ),
            "district_decisions_prev_12m": _previous_months_measure(
                counts, "district", district, filing_dates, "decisions", WORKLOAD_WINDOW_MONTHS
            ),
            "court_decisions_prev_12m": _previous_months_measure(
                counts, "court", court, filing_dates, "decisions", WORKLOAD_WINDOW_MONTHS
            ),
            "district_pending_at_filing": _pending_at_filing(
                counts, "district", district, filing_dates
            ),
            "court_pending_at_filing": _pending_at_filing(counts, "court", court, filing_dates),
            "district_1y_disposal_rate": district_disposal_rate,
            "court_1y_disposal_rate": court_disposal_rate,
        },
        index=data.index,
    )
    return features.loc[:, list(PREDICTION_FEATURE_COLUMNS)]


def build_prediction_preprocessor(
    feature_columns: tuple[str, ...] | None = None,
) -> ColumnTransformer:
    selected_columns = tuple(
        PREDICTION_FEATURE_COLUMNS if feature_columns is None else feature_columns
    )
    unknown_columns = set(selected_columns).difference(PREDICTION_FEATURE_COLUMNS)
    if unknown_columns:
        raise ValueError(f"Unknown prediction features: {sorted(unknown_columns)}")
    if len(set(selected_columns)) != len(selected_columns) or not selected_columns:
        raise ValueError("feature_columns must be non-empty and unique")
    categorical = [
        column for column in PREDICTION_CATEGORICAL_FEATURES if column in selected_columns
    ]
    numeric = [
        column for column in PREDICTION_NUMERIC_FEATURES if column in selected_columns
    ]
    transformers = []
    if categorical:
        transformers.append(
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                categorical,
            )
        )
    if numeric:
        transformers.append(("numeric", "passthrough", numeric))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0,
    )


class _LightGBMPreprocessor(BaseEstimator, TransformerMixin):
    """Keep ordinal-encoded categories as pandas categoricals for LightGBM."""

    def __init__(self, feature_columns: tuple[str, ...] | None = None) -> None:
        self.feature_columns = feature_columns

    def fit(self, features: pd.DataFrame, target: object = None) -> "_LightGBMPreprocessor":
        self.preprocessor_ = build_prediction_preprocessor(self.feature_columns)
        self.preprocessor_.fit(features, target)
        self.categorical_features_ = tuple(
            column
            for column in PREDICTION_CATEGORICAL_FEATURES
            if column
            in (
                PREDICTION_FEATURE_COLUMNS
                if self.feature_columns is None
                else self.feature_columns
            )
        )
        encoder = self.preprocessor_.named_transformers_.get("categorical")
        self.category_sizes_ = (
            tuple(len(categories) for categories in encoder.categories_)
            if encoder is not None
            else ()
        )
        self.feature_names_ = (
            *self.categorical_features_,
            *(
                column
                for column in PREDICTION_NUMERIC_FEATURES
                if column
                in (
                    PREDICTION_FEATURE_COLUMNS
                    if self.feature_columns is None
                    else self.feature_columns
                )
            ),
        )
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        transformed = self.preprocessor_.transform(features)
        result = pd.DataFrame(
            transformed,
            columns=self.feature_names_,
            index=features.index,
        )
        for column, category_count in zip(
            self.categorical_features_, self.category_sizes_
        ):
            result[column] = pd.Categorical(
                result[column].astype(int),
                categories=range(category_count),
            )
        return result


def build_prediction_pipeline(
    random_state: int = RANDOM_STATE,
    *,
    family: str = "hist_gradient_boosting",
    model_params: dict[str, object] | None = None,
    feature_columns: tuple[str, ...] | None = None,
) -> BaseEstimator:
    """Build an HGB, LightGBM, or cumulative-ordinal prediction model."""
    parameters = dict(model_params or {})
    selected_columns = tuple(
        PREDICTION_FEATURE_COLUMNS if feature_columns is None else feature_columns
    )
    categorical_features = [
        column for column in PREDICTION_CATEGORICAL_FEATURES if column in selected_columns
    ]
    categorical_indices = list(range(len(categorical_features)))
    common = {
        "learning_rate": 0.1,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "l2_regularization": 0.0,
        "max_iter": 300,
        "early_stopping": False,
        "random_state": random_state,
    }

    if family in {"hist_gradient_boosting", "cumulative_ordinal_hgb"}:
        classifier = HistGradientBoostingClassifier(
            categorical_features=categorical_indices,
            **(common | parameters),
        )
        if family == "cumulative_ordinal_hgb":
            return CumulativeOrdinalClassifier(
                base_estimator=classifier,
                preprocessor_factory=partial(
                    build_prediction_preprocessor,
                    feature_columns=selected_columns,
                ),
                random_state=random_state,
            )
        return Pipeline(
            steps=[
                ("preprocessor", build_prediction_preprocessor(selected_columns)),
                ("classifier", classifier),
            ]
        )

    if family == "lightgbm":
        lightgbm_params = {
            "learning_rate": 0.1,
            "num_leaves": 31,
            "min_child_samples": 100,
            "reg_lambda": 0.0,
            "n_estimators": 300,
            "random_state": random_state,
            "verbosity": -1,
        }
        return Pipeline(
            steps=[
                ("preprocessor", _LightGBMPreprocessor(selected_columns)),
                ("classifier", LGBMClassifier(**(lightgbm_params | parameters))),
            ]
        )
    raise ValueError(
        "family must be 'hist_gradient_boosting', 'lightgbm', or "
        "'cumulative_ordinal_hgb'"
    )


def median_band(probabilities: np.ndarray, labels: tuple[str, ...] = BAND_LABELS) -> np.ndarray:
    """Ordinal decoding: the first band whose cumulative probability reaches 50%."""
    matrix = np.asarray(probabilities, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(labels):
        raise ValueError("Probability columns must match the band labels")
    return np.asarray(labels, dtype=object)[(matrix.cumsum(axis=1) >= 0.5 - 1e-9).argmax(axis=1)]


def most_likely_band(
    probabilities: np.ndarray,
    labels: tuple[str, ...] = BAND_LABELS,
) -> np.ndarray:
    """Decode each row to the band with the largest individual probability."""
    matrix = np.asarray(probabilities, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(labels):
        raise ValueError("Probability columns must match the band labels")
    return np.asarray(labels, dtype=object)[matrix.argmax(axis=1)]


def merged_band_probabilities(probabilities: np.ndarray) -> dict[str, pd.DataFrame]:
    """Return 3-band and binary views by summing the primary four-band probabilities."""
    matrix = np.asarray(probabilities, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(BAND_LABELS):
        raise ValueError("Probability columns must match the four primary bands")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Probabilities must be finite and non-negative")
    return {
        "3-band": pd.DataFrame(
            {
                "<=1y": matrix[:, 0],
                "1-3y": matrix[:, 1] + matrix[:, 2],
                ">3y": matrix[:, 3],
            }
        ),
        "binary": pd.DataFrame(
            {
                "<=1y": matrix[:, 0],
                ">1y": matrix[:, 1:].sum(axis=1),
            }
        ),
    }


def likely_band_range(
    probabilities: np.ndarray,
    *,
    coverage: float = 0.8,
    labels: tuple[str, ...] = BAND_LABELS,
) -> tuple[str, str]:
    """Shortest central band interval holding at least `coverage` of one row's probability."""
    row = np.asarray(probabilities, dtype=float).ravel()
    if row.shape[0] != len(labels):
        raise ValueError("Probability vector must match the band labels")
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    cumulative = row.cumsum()
    tail = (1 - coverage) / 2
    low = int((cumulative > tail + 1e-9).argmax())
    high = int((cumulative >= 1 - tail - 1e-9).argmax())
    return labels[low], labels[high]


def default_workload(
    counts: pd.DataFrame,
    dist_code: str,
    court_no: str,
    filing_date: pd.Timestamp,
    *,
    window_months: int = WORKLOAD_WINDOW_MONTHS,
) -> dict[str, object]:
    """Track record at filing; future dates reuse the latest available reference month."""
    if isinstance(window_months, bool) or window_months < 1:
        raise ValueError("window_months must be a positive integer")
    activity = counts.loc[counts["level"].eq("overall")]
    filing_activity = activity.loc[activity["filings"].gt(0), "month"]
    if filing_activity.empty:
        raise ValueError("Activity history contains no filing months")
    filing_months = pd.PeriodIndex(filing_activity, freq="M")
    first_filing_month, last_filing_month = filing_months.min(), filing_months.max()
    filing_month = pd.Timestamp(filing_date).to_period("M")
    reference_month = min(filing_month, last_filing_month + 1)
    case = pd.DataFrame(
        {
            "dist_code": [str(dist_code)],
            "court_no": [str(court_no)],
            "judge_position": [MISSING_CATEGORY],
            "date_of_filing": [reference_month.to_timestamp()],
        }
    )
    feature_row = build_prediction_features(case, counts).iloc[0]
    workload = {
        column: float(feature_row[column])
        for column in PREDICTION_NUMERIC_FEATURES
        if column not in {"filing_month", "filing_year"}
    }
    district = pd.Series([str(dist_code)])
    court = court_key(district, pd.Series([str(court_no)]))
    reference = pd.Series([reference_month.to_timestamp()])
    workload["district_filings_prev_12m"] = float(
        previous_months_filings(
            counts, "district", district, reference, window_months=window_months
        ).iloc[0]
    )
    workload["court_filings_prev_12m"] = float(
        previous_months_filings(
            counts, "court", court, reference, window_months=window_months
        ).iloc[0]
    )
    return workload | {
        "from_history": (
            filing_month - window_months >= first_filing_month
            and filing_month <= last_filing_month + 1
        ),
    }


def predict_delay_band(
    model: BaseEstimator,
    counts: pd.DataFrame,
    *,
    dist_code: str,
    court_no: str,
    judge_position: str,
    filing_date: pd.Timestamp,
    district_filings_prev_12m: float | None = None,
    court_filings_prev_12m: float | None = None,
    district_decisions_prev_12m: float | None = None,
    court_decisions_prev_12m: float | None = None,
    district_pending_at_filing: float | None = None,
    court_pending_at_filing: float | None = None,
    district_1y_disposal_rate: float | None = None,
    court_1y_disposal_rate: float | None = None,
    decoding: str = "median",
) -> dict[str, object]:
    """Predict one filing's distribution; activity overrides replace history lookups."""
    if decoding not in {"median", "most_likely"}:
        raise ValueError("decoding must be 'median' or 'most_likely'")
    case = pd.DataFrame(
        {
            "dist_code": [str(dist_code)],
            "court_no": [str(court_no)],
            "judge_position": [str(judge_position)],
            "date_of_filing": [pd.Timestamp(filing_date)],
        }
    )
    workload = default_workload(counts, dist_code, court_no, filing_date)
    features = build_prediction_features(case, counts)
    overrides = {
        "district_filings_prev_12m": district_filings_prev_12m,
        "court_filings_prev_12m": court_filings_prev_12m,
        "district_decisions_prev_12m": district_decisions_prev_12m,
        "court_decisions_prev_12m": court_decisions_prev_12m,
        "district_pending_at_filing": district_pending_at_filing,
        "court_pending_at_filing": court_pending_at_filing,
        "district_1y_disposal_rate": district_1y_disposal_rate,
        "court_1y_disposal_rate": court_1y_disposal_rate,
    }
    for column, override in overrides.items():
        if override is None:
            features[column] = workload[column]
        else:
            value = float(override)
            if not np.isfinite(value):
                raise ValueError(f"{column} must be finite")
            if column.endswith("_1y_disposal_rate"):
                if not 0 <= value <= 1:
                    raise ValueError(f"{column} must be between 0 and 1")
            elif value < 0:
                raise ValueError(f"{column} must not be negative")
            features[column] = value
    probabilities = model.predict_proba(features)[0]
    if hasattr(model, "named_steps"):
        model_classes = model.named_steps["classifier"].classes_
    else:
        model_classes = model.classes_
    classes = [str(label) for label in model_classes]
    aligned = pd.Series(probabilities, index=classes).reindex(BAND_LABELS, fill_value=0.0)
    low, high = likely_band_range(aligned.to_numpy())
    merges = merged_band_probabilities(aligned.to_numpy()[None, :])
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
        "merged_band_probabilities": merges,
        "long_delay_probability": float(aligned.loc[list(BAND_LABELS[2:])].sum()),
        "features": features.iloc[0].to_dict(),
        "workload_from_history": bool(workload["from_history"]),
    }
