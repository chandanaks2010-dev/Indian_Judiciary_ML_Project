import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import CATEGORICAL_FEATURES, FEATURES, FORBIDDEN_FEATURES, NUMERIC_FEATURES
from delay_band.prediction import court_key

MISSING_CATEGORY = "__missing__"
MIN_CATEGORY_FREQUENCY = 30

if set(FEATURES) & set(FORBIDDEN_FEATURES):
    raise RuntimeError("Disposal feature schema contains forbidden outcome fields")


def build_feature_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Build the shared feature schema or accept rows already built by the delay model."""
    data = data.reset_index(drop=True)
    if set(FEATURES).issubset(data.columns):
        return data.loc[:, list(FEATURES)].copy()

    if "date_of_filing" in data:
        filed = pd.to_datetime(data["date_of_filing"], errors="coerce")
        year, month = filed.dt.year, filed.dt.month
    else:
        year = pd.to_numeric(data.get("filing_year"), errors="coerce")
        month = pd.to_numeric(data.get("filing_month"), errors="coerce")
    if year is None or month is None:
        raise ValueError("A filing date or filing year and month are required")

    district = data.get("dist_code", pd.Series(pd.NA, index=data.index)).astype("string")
    court = data.get("court_no", pd.Series(pd.NA, index=data.index)).astype("string")
    features = pd.DataFrame(index=data.index)
    features["dist_code"] = district.fillna(MISSING_CATEGORY).astype(object)
    features["court"] = court_key(district, court)
    features["judge_position"] = (
        data.get("judge_position", pd.Series(pd.NA, index=data.index))
        .astype("string")
        .fillna(MISSING_CATEGORY)
        .astype(object)
    )
    features["filing_month"] = pd.to_numeric(month, errors="coerce").astype(float)
    features["filing_year"] = pd.to_numeric(year, errors="coerce").astype(float)
    for column in NUMERIC_FEATURES:
        if column not in features:
            if column not in data.columns:
                raise ValueError(f"Missing required filing-time activity feature: {column}")
            features[column] = pd.to_numeric(data[column], errors="coerce")
    return features.loc[:, list(FEATURES)]


def build_preprocessor() -> ColumnTransformer:
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=MIN_CATEGORY_FREQUENCY,
                ),
            ),
        ]
    )
    numeric = SimpleImputer(strategy="median")
    return ColumnTransformer(
        [
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
            ("numeric", numeric, list(NUMERIC_FEATURES)),
        ],
        sparse_threshold=0.3,
    )


def build_model_pipeline(estimator: BaseEstimator) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor()), ("classifier", estimator)])
