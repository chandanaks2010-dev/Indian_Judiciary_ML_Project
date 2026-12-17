import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import CATEGORICAL_FEATURES, FEATURES, FORBIDDEN_FEATURES, NUMERIC_FEATURES

MISSING_CATEGORY = "__missing__"
MIN_CATEGORY_FREQUENCY = 30

assert not set(FEATURES) & set(FORBIDDEN_FEATURES)


def build_feature_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Build filing-time features; absent columns or values become missing, never errors."""
    data = data.reset_index(drop=True)
    features = pd.DataFrame(index=data.index)
    absent = pd.Series(pd.NA, index=data.index, dtype="object")
    if "date_of_filing" in data:
        filed = pd.to_datetime(data["date_of_filing"], errors="coerce")
        year, month = filed.dt.year, filed.dt.month
    else:
        year = pd.to_numeric(data.get("filing_year", absent), errors="coerce")
        month = pd.to_numeric(data.get("filing_month", absent), errors="coerce")
    for column in CATEGORICAL_FEATURES:
        source = month if column == "filing_month" else data.get(column, absent)
        values = source.astype("Int64").astype("string") if column == "filing_month" else source.astype("string")
        features[column] = values.str.strip().replace("", pd.NA).fillna(MISSING_CATEGORY).astype(object)
    features["filing_year"] = pd.to_numeric(year, errors="coerce").astype("float64")
    return features.loc[:, list(FEATURES)]


def build_preprocessor() -> ColumnTransformer:
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=MIN_CATEGORY_FREQUENCY,
            sparse_output=False,
        )),
    ])
    numeric = SimpleImputer(strategy="median")
    return ColumnTransformer(
        [("categorical", categorical, list(CATEGORICAL_FEATURES)), ("numeric", numeric, list(NUMERIC_FEATURES))],
        sparse_threshold=0,
    )


def build_model_pipeline(estimator: BaseEstimator) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor()), ("classifier", estimator)])
