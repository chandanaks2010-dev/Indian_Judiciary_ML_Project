import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator

BASE_CATEGORICAL_FEATURES = ("dist_code", "filing_month")
OPTIONAL_CATEGORICAL_FEATURES = ("type_name_s",)
NUMERIC_FEATURES = ("filing_year",)
BASE_FEATURE_COLUMNS = (*BASE_CATEGORICAL_FEATURES, *NUMERIC_FEATURES)
MISSING_CATEGORY = "__missing__"


def build_feature_frame(
    data: pd.DataFrame,
    *,
    include_case_type: bool = False,
) -> pd.DataFrame:
    """Derive filing-time features; case type is optional pending timing verification."""
    required = {"dist_code", "date_of_filing"}
    if include_case_type:
        required.add("type_name_s")
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input data is missing required feature columns: {sorted(missing)}")

    filing_dates = pd.to_datetime(data["date_of_filing"], errors="coerce")
    if filing_dates.isna().any():
        raise ValueError("Filing dates must be present and parseable to derive filing time features")

    features = pd.DataFrame(index=data.index)
    categorical_features = list(BASE_CATEGORICAL_FEATURES)
    if include_case_type:
        categorical_features.extend(OPTIONAL_CATEGORICAL_FEATURES)
    for column in categorical_features:
        if column == "filing_month":
            features[column] = filing_dates.dt.month.astype(str)
            continue
        features[column] = (
            data[column]
            .astype("string")
            .fillna(MISSING_CATEGORY)
            .astype(object)
        )
    features["filing_year"] = filing_dates.dt.year.astype("int64")
    return features.loc[:, [*categorical_features, *NUMERIC_FEATURES]]


def build_preprocessor(*, include_case_type: bool = False) -> ColumnTransformer:
    """Create preprocessing fitted by its enclosing estimator pipeline on training folds."""
    categorical_features = list(BASE_CATEGORICAL_FEATURES)
    if include_case_type:
        categorical_features.extend(OPTIONAL_CATEGORICAL_FEATURES)
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical, categorical_features),
            ("numeric", numeric, list(NUMERIC_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def build_model_pipeline(
    estimator: BaseEstimator,
    *,
    include_case_type: bool = False,
) -> Pipeline:
    """Keep preprocessing inside the estimator so CV fits it on training folds only."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(include_case_type=include_case_type)),
            ("classifier", estimator),
        ]
    )
