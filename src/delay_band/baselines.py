import numpy as np
import pandas as pd

from .config import BAND_LABELS


class HistoricalBandBaseline:
    """Predict training-set band priors by known filing-time groups."""

    def __init__(
        self,
        group_columns: tuple[str, ...] = ("dist_code",),
        labels: tuple[str, ...] = BAND_LABELS,
    ) -> None:
        if not group_columns:
            raise ValueError("At least one group column is required")
        self.group_columns = group_columns
        self.labels = labels
        self._global_prior: np.ndarray | None = None
        self._group_priors: dict[tuple[object, ...], np.ndarray] = {}

    def fit(self, features: pd.DataFrame, target: pd.Series | np.ndarray) -> "HistoricalBandBaseline":
        missing = set(self.group_columns).difference(features.columns)
        if missing:
            raise ValueError(f"Features are missing group columns: {sorted(missing)}")
        if not features.index.is_unique:
            raise ValueError("Feature index must be unique")
        values = np.asarray(target, dtype=str)
        if len(values) != len(features):
            raise ValueError("Features and target must have the same number of rows")
        if len(values) == 0:
            raise ValueError("Training data must not be empty")
        unknown = set(values).difference(self.labels)
        if unknown:
            raise ValueError(f"Unknown target labels: {sorted(unknown)}")
        if features.loc[:, list(self.group_columns)].isna().any().any():
            raise ValueError("Historical baseline groups must not be missing")

        target_series = pd.Series(values, index=features.index, name="target")
        self._global_prior = (
            target_series.value_counts(normalize=True)
            .reindex(self.labels, fill_value=0)
            .to_numpy(dtype=float)
        )
        self._group_priors = {}
        grouped = features.loc[:, list(self.group_columns)].copy()
        grouped["target"] = target_series
        for key, group in grouped.groupby(list(self.group_columns), sort=False, dropna=False):
            group_key = key if isinstance(key, tuple) else (key,)
            self._group_priors[group_key] = (
                group["target"].value_counts(normalize=True)
                .reindex(self.labels, fill_value=0)
                .to_numpy(dtype=float)
            )
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        if self._global_prior is None:
            raise ValueError("Baseline must be fit before prediction")
        missing = set(self.group_columns).difference(features.columns)
        if missing:
            raise ValueError(f"Features are missing group columns: {sorted(missing)}")
        if features.loc[:, list(self.group_columns)].isna().any().any():
            raise ValueError("Historical baseline groups must not be missing")
        if features.empty:
            raise ValueError("Prediction data must not be empty")
        return np.vstack(
            [
                self._group_priors.get(tuple(key), self._global_prior)
                for key in features.loc[:, list(self.group_columns)].itertuples(
                    index=False,
                    name=None,
                )
            ]
        )

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        probabilities = self.predict_proba(features)
        return np.asarray(self.labels, dtype=str)[probabilities.argmax(axis=1)]
