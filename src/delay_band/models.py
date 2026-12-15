from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import BAND_LABELS, RANDOM_STATE
from .features import build_model_pipeline


class CumulativeOrdinalClassifier(ClassifierMixin, BaseEstimator):
    """Fit cumulative binary classifiers and convert them to ordered-band probabilities."""

    def __init__(
        self,
        base_estimator: BaseEstimator | None = None,
        *,
        include_case_type: bool = False,
        labels: tuple[str, ...] = BAND_LABELS,
        random_state: int = RANDOM_STATE,
        preprocessor_factory: Callable[[], BaseEstimator] | None = None,
    ) -> None:
        self.base_estimator = base_estimator
        self.include_case_type = include_case_type
        self.labels = labels
        self.random_state = random_state
        self.preprocessor_factory = preprocessor_factory

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series | np.ndarray,
    ) -> "CumulativeOrdinalClassifier":
        if len(self.labels) < 2:
            raise ValueError("At least two ordered labels are required")
        values = np.asarray(target, dtype=str)
        if len(values) != len(features):
            raise ValueError("Features and target must have the same number of rows")
        if len(values) == 0:
            raise ValueError("Training data must not be empty")
        unknown = set(values).difference(self.labels)
        if unknown:
            raise ValueError(f"Unknown target labels: {sorted(unknown)}")

        label_order = {label: index for index, label in enumerate(self.labels)}
        ordinal_target = np.fromiter(
            (label_order[value] for value in values),
            dtype=int,
            count=len(values),
        )
        self.models_ = []
        for threshold in range(len(self.labels) - 1):
            binary_target = (ordinal_target > threshold).astype(int)
            if np.unique(binary_target).size != 2:
                raise ValueError(
                    f"Training data must contain examples on both sides of threshold {threshold}"
                )
            estimator = (
                clone(self.base_estimator)
                if self.base_estimator is not None
                else LogisticRegression(max_iter=1000, random_state=self.random_state)
            )
            if self.preprocessor_factory is None:
                pipeline = build_model_pipeline(
                    estimator,
                    include_case_type=self.include_case_type,
                )
            else:
                pipeline = Pipeline(
                    steps=[
                        ("preprocessor", self.preprocessor_factory()),
                        ("classifier", estimator),
                    ]
                )
            pipeline.fit(features, binary_target)
            self.models_.append(pipeline)
        self.classes_ = np.asarray(self.labels, dtype=str)
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "models_"):
            raise ValueError("Classifier must be fit before prediction")
        cumulative = []
        for model in self.models_:
            binary_classes = model.named_steps["classifier"].classes_
            positive_index = list(binary_classes).index(1)
            cumulative.append(model.predict_proba(features)[:, positive_index])

        cumulative_probabilities = np.minimum.accumulate(
            np.column_stack(cumulative),
            axis=1,
        )
        class_probabilities = np.column_stack(
            [
                1.0 - cumulative_probabilities[:, 0],
                *(
                    cumulative_probabilities[:, index]
                    - cumulative_probabilities[:, index + 1]
                    for index in range(cumulative_probabilities.shape[1] - 1)
                ),
                cumulative_probabilities[:, -1],
            ]
        )
        class_probabilities = np.clip(class_probabilities, 0.0, 1.0)
        return class_probabilities / class_probabilities.sum(axis=1, keepdims=True)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(features).argmax(axis=1)]


def candidate_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Build validation candidates; hyperparameter search is deferred to Phase 4."""
    return {
        "logistic_regression": build_model_pipeline(
            LogisticRegression(max_iter=1000, random_state=random_state)
        ),
        "logistic_regression_balanced": build_model_pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
            )
        ),
        "random_forest": build_model_pipeline(
            RandomForestClassifier(
                max_features="sqrt",
                min_samples_leaf=2,
                n_estimators=200,
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "hist_gradient_boosting": build_model_pipeline(
            HistGradientBoostingClassifier(
                l2_regularization=1.0,
                learning_rate=0.1,
                max_iter=100,
                max_leaf_nodes=31,
                random_state=random_state,
            )
        ),
    }
