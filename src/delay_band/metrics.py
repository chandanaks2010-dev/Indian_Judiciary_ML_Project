import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
)

from .config import BAND_LABELS

LONG_DELAY_LABELS = BAND_LABELS[2:]


def align_probabilities(
    probabilities: np.ndarray,
    classes: tuple[str, ...] | list[str] | np.ndarray,
    *,
    labels: tuple[str, ...] = BAND_LABELS,
) -> np.ndarray:
    """Place estimator probability columns into the project's fixed label order."""
    matrix = np.asarray(probabilities, dtype=float)
    class_labels = tuple(str(label) for label in classes)
    if matrix.ndim != 2 or matrix.shape[1] != len(class_labels):
        raise ValueError("Probability columns must match the estimator classes")
    if len(set(class_labels)) != len(class_labels):
        raise ValueError("Estimator classes must be unique")
    unknown = set(class_labels).difference(labels)
    if unknown:
        raise ValueError(f"Estimator produced unknown classes: {sorted(unknown)}")
    aligned = np.zeros((matrix.shape[0], len(labels)), dtype=float)
    for column, label in enumerate(class_labels):
        aligned[:, labels.index(label)] = matrix[:, column]
    return _validate_probabilities(aligned, n_rows=matrix.shape[0], labels=labels)


def _validate_labels(values: pd.Series | np.ndarray, labels: tuple[str, ...]) -> np.ndarray:
    array = np.asarray(values, dtype=str)
    unknown = set(array).difference(labels)
    if unknown:
        raise ValueError(f"Unknown target labels: {sorted(unknown)}")
    if array.size == 0:
        raise ValueError("Target values must not be empty")
    return array


def _validate_probabilities(
    probabilities: np.ndarray,
    *,
    n_rows: int,
    labels: tuple[str, ...],
) -> np.ndarray:
    matrix = np.asarray(probabilities, dtype=float)
    if matrix.shape != (n_rows, len(labels)):
        raise ValueError(
            f"Expected probability matrix shape {(n_rows, len(labels))}, got {matrix.shape}"
        )
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any():
        raise ValueError("Probabilities must be finite values between 0 and 1")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Each probability row must sum to 1")
    return matrix


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    *,
    labels: tuple[str, ...] = BAND_LABELS,
) -> dict[str, object]:
    """Return macro-F1, per-band precision/recall, confusion matrix, and ordinal MAE."""
    truth = _validate_labels(y_true, labels)
    predicted = _validate_labels(y_pred, labels)
    if len(truth) != len(predicted):
        raise ValueError("y_true and y_pred must have the same number of rows")

    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        predicted,
        labels=list(labels),
        zero_division=0,
    )
    per_band = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        },
        index=pd.Index(labels, name="band"),
    )
    ordinal = {label: index for index, label in enumerate(labels)}
    distance = np.fromiter(
        (abs(ordinal[actual] - ordinal[pred]) for actual, pred in zip(truth, predicted)),
        dtype=float,
        count=len(truth),
    )
    return {
        "macro_f1": float(f1_score(truth, predicted, labels=list(labels), average="macro", zero_division=0)),
        "per_band": per_band,
        "confusion_matrix": confusion_matrix(truth, predicted, labels=list(labels)),
        "mean_absolute_band_distance": float(distance.mean()),
    }


def long_delay_scores(
    probabilities: np.ndarray,
    *,
    labels: tuple[str, ...] = BAND_LABELS,
) -> np.ndarray:
    """Sum probabilities for bands 3-4, preserving the supplied class-column order."""
    matrix = np.asarray(probabilities, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("Probabilities must be a two-dimensional matrix")
    matrix = _validate_probabilities(matrix, n_rows=matrix.shape[0], labels=labels)
    positive_indices = [labels.index(label) for label in LONG_DELAY_LABELS if label in labels]
    if not positive_indices:
        raise ValueError("At least one long-delay class must be present in labels")
    return matrix[:, positive_indices].sum(axis=1)


def select_long_delay_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    *,
    labels: tuple[str, ...] = BAND_LABELS,
) -> dict[str, float]:
    """Choose the validation threshold with highest long-delay F1."""
    truth = _validate_labels(y_true, labels)
    scores = long_delay_scores(probabilities, labels=labels)
    if len(truth) != len(scores):
        raise ValueError("y_true and probabilities must have the same number of rows")
    actual_long = np.isin(truth, LONG_DELAY_LABELS)
    if actual_long.all() or not actual_long.any():
        raise ValueError("Threshold selection requires positive and negative examples")

    precision, recall, thresholds = precision_recall_curve(actual_long, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_f1 = f1.max()
    best_indices = np.flatnonzero(np.isclose(f1, best_f1))
    best_index = best_indices[np.argmax(thresholds[best_indices])]
    return {
        "threshold": float(thresholds[best_index]),
        "f1": float(f1[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
    }


def long_delay_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    *,
    labels: tuple[str, ...] = BAND_LABELS,
    threshold: float = 0.5,
    capacity_fractions: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> dict[str, object]:
    """Evaluate the bands-3/4 view using PR-AUC, threshold metrics, and top-k ranking."""
    truth = _validate_labels(y_true, labels)
    matrix = _validate_probabilities(probabilities, n_rows=len(truth), labels=labels)
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if not capacity_fractions or any(not 0 < fraction <= 1 for fraction in capacity_fractions):
        raise ValueError("capacity_fractions must contain values in (0, 1]")
    if len(set(capacity_fractions)) != len(capacity_fractions):
        raise ValueError("capacity_fractions must be unique")

    positive_indices = [labels.index(label) for label in LONG_DELAY_LABELS if label in labels]
    if not positive_indices:
        raise ValueError("At least one long-delay class must be present in labels")
    scores = matrix[:, positive_indices].sum(axis=1)
    actual_long = np.isin(truth, LONG_DELAY_LABELS)
    if actual_long.all() or not actual_long.any():
        raise ValueError("Long-delay evaluation requires both positive and negative examples")
    predicted_long = scores >= threshold
    threshold_precision, threshold_recall, _, _ = precision_recall_fscore_support(
        actual_long,
        predicted_long,
        labels=[False, True],
        zero_division=0,
    )

    ranking_metrics = {}
    for fraction in capacity_fractions:
        selected_count = max(1, int(np.ceil(fraction * len(truth))))
        cutoff_score = np.sort(scores)[::-1][selected_count - 1]
        above_cutoff = scores > cutoff_score
        tied_at_cutoff = scores == cutoff_score
        remaining_capacity = selected_count - int(above_cutoff.sum())
        expected_true_positives = (
            int(actual_long[above_cutoff].sum())
            + remaining_capacity * float(actual_long[tied_at_cutoff].mean())
        )
        ranking_metrics[f"precision_at_{fraction:.0%}"] = float(
            expected_true_positives / selected_count
        )
        ranking_metrics[f"recall_at_{fraction:.0%}"] = float(
            expected_true_positives / actual_long.sum()
        )

    return {
        "pr_auc": float(average_precision_score(actual_long, scores)),
        "threshold": threshold,
        "threshold_precision": float(threshold_precision[1]),
        "threshold_recall": float(threshold_recall[1]),
        "confusion_matrix": confusion_matrix(actual_long, predicted_long, labels=[False, True]),
        **ranking_metrics,
    }


def calibration_table(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    *,
    labels: tuple[str, ...] = BAND_LABELS,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Return one-vs-rest reliability points for a multiclass probability matrix."""
    truth = _validate_labels(y_true, labels)
    matrix = _validate_probabilities(probabilities, n_rows=len(truth), labels=labels)
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")

    rows = []
    for index, label in enumerate(labels):
        observed_fraction, mean_probability = calibration_curve(
            truth == label,
            matrix[:, index],
            n_bins=n_bins,
            strategy="quantile",
        )
        rows.extend(
            {
                "band": label,
                "mean_predicted_probability": float(mean),
                "observed_fraction": float(observed),
            }
            for mean, observed in zip(mean_probability, observed_fraction)
        )
    return pd.DataFrame(rows)
