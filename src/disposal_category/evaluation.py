import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_predictions(y_true, y_pred, labels: list[str]) -> dict:
    """Metrics plus confusion matrix and classification report for one holdout."""
    kwargs = {"labels": labels, "zero_division": 0}
    return {
        "rows": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", **kwargs),
        "macro_recall": recall_score(y_true, y_pred, average="macro", **kwargs),
        "macro_f1": f1_score(y_true, y_pred, average="macro", **kwargs),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", **kwargs),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", **kwargs),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", **kwargs),
        "confusion_matrix": pd.DataFrame(
            confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels
        ),
        "classification_report": pd.DataFrame(
            classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
        ).T,
    }


def scalar_metrics(result: dict) -> dict:
    return {k: v for k, v in result.items() if not isinstance(v, pd.DataFrame)}


def feature_importance(pipeline) -> pd.DataFrame | None:
    """Per-original-feature importance summed over encoded columns; None if unsupported."""
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        return None
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = np.asarray(classifier.feature_importances_, dtype=float)
    frame = pd.DataFrame({"encoded": names, "importance": importances})
    frame["feature"] = frame["encoded"].str.replace(r"^(categorical|numeric)__", "", regex=True)
    frame["feature"] = frame["feature"].str.replace(
        r"^(dist_code|court_no|judge_position|type_name_s|filing_month)_.*$", r"\1", regex=True
    )
    total = frame["importance"].sum()
    grouped = frame.groupby("feature", as_index=False)["importance"].sum()
    if total > 0:
        grouped["importance"] /= total
    return grouped.sort_values("importance", ascending=False, ignore_index=True)
