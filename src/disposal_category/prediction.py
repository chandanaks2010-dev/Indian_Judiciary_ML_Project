from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import FEATURES, MODELS_DIR
from .features import build_feature_frame

PIPELINE_FILE = "disposal_pipeline.joblib"


def load_artifacts(models_dir: Path = MODELS_DIR) -> dict:
    """Load both grouped and detailed models from the joint artifact bundle."""
    pipeline = joblib.load(models_dir / PIPELINE_FILE)
    detail_path = models_dir / "disposal_detail_pipeline.joblib"
    return {
        "pipeline": pipeline,
        "detail_pipeline": joblib.load(detail_path) if detail_path.exists() else None,
        "feature_list": list(FEATURES),
        "class_labels": [str(label) for label in pipeline.classes_],
    }


def predict_disposal(
    pipeline,
    case: dict | pd.DataFrame,
    *,
    detail_pipeline=None,
) -> dict:
    """Predict a disposal category and the model's class probabilities for one case.

    Accept the shared feature row used by the delay model so both predictions agree on inputs.
    """
    frame = pd.DataFrame([case]) if isinstance(case, dict) else case.iloc[[0]]
    feature_frame = build_feature_frame(frame)
    probabilities = pipeline.predict_proba(feature_frame)[0]
    classes = [str(label) for label in pipeline.classes_]
    ranked = sorted(zip(classes, probabilities), key=lambda item: -item[1])
    detail_probabilities = {}
    if detail_pipeline is not None:
        detail_values = detail_pipeline.predict_proba(feature_frame)[0]
        detail_probabilities = {
            str(label): float(probability)
            for label, probability in zip(detail_pipeline.classes_, detail_values)
        }
    return {
        "predicted_class": ranked[0][0],
        "confidence": float(ranked[0][1]),
        "probabilities": {label: float(p) for label, p in ranked},
        "detail_probabilities": detail_probabilities,
        "probability_sum": float(np.sum(probabilities)),
    }
