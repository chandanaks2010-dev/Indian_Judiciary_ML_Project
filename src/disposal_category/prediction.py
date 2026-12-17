import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR
from .features import build_feature_frame

PIPELINE_FILE = "disposal_pipeline.joblib"


def load_artifacts(models_dir: Path = MODELS_DIR) -> dict:
    """Load the trained pipeline and its metadata files."""
    pipeline = joblib.load(models_dir / PIPELINE_FILE)
    return {
        "pipeline": pipeline,
        "feature_list": json.loads((models_dir / "feature_list.json").read_text()),
        "class_labels": json.loads((models_dir / "class_labels.json").read_text()),
        "config": json.loads((models_dir / "training_config.json").read_text()),
    }


def predict_disposal(pipeline, case: dict | pd.DataFrame) -> dict:
    """Predict a disposal category and the model's class probabilities for one case.

    Missing inputs and unseen categories are tolerated (treated as missing/infrequent).
    """
    frame = pd.DataFrame([case]) if isinstance(case, dict) else case.iloc[[0]]
    probabilities = pipeline.predict_proba(build_feature_frame(frame))[0]
    classes = [str(label) for label in pipeline.classes_]
    ranked = sorted(zip(classes, probabilities), key=lambda item: -item[1])
    return {
        "predicted_class": ranked[0][0],
        "confidence": float(ranked[0][1]),
        "probabilities": {label: float(p) for label, p in ranked},
        "probability_sum": float(np.sum(probabilities)),
    }
