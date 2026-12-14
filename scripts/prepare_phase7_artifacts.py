"""Prepare disclosure-limited dashboard aggregates and the historical demo model."""
import json
import sys
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from delay_band.app_data import build_demo_priors, build_safe_aggregate_counts
from delay_band.config import (
    BAND_LABELS,
    CORE_FILING_YEARS,
    RANDOM_STATE,
    TRAINING_YEARS,
)
from delay_band.data import load_dataset
from delay_band.features import build_feature_frame, build_model_pipeline


def main() -> None:
    data = load_dataset(eligible_only=True)
    aggregate_counts = build_safe_aggregate_counts(data)

    training = data.loc[
        data["date_of_filing"].dt.year.isin(TRAINING_YEARS)
    ].copy()
    if set(training["band"].astype(str)) != set(BAND_LABELS):
        raise ValueError("The training period must contain all four delay bands")

    features = build_feature_frame(training)
    model = build_model_pipeline(
        RandomForestClassifier(
            class_weight="balanced_subsample",
            max_depth=12,
            max_features="sqrt",
            min_samples_leaf=8,
            n_estimators=100,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    )
    model.fit(features, training["band"].astype(str))

    metadata = build_demo_priors(training)
    metadata.update(
        {
            "labels": list(BAND_LABELS),
            "training_years": list(TRAINING_YEARS),
            "demo_years": list(CORE_FILING_YEARS),
            "purpose": "Historical research demonstration only; not for case decisions.",
        }
    )

    aggregate_path = PROJECT_ROOT / "reports" / "app_safe_aggregate_counts.csv"
    model_path = PROJECT_ROOT / "models" / "historical_demo_pipeline.joblib"
    metadata_path = PROJECT_ROOT / "models" / "historical_demo_metadata.json"
    for path in (aggregate_path, model_path, metadata_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    aggregate_counts.to_csv(aggregate_path, index=False)
    joblib.dump(model, model_path)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(f"Safe aggregates: {aggregate_path} ({len(aggregate_counts)} rows)")
    print(f"Historical demo model: {model_path}")
    print(f"Historical demo metadata: {metadata_path}")


if __name__ == "__main__":
    main()
