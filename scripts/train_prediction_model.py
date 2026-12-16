"""Fit the frozen Phase 11 app model without evaluating the lockbox."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from delay_band.app_data import build_demo_priors
from delay_band.config import BAND_LABELS, CORE_FILING_YEARS, RANDOM_STATE
from delay_band.data import load_dataset
from delay_band.prediction import (
    PREDICTION_FEATURE_COLUMNS,
    build_prediction_features,
    build_prediction_pipeline,
    monthly_activity_table,
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "prediction_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "prediction_metadata.json"
ACTIVITY_PATH = MODELS_DIR / "prediction_monthly_activity.csv"
SELECTED_CONFIG_PATH = REPORTS_DIR / "phase11_selected_config.json"


def load_selected_config() -> dict[str, object]:
    if not SELECTED_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            "Frozen Phase 11 selection is missing. Run "
            "notebooks/08_accuracy_improvements.ipynb through the CV selection "
            "cells first."
        )
    with SELECTED_CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)
    if config.get("family") not in {
        "hist_gradient_boosting",
        "lightgbm",
        "cumulative_ordinal_hgb",
    }:
        raise ValueError("Selected config contains an unsupported model family")
    if config.get("decoding") not in {"median", "most_likely"}:
        raise ValueError("Selected config must freeze a supported decoding rule")
    if not isinstance(config.get("model_params"), dict):
        raise ValueError("Selected config must include model_params as an object")
    if config.get("selection_rule") != (
        "highest mean CV exact accuracy subject to ordinal MAE no worse than "
        "the district prior; ties within 0.002 broken by macro-F1"
    ):
        raise ValueError("Selected config does not match the pre-specified rule")
    return config


def court_options(data: pd.DataFrame) -> dict[str, list[dict[str, object]]]:
    options: dict[str, list[dict[str, object]]] = {}
    for (district, court_no), group in data.groupby(["dist_code", "court_no"], sort=True):
        designations = group["judge_position"].astype(str).value_counts()
        options.setdefault(str(district), []).append(
            {
                "court_no": str(court_no),
                "judge_positions": designations.index.tolist(),
                "training_cases": int(len(group)),
            }
        )
    return options


def main() -> None:
    config = load_selected_config()
    all_rows = load_dataset(eligible_only=False)
    activity = monthly_activity_table(all_rows)
    eligible = all_rows.loc[all_rows["eligible"]]
    core = eligible.loc[
        eligible["date_of_filing"].dt.year.isin(CORE_FILING_YEARS)
    ].reset_index(drop=True)
    if core.empty:
        raise ValueError("No eligible 2013-2016 training rows were found")

    model = build_prediction_pipeline(
        RANDOM_STATE,
        family=str(config["family"]),
        model_params=config["model_params"],
    )
    features = build_prediction_features(core, activity)
    model.fit(features, core["band"].astype(str).to_numpy())

    priors = build_demo_priors(core)
    filing_activity = activity.loc[
        activity["level"].eq("overall") & activity["filings"].gt(0), "month"
    ]
    activity_first_filing_month = pd.PeriodIndex(filing_activity, freq="M").min()
    activity_last_filing_month = pd.PeriodIndex(filing_activity, freq="M").max()
    metadata = {
        **priors,
        "labels": list(BAND_LABELS),
        "training_years": list(CORE_FILING_YEARS),
        "selection_training_years": [2013, 2014, 2015],
        "feature_columns": list(PREDICTION_FEATURE_COLUMNS),
        "activity_first_filing_month": str(activity_first_filing_month),
        "activity_last_filing_month": str(activity_last_filing_month),
        "courts": court_options(core),
        "model_family": config["family"],
        "selected_decoding": config["decoding"],
        "selection_rule": config["selection_rule"],
        "selected_config_path": str(SELECTED_CONFIG_PATH.relative_to(PROJECT_ROOT)),
        "purpose": (
            "Filing-time delay-band prediction for research and planning support. "
            "Not legal advice and not for decisions about individual parties."
        ),
    }

    for path in (MODEL_PATH, METADATA_PATH, ACTIVITY_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    activity.to_csv(ACTIVITY_PATH, index=False)
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(
        f"Fitted {config['family']} on {len(core):,} eligible 2013-2016 rows "
        f"with {config['decoding']} decoding."
    )
    print(f"Saved app artifacts: {MODEL_PATH}, {METADATA_PATH}, {ACTIVITY_PATH}")
    print(
        "No 2017 lockbox labels were used to fit, tune, evaluate, or score this "
        "model. The monthly activity artifact uses full event history, while "
        "features for each filing exclude its filing month and all later months."
    )


if __name__ == "__main__":
    main()
