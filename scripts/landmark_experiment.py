"""Exploratory CV: does early-stage (90-day landmark) information improve delay/outcome prediction?

Compares feature sets on the SAME landmark cohort and the SAME expanding-quarter folds within
2013-2015. 2016 and the 2017 Q1 lockbox are not used or scored.

  A  filing-time features only (the current app inputs)
  B  A + first-listing timing known by the landmark
  C  B + court/district activity recomputed at the landmark month

Usage: python scripts/landmark_experiment.py [--landmark-days 90]
"""
import argparse
import logging
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from delay_band.baselines import HistoricalBandBaseline
from delay_band.config import BAND_LABELS
from delay_band.data import load_dataset
from delay_band.landmark import (
    LANDMARK_CANDIDATE_FEATURES,
    LANDMARK_DAYS,
    build_landmark_features,
    build_landmark_pipeline,
    pending_at_landmark,
)
from delay_band.prediction import PREDICTION_FEATURE_COLUMNS, median_band, monthly_activity_table
from delay_band.splits import expanding_quarter_splits
from shared_features import DISPOSAL_GROUP_LABELS, build_shared_feature_frame, select_shared_cohort
from train_joint_models import DISPOSAL_DATA_PATH, TARGET_COLUMN, _align_probability_columns, _disposal_targets

FIRST_LISTING_PATH = PROJECT_ROOT / "data" / "ni138_first_listing.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "landmark"
FEATURE_SETS = {
    "A_filing_time": PREDICTION_FEATURE_COLUMNS,
    **LANDMARK_CANDIDATE_FEATURES,
}
logger = logging.getLogger(__name__)


def _scores(task: str, truth: np.ndarray, probabilities: np.ndarray, labels: tuple[str, ...]) -> dict:
    rows = {}
    decoders = {"argmax": np.asarray(labels, dtype=object)[probabilities.argmax(axis=1)]}
    if task == "delay":
        decoders["median"] = median_band(probabilities, labels)
    for decoding, predicted in decoders.items():
        row = {
            "accuracy": accuracy_score(truth, predicted),
            "macro_f1": f1_score(truth, predicted, labels=list(labels), average="macro", zero_division=0),
        }
        if task == "delay":
            distance = np.abs(pd.Index(labels).get_indexer(truth) - pd.Index(labels).get_indexer(predicted))
            row["within_one_band"] = float(np.mean(distance <= 1))
            row["ordinal_mae"] = float(distance.mean())
        recalls = recall_score(truth, predicted, labels=list(labels), average=None, zero_division=0)
        row |= {f"recall[{label}]": value for label, value in zip(labels, recalls)}
        rows[decoding] = row
    return rows


def _run_task(
    task: str,
    features: pd.DataFrame,
    target: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    labels: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    oof: dict[str, list[np.ndarray]] = {}
    fold_rows = []
    truths = []
    for number, (train_positions, validation_positions) in enumerate(folds, start=1):
        train_idx = train_positions[target.iloc[train_positions].notna().to_numpy()]
        valid_idx = validation_positions[target.iloc[validation_positions].notna().to_numpy()]
        if not len(train_idx) or not len(valid_idx):
            continue
        y_train = target.iloc[train_idx].astype(str)
        x_train, x_valid = features.iloc[train_idx], features.iloc[valid_idx]
        fold_truth = target.iloc[valid_idx].astype(str).to_numpy()
        truths.append(fold_truth)
        fold_probabilities = {}
        for name, columns in FEATURE_SETS.items():
            start = perf_counter()
            model = build_landmark_pipeline(columns).fit(x_train.loc[:, list(columns)], y_train)
            raw = model.predict_proba(x_valid.loc[:, list(columns)])
            probabilities = _align_probability_columns(
                raw, tuple(map(str, model.classes_)), labels
            )
            oof.setdefault(name, []).append(probabilities)
            fold_probabilities[name] = probabilities
            logger.info("%s fold %d/%d %s: %.1fs", task, number, len(folds), name, perf_counter() - start)
        prior = HistoricalBandBaseline(group_columns=("dist_code",), labels=labels)
        prior.fit(x_train.loc[:, ["dist_code"]], y_train)
        district_probabilities = prior.predict_proba(x_valid.loc[:, ["dist_code"]])
        oof.setdefault("district_prior", []).append(district_probabilities)
        fold_probabilities["district_prior"] = district_probabilities
        majority = DummyClassifier(strategy="prior").fit(x_train, y_train)
        majority_probabilities = _align_probability_columns(
            majority.predict_proba(x_valid), tuple(map(str, majority.classes_)), labels
        )
        oof.setdefault("majority_prior", []).append(majority_probabilities)
        fold_probabilities["majority_prior"] = majority_probabilities
        for model_name, probabilities in fold_probabilities.items():
            for decoding, metrics in _scores(task, fold_truth, probabilities, labels).items():
                fold_rows.append(
                    {
                        "task": task,
                        "model": model_name,
                        "decoding": decoding,
                        "fold": number,
                        "rows": len(fold_truth),
                        **metrics,
                    }
                )
    truth = np.concatenate(truths)
    rows = []
    for model_name, parts in oof.items():
        for decoding, metrics in _scores(task, truth, np.vstack(parts), labels).items():
            rows.append({"task": task, "model": model_name, "decoding": decoding, "rows": len(truth), **metrics})
    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def main(landmark_days: int) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if not FIRST_LISTING_PATH.exists():
        raise FileNotFoundError(f"{FIRST_LISTING_PATH} not found; run scripts/export_first_listing.py")
    delay_all = load_dataset(eligible_only=False)
    activity = monthly_activity_table(delay_all)
    first_listing = pd.read_csv(FIRST_LISTING_PATH, dtype={"ddl_case_id": "string"}, parse_dates=["date_first_list"])
    disposal_all = pd.read_csv(
        DISPOSAL_DATA_PATH,
        dtype={"ddl_case_id": "string", "dist_code": "string", "court_no": "string"},
        parse_dates=["date_of_filing"],
    )
    core = (
        select_shared_cohort(delay_all)
        .merge(first_listing, on="ddl_case_id", how="left", validate="one_to_one")
        .merge(disposal_all.loc[:, ["ddl_case_id", TARGET_COLUMN]], on="ddl_case_id", how="left", validate="one_to_one")
        .sort_values(["date_of_filing", "ddl_case_id"], kind="stable")
        .reset_index(drop=True)
    )
    filed = pd.to_datetime(core["date_of_filing"])
    keep = filed.dt.year.between(2013, 2015) & pending_at_landmark(core, landmark_days=landmark_days)
    logger.info(
        "Landmark %d days: %d of %d 2013-2015 cases still pending (%.1f%%)",
        landmark_days, int(keep.sum()), int(filed.dt.year.between(2013, 2015).sum()),
        100 * keep.sum() / filed.dt.year.between(2013, 2015).sum(),
    )
    cohort = core.loc[keep].reset_index(drop=True)
    filing_features = build_shared_feature_frame(cohort, activity)
    features = build_landmark_features(cohort, activity, filing_features, landmark_days=landmark_days)
    folds = expanding_quarter_splits(cohort, min_training_quarters=3, allowed_years=(2013, 2014, 2015))
    group_target, _ = _disposal_targets(cohort[TARGET_COLUMN])

    task_results = [
        _run_task("delay", features, cohort["band"].astype(str), folds, BAND_LABELS),
        _run_task("disposal", features, group_target, folds, DISPOSAL_GROUP_LABELS),
    ]
    results = pd.concat([pooled for pooled, _ in task_results], ignore_index=True)
    fold_results = pd.concat([by_fold for _, by_fold in task_results], ignore_index=True)
    results = results.assign(landmark_days=landmark_days)
    fold_results = fold_results.assign(landmark_days=landmark_days)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"landmark_{landmark_days}d_cv_comparison.csv"
    results.to_csv(out, index=False)
    fold_out = REPORT_DIR / f"landmark_{landmark_days}d_cv_folds.csv"
    fold_results.to_csv(fold_out, index=False)
    columns = ["task", "model", "decoding", "rows", "accuracy", "macro_f1", "within_one_band", "ordinal_mae"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(results.loc[:, columns].round(3).to_string(index=False))
    print(f"Saved {out}")
    print(f"Saved {fold_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--landmark-days", type=int, default=LANDMARK_DAYS)
    main(parser.parse_args().landmark_days)
