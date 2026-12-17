"""Train both filing-time models with one shared cohort and chronological protocol."""
import argparse
import json
import logging
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import TimeSeriesSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from delay_band.app_data import build_demo_priors
from delay_band.baselines import HistoricalBandBaseline
from delay_band.config import BAND_LABELS, RANDOM_STATE
from delay_band.data import load_dataset
from delay_band.landmark import (
    C_LANDMARK_CANDIDATE,
    LANDMARK_CANDIDATE_FEATURES,
    LANDMARK_DAYS,
    build_landmark_features,
    build_landmark_pipeline,
    pending_at_landmark,
)
from delay_band.metrics import calibration_table, classification_metrics, long_delay_metrics
from delay_band.prediction import build_prediction_pipeline, median_band, monthly_activity_table
from delay_band.splits import expanding_quarter_splits
from disposal_category.config import DATA_PATH as DISPOSAL_DATA_PATH
from disposal_category.config import NO_DISPOSITION_LABEL, TARGET_COLUMN
from disposal_category.features import build_model_pipeline
from shared_features import (
    DISPOSAL_GROUP_LABELS,
    DISPOSAL_GROUP_OF,
    EXCLUDED_DISPOSAL_LABELS,
    FORBIDDEN_FEATURES,
    build_shared_feature_frame,
    select_shared_cohort,
)

JOINT_MODELS_DIR = PROJECT_ROOT / "models" / "joint"
MODEL_METADATA_PATH = JOINT_MODELS_DIR / "model_metadata.json"
MODEL_OUTPUT_PATH = JOINT_MODELS_DIR / "delay_pipeline.joblib"
DISPOSAL_MODEL_PATH = JOINT_MODELS_DIR / "disposal_pipeline.joblib"
DISPOSAL_DETAIL_MODEL_PATH = JOINT_MODELS_DIR / "disposal_detail_pipeline.joblib"
LANDMARK_MODEL_PATH = JOINT_MODELS_DIR / "landmark_delay_pipeline.joblib"
LANDMARK_SELECTION_PATH = JOINT_MODELS_DIR / "landmark_delay_selection.json"
FIRST_LISTING_PATH = PROJECT_ROOT / "data" / "ni138_first_listing.csv"
ACTIVITY_PATH = JOINT_MODELS_DIR / "monthly_activity.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "joint_modeling"
LANDMARK_REPORT_DIR = PROJECT_ROOT / "reports" / "landmark"
LANDMARK_CV_PATH = LANDMARK_REPORT_DIR / "landmark_90d_cv_comparison.csv"
LANDMARK_FOLD_CV_PATH = LANDMARK_REPORT_DIR / "landmark_90d_cv_folds.csv"
SELECTION_RULE = "highest mean expanding-quarter CV macro F1; ties use candidate name"
BOOTSTRAP_REPLICATES = 1000
DELAY_DECODING = "median"
TARGET_PROTOCOL_VERSION = 2
# Bump whenever candidate definitions, decoding, or calibration change so stale selections are rejected.
CANDIDATE_SET_VERSION = 2
LANDMARK_SELECTION_VERSION = 1
logger = logging.getLogger(__name__)


def _disposal_targets(raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    labels = raw.astype("string")
    known = labels.notna() & labels.ne(NO_DISPOSITION_LABEL)
    unknown = set(labels.loc[known].unique()).difference(DISPOSAL_GROUP_OF, EXCLUDED_DISPOSAL_LABELS)
    if unknown:
        raise ValueError(f"Unmapped recorded disposal labels: {sorted(unknown)}")
    detail = labels.where(known & labels.isin(DISPOSAL_GROUP_OF))
    return detail.map(DISPOSAL_GROUP_OF), detail


def _select_landmark_candidate(
    cv_scores: pd.DataFrame,
    fold_scores: pd.DataFrame,
) -> dict[str, object]:
    required_scores = {"task", "model", "decoding", "accuracy", "macro_f1"}
    required_folds = {"task", "model", "decoding", "fold", "accuracy", "macro_f1"}
    if not required_scores.issubset(cv_scores.columns) or not required_folds.issubset(fold_scores.columns):
        raise ValueError("Landmark CV reports are missing required metric columns")

    delay_scores = cv_scores.loc[
        cv_scores["task"].eq("delay")
        & cv_scores["decoding"].eq("median")
        & cv_scores["model"].isin(
            ["A_filing_time", "B_plus_first_listing", C_LANDMARK_CANDIDATE, "majority_prior"]
        )
    ].set_index("model")
    required_models = {"A_filing_time", "B_plus_first_listing", C_LANDMARK_CANDIDATE, "majority_prior"}
    if not required_models.issubset(delay_scores.index):
        raise ValueError("Landmark CV report is missing delay candidates or the majority baseline")

    candidates = ("B_plus_first_listing", C_LANDMARK_CANDIDATE)
    selected_candidate = sorted(
        candidates,
        key=lambda name: (-float(delay_scores.loc[name, "macro_f1"]), name),
    )[0]
    selected = delay_scores.loc[selected_candidate]
    filing_time = delay_scores.loc["A_filing_time"]
    accuracy_gain = float(selected["accuracy"] - filing_time["accuracy"])
    macro_f1_gain = float(selected["macro_f1"] - filing_time["macro_f1"])
    if max(accuracy_gain, macro_f1_gain) < 0.02:
        raise ValueError("No landmark candidate clears the 2-point pooled CV gain threshold")

    delay_folds = fold_scores.loc[
        fold_scores["task"].eq("delay")
        & fold_scores["decoding"].eq("median")
        & fold_scores["model"].isin(["A_filing_time", selected_candidate])
    ]
    fold_comparison = delay_folds.pivot(index="fold", columns="model", values=["accuracy", "macro_f1"])
    if (
        len(fold_comparison) < 1
        or fold_comparison.isna().any().any()
        or not {"A_filing_time", selected_candidate}.issubset(fold_comparison["accuracy"].columns)
    ):
        raise ValueError("Landmark fold report does not contain paired A/candidate metrics")
    folds = len(fold_comparison)
    minimum_consistent_folds = int(np.ceil(0.8 * folds))
    accuracy_wins = int(
        (fold_comparison["accuracy"][selected_candidate] > fold_comparison["accuracy"]["A_filing_time"]).sum()
    )
    macro_f1_wins = int(
        (fold_comparison["macro_f1"][selected_candidate] > fold_comparison["macro_f1"]["A_filing_time"]).sum()
    )
    if max(accuracy_wins, macro_f1_wins) < minimum_consistent_folds:
        raise ValueError("Landmark candidate gains are not consistent across CV folds")

    def metric_values(row: pd.Series) -> dict[str, float]:
        return {
            column: float(row[column])
            for column in ("accuracy", "macro_f1", "within_one_band", "ordinal_mae")
            if column in row.index and pd.notna(row[column])
        }

    return {
        "version": LANDMARK_SELECTION_VERSION,
        "landmark_days": LANDMARK_DAYS,
        "selection_rule": "highest median-decoding pooled CV macro F1 among B/C; require a >=2-point gain and improvement in >=80% of folds",
        "selected_candidate": selected_candidate,
        "feature_columns": list(LANDMARK_CANDIDATE_FEATURES[selected_candidate]),
        "cv_validation_years": [2013, 2014, 2015],
        "selected_metrics": metric_values(selected),
        "filing_time_metrics": metric_values(filing_time),
        "majority_prior_metrics": metric_values(delay_scores.loc["majority_prior"]),
        "improvement_vs_filing_time": {
            "accuracy": accuracy_gain,
            "macro_f1": macro_f1_gain,
        },
        "fold_consistency": {
            "folds": folds,
            "minimum_wins_required": minimum_consistent_folds,
            "accuracy_wins": accuracy_wins,
            "macro_f1_wins": macro_f1_wins,
        },
        "lockbox_2017_q1_labels_used": False,
        "secondary_2016_scored": False,
    }


def _load_or_freeze_landmark_selection() -> dict[str, object]:
    if not LANDMARK_CV_PATH.exists() or not LANDMARK_FOLD_CV_PATH.exists():
        raise FileNotFoundError(
            "Landmark CV reports are missing; run scripts\\landmark_experiment.py before refitting."
        )
    candidate_selection = _select_landmark_candidate(
        pd.read_csv(LANDMARK_CV_PATH),
        pd.read_csv(LANDMARK_FOLD_CV_PATH),
    )
    if LANDMARK_SELECTION_PATH.exists():
        with LANDMARK_SELECTION_PATH.open(encoding="utf-8") as file:
            frozen = json.load(file)
        if (
            frozen.get("version") != LANDMARK_SELECTION_VERSION
            or frozen.get("selected_candidate") != candidate_selection["selected_candidate"]
            or frozen.get("feature_columns") != candidate_selection["feature_columns"]
            or frozen.get("landmark_days") != LANDMARK_DAYS
        ):
            raise ValueError("Existing landmark selection does not match the current CV evidence")
        return frozen
    LANDMARK_SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LANDMARK_SELECTION_PATH.open("x", encoding="utf-8") as file:
        json.dump(candidate_selection, file, indent=2)
    return candidate_selection


def _fit_landmark_delay_model(
    core: pd.DataFrame,
    activity: pd.DataFrame,
    selection: dict[str, object],
) -> tuple[object, int]:
    if "date_first_list" in core.columns:
        landmark_core = core.copy()
        landmark_core["date_first_list"] = pd.to_datetime(
            landmark_core["date_first_list"], errors="coerce"
        )
    else:
        if not FIRST_LISTING_PATH.exists():
            raise FileNotFoundError(
                f"{FIRST_LISTING_PATH} not found; run scripts\\export_first_listing.py"
            )
        first_listing = pd.read_csv(
            FIRST_LISTING_PATH,
            dtype={"ddl_case_id": "string"},
            parse_dates=["date_first_list"],
        )
        landmark_core = core.merge(
            first_listing, on="ddl_case_id", how="left", validate="one_to_one"
        )
    landmark_core = (
        landmark_core.sort_values(["date_of_filing", "ddl_case_id"], kind="stable")
        .reset_index(drop=True)
    )
    pending = pending_at_landmark(landmark_core, landmark_days=LANDMARK_DAYS)
    fit_data = landmark_core.loc[pending].reset_index(drop=True)
    filing_features = build_shared_feature_frame(fit_data, activity)
    features = build_landmark_features(
        fit_data, activity, filing_features, landmark_days=LANDMARK_DAYS
    )
    feature_columns = tuple(selection["feature_columns"])
    model = build_landmark_pipeline(feature_columns).fit(
        features.loc[:, list(feature_columns)],
        fit_data["band"].astype(str),
    )
    logger.info(
        "Fitted early-stage delay model on %d cases pending at %d days",
        len(fit_data), LANDMARK_DAYS,
    )
    return model, len(fit_data)


def _delay_candidates() -> dict[str, object]:
    return {
        "hist_gradient_boosting": build_prediction_pipeline(
            family="hist_gradient_boosting",
            model_params={"max_iter": 150, "min_samples_leaf": 100},
        ),
        "cumulative_ordinal_hgb": build_prediction_pipeline(
            family="cumulative_ordinal_hgb",
            model_params={"max_iter": 150, "min_samples_leaf": 100},
        ),
        "lightgbm": build_prediction_pipeline(
            family="lightgbm",
            model_params={
                "n_estimators": 200,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 50,
                "reg_lambda": 0.0,
                "class_weight": "balanced",
            },
        ),
    }


def _disposal_candidates() -> dict[str, object]:
    return {
        "decision_tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=50, class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=20, min_samples_leaf=20,
            class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=31,
            min_child_samples=50, class_weight="balanced", random_state=RANDOM_STATE,
            n_jobs=-1, verbose=-1,
        ),
    }


def _pipeline(task: str, estimator: object) -> object:
    if task == "delay":
        return estimator
    return build_model_pipeline(estimator)


def _calibrated(estimator: object) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        estimator=estimator,
        method="isotonic",
        cv=TimeSeriesSplit(n_splits=3),
    )


def _aligned_probabilities(model: object, features: pd.DataFrame, labels: tuple[str, ...]) -> np.ndarray:
    raw = model.predict_proba(features)
    classes = tuple(str(label) for label in model.classes_)
    return _align_probability_columns(raw, classes, labels)


def _align_probability_columns(
    raw: np.ndarray,
    classes: tuple[str, ...] | list[str] | np.ndarray,
    labels: tuple[str, ...],
) -> np.ndarray:
    raw = np.asarray(raw)
    aligned = np.zeros((raw.shape[0], len(labels)), dtype=float)
    for column, label in enumerate(classes):
        if label not in labels:
            raise ValueError(f"Model produced unknown target label: {label}")
        aligned[:, labels.index(label)] = raw[:, column]
    return aligned


def _score_rows(
    truth: np.ndarray,
    probabilities: np.ndarray,
    labels: tuple[str, ...],
    *,
    task: str,
    split: str,
    candidate: str,
) -> tuple[dict[str, object], pd.DataFrame]:
    predicted = (
        median_band(probabilities)
        if task == "delay" else np.asarray(labels, dtype=object)[probabilities.argmax(axis=1)]
    )
    row: dict[str, object] = {
        "task": task,
        "split": split,
        "candidate": candidate,
        "rows": int(len(truth)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=list(labels), average="macro", zero_division=0)),
    }
    if task == "delay":
        ordinal = classification_metrics(truth, predicted)
        distances = np.abs(pd.Index(labels).get_indexer(truth) - pd.Index(labels).get_indexer(predicted))
        row["within_one_band"] = float(np.mean(distances <= 1))
        row["mean_absolute_band_distance"] = ordinal["mean_absolute_band_distance"]
        is_long = np.isin(truth, BAND_LABELS[2:])
        if is_long.any() and (~is_long).any():
            row["long_delay_pr_auc"] = long_delay_metrics(truth, probabilities)["pr_auc"]
        else:
            logger.warning("%s %s: long-delay PR-AUC is undefined without both classes", task, split)
            row["long_delay_pr_auc"] = np.nan
    recall = recall_score(truth, predicted, labels=list(labels), average=None, zero_division=0)
    recall_frame = pd.DataFrame(
        {"task": task, "split": split, "candidate": candidate, "label": labels, "recall": recall}
    )
    return row, recall_frame


def _cluster_intervals(
    truth: np.ndarray,
    probabilities: np.ndarray,
    labels: tuple[str, ...],
    districts: np.ndarray,
    *,
    task: str,
    split: str,
    candidate: str,
) -> dict[str, object]:
    predicted = (
        median_band(probabilities, labels).tolist()
        if task == "delay"
        else np.asarray(labels, dtype=object)[probabilities.argmax(axis=1)].tolist()
    )
    predicted = np.asarray(predicted)
    predicted_codes = pd.Index(labels).get_indexer(predicted)
    groups, district_codes = np.unique(districts, return_inverse=True)
    truth_codes = pd.Index(labels).get_indexer(truth)
    if not len(groups) or (truth_codes < 0).any() or (predicted_codes < 0).any():
        raise ValueError("Bootstrap requires nonempty districts and known target labels")
    counts = np.zeros((len(groups), len(labels), len(labels)), dtype=np.int64)
    np.add.at(counts, (district_codes, truth_codes, predicted_codes), 1)
    rng = np.random.default_rng(RANDOM_STATE)
    values = np.empty((BOOTSTRAP_REPLICATES, 2), dtype=float)
    for replicate in range(BOOTSTRAP_REPLICATES):
        sampled = rng.choice(len(groups), size=len(groups), replace=True)
        confusion = counts[sampled].sum(axis=0)
        true_positive = np.diag(confusion)
        denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
        values[replicate, 0] = true_positive.sum() / confusion.sum()
        values[replicate, 1] = np.divide(
            2 * true_positive, denominator,
            out=np.zeros(len(labels), dtype=float), where=denominator != 0,
        ).mean()
    logger.info(
        "%s %s %s: finished %d district bootstrap replicates",
        task, split, candidate, BOOTSTRAP_REPLICATES,
    )
    return {
        "task": task,
        "split": split,
        "candidate": candidate,
        "accuracy_ci_2_5": float(np.quantile(values[:, 0], 0.025)),
        "accuracy_ci_97_5": float(np.quantile(values[:, 0], 0.975)),
        "macro_f1_ci_2_5": float(np.quantile(values[:, 1], 0.025)),
        "macro_f1_ci_97_5": float(np.quantile(values[:, 1], 0.975)),
        "district_clusters": int(len(groups)),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    }


def _fit_candidate(
    task: str,
    candidate: str,
    estimator: object,
    features: pd.DataFrame,
    target: pd.Series,
) -> CalibratedClassifierCV:
    logger.info("Fitting %s / %s on %d rows (3 isotonic calibration folds)", task, candidate, len(features))
    start = perf_counter()
    model = _calibrated(_pipeline(task, estimator)).fit(features, target)
    logger.info("Finished %s / %s fit in %.1f seconds", task, candidate, perf_counter() - start)
    return model


def _evaluate_task_cv(
    task: str,
    candidates: dict[str, object],
    features: pd.DataFrame,
    target: pd.Series,
    districts: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    labels: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, dict[str, object]], dict[str, pd.DataFrame]]:
    scores = []
    predictions: dict[str, dict[str, object]] = {}
    recalls = []
    for fold_number, (train_positions, validation_positions) in enumerate(folds, start=1):
        logger.info(
            "%s: CV fold %d/%d (%d training, %d validation rows)",
            task, fold_number, len(folds), len(train_positions), len(validation_positions),
        )
        train_mask = target.iloc[train_positions].notna().to_numpy()
        validation_mask = target.iloc[validation_positions].notna().to_numpy()
        train_indices = train_positions[train_mask]
        validation_indices = validation_positions[validation_mask]
        if not len(train_indices) or not len(validation_indices):
            continue
        y_train = target.iloc[train_indices].astype(str)
        y_validation = target.iloc[validation_indices].astype(str).to_numpy()
        x_train = features.iloc[train_indices]
        x_validation = features.iloc[validation_indices]
        fold_districts = districts.iloc[validation_indices].astype(str).to_numpy()
        fold_outputs = []
        for candidate, estimator in candidates.items():
            model = _fit_candidate(task, candidate, estimator, x_train, y_train)
            probabilities = _aligned_probabilities(model, x_validation, labels)
            fold_outputs.append((candidate, probabilities))
        district_prior = HistoricalBandBaseline(group_columns=("dist_code",), labels=labels)
        district_prior.fit(x_train.loc[:, ["dist_code"]], y_train)
        fold_outputs.append(
            ("district_prior", district_prior.predict_proba(x_validation.loc[:, ["dist_code"]]))
        )
        majority = DummyClassifier(strategy="prior").fit(x_train, y_train)
        fold_outputs.append(
            ("majority_prior", _aligned_probabilities(majority, x_validation, labels))
        )
        for candidate, probabilities in fold_outputs:
            result, recall_frame = _score_rows(
                y_validation, probabilities, labels,
                task=task, split=f"cv_fold_{fold_number}", candidate=candidate,
            )
            scores.append(result)
            recalls.append(recall_frame)
            predictions.setdefault(candidate, {})[str(fold_number)] = {
                "indices": validation_indices,
                "truth": y_validation,
                "probabilities": probabilities,
                "districts": fold_districts,
                "predicted": (
                    median_band(probabilities, labels)
                    if task == "delay"
                    else np.asarray(labels, dtype=object)[probabilities.argmax(axis=1)]
                ),
            }
    score_frame = pd.DataFrame(scores)
    summary = (
        score_frame.loc[score_frame["candidate"].isin(candidates)]
        .groupby("candidate", as_index=False)
        .agg(mean_cv_macro_f1=("macro_f1", "mean"), mean_cv_accuracy=("accuracy", "mean"))
        .sort_values(["mean_cv_macro_f1", "candidate"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return summary, predictions, {
        "scores": score_frame,
        "recalls": pd.concat(recalls, ignore_index=True) if recalls else pd.DataFrame(),
    }


def _merge_oof(predictions: dict[str, dict[str, object]], candidate: str) -> dict[str, np.ndarray]:
    folds = list(predictions[candidate].values())
    return {
        key: np.concatenate([fold[key] for fold in folds])
        for key in ("truth", "probabilities", "districts", "predicted")
    }


def _model_and_baselines(
    task: str,
    best: str,
    estimator: object,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    districts: pd.Series,
    labels: tuple[str, ...],
) -> tuple[object, list[dict[str, object]], list[pd.DataFrame], list[dict[str, object]]]:
    trained = _fit_candidate(task, best, estimator, x_train, y_train)
    outputs = [("selected_model", trained.predict_proba(x_test), trained.classes_)]
    district_prior = HistoricalBandBaseline(group_columns=("dist_code",), labels=labels)
    district_prior.fit(x_train.loc[:, ["dist_code"]], y_train)
    outputs.append(("district_prior", district_prior.predict_proba(x_test.loc[:, ["dist_code"]]), labels))
    majority = DummyClassifier(strategy="prior").fit(x_train, y_train)
    outputs.append(("majority_prior", majority.predict_proba(x_test), majority.classes_))

    rows, recalls, intervals = [], [], []
    for candidate_name, raw_probabilities, class_order in outputs:
        aligned = _align_probability_columns(
            raw_probabilities,
            tuple(str(label) for label in class_order),
            labels,
        )
        row, recall = _score_rows(
            y_test.astype(str).to_numpy(), aligned, labels, task=task,
            split="secondary_2016", candidate=candidate_name,
        )
        rows.append(row)
        recalls.append(recall)
        intervals.append(
            _cluster_intervals(
                y_test.astype(str).to_numpy(), aligned, labels,
                districts.astype(str).to_numpy(), task=task,
                split="secondary_2016", candidate=candidate_name,
            )
        )
    return trained, rows, recalls, intervals


def _reliability_frame(
    truth: np.ndarray,
    probabilities: np.ndarray,
    labels: tuple[str, ...],
    task: str,
    split: str,
) -> pd.DataFrame:
    frame = calibration_table(truth, probabilities, labels=labels, n_bins=10)
    frame.insert(0, "task", task)
    frame.insert(1, "split", split)
    return frame


def _save_joint_reports(
    cv_scores: list[pd.DataFrame],
    selected_scores: list[dict[str, object]],
    recalls: list[pd.DataFrame],
    intervals: list[dict[str, object]],
    calibrations: list[pd.DataFrame],
    consistency: pd.DataFrame,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(cv_scores, ignore_index=True).to_csv(REPORT_DIR / "cv_model_scores.csv", index=False)
    selected_frame = pd.DataFrame(selected_scores)
    selected_frame.loc[selected_frame["split"].eq("cv_oof_selected")].to_csv(
        REPORT_DIR / "cv_oof_selected_scores.csv", index=False
    )
    selected_frame.loc[selected_frame["split"].eq("secondary_2016")].to_csv(
        REPORT_DIR / "secondary_2016_scores.csv", index=False
    )
    pd.concat(recalls, ignore_index=True).to_csv(REPORT_DIR / "per_class_recall.csv", index=False)
    pd.DataFrame(intervals).to_csv(REPORT_DIR / "district_bootstrap_intervals.csv", index=False)
    pd.concat(calibrations, ignore_index=True).to_csv(REPORT_DIR / "calibration_curves.csv", index=False)
    consistency.to_csv(REPORT_DIR / "cross_task_consistency.csv", index=False)


def _consistency_report(delay_oof: dict, delay_best: str, disposal_oof: dict, disposal_best: str) -> pd.DataFrame:
    delay_pairs = []
    disposal_pairs = []
    for fold_key, delay_fold in delay_oof[delay_best].items():
        if fold_key not in disposal_oof[disposal_best]:
            continue
        disposal_fold = disposal_oof[disposal_best][fold_key]
        common = np.intersect1d(delay_fold["indices"], disposal_fold["indices"], assume_unique=True)
        if len(common):
            delay_pairs.extend(delay_fold["predicted"][pd.Index(delay_fold["indices"]).get_indexer(common)])
            disposal_pairs.extend(disposal_fold["predicted"][pd.Index(disposal_fold["indices"]).get_indexer(common)])
    delays = np.asarray(delay_pairs, dtype=str)
    outcomes = np.asarray(disposal_pairs, dtype=str)
    early = outcomes == "Ended early"
    verdict = outcomes == "Verdict"
    expected = early | verdict
    consistent = (early & (delays == BAND_LABELS[0])) | (verdict & np.isin(delays, BAND_LABELS[2:]))
    rows = []
    for name, mask, agreement in (
        ("ended_early_predictions_<=1y", early, delays == BAND_LABELS[0]),
        ("verdict_predictions_>2y", verdict, np.isin(delays, BAND_LABELS[2:])),
        ("directional_agreement_among_early_or_verdict", expected, consistent),
        ("directional_disagreement_among_early_or_verdict", expected, ~consistent),
    ):
        total = int(mask.sum())
        positive = int(agreement[mask].sum())
        suppressed = total < 100 or any(0 < count < 30 for count in (positive, total - positive))
        rows.append({
            "measure": name,
            "value": np.nan if suppressed else positive / total,
            "rows": np.nan if suppressed else total,
            "suppressed": suppressed,
        })
    if rows[0]["suppressed"] or rows[1]["suppressed"]:
        for row in rows[2:]:
            row.update(value=np.nan, rows=np.nan, suppressed=True)
    return pd.DataFrame(rows)


def main(*, cv_only: bool = False, fit_app: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logger.info("Starting joint training; 2017 Q1 lockbox labels will not be scored")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frozen_selection_path = REPORT_DIR / "frozen_selection.json"
    one_time_2016_path = REPORT_DIR / "secondary_2016_scores.csv"
    started_2016_path = REPORT_DIR / "secondary_2016_started.json"
    uncertain_2016_path = REPORT_DIR / "secondary_2016_prior_attempt_unknown.json"
    if not cv_only and (one_time_2016_path.exists() or started_2016_path.exists() or uncertain_2016_path.exists()):
        raise FileExistsError(
            "The one-time 2016 secondary evaluation was already started or reported. "
            "Do not rerun this trainer; inspect the saved run before any further evaluation."
        )
    frozen_selection = None
    if frozen_selection_path.exists():
        with frozen_selection_path.open(encoding="utf-8") as file:
            frozen_selection = json.load(file)
        if (
            frozen_selection.get("selection_rule") != SELECTION_RULE
            or frozen_selection.get("secondary_test_year") != 2016
        ):
            raise ValueError("Existing frozen selection has an unexpected protocol")
        if frozen_selection.get("target_protocol_version") != TARGET_PROTOCOL_VERSION:
            raise ValueError("Frozen selection uses an obsolete disposal target; archive it and rerun CV")
        if (
            frozen_selection.get("candidate_set_version") != CANDIDATE_SET_VERSION
            or frozen_selection.get("delay_decoding") != DELAY_DECODING
        ):
            raise ValueError(
                "Frozen selection was made with different candidates, decoding, or calibration; "
                "archive it and rerun CV"
            )
        if not cv_only and frozen_selection.get("secondary_2016_start_marker_version") != 1:
            raise RuntimeError(
                "This frozen selection predates the 2016 start marker. A missing 2016 report "
                "does not prove scoring did not start. Inspect the prior run before resuming."
            )
        logger.info("Using existing frozen selection; only selected candidates will be refit")
    resumed_selection = frozen_selection is not None
    logger.info("Loading datasets and building month-strict activity features")
    delay_all = load_dataset(eligible_only=False)
    disposal_all = pd.read_csv(
        DISPOSAL_DATA_PATH,
        dtype={"ddl_case_id": "string", "dist_code": "string", "court_no": "string"},
        parse_dates=["date_of_filing"],
    )
    activity = monthly_activity_table(delay_all)
    # Chronological row order is required by the TimeSeriesSplit calibration folds.
    chronological = ["date_of_filing", "ddl_case_id"]
    core = (
        select_shared_cohort(delay_all)
        .sort_values(chronological, kind="stable")
        .reset_index(drop=True)
    )
    disposal_core = (
        select_shared_cohort(disposal_all)
        .sort_values(chronological, kind="stable")
        .reset_index(drop=True)
    )
    if core["ddl_case_id"].tolist() != disposal_core["ddl_case_id"].tolist():
        raise ValueError("Delay and disposal files do not describe the same shared cohort")
    features = build_shared_feature_frame(core, activity)
    if FORBIDDEN_FEATURES.intersection(features.columns):
        raise ValueError("A forbidden target or post-filing field entered the shared features")

    filed = pd.to_datetime(core["date_of_filing"])
    train_mask = filed.dt.year.between(2013, 2015)
    test_mask = filed.dt.year.eq(2016)
    train_rows = np.flatnonzero(train_mask.to_numpy())
    test_rows = np.flatnonzero(test_mask.to_numpy())
    cv_core = core.iloc[train_rows].reset_index(drop=True)
    cv_features = features.iloc[train_rows].reset_index(drop=True)
    folds = expanding_quarter_splits(
        cv_core,
        min_training_quarters=3,
        allowed_years=(2013, 2014, 2015),
    )
    logger.info("Shared cohort: %d rows; %d expanding-quarter CV folds", len(core), len(folds))
    district = core["dist_code"].astype(str)
    y_delay = core["band"].astype(str)
    group_names = set(DISPOSAL_GROUP_OF)
    group_target, detail_target = _disposal_targets(disposal_core[TARGET_COLUMN])
    known_disposal = group_target.notna()
    detail_labels = tuple(sorted(group_names))

    delay_candidates = _delay_candidates()
    disposal_candidates = _disposal_candidates()
    if frozen_selection is not None:
        delay_cv = pd.DataFrame(frozen_selection["delay_cv_summary"])
        disposal_cv = pd.DataFrame(frozen_selection["disposal_cv_summary"])
        delay_best = str(frozen_selection["delay_candidate"])
        disposal_best = str(frozen_selection["disposal_candidate"])
        if (
            delay_cv.empty
            or disposal_cv.empty
            or str(delay_cv.iloc[0]["candidate"]) != delay_best
            or str(disposal_cv.iloc[0]["candidate"]) != disposal_best
            or delay_best not in delay_candidates
            or disposal_best not in disposal_candidates
        ):
            raise ValueError("Frozen CV summary does not match the recorded selection")
        delay_cv_candidates = {delay_best: delay_candidates[delay_best]}
        disposal_cv_candidates = {disposal_best: disposal_candidates[disposal_best]}
    else:
        delay_cv_candidates = delay_candidates
        disposal_cv_candidates = disposal_candidates
    delay_cv, delay_oof, delay_parts = _evaluate_task_cv(
        "delay", delay_cv_candidates, cv_features, y_delay.iloc[train_rows].reset_index(drop=True),
        district.iloc[train_rows].reset_index(drop=True), folds, BAND_LABELS,
    )
    disposal_cv, disposal_oof, disposal_parts = _evaluate_task_cv(
        "disposal", disposal_cv_candidates, cv_features,
        group_target.iloc[train_rows].reset_index(drop=True),
        district.iloc[train_rows].reset_index(drop=True), folds, DISPOSAL_GROUP_LABELS,
    )
    if frozen_selection is None:
        delay_best = str(delay_cv.iloc[0]["candidate"])
        disposal_best = str(disposal_cv.iloc[0]["candidate"])
    _, detail_oof, detail_parts = _evaluate_task_cv(
        "disposal_detail",
        {disposal_best: disposal_candidates[disposal_best]},
        cv_features,
        detail_target.iloc[train_rows].reset_index(drop=True),
        district.iloc[train_rows].reset_index(drop=True),
        folds,
        detail_labels,
    )
    if frozen_selection is None:
        frozen_selection = {
            "selection_rule": SELECTION_RULE,
            "delay_candidate": delay_best,
            "disposal_candidate": disposal_best,
            "delay_cv_summary": delay_cv.to_dict(orient="records"),
            "disposal_cv_summary": disposal_cv.to_dict(orient="records"),
            "cv_validation_years": [2013, 2014, 2015],
            "secondary_test_year": 2016,
            "secondary_2016_start_marker_version": 1,
            "target_protocol_version": TARGET_PROTOCOL_VERSION,
            "delay_decoding": DELAY_DECODING,
            "candidate_set_version": CANDIDATE_SET_VERSION,
            "lockbox_2017_q1_labels_used": False,
        }
        with frozen_selection_path.open("x", encoding="utf-8") as file:
            json.dump(frozen_selection, file, indent=2)

    selected_cv_scores = []
    selected_recall_frames = []
    intervals = []
    calibrations = []
    logger.info("Computing selected CV metrics and district bootstrap intervals")
    for task, best, predictions, labels in (
        ("delay", delay_best, delay_oof, BAND_LABELS),
        ("disposal", disposal_best, disposal_oof, DISPOSAL_GROUP_LABELS),
        ("disposal_detail", disposal_best, detail_oof, detail_labels),
    ):
        for candidate in (best, "district_prior", "majority_prior"):
            oof = _merge_oof(predictions, candidate)
            row, recall = _score_rows(
                oof["truth"], oof["probabilities"], labels, task=task,
                split="cv_oof_selected", candidate=candidate,
            )
            selected_cv_scores.append(row)
            selected_recall_frames.append(recall)
            intervals.append(
                _cluster_intervals(
                    oof["truth"], oof["probabilities"], labels, oof["districts"],
                    task=task, split="cv_oof_selected", candidate=candidate,
                )
            )
            calibrations.append(
                _reliability_frame(oof["truth"], oof["probabilities"], labels, task, "cv_oof_selected")
            )

    consistency = _consistency_report(delay_oof, delay_best, disposal_oof, disposal_best)
    if cv_only:
        cv_results = pd.concat(
            [
                delay_parts["scores"].assign(target="delay"),
                disposal_parts["scores"].assign(target="disposal"),
                detail_parts["scores"].assign(target="disposal_detail"),
            ],
            ignore_index=True,
        )
        cv_scores_path = REPORT_DIR / "cv_only_model_scores.csv"
        if resumed_selection and cv_scores_path.exists():
            logger.info("Preserving existing full candidate CV scores")
        else:
            cv_results.to_csv(cv_scores_path, index=False)
        pd.DataFrame(selected_cv_scores).to_csv(REPORT_DIR / "cv_only_selected_scores.csv", index=False)
        pd.concat(selected_recall_frames, ignore_index=True).to_csv(REPORT_DIR / "cv_only_per_class_recall.csv", index=False)
        pd.DataFrame(intervals).to_csv(REPORT_DIR / "cv_only_bootstrap_intervals.csv", index=False)
        pd.concat(calibrations, ignore_index=True).to_csv(REPORT_DIR / "cv_only_calibration_curves.csv", index=False)
        consistency.to_csv(REPORT_DIR / "cv_only_cross_task_consistency.csv", index=False)
        logger.info("Saved CV-only reports; 2016 was not scored")
        if not fit_app:
            return
    else:
        test_core = core.iloc[test_rows]
        test_features = features.iloc[test_rows]
        train_features = features.iloc[train_rows]
        model_scores, model_recalls, model_intervals = [], [], []
        with started_2016_path.open("x", encoding="utf-8") as file:
            json.dump({"year": 2016, "delay_candidate": delay_best, "disposal_candidate": disposal_best}, file, indent=2)
        logger.info("Starting previously viewed 2016 secondary evaluation")
        for task, best, candidates, labels, target in (
            ("delay", delay_best, delay_candidates, BAND_LABELS, y_delay),
            ("disposal", disposal_best, disposal_candidates, DISPOSAL_GROUP_LABELS, group_target),
            ("disposal_detail", disposal_best, disposal_candidates, detail_labels, detail_target),
        ):
            train_valid = target.iloc[train_rows].notna()
            test_valid = target.iloc[test_rows].notna()
            task_train_features = train_features.loc[train_valid.to_numpy()]
            task_test_features = test_features.loc[test_valid.to_numpy()]
            task_train_target = target.iloc[train_rows].loc[train_valid].astype(str)
            task_test_target = target.iloc[test_rows].loc[test_valid].astype(str)
            task_districts = test_core.loc[test_valid.to_numpy(), "dist_code"].astype(str)
            trained, rows, recalls, intervals_for_task = _model_and_baselines(
                task, best, candidates[best], task_train_features, task_train_target,
                task_test_features, task_test_target, task_districts, labels,
            )
            model_scores.extend(rows)
            model_recalls.extend(recalls)
            model_intervals.extend(intervals_for_task)
            calibrations.append(
                _reliability_frame(
                    task_test_target.to_numpy(), _aligned_probabilities(trained, task_test_features, labels),
                    labels, task, "secondary_2016",
                )
            )
        selected_recall_frames.extend(model_recalls)
        intervals.extend(model_intervals)

    # The secondary detailed-category predictor shares the selected grouped model family.
    detail_mask = detail_target.notna()
    logger.info("Refitting final app models on the full shared cohort")
    detailed_estimator = _disposal_candidates()[disposal_best]
    detailed_model = _fit_candidate(
        "disposal_detail",
        disposal_best,
        detailed_estimator,
        features.loc[detail_mask],
        detail_target.loc[detail_mask].astype(str),
    )

    # Refit both primary models on the same full 2013-2016 shared cohort for the app.
    app_delay = _fit_candidate("delay", delay_best, delay_candidates[delay_best], features, y_delay)
    app_disposal = _fit_candidate(
        "disposal",
        disposal_best,
        disposal_candidates[disposal_best],
        features.loc[known_disposal],
        group_target.loc[known_disposal].astype(str),
    )
    landmark_selection = None
    landmark_model = None
    landmark_training_rows = None
    if fit_app:
        landmark_selection = _load_or_freeze_landmark_selection()
        landmark_model, landmark_training_rows = _fit_landmark_delay_model(
            core, activity, landmark_selection
        )
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DISPOSAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(app_delay, MODEL_OUTPUT_PATH, compress=3)
    joblib.dump(app_disposal, DISPOSAL_MODEL_PATH, compress=3)
    joblib.dump(detailed_model, DISPOSAL_DETAIL_MODEL_PATH, compress=3)
    if landmark_model is not None:
        joblib.dump(landmark_model, LANDMARK_MODEL_PATH, compress=3)
    activity.to_csv(ACTIVITY_PATH, index=False)
    logger.info("Saved model pipelines and activity table; writing metadata and reports")

    delay_prior = build_demo_priors(core)
    courts = {}
    for (district_code, court_no), group in core.groupby(["dist_code", "court_no"], sort=True):
        designations = group["judge_position"].astype(str).value_counts()
        courts.setdefault(str(district_code), []).append(
            {
                "court_no": str(court_no),
                "judge_positions": designations.index.tolist(),
                "training_cases": int(len(group)),
            }
        )
    manifest = {
        "version": 1,
        "model_bundle": "joint-filing-time-models",
        "protocol": "exploratory post-lockbox change; no 2017 Q1 labels used or scored",
        "selection_rule": SELECTION_RULE,
        "cohort": {
            "years": [2013, 2014, 2015, 2016],
            "eligible_rows": int(len(core)),
            "mis_tagged_case_types_excluded": ["M.V.C.", "G&W.C.", "O.S.", "Ex.", "Crl.A.", "Crl.Misc.", "CR", "CMC"],
            "features": list(features.columns),
            "feature_cutoff": "strictly before the filing month",
        },
        "delay": {
            **delay_prior,
            "labels": list(BAND_LABELS),
            "selected_candidate": delay_best,
            "selection_rule": SELECTION_RULE,
            "training_years": [2013, 2014, 2015, 2016],
            "selected_decoding": DELAY_DECODING,
            "courts": courts,
            "purpose": "Exploratory historical research only; not legal advice or individual-case ranking.",
        },
        "disposal": {
            "labels": list(DISPOSAL_GROUP_LABELS),
            "detailed_labels": sorted(map(str, detail_target.loc[detail_mask].unique())),
            "excluded_detailed_labels": sorted(EXCLUDED_DISPOSAL_LABELS),
            "selected_candidate": disposal_best,
            "selection_rule": SELECTION_RULE,
            "training_years": [2013, 2014, 2015, 2016],
            "calibration": "isotonic; 3 chronological TimeSeriesSplit folds within each training set",
            "detailed_probabilities_calibrated": True,
        },
        "secondary_test": {
            "year": 2016,
            "status": "not scored in this run; prior attempt status unknown" if cv_only else
            "reported once after selection; previously viewed historically",
        },
        "target_protocol_version": TARGET_PROTOCOL_VERSION,
        "artifacts": {
            "delay_model": str(MODEL_OUTPUT_PATH.relative_to(PROJECT_ROOT)),
            "disposal_model": str(DISPOSAL_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "disposal_detail_model": str(DISPOSAL_DETAIL_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "activity": str(ACTIVITY_PATH.relative_to(PROJECT_ROOT)),
        },
    }
    if landmark_selection is not None and landmark_training_rows is not None:
        manifest["landmark_delay"] = {
            "model_artifact": str(LANDMARK_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "selection_artifact": str(LANDMARK_SELECTION_PATH.relative_to(PROJECT_ROOT)),
            "selected_candidate": landmark_selection["selected_candidate"],
            "landmark_days": LANDMARK_DAYS,
            "training_years": [2013, 2014, 2015, 2016],
            "training_rows": landmark_training_rows,
            "cv_validation_years": [2013, 2014, 2015],
            "cv_metrics": landmark_selection["selected_metrics"],
            "majority_prior_metrics": landmark_selection["majority_prior_metrics"],
            "fold_consistency": landmark_selection["fold_consistency"],
            "feature_cutoff": "court activity strictly before the landmark month",
        }
    with MODEL_METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    cv_results = pd.concat(
        [
            delay_parts["scores"].assign(target="delay"),
            disposal_parts["scores"].assign(target="disposal"),
            detail_parts["scores"].assign(target="disposal_detail"),
        ],
        ignore_index=True,
    )
    if not cv_only:
        _save_joint_reports(
            [cv_results], selected_cv_scores + model_scores, selected_recall_frames,
            intervals, calibrations, consistency,
        )
    print(
        f"Selected delay={delay_best}, disposal={disposal_best} by expanding-quarter CV macro F1. "
        f"Saved both models and shared metadata to {MODEL_METADATA_PATH}."
    )
    print("2016 is secondary; 2017 Q1 lockbox labels were not used or scored.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--cv-only",
        action="store_true",
        help="Rebuild CV reports without scoring 2016 or fitting app models.",
    )
    group.add_argument(
        "--cv-and-app",
        action="store_true",
        help="Rebuild CV reports and fit both app models without scoring 2016.",
    )
    args = parser.parse_args()
    main(cv_only=args.cv_only or args.cv_and_app, fit_app=args.cv_and_app)
