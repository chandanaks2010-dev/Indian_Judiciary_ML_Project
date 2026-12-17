"""Reproduce supplementary, exploratory 2013-2015 CV evidence only.

The frozen joint selection and app artifacts are never changed. The disposal
parameter comparisons are descriptive and are not used to select a model.
"""
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit

from delay_band.config import BAND_LABELS, RANDOM_STATE
from delay_band.data import load_dataset
from delay_band.prediction import median_band, monthly_activity_table
from delay_band.splits import expanding_quarter_splits
from shared_features import DISPOSAL_GROUP_LABELS, build_shared_feature_frame, select_shared_cohort
from scripts.train_joint_models import (
    DISPOSAL_DATA_PATH,
    TARGET_COLUMN,
    _aligned_probabilities,
    _delay_candidates,
    _disposal_candidates,
    _disposal_targets,
    _fit_candidate,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "joint_modeling"
LOGGER = logging.getLogger(__name__)
CV_YEARS = (2013, 2014, 2015)


def decode(task, probabilities, labels):
    if task == "delay":
        return median_band(probabilities, labels)
    return np.asarray(labels, dtype=object)[probabilities.argmax(axis=1)]


def score(task, truth, probabilities, labels):
    predicted = decode(task, probabilities, labels)
    result = {
        "rows": len(truth),
        "accuracy": float(np.mean(truth == predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=list(labels), average="macro", zero_division=0)),
    }
    if task == "delay":
        positions = pd.Index(labels)
        result["ordinal_mae"] = float(np.abs(positions.get_indexer(truth) - positions.get_indexer(predicted)).mean())
        binary = np.isin(truth, labels[2:])
        if binary.any() and (~binary).any():
            result["long_delay_pr_auc"] = float(average_precision_score(binary, probabilities[:, 2:].sum(axis=1)))
    return result


def _fit(task, estimator, x, y):
    estimator = clone(estimator)
    if "n_jobs" in estimator.get_params(deep=False):
        estimator.set_params(n_jobs=2)
    return _fit_candidate(task, "fixed_or_descriptive_cv", estimator, x, y)


def _eligible_positions(target, positions):
    return positions[target.iloc[positions].notna().to_numpy()]


def _development_cohorts(core, disposal):
    if core["ddl_case_id"].tolist() != disposal["ddl_case_id"].tolist():
        raise ValueError("Delay and disposal cohorts do not match")
    mask = core["date_of_filing"].dt.year.isin(CV_YEARS)
    return core.loc[mask].reset_index(drop=True), disposal.loc[mask].reset_index(drop=True)


def _predict(model, x, labels):
    return _aligned_probabilities(model, x, labels)


def selected_calibration_curves(frame):
    """Extract selected-model curves from the legacy report's ordered blocks."""
    selected = []
    for task, labels in (("delay", BAND_LABELS), ("disposal", DISPOSAL_GROUP_LABELS)):
        rows = frame.loc[frame["task"].eq(task)].reset_index(drop=True)
        starts = rows["band"].ne(rows["band"].shift())
        ordered_labels = rows.loc[starts, "band"].tolist()
        if ordered_labels != list(labels) * 3:
            raise ValueError(f"Unexpected saved calibration block order for {task}")
        candidate_block = (starts & rows["band"].eq(labels[0])).cumsum()
        selected.append(rows.loc[candidate_block.eq(1)])
    return pd.concat(selected, ignore_index=True)


def _summaries(task, truth, probabilities, labels):
    prediction = decode(task, probabilities, labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=list(labels), zero_division=0
    )
    rows = []
    for i, label in enumerate(labels):
        binary = truth == label
        pr_auc = float(average_precision_score(binary, probabilities[:, i])) if binary.any() and (~binary).any() else np.nan
        rows.append({"task": task, "label": label, "precision": precision[i], "recall": recall[i],
                     "f1": f1[i], "support": support[i], "one_vs_rest_pr_auc": pr_auc})
    matrix = confusion_matrix(truth, prediction, labels=list(labels))
    confusion = [
        {"task": task, "actual": actual, "predicted": predicted, "count": int(matrix[i, j])}
        for i, actual in enumerate(labels) for j, predicted in enumerate(labels)
    ]
    return rows, confusion


def _slices(task, truth, probabilities, labels, metadata):
    rows = []
    for column in ("dist_code", "judge_position"):
        values = metadata[column].fillna("__missing__").astype(str).to_numpy()
        for value in np.unique(values):
            mask = values == value
            if mask.sum() < 100:
                continue
            counts = pd.Series(truth[mask]).value_counts()
            if ((counts > 0) & (counts < 30)).any():
                continue
            rows.append({"task": task, "slice": column, "value": value,
                         **score(task, truth[mask], probabilities[mask], labels)})
    return rows


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    all_delay = load_dataset(eligible_only=False)
    activity = monthly_activity_table(all_delay)
    disposal = pd.read_csv(
        DISPOSAL_DATA_PATH,
        dtype={"ddl_case_id": "string", "dist_code": "string", "court_no": "string"},
        parse_dates=["date_of_filing"],
    )
    order = ["date_of_filing", "ddl_case_id"]
    core = select_shared_cohort(all_delay).sort_values(order, kind="stable").reset_index(drop=True)
    disposal = select_shared_cohort(disposal).sort_values(order, kind="stable").reset_index(drop=True)
    core, disposal = _development_cohorts(core, disposal)
    if not core["date_of_filing"].dt.year.isin(CV_YEARS).all():
        raise RuntimeError("Only 2013-2015 cases may be evaluated")
    features = build_shared_feature_frame(core, activity)
    folds = expanding_quarter_splits(core, min_training_quarters=3, allowed_years=CV_YEARS)
    group, _ = _disposal_targets(disposal[TARGET_COLUMN])
    tasks = {
        "delay": (core["band"].astype(str), BAND_LABELS, _delay_candidates()["lightgbm"]),
        "disposal": (group, DISPOSAL_GROUP_LABELS, _disposal_candidates()["random_forest"]),
    }
    metrics, per_class, matrices, slices, importance, curves, searches, robustness = ([] for _ in range(8))
    threshold = []
    for task, (target, labels, estimator) in tasks.items():
        truths, probabilities, indices = [], [], []
        last_model = last_train = last_valid = None
        for number, (train, valid) in enumerate(folds, 1):
            train = _eligible_positions(target, train)
            valid = _eligible_positions(target, valid)
            LOGGER.info("%s fixed model: fold %d/%d", task, number, len(folds))
            model = _fit(task, estimator, features.iloc[train], target.iloc[train].astype(str))
            prob = _predict(model, features.iloc[valid], labels)
            truth = target.iloc[valid].astype(str).to_numpy()
            metrics.append({"task": task, "fold": number, **score(task, truth, prob, labels)})
            truths.append(truth)
            probabilities.append(prob)
            indices.append(valid)
            last_model, last_train, last_valid = model, train, valid
        truth = np.concatenate(truths)
        prob = np.vstack(probabilities)
        positions = np.concatenate(indices)
        class_rows, confusion_rows = _summaries(task, truth, prob, labels)
        per_class.extend(class_rows)
        matrices.extend(confusion_rows)
        slices.extend(_slices(task, truth, prob, labels, core.iloc[positions]))
        metrics.append({"task": task, "fold": "pooled_oof", **score(task, truth, prob, labels)})
        if task == "delay":
            actual = np.isin(truth, labels[2:])
            predicted = prob[:, 2:].sum(axis=1) >= 0.5
            for a in (False, True):
                for p in (False, True):
                    threshold.append({"threshold": 0.5, "actual_long": a, "predicted_long": p,
                                      "count": int(np.sum((actual == a) & (predicted == p)))})
        valid_truth = target.iloc[last_valid].astype(str).to_numpy()
        original = score(task, valid_truth, _predict(last_model, features.iloc[last_valid], labels), labels)["macro_f1"]
        rng = np.random.default_rng(RANDOM_STATE)
        for column in features.columns:
            shuffled = features.iloc[last_valid].copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            value = score(task, valid_truth, _predict(last_model, shuffled, labels), labels)["macro_f1"]
            importance.append({"task": task, "feature": column, "macro_f1_drop": original - value,
                               "fold": len(folds), "repeats": 1})
        for fraction in (0.5, 1.0):
            subset = last_train[:int(len(last_train) * fraction)]
            fitted = last_model if fraction == 1.0 else _fit(
                task, estimator, features.iloc[subset], target.iloc[subset].astype(str)
            )
            curves.append({"task": task, "fraction": fraction, "train_rows": len(subset),
                           **score(task, valid_truth, _predict(fitted, features.iloc[last_valid], labels), labels)})
        train, valid = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE).split(
            features, groups=core["dist_code"]
        ))
        for check in ("unseen_district", "decided_only"):
            if check == "decided_only":
                train, valid = folds[-1]
                decided = core["date_of_decision"].notna().to_numpy()
                train, valid = train[decided[train]], valid[decided[valid]]
            train, valid = _eligible_positions(target, train), _eligible_positions(target, valid)
            fitted = _fit(task, estimator, features.iloc[train], target.iloc[train].astype(str))
            actual = target.iloc[valid].astype(str).to_numpy()
            robustness.append({"task": task, "check": check,
                               **score(task, actual, _predict(fitted, features.iloc[valid], labels), labels)})
    # One-at-a-time changes across three hyperparameters, on the last three
    # chronological folds. This is diagnostic only and never changes selection.
    configurations = [
        ("frozen", {}),
        ("max_depth", {"max_depth": 12}),
        ("min_samples_leaf", {"min_samples_leaf": 50}),
        ("n_estimators", {"n_estimators": 100}),
    ]
    for name, changes in configurations:
        candidate = clone(tasks["disposal"][2]).set_params(**changes)
        for fold_index in range(len(folds) - 3, len(folds)):
            train, valid = folds[fold_index]
            train, valid = _eligible_positions(group, train), _eligible_positions(group, valid)
            start = perf_counter()
            model = _fit("disposal", candidate, features.iloc[train], group.iloc[train].astype(str))
            elapsed = perf_counter() - start
            truth = group.iloc[valid].astype(str).to_numpy()
            searches.append({"configuration": name, "fold": fold_index + 1,
                             "max_depth": candidate.max_depth, "min_samples_leaf": candidate.min_samples_leaf,
                             "n_estimators": candidate.n_estimators, "fit_seconds": elapsed,
                             **score("disposal", truth, _predict(model, features.iloc[valid], DISPOSAL_GROUP_LABELS),
                                     DISPOSAL_GROUP_LABELS)})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("metrics", metrics), ("per_class", per_class), ("confusion", matrices),
        ("threshold", threshold), ("error_slices", slices), ("permutation", importance),
        ("learning_curve", curves), ("disposal_search", searches), ("robustness", robustness),
    ):
        pd.DataFrame(rows).to_csv(OUTPUT / f"submission_cv_{name}.csv", index=False)
    LOGGER.info("Saved supplementary CV reports; 2016 and 2017 were not scored")


if __name__ == "__main__":
    main()
