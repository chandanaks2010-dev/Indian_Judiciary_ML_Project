import logging
import json
import os

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from scripts import train_joint_models as train
from disposal_category.config import NUMERIC_FEATURES
from delay_band.prediction import median_band


def test_app_reloads_changed_bundle_artifacts(tmp_path, monkeypatch):
    from app import app

    metadata = tmp_path / "model_metadata.json"
    model = tmp_path / "delay_pipeline.joblib"
    activity = tmp_path / "monthly_activity.csv"
    grouped = tmp_path / "disposal_pipeline.joblib"
    detail = tmp_path / "disposal_detail_pipeline.joblib"
    metadata.write_text('{"version": 1}', encoding="utf-8")
    joblib.dump("old", model)
    activity.write_text("key,month,value\n1,2015-01,1\n", encoding="utf-8")
    grouped.write_text("old group", encoding="utf-8")
    detail.write_text("old detail", encoding="utf-8")
    monkeypatch.setattr(app, "PREDICTION_ACTIVITY_PATH", activity)
    monkeypatch.setattr(app, "JOINT_MODELS_DIR", tmp_path)
    monkeypatch.setattr(
        app, "load_disposal_artifacts",
        lambda models_dir: (grouped.read_text(), detail.read_text()),
    )

    assert app.load_metadata(str(metadata))["version"] == 1
    assert app.load_model(str(model)) == "old"
    assert app.load_prediction_counts()["value"].iloc[0] == 1
    assert app.load_disposal_model() == ("old group", "old detail")

    files = (metadata, model, activity, grouped, detail)
    original_times = [path.stat().st_mtime_ns for path in files]
    metadata.write_text('{"version": 2}', encoding="utf-8")
    joblib.dump("new", model)
    activity.write_text("key,month,value\n1,2015-01,2\n", encoding="utf-8")
    grouped.write_text("new group", encoding="utf-8")
    detail.write_text("new detail", encoding="utf-8")
    for path, old_time in zip(files, original_times):
        os.utime(path, ns=(old_time + 2_000_000_000, old_time + 2_000_000_000))

    assert app.load_metadata(str(metadata))["version"] == 2
    assert app.load_model(str(model)) == "new"
    assert app.load_prediction_counts()["value"].iloc[0] == 2
    assert app.load_disposal_model() == ("new group", "new detail")


def test_cluster_bootstrap_matches_row_level_resampling(monkeypatch):
    labels = ("a", "b", "c")
    truth = np.array(["a", "b", "a", "b", "b", "a"])
    predicted = np.array(["a", "a", "b", "b", "a", "a"])
    probabilities = np.eye(len(labels))[[labels.index(label) for label in predicted]]
    districts = np.array(["1", "1", "2", "2", "3", "3"])
    monkeypatch.setattr(train, "BOOTSTRAP_REPLICATES", 50)

    result = train._cluster_intervals(
        truth, probabilities, labels, districts, task="test", split="cv", candidate="model"
    )
    rng = np.random.default_rng(train.RANDOM_STATE)
    groups = np.unique(districts)
    scores = []
    for _ in range(50):
        sample = rng.choice(groups, size=len(groups), replace=True)
        indices = np.concatenate([np.flatnonzero(districts == group) for group in sample])
        scores.append((
            accuracy_score(truth[indices], predicted[indices]),
            f1_score(truth[indices], predicted[indices], labels=list(labels), average="macro", zero_division=0),
        ))
    intervals = np.quantile(scores, [0.025, 0.975], axis=0)
    assert result["accuracy_ci_2_5"] == pytest.approx(intervals[0, 0])
    assert result["accuracy_ci_97_5"] == pytest.approx(intervals[1, 0])
    assert result["macro_f1_ci_2_5"] == pytest.approx(intervals[0, 1])
    assert result["macro_f1_ci_97_5"] == pytest.approx(intervals[1, 1])


def test_training_logs_fit_start_and_finish(caplog):
    features = pd.DataFrame({
        "dist_code": ["01"] * 9, "court": ["01-1"] * 9, "judge_position": ["jmfc"] * 9,
        **{name: [1.0] * 9 for name in NUMERIC_FEATURES},
    })
    target = pd.Series(["a", "b", "c"] * 3)
    with caplog.at_level(logging.INFO, logger=train.__name__):
        train._fit_candidate("disposal", "tree", DecisionTreeClassifier(), features, target)
    assert "Fitting disposal / tree on 9 rows" in caplog.text
    assert "Finished disposal / tree fit" in caplog.text


def test_started_secondary_evaluation_blocks_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "REPORT_DIR", tmp_path)
    (tmp_path / "secondary_2016_started.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already started"):
        train.main()


def test_legacy_frozen_selection_requires_review(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "REPORT_DIR", tmp_path)
    selection = {"selection_rule": train.SELECTION_RULE, "secondary_test_year": 2016}
    (tmp_path / "frozen_selection.json").write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(ValueError, match="obsolete disposal target"):
        train.main()


def test_stale_candidate_selection_requires_new_cv(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "REPORT_DIR", tmp_path)
    selection = {
        "selection_rule": train.SELECTION_RULE, "secondary_test_year": 2016,
        "target_protocol_version": train.TARGET_PROTOCOL_VERSION,
        "delay_decoding": "most_likely",
    }
    (tmp_path / "frozen_selection.json").write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(ValueError, match="different candidates, decoding, or calibration"):
        train.main(cv_only=True)


def test_cv_only_never_starts_2016(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "REPORT_DIR", tmp_path)
    selection = {
        "selection_rule": train.SELECTION_RULE, "secondary_test_year": 2016,
        "delay_candidate": "tree", "disposal_candidate": "tree",
        "delay_cv_summary": [{"candidate": "tree"}],
        "disposal_cv_summary": [{"candidate": "tree"}],
        "target_protocol_version": train.TARGET_PROTOCOL_VERSION,
        "candidate_set_version": train.CANDIDATE_SET_VERSION,
        "delay_decoding": train.DELAY_DECODING,
    }
    frozen = tmp_path / "frozen_selection.json"
    frozen.write_text(json.dumps(selection), encoding="utf-8")
    core = pd.DataFrame({
        "ddl_case_id": ["1"], "date_of_filing": [pd.Timestamp("2014-01-01")],
        "dist_code": ["01"], "band": [train.BAND_LABELS[0]], "disp_name_s": ["closed"],
    })
    monkeypatch.setattr(train, "load_dataset", lambda **kwargs: core)
    monkeypatch.setattr(train.pd, "read_csv", lambda *args, **kwargs: core)
    monkeypatch.setattr(train, "monthly_activity_table", lambda data: pd.DataFrame())
    monkeypatch.setattr(train, "select_shared_cohort", lambda data: data)
    monkeypatch.setattr(train, "build_shared_feature_frame", lambda data, activity: pd.DataFrame({"dist_code": ["01"]}))
    monkeypatch.setattr(train, "expanding_quarter_splits", lambda *args, **kwargs: [(np.array([0]), np.array([0]))])
    monkeypatch.setattr(train, "_delay_candidates", lambda: {"tree": object()})
    monkeypatch.setattr(train, "_disposal_candidates", lambda: {"tree": object()})

    def fake_cv(task, candidates, features, target, districts, folds, labels):
        prediction = {
            "truth": np.array([labels[0]]), "probabilities": np.eye(len(labels))[:1],
            "districts": np.array(["01"]), "predicted": np.array([labels[0]]), "indices": np.array([0]),
        }
        return pd.DataFrame(), {name: {"1": prediction} for name in ("tree", "district_prior", "majority_prior")}, {
            "scores": pd.DataFrame([{"candidate": "tree", "split": "cv_fold_1"}])
        }

    monkeypatch.setattr(train, "_evaluate_task_cv", fake_cv)
    monkeypatch.setattr(train, "_cluster_intervals", lambda *args, **kwargs: {})
    monkeypatch.setattr(train, "_reliability_frame", lambda *args: pd.DataFrame({"value": [1]}))
    monkeypatch.setattr(train, "_model_and_baselines", lambda *args, **kwargs: pytest.fail("2016 scoring started"))
    train.main(cv_only=True)
    assert not (tmp_path / "secondary_2016_started.json").exists()
    assert json.loads(frozen.read_text(encoding="utf-8")) == selection
    assert (tmp_path / "cv_only_selected_scores.csv").exists()


def test_disposal_targets_exclude_pending_and_audited_rare_labels():
    raw = pd.Series(["closed", "disposition var missing", None, "compounded", "convicted"])
    grouped, detailed = train._disposal_targets(raw)
    assert grouped.notna().tolist() == [True, False, False, False, True]
    assert detailed.notna().tolist() == grouped.notna().tolist()
    assert grouped.dropna().tolist() == ["Ended early", "Verdict"]
    with pytest.raises(ValueError, match="Unmapped recorded disposal labels"):
        train._disposal_targets(pd.Series(["unexpected label"]))


def test_delay_report_scores_use_median_decoding_as_app():
    labels = train.BAND_LABELS
    probs = np.array([[0.3, 0.4, 0.2, 0.1], [0.1, 0.1, 0.1, 0.7]])
    truth = np.array([labels[1], labels[3]])
    row, _ = train._score_rows(truth, probs, labels, task="delay", split="cv", candidate="model")
    assert train.DELAY_DECODING == "median"
    assert median_band(probs).tolist() == [labels[1], labels[3]]
    assert row["accuracy"] == 1
    assert row["within_one_band"] == 1
    assert row["mean_absolute_band_distance"] == 0
    assert row["long_delay_pr_auc"] == 1


def test_landmark_selection_requires_pooled_gain_and_fold_consistency():
    from delay_band.landmark import C_LANDMARK_CANDIDATE, LANDMARK_CANDIDATE_FEATURES

    scores = pd.DataFrame(
        [
            {"task": "delay", "model": model, "decoding": "median", "accuracy": accuracy, "macro_f1": macro_f1}
            for model, accuracy, macro_f1 in (
                ("A_filing_time", 0.319, 0.319),
                ("B_plus_first_listing", 0.347, 0.343),
                (C_LANDMARK_CANDIDATE, 0.351, 0.346),
                ("majority_prior", 0.221, 0.090),
            )
        ]
    )
    fold_scores = pd.DataFrame(
        [
            {
                "task": "delay",
                "model": model,
                "decoding": "median",
                "fold": fold,
                "accuracy": 0.35 if model == C_LANDMARK_CANDIDATE else 0.32,
                "macro_f1": (0.34 if fold < 9 else 0.30)
                if model == C_LANDMARK_CANDIDATE
                else 0.32,
            }
            for fold in range(1, 10)
            for model in ("A_filing_time", C_LANDMARK_CANDIDATE)
        ]
    )

    selection = train._select_landmark_candidate(scores, fold_scores)

    assert selection["selected_candidate"] == C_LANDMARK_CANDIDATE
    assert selection["feature_columns"] == list(LANDMARK_CANDIDATE_FEATURES[C_LANDMARK_CANDIDATE])
    assert selection["fold_consistency"]["macro_f1_wins"] == 8
    assert selection["secondary_2016_scored"] is False
    assert selection["lockbox_2017_q1_labels_used"] is False


def test_consistency_suppresses_small_cells():
    delays = np.array([train.BAND_LABELS[0]] * 90 + [train.BAND_LABELS[2]] * 10)
    outcomes = np.array(["Ended early"] * 100)
    delay_oof = {"model": {"1": {"indices": np.arange(100), "predicted": delays}}}
    disposal_oof = {"model": {"1": {"indices": np.arange(100), "predicted": outcomes}}}
    result = train._consistency_report(delay_oof, "model", disposal_oof, "model")
    assert result["suppressed"].all()
    assert result["value"].isna().all()
    assert result["rows"].isna().all()


def test_consistency_suppresses_combined_values_when_verdict_group_is_small():
    delays = np.array([train.BAND_LABELS[0]] * 150 + [train.BAND_LABELS[2]] * 50 + [train.BAND_LABELS[2]])
    outcomes = np.array(["Ended early"] * 200 + ["Verdict"])
    indices = np.arange(201)
    delay_oof = {"model": {"1": {"indices": indices, "predicted": delays}}}
    disposal_oof = {"model": {"1": {"indices": indices, "predicted": outcomes}}}
    result = train._consistency_report(delay_oof, "model", disposal_oof, "model").set_index("measure")
    assert result.loc["ended_early_predictions_<=1y", "value"] == pytest.approx(0.75)
    assert result.loc["verdict_predictions_>2y", "suppressed"]
    assert result.loc["directional_agreement_among_early_or_verdict", "suppressed"]
