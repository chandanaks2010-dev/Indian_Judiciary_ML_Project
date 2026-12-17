import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from disposal_category.config import FEATURES, FORBIDDEN_FEATURES, MODELS_DIR
from disposal_category.data import select_modelling_cohort
from disposal_category.features import build_feature_frame, build_model_pipeline
from disposal_category.prediction import PIPELINE_FILE, load_artifacts, predict_disposal


def _cases(n=60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "dist_code": rng.choice(["01", "02"], n),
            "court_no": rng.choice(["1", "2"], n),
            "judge_position": "jmfc",
            "type_name_s": "c.c.",
            "date_of_filing": pd.to_datetime("2014-01-01") + pd.to_timedelta(rng.integers(0, 700, n), "D"),
            "disp_name_s": rng.choice(["closed", "dismissed", "allowed"], n),
        }
    )


def _tiny_pipeline():
    cases = _cases()
    return build_model_pipeline(DecisionTreeClassifier(random_state=0)).fit(
        build_feature_frame(cases), cases["disp_name_s"]
    )


def test_no_target_leakage_in_features():
    assert not set(FEATURES) & set(FORBIDDEN_FEATURES)
    leaky = _cases().assign(
        purpose_name="x", date_of_decision="2016-01-01", delay_days=5, band="1", disp_name="1"
    )
    assert list(build_feature_frame(leaky).columns) == list(FEATURES)


def test_cohort_excludes_pending_and_rare_labels():
    rows = ["closed"] * 5 + ["disposition var missing"] * 5 + ["rare"] * 2
    data = pd.DataFrame({"disp_name_s": rows, "eligible": True, "bad_decision_date": False})
    cohort, _, dropped = select_modelling_cohort(data, min_rows=3)
    assert set(cohort["disp_name_s"]) == {"closed"}
    assert dropped == ["disposition var missing", "rare"] or "rare" in dropped


def test_missing_and_unseen_inputs_are_handled():
    pipeline = _tiny_pipeline()
    for case in ({}, {"dist_code": "unseen", "court_no": "99", "date_of_filing": None}):
        result = predict_disposal(pipeline, case)
        assert result["predicted_class"] in {"closed", "dismissed", "allowed"}
        assert result["probability_sum"] == pytest.approx(1.0)


@pytest.mark.skipif(not (MODELS_DIR / PIPELINE_FILE).exists(), reason="disposal model not trained")
def test_saved_model_returns_valid_classes_and_probabilities():
    artifacts = load_artifacts()
    labels = artifacts["class_labels"]
    for case in ({}, {"dist_code": "01", "date_of_filing": "2015-05-05"}, {"dist_code": "ZZZ"}):
        result = predict_disposal(artifacts["pipeline"], case)
        assert result["predicted_class"] in labels
        assert set(result["probabilities"]) == set(labels)
        assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert artifacts["feature_list"] == list(FEATURES)
