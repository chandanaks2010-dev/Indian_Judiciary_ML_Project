import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from disposal_category.config import FEATURES, FORBIDDEN_FEATURES, MODELS_DIR, NUMERIC_FEATURES
from disposal_category.data import select_modelling_cohort
from disposal_category.features import build_feature_frame, build_model_pipeline
from disposal_category.prediction import PIPELINE_FILE, load_artifacts, predict_disposal
from shared_features import (
    DISPOSAL_GROUP_LABELS,
    build_shared_activity,
    build_shared_feature_frame,
    select_shared_cohort,
)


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
            **{name: 0.0 for name in NUMERIC_FEATURES},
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
    data = pd.DataFrame(
        {
            "disp_name_s": rows,
            "eligible": True,
            "bad_decision_date": False,
            "type_name_s": "c.c.",
            "date_of_filing": pd.date_range("2013-01-01", periods=len(rows), freq="D"),
        }
    )
    cohort, _, dropped = select_modelling_cohort(data, min_rows=3)
    assert set(cohort["disp_name_s"]) == {"closed"}
    assert dropped == ["disposition var missing", "rare"] or "rare" in dropped


def test_shared_cohort_drops_mistagged_types_and_uses_same_leakage_safe_features():
    cases = _cases(8).assign(
        ddl_case_id=[str(index) for index in range(8)],
        eligible=True,
        bad_decision_date=False,
        type_name_s=["c.c.", "p.c.r.", "m.v.c.", "g and w.c.", "o.s.", "ex", "c.c.", "p.c.r."],
        date_of_decision=pd.to_datetime(["2015-01-01"] * 8),
        delay_days=20,
        band="1: <=1y",
        disp_name="1",
        disp_name_s="closed",
        purpose_name="not an input",
    )
    cohort = select_shared_cohort(cases)
    activity = build_shared_activity(cases)
    features = build_shared_feature_frame(cohort, activity)

    assert cohort["type_name_s"].tolist() == ["c.c.", "p.c.r.", "c.c.", "p.c.r."]
    assert list(features.columns) == list(FEATURES)
    assert not set(FEATURES).intersection(FORBIDDEN_FEATURES)
    assert "type_name_s" not in features
    assert set(DISPOSAL_GROUP_LABELS) == {
        "Verdict", "Settled", "Ended early", "Moved elsewhere", "Other"
    }


def test_delay_and_disposal_receive_identical_features_without_outcome_fields():
    cases = _cases(1).assign(
        eligible=True,
        bad_decision_date=False,
        ddl_case_id="case-1",
        date_of_decision=pd.Timestamp("2015-03-01"),
        delay_days=425,
        band="2: 1-2y",
        disp_name="22",
        disp_name_s="closed",
        purpose_name="judgement",
        type_name_s="c.c.",
    )
    activity = build_shared_activity(cases)
    before = build_shared_feature_frame(select_shared_cohort(cases), activity)
    cases.loc[0, ["date_of_decision", "delay_days", "band", "disp_name", "disp_name_s", "purpose_name"]] = [
        pd.Timestamp("2018-01-01"), 1700, "4: >3y", "99", "dismissed", "summons"
    ]
    after_activity = build_shared_activity(cases)
    after = build_shared_feature_frame(select_shared_cohort(cases), after_activity)

    pd.testing.assert_frame_equal(before, after)
    pd.testing.assert_frame_equal(before, build_feature_frame(before))


def test_shared_cohort_excludes_case_type_spelling_variants():
    types = ["c.c.", "m.v.c.", "g and w.c.", "G&W.C.", "o.s.", "ex", "crl.a", "crl.misc.", "cr", "cmc", "c.m.c."]
    cases = _cases(len(types)).assign(eligible=True, bad_decision_date=False, type_name_s=types)
    assert select_shared_cohort(cases)["type_name_s"].tolist() == ["c.c."]


def test_missing_and_unseen_inputs_are_handled():
    pipeline = _tiny_pipeline()
    with pytest.raises(ValueError, match="Missing required filing-time activity feature"):
        predict_disposal(pipeline, {})
    case = {
        "dist_code": "unseen",
        "court_no": "99",
        "date_of_filing": "2015-05-05",
        **{name: 0.0 for name in NUMERIC_FEATURES},
    }
    result = predict_disposal(pipeline, case)
    assert result["predicted_class"] in {"closed", "dismissed", "allowed"}
    assert result["probability_sum"] == pytest.approx(1.0)


@pytest.mark.skipif(
    not (MODELS_DIR / "model_metadata.json").exists(),
    reason="joint model bundle not trained",
)
def test_saved_model_returns_valid_classes_and_probabilities():
    artifacts = load_artifacts()
    labels = artifacts["class_labels"]
    base_activity = {name: 0.0 for name in NUMERIC_FEATURES}
    for case in (
        {"dist_code": "01", "date_of_filing": "2015-05-05", **base_activity},
        {"dist_code": "ZZZ", **base_activity},
    ):
        result = predict_disposal(artifacts["pipeline"], case)
        assert result["predicted_class"] in labels
        assert set(result["probabilities"]) == set(labels)
        assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert artifacts["feature_list"] == list(FEATURES)
