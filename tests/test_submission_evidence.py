import numpy as np
import pandas as pd
import pytest

from delay_band.config import BAND_LABELS
from shared_features import DISPOSAL_GROUP_LABELS
from submission_evidence import (
    _development_cohorts, _eligible_positions, _summaries, decode, score, selected_calibration_curves,
)


def test_supplementary_delay_metrics_use_median_decoding():
    labels = ("short", "middle", "long", "very long")
    probabilities = np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.1, 0.2, 0.6]])
    truth = np.array(["middle", "long"])
    assert decode("delay", probabilities, labels).tolist() == ["middle", "very long"]
    result = score("delay", truth, probabilities, labels)
    assert result["ordinal_mae"] == 0.5
    assert result["long_delay_pr_auc"] == 1.0


def test_supplementary_disposal_excludes_missing_targets_and_reports_classes():
    target = pd.Series(["a", None, "b"])
    indices = _eligible_positions(target, np.arange(3))
    assert indices.tolist() == [0, 2]
    truth = target.iloc[indices].to_numpy()
    probabilities = np.array([[0.9, 0.1], [0.8, 0.2]])
    rows, matrix = _summaries("disposal", truth, probabilities, ("a", "b"))
    assert rows[1]["recall"] == 0.0
    assert sum(row["count"] for row in matrix) == 2
    assert "ordinal_mae" not in score("disposal", truth, probabilities, ("a", "b"))


def test_saved_calibration_blocks_only_include_selected_models():
    rows = [
        {"task": task, "band": label, "block": block}
        for task, labels in (("delay", BAND_LABELS), ("disposal", DISPOSAL_GROUP_LABELS))
        for block in range(3)
        for label in labels
    ]
    frame = pd.DataFrame(rows)
    selected = selected_calibration_curves(frame)
    assert set(selected["block"]) == {0}
    assert len(selected) == len(BAND_LABELS) + len(DISPOSAL_GROUP_LABELS)
    with pytest.raises(ValueError, match="calibration block order"):
        selected_calibration_curves(frame.iloc[:-1])


def test_supplementary_cohort_never_includes_2016_or_2017():
    cases = pd.DataFrame({
        "ddl_case_id": ["a", "b", "c", "d"],
        "date_of_filing": pd.to_datetime(["2013-01-01", "2015-01-01", "2016-01-01", "2017-01-01"]),
    })
    delay, disposal = _development_cohorts(cases, cases.copy())
    assert delay["ddl_case_id"].tolist() == ["a", "b"]
    assert disposal["ddl_case_id"].tolist() == ["a", "b"]
    with pytest.raises(ValueError, match="cohorts do not match"):
        _development_cohorts(cases, cases.iloc[::-1])
