import numpy as np
import pandas as pd
import pytest

from delay_band.landmark import (
    build_landmark_features,
    first_listing_features,
    landmark_workload_features,
    pending_at_landmark,
)
from delay_band.prediction import build_prediction_features, monthly_activity_table


def _landmark_cases() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dist_code": ["01"] * 4,
            "court_no": ["1"] * 4,
            "judge_position": ["jmfc"] * 4,
            "date_of_filing": pd.to_datetime(
                ["2014-01-01", "2014-01-01", "2014-01-01", "2014-01-01"]
            ),
            "date_of_decision": pd.to_datetime(
                ["2014-01-01", "2014-04-01", "2014-04-02", None]
            ),
            "date_first_list": pd.to_datetime(
                ["2014-04-02", "2014-04-03", "2013-12-31", None]
            ),
        }
    )


def test_pending_at_landmark_excludes_decisions_on_or_before_landmark():
    cases = _landmark_cases()
    cases.loc[0, "date_of_decision"] = pd.Timestamp("2013-12-31")

    assert pending_at_landmark(cases).tolist() == [True, False, True, True]


def test_first_listing_features_hide_late_listings_and_invalid_pre_filing_dates():
    filing = pd.Series(pd.to_datetime(["2014-01-01", "2014-01-01"]))
    first_listing = pd.Series(pd.to_datetime(["2014-04-02", "2013-12-31"]))

    features = first_listing_features(filing, first_listing)

    assert features.loc[0, "listed_by_landmark"] == 0
    assert np.isnan(features.loc[0, "days_to_first_listing"])
    assert np.isnan(features.loc[1, "listed_by_landmark"])
    assert np.isnan(features.loc[1, "days_to_first_listing"])


def test_landmark_workload_excludes_activity_in_landmark_month():
    cases = pd.DataFrame(
        {
            "dist_code": ["01"] * 3,
            "court_no": ["1"] * 3,
            "judge_position": ["jmfc"] * 3,
            "date_of_filing": pd.to_datetime(
                ["2014-01-15", "2014-03-10", "2014-04-10"]
            ),
            "date_of_decision": pd.to_datetime([None, None, None]),
        }
    )
    features = landmark_workload_features(cases, monthly_activity_table(cases))

    # The first case reaches its 90-day landmark in April; only January and March count.
    assert features.loc[0, "district_filings_prev_12m_at_landmark"] == 2
    assert features.loc[0, "district_filings_prev_12m_at_landmark"] != 3


def test_landmark_features_reject_snapshot_fields():
    cases = _landmark_cases()
    activity = monthly_activity_table(cases)
    filing_features = build_prediction_features(cases, activity)
    filing_features["date_last_list"] = pd.Timestamp("2014-05-01")

    with pytest.raises(ValueError, match="Snapshot fields are not landmark-safe"):
        build_landmark_features(cases, activity, filing_features)
