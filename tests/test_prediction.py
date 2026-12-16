import numpy as np
import pandas as pd
import pytest

from delay_band.config import BAND_LABELS
from delay_band.prediction import (
    build_prediction_features,
    build_prediction_pipeline,
    default_workload,
    likely_band_range,
    median_band,
    merged_band_probabilities,
    most_likely_band,
    monthly_activity_table,
    predict_delay_band,
)


def _filings() -> pd.DataFrame:
    dates = ["2014-01-10", "2014-06-05", "2014-12-20", "2015-01-03", "2015-01-25", "2015-02-01"]
    return pd.DataFrame(
        {
            "dist_code": ["01", "01", "01", "01", "01", "02"],
            "court_no": ["1", "2", "1", "1", "1", "1"],
            "judge_position": ["jmfc"] * 6,
            "date_of_filing": pd.to_datetime(dates),
            "date_of_decision": pd.to_datetime(
                ["2014-12-10", "2014-10-15", None, "2015-02-20", None, None]
            ),
            "band": [BAND_LABELS[index % 4] for index in range(6)],
        }
    )


def test_workload_counts_only_previous_twelve_months():
    data = _filings()
    features = build_prediction_features(data, monthly_activity_table(data))

    # 2015-01-25: previous 12 months are 2014-01..2014-12 (3 district, 2 court filings);
    # same-month filings, including the case itself, are excluded.
    assert features.loc[4, "district_filings_prev_12m"] == 3
    assert features.loc[4, "court_filings_prev_12m"] == 2
    # District 02 and the first filing have no earlier history.
    assert features.loc[5, "district_filings_prev_12m"] == 0
    assert features.loc[0, "district_filings_prev_12m"] == 0


def test_median_band_uses_cumulative_probability():
    # Argmax would pick band 1 for the first row; the median band is band 3.
    probabilities = np.array([[0.45, 0.0, 0.1, 0.45], [0.6, 0.2, 0.1, 0.1]])

    assert median_band(probabilities).tolist() == [BAND_LABELS[2], BAND_LABELS[0]]


def test_decoding_and_merged_views_use_the_same_probabilities():
    probabilities = np.array([[0.45, 0.0, 0.1, 0.45]])

    assert most_likely_band(probabilities).tolist() == [BAND_LABELS[0]]
    assert median_band(probabilities).tolist() == [BAND_LABELS[2]]
    merged = merged_band_probabilities(probabilities)
    assert merged["3-band"].iloc[0].tolist() == pytest.approx([0.45, 0.1, 0.45])
    assert merged["binary"].iloc[0].tolist() == pytest.approx([0.45, 0.55])


def test_decision_in_filing_month_or_later_does_not_change_track_record():
    data = _filings()
    data.loc[0, "date_of_decision"] = pd.Timestamp("2014-12-10")
    before_filing_month = build_prediction_features(data, monthly_activity_table(data)).loc[3]
    data.loc[0, "date_of_decision"] = pd.Timestamp("2015-01-03")
    same_month = build_prediction_features(data, monthly_activity_table(data)).loc[3]
    data.loc[0, "date_of_decision"] = pd.Timestamp("2015-02-01")
    after_filing_month = build_prediction_features(data, monthly_activity_table(data)).loc[3]

    assert before_filing_month["court_decisions_prev_12m"] == 1
    assert same_month["court_decisions_prev_12m"] == 0
    assert after_filing_month["court_decisions_prev_12m"] == 0
    assert same_month["court_pending_at_filing"] == after_filing_month["court_pending_at_filing"]


def test_pending_at_filing_is_earlier_filings_minus_decisions():
    data = _filings()
    features = build_prediction_features(data, monthly_activity_table(data))

    # Court 01 has three earlier filings and one earlier valid decision by January 2015.
    assert features.loc[3, "court_pending_at_filing"] == 1
    assert features.loc[3, "court_decisions_prev_12m"] == 1


def test_activity_table_ignores_invalid_and_post_cutoff_decision_dates():
    data = pd.DataFrame(
        {
            "dist_code": ["01", "01", "01"],
            "court_no": ["1", "1", "1"],
            "date_of_filing": pd.to_datetime(
                ["2015-01-01", "2015-01-02", "2015-01-03"]
            ),
            "date_of_decision": pd.to_datetime(
                ["2014-12-31", "2021-01-01", "2015-02-01"]
            ),
        }
    )

    activity = monthly_activity_table(data)
    district = activity.loc[activity["level"].eq("district")]

    assert district["decisions"].sum() == 1
    assert district["decided_within_1y"].sum() == 1


def test_disposal_rate_uses_only_fully_observable_cohorts_and_shrinks_to_district():
    data = pd.DataFrame(
        {
            "dist_code": ["01", "01", "01"],
            "court_no": ["1", "2", "2"],
            "judge_position": ["jmfc"] * 3,
            "date_of_filing": pd.to_datetime(
                ["2013-04-01", "2014-04-01", "2015-04-01"]
            ),
            "date_of_decision": pd.to_datetime(
                [None, "2014-10-01", None]
            ),
        }
    )
    features = build_prediction_features(data, monthly_activity_table(data))

    # At April 2015, only the April 2013 cohort is in the fully observed 12-month window.
    assert features.loc[2, "district_1y_disposal_rate"] == pytest.approx(0.0)
    # Court 2 has no eligible cohort support in that window, so it falls back to district.
    assert features.loc[2, "court_1y_disposal_rate"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ([0.95, 0.05, 0.0, 0.0], (BAND_LABELS[0], BAND_LABELS[0])),
        ([0.3, 0.3, 0.2, 0.2], (BAND_LABELS[0], BAND_LABELS[3])),
        ([0.05, 0.5, 0.4, 0.05], (BAND_LABELS[1], BAND_LABELS[2])),
    ],
)
def test_likely_band_range_covers_central_probability(row, expected):
    assert likely_band_range(np.array(row)) == expected


def test_prediction_defaults_to_latest_workload_and_accepts_overrides():
    data = _filings()
    counts = monthly_activity_table(data)
    model = build_prediction_pipeline().fit(
        build_prediction_features(data, counts), data["band"]
    )

    future = default_workload(counts, "01", "1", pd.Timestamp("2030-05-01"))
    assert not future["from_history"]
    assert future["district_filings_prev_12m"] == 4

    result = predict_delay_band(
        model,
        counts,
        dist_code="01",
        court_no="1",
        judge_position="jmfc",
        filing_date=pd.Timestamp("2030-05-01"),
        court_filings_prev_12m=250,
    )
    assert result["features"]["district_filings_prev_12m"] == 4
    assert result["features"]["court_filings_prev_12m"] == 250
    assert result["most_likely_band"] in BAND_LABELS
    assert result["selected_band"] == result["predicted_band"]
    most_likely_result = predict_delay_band(
        model,
        counts,
        dist_code="01",
        court_no="1",
        judge_position="jmfc",
        filing_date=pd.Timestamp("2030-05-01"),
        decoding="most_likely",
    )
    assert most_likely_result["selected_band"] == most_likely_result["most_likely_band"]
    assert most_likely_result["secondary_band"] == most_likely_result["predicted_band"]
    assert result["probabilities"].index.tolist() == list(BAND_LABELS)
    assert result["probabilities"].sum() == pytest.approx(1.0)

    with pytest.raises(ValueError, match="negative"):
        predict_delay_band(
            model,
            counts,
            dist_code="01",
            court_no="1",
            judge_position="jmfc",
            filing_date=pd.Timestamp("2015-03-01"),
            district_filings_prev_12m=-1,
        )

    with pytest.raises(ValueError, match="between 0 and 1"):
        predict_delay_band(
            model,
            counts,
            dist_code="01",
            court_no="1",
            judge_position="jmfc",
            filing_date=pd.Timestamp("2015-03-01"),
            court_1y_disposal_rate=1.1,
        )


def test_future_workload_reference_uses_last_filing_month_not_last_decision_month():
    data = _filings()
    data.loc[3, "date_of_decision"] = pd.Timestamp("2015-03-15")
    counts = monthly_activity_table(data)

    future = default_workload(
        counts, "01", "1", pd.Timestamp("2030-05-01")
    )

    assert counts["month"].max() == "2015-03"
    assert not future["from_history"]
    assert future["district_filings_prev_12m"] == 4
    assert future["district_decisions_prev_12m"] == 2


@pytest.mark.parametrize(
    ("family", "params"),
    [
        ("lightgbm", {"n_estimators": 5, "num_leaves": 3, "min_child_samples": 1}),
        ("cumulative_ordinal_hgb", {"max_iter": 5, "min_samples_leaf": 1}),
    ],
)
def test_alternative_prediction_families_fit_and_return_ordered_probabilities(
    family, params
):
    data = _filings()
    activity = monthly_activity_table(data)
    features = build_prediction_features(data, activity)
    model = build_prediction_pipeline(family=family, model_params=params)

    model.fit(features, data["band"].astype(str))
    probabilities = model.predict_proba(features)

    assert probabilities.shape == (len(data), len(BAND_LABELS))
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_prediction_pipeline_accepts_an_explicit_feature_ablation():
    data = _filings()
    activity = monthly_activity_table(data)
    features = build_prediction_features(data, activity)
    selected_columns = ("dist_code", "filing_month", "district_pending_at_filing")
    model = build_prediction_pipeline(
        feature_columns=selected_columns,
        model_params={"l2_regularization": 1.0, "max_iter": 5},
    )

    model.fit(features.loc[:, selected_columns], data["band"].astype(str))

    assert model.predict_proba(features.loc[:, selected_columns]).shape == (
        len(data),
        len(BAND_LABELS),
    )
