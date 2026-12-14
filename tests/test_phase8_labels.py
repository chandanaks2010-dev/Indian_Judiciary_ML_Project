import pandas as pd
import pytest

from delay_band.config import BAND_LABELS
from delay_band.labels import derive_delay_labels


def test_delay_bands_use_inclusive_day_boundaries_and_keep_pending_as_band_four():
    filing_date = pd.Timestamp("2017-03-01")
    cutoff = pd.Timestamp("2021-12-31")
    decision_dates = [
        filing_date + pd.Timedelta(days=days)
        for days in (365, 366, 730, 731, 1095, 1096)
    ]
    decision_dates.extend(
        [
            pd.NaT,
            filing_date - pd.Timedelta(days=1),
            cutoff,
            cutoff + pd.Timedelta(days=1),
        ]
    )
    filings = pd.Series([filing_date] * len(decision_dates))
    decisions = pd.Series(decision_dates)

    labels = derive_delay_labels(filings, decisions, cutoff=cutoff)

    assert labels["band"].tolist() == [
        BAND_LABELS[0],
        BAND_LABELS[1],
        BAND_LABELS[1],
        BAND_LABELS[2],
        BAND_LABELS[2],
        BAND_LABELS[3],
        BAND_LABELS[3],
        BAND_LABELS[3],
        BAND_LABELS[3],
        BAND_LABELS[3],
    ]
    assert labels["eligible"].tolist() == [
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        False,
    ]
    assert labels["bad_decision_date"].tolist() == [
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        True,
    ]


def test_recent_filing_is_ineligible_even_when_its_decision_date_is_valid():
    cutoff = pd.Timestamp("2021-12-30")
    labels = derive_delay_labels(
        pd.Series([pd.Timestamp("2019-01-01")]),
        pd.Series([pd.Timestamp("2020-01-01")]),
        cutoff=cutoff,
    )

    assert labels.loc[0, "band"] == BAND_LABELS[0]
    assert not labels.loc[0, "eligible"]
    assert not labels.loc[0, "bad_decision_date"]


def test_label_derivation_rejects_misaligned_inputs_and_invalid_windows():
    filings = pd.Series([pd.Timestamp("2017-01-01")], index=[0])
    decisions = pd.Series([pd.Timestamp("2017-02-01")], index=[1])

    with pytest.raises(ValueError, match="matching indexes"):
        derive_delay_labels(filings, decisions)
    with pytest.raises(ValueError, match="positive integer"):
        derive_delay_labels(filings, filings, window_days=0)
