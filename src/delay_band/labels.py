import pandas as pd

from .config import BAND_LABELS

OBSERVATION_CUTOFF = pd.Timestamp("2020-02-29")
OBSERVATION_WINDOW_DAYS = 1095


def derive_delay_labels(
    date_of_filing: pd.Series,
    date_of_decision: pd.Series,
    *,
    cutoff: pd.Timestamp = OBSERVATION_CUTOFF,
    window_days: int = OBSERVATION_WINDOW_DAYS,
) -> pd.DataFrame:
    """Derive valid delay bands, decision-date flags, and follow-up eligibility."""
    if not date_of_filing.index.equals(date_of_decision.index):
        raise ValueError("Filing and decision dates must have matching indexes")
    if isinstance(window_days, bool) or not isinstance(window_days, int) or window_days < 1:
        raise ValueError("window_days must be a positive integer")

    filing_dates = pd.to_datetime(date_of_filing, errors="coerce")
    decision_dates = pd.to_datetime(date_of_decision, errors="coerce")
    observation_cutoff = pd.Timestamp(cutoff)
    valid_decisions = (
        decision_dates.ge(filing_dates)
        & decision_dates.le(observation_cutoff)
    )
    clean_decisions = decision_dates.where(valid_decisions)
    bad_decision_date = decision_dates.notna() & clean_decisions.isna()
    delay_days = (clean_decisions - filing_dates).dt.days
    eligible = (
        filing_dates + pd.Timedelta(days=window_days) <= observation_cutoff
    ) & ~bad_decision_date

    band = pd.cut(
        delay_days,
        bins=[-1, 365, 730, 1095, 10**7],
        labels=list(BAND_LABELS),
    ).astype(object)
    band.loc[delay_days.isna()] = BAND_LABELS[-1]

    return pd.DataFrame(
        {
            "delay_days": delay_days,
            "band": band,
            "eligible": eligible,
            "bad_decision_date": bad_decision_date,
        },
        index=date_of_filing.index,
    )
