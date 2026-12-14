import pandas as pd
import pytest

from delay_band.app_data import (
    build_demo_priors,
    build_safe_aggregate_counts,
    find_missing_artifacts,
    validate_demo_inputs,
)
from delay_band.config import BAND_LABELS


def _app_data() -> pd.DataFrame:
    rows = []
    for band in BAND_LABELS:
        rows.extend(
            {
                "ddl_case_id": f"large-{band}-{index}",
                "dist_code": "01",
                "district_name": "LARGE",
                "date_of_filing": "2013-01-02",
                "band": band,
                "eligible": True,
            }
            for index in range(30)
        )
    rows.extend(
        {
            "ddl_case_id": f"small-{index}",
            "dist_code": "02",
            "district_name": "SMALL",
            "date_of_filing": "2013-01-02",
            "band": BAND_LABELS[0],
            "eligible": True,
        }
        for index in range(29)
    )
    rows.append(
        {
            "ddl_case_id": "out-of-period",
            "dist_code": "01",
            "district_name": "LARGE",
            "date_of_filing": "2020-01-02",
            "band": BAND_LABELS[-1],
            "eligible": True,
        }
    )
    return pd.DataFrame(rows)


def test_safe_aggregates_exclude_identifiers_and_suppress_small_districts():
    aggregates = build_safe_aggregate_counts(_app_data())

    assert set(aggregates.columns) == {
        "dimension",
        "group_value",
        "band",
        "case_count",
        "total_cases",
    }
    assert "ddl_case_id" not in aggregates.columns
    district_rows = aggregates.loc[aggregates["dimension"].eq("district")]
    assert set(district_rows["group_value"]) == {"LARGE (01)"}

    for _, group in aggregates.groupby(["dimension", "group_value"]):
        assert group["total_cases"].nunique() == 1
        nonzero_cells = group.loc[group["case_count"].gt(0), "case_count"]
        assert nonzero_cells.ge(30).all()

    overall = aggregates.loc[aggregates["dimension"].eq("overall")]
    assert overall["total_cases"].iloc[0] == 149


def test_demo_priors_omit_unsupported_district_cells():
    training = _app_data().loc[lambda data: data["date_of_filing"].eq("2013-01-02")]
    priors = build_demo_priors(training)

    assert set(priors["district_names"]) == {"01", "02"}
    assert set(priors["district_priors"]) == {"01"}
    assert sum(priors["global_prior"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("district_code", "year", "month", "message"),
    [
        ("01", 2020, 1, "year"),
        ("missing", 2013, 1, "District"),
        ("01", 2013, 0, "month"),
    ],
)
def test_demo_inputs_reject_unsupported_values(district_code, year, month, message):
    with pytest.raises(ValueError, match=message):
        validate_demo_inputs(
            district_code,
            year,
            month,
            allowed_districts={"01"},
        )


def test_demo_inputs_accept_supported_historical_values():
    validate_demo_inputs("01", 2016, 12, allowed_districts={"01"})


def test_missing_artifact_check_reports_only_absent_paths(tmp_path):
    present = tmp_path / "present.csv"
    missing = tmp_path / "missing.csv"
    present.touch()

    assert find_missing_artifacts([present, missing]) == [missing]
