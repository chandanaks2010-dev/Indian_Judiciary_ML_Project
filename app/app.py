import json
import re
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from delay_band.app_data import find_missing_artifacts
from delay_band.config import BAND_LABELS
from delay_band.prediction import default_workload, predict_delay_band
from disposal_category.config import DATA_PATH as DISPOSAL_DATA_PATH
from disposal_category.config import MODELS_DIR as DISPOSAL_MODELS_DIR
from disposal_category.config import REPORTS_DIR as DISPOSAL_REPORTS_DIR
from disposal_category.prediction import load_artifacts as load_disposal_artifacts
from disposal_category.prediction import predict_disposal

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
AGGREGATE_PATH = REPORTS_DIR / "app_safe_aggregate_counts.csv"
METADATA_PATH = MODELS_DIR / "historical_demo_metadata.json"
PREDICTION_MODEL_PATH = MODELS_DIR / "prediction_pipeline.joblib"
PREDICTION_METADATA_PATH = MODELS_DIR / "prediction_metadata.json"
PREDICTION_ACTIVITY_PATH = MODELS_DIR / "prediction_monthly_activity.csv"
PHASE11_HELD_OUT_PATH = REPORTS_DIR / "phase11_held_out_metrics.csv"
PHASE11_MERGED_METRICS_PATH = REPORTS_DIR / "phase11_merged_band_metrics.csv"

EMPTY_MESSAGE = "Enter case details and press Predict to see results."
NOT_PROVIDED = "(not provided)"
MIN_CASE_TYPE_ROWS = 500
MODEL_NAMES = {
    "prediction_model": "Delay model (app)",
    "historical_district_prior": "District average",
    "majority_prior": "Most common band",
    "random_forest": "Random Forest",
}
COHORT_LABELS = {
    "secondary_2016_previously_viewed": "2016 held-out (previously viewed)",
    "lockbox_2017_q1": "Jan–Mar 2017 (one-time check)",
}
PERCENT_METRICS = {
    "accuracy",
    "within_one_band",
    "macro_f1",
    "long_delay_pr_auc",
    "precision_at_10pct",
    "threshold_precision",
    "threshold_recall",
}
METRIC_NAMES = {
    "macro_f1": "Macro F1 (higher is better)",
    "mean_absolute_band_distance": "Ordinal error (lower is better)",
    "long_delay_pr_auc": "Long-delay PR-AUC (higher is better)",
    "precision_at_10pct": "Precision at top 10% (higher is better)",
    "threshold_precision": "Locked-threshold precision",
    "threshold_recall": "Locked-threshold recall",
}
FRIENDLY_NAMES = {
    "metric": "Measure",
    "model": "Model",
    "cohort": "Evaluation",
    "rows": "Cases",
    "analysis": "Analysis",
    "accuracy": "Exactly right",
    "accuracy_ci_2_5": "Exactly right, 2.5% bound",
    "accuracy_ci_97_5": "Exactly right, 97.5% bound",
    "within_one_band": "Within one band",
    "macro_f1": "Macro F1",
    "mean_absolute_band_distance": "Ordinal error",
    "long_delay_pr_auc": "Long-delay PR-AUC",
    "precision_at_10pct": "Precision at top 10%",
    "threshold_precision": "Locked-threshold precision",
    "threshold_recall": "Locked-threshold recall",
    "2015_validation": "2015 validation",
    "2016_test": "2016 held-out",
    "2016_minus_2015": "Change, 2016 vs 2015",
}
ANALYSIS_NAMES = {
    "exclude_missing_decision_dates": "Excluding cases without valid decision dates",
}
CASE_TYPE_LABELS = {
    "cc": "C.C. (Criminal Case: complaint accepted for trial)",
    "pcr": "P.C.R. (Private Complaint Register: complaint filed, not yet accepted for trial)",
    "pc": "P.C. (meaning not yet confirmed)",
    "crlmisc": "Crl.Misc. (Criminal Miscellaneous Petition)",
}
DISPOSAL_GROUPS = {
    "Verdict": ["convicted", "acquitted"],
    "Settled out of court": ["compromise", "settled", "referred to lok adalat", "withdrawn"],
    "Ended early": ["dismissed", "reject", "closed", "procedural"],
    "Moved elsewhere": ["transferred", "committed"],
    "Other / unclear": ["other", "disposed-otherwise", "allowed"],
}
DISPOSAL_GROUP_OF = {
    label: group for group, labels in DISPOSAL_GROUPS.items() for label in labels
}
# Raw label -> (title-case name, meaning). Meanings are interpretations pending the DDL key check.
DISPOSAL_DETAILS = {
    "acquitted": ("Acquitted", "accused found not guilty"),
    "allowed": ("Allowed", "petition or appeal granted"),
    "closed": ("Closed", "ended without a verdict, e.g. administrative closure"),
    "committed": ("Committed", "sent to the Sessions Court for trial"),
    "compromise": ("Compromise", "parties settled; the offence was compounded"),
    "convicted": ("Convicted", "accused found guilty"),
    "dismissed": ("Dismissed", "complaint thrown out, e.g. the complainant did not attend or pursue it"),
    "disposed-otherwise": ("Disposed otherwise", "ended by some other unspecified means"),
    "other": ("Other", "outcome recorded in the source data that fits no other category"),
    "procedural": ("Procedural", "ended on technical grounds, e.g. complaint returned"),
    "referred to lok adalat": ("Referred to Lok Adalat", "sent to a people's court for settlement"),
    "reject": ("Rejected", "complaint or petition not admitted"),
    "settled": ("Settled", "dispute resolved between the parties"),
    "transferred": ("Transferred", "moved to another court; not a final outcome"),
    "withdrawn": ("Withdrawn", "complainant withdrew the case"),
}
BAND_PLAIN_NAMES = {
    "1: <=1y": "Up to 1 year",
    "2: 1-2y": "1 to 2 years",
    "3: 2-3y": "2 to 3 years",
    "4: >3y": "Over 3 years",
}
PLAIN_BANDS = list(BAND_PLAIN_NAMES.values())
BAND_COLORS = {
    "1: <=1y": "#0072B2",
    "2: 1-2y": "#009E73",
    "3: 2-3y": "#E69F00",
    "4: >3y": "#D55E00",
}
SIMPLE_BAND_NAMES = {"<=1y": "Up to 1 year", "1-3y": "1 to 3 years", ">3y": "Over 3 years"}
DESIGNATION_ABBREVIATIONS = {"jmfc": "JMFC"}
FEATURE_NAMES = {
    "dist_code": "District",
    "filing_month": "Filing month",
    "court_no": "Court number",
    "filing_year": "Filing year",
    "judge_position": "Court designation",
    "type_name_s": "Case type",
}
CASE_TYPE_HELP = (
    "Optional. Used by the disposal model only; the delay model ignores it. The recorded "
    "type may partly reflect how a case ended (P.C.R. cases are sometimes re-registered "
    "as C.C.), which is not yet verified against eCourts timing."
)


def normalise_case_type(raw: str) -> str:
    return re.sub(r"[.\s]", "", raw.lower())


def designation_label(raw: str) -> str:
    return DESIGNATION_ABBREVIATIONS.get(raw, raw.title())


def format_history_group(value: str) -> str:
    text = re.sub(r"\s*\(\d+\)\s*$", "", str(value)).strip()
    text = re.sub(r"^\d+\s*-\s*", "", text)
    return text.title() if text.isupper() else text


def friendly_table(frame: pd.DataFrame) -> pd.DataFrame:
    table = frame.copy()
    value_names = {
        "model": MODEL_NAMES,
        "metric": {**FRIENDLY_NAMES, **METRIC_NAMES},
        "analysis": ANALYSIS_NAMES,
    }
    for column, names in value_names.items():
        if column in table:
            table[column] = table[column].map(names).fillna(table[column])
    return table.rename(
        columns=lambda name: FRIENDLY_NAMES.get(name, name.replace("_", " ").capitalize())
    )


def group_disposal_probabilities(probabilities: dict) -> pd.Series:
    series = pd.Series(probabilities, dtype=float)
    grouped = series.groupby(
        lambda label: DISPOSAL_GROUP_OF.get(label, "Other / unclear")
    ).sum()
    return grouped.sort_values(ascending=False)


def band_bar_chart(values: pd.Series, title: str, counts: pd.Series | None = None) -> alt.Chart:
    data = pd.DataFrame(
        {
            "Band": [BAND_PLAIN_NAMES[label] for label in BAND_LABELS],
            "Share": values.reindex(BAND_LABELS, fill_value=0.0).to_numpy(dtype=float),
        }
    )
    tooltips = [alt.Tooltip("Band:N"), alt.Tooltip("Share:Q", format=".1%", title="Share")]
    if counts is not None:
        data["Cases"] = counts.reindex(BAND_LABELS, fill_value=0).to_numpy()
        tooltips.append(alt.Tooltip("Cases:Q", format=",", title="Cases"))
    base = alt.Chart(data).encode(
        x=alt.X("Band:N", sort=PLAIN_BANDS, title=None, axis=alt.Axis(labelLimit=200)),
        y=alt.Y("Share:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
        color=alt.Color(
            "Band:N",
            scale=alt.Scale(
                domain=PLAIN_BANDS, range=[BAND_COLORS[label] for label in BAND_LABELS]
            ),
            legend=None,
        ),
        tooltip=tooltips,
    )
    labels = base.mark_text(dy=-6).encode(text=alt.Text("Share:Q", format=".0%"))
    return (base.mark_bar() + labels).properties(title=title, height=260)


def group_bar_chart(groups: pd.Series) -> alt.Chart:
    data = pd.DataFrame({"Group": groups.index, "Probability": groups.to_numpy(dtype=float)})
    base = alt.Chart(data).encode(
        y=alt.Y("Group:N", sort="-x", title=None),
        x=alt.X(
            "Probability:Q",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format="%"),
            title="Model probability",
        ),
        tooltip=[alt.Tooltip("Group:N"), alt.Tooltip("Probability:Q", format=".1%")],
    )
    labels = base.mark_text(align="left", dx=3).encode(
        text=alt.Text("Probability:Q", format=".0%")
    )
    return (base.mark_bar(color="#56B4E9") + labels).properties(height=220)


def confusion_chart(matrix: pd.DataFrame) -> alt.Chart:
    data = pd.DataFrame(
        [
            (BAND_PLAIN_NAMES[actual], BAND_PLAIN_NAMES[predicted], int(matrix.loc[actual, predicted]))
            for actual in BAND_LABELS
            for predicted in BAND_LABELS
        ],
        columns=["Observed band", "Predicted band", "Cases"],
    )
    base = alt.Chart(data).encode(
        x=alt.X("Predicted band:N", sort=PLAIN_BANDS, title="Predicted band"),
        y=alt.Y("Observed band:N", sort=PLAIN_BANDS, title="Observed band"),
    )
    heat = base.mark_rect().encode(
        color=alt.Color("Cases:Q", scale=alt.Scale(scheme="blues"), title="Cases"),
        tooltip=[
            alt.Tooltip("Observed band:N"),
            alt.Tooltip("Predicted band:N"),
            alt.Tooltip("Cases:Q", format=","),
        ],
    )
    threshold = data["Cases"].max() / 2
    text = base.mark_text().encode(
        text=alt.Text("Cases:Q", format=","),
        color=alt.condition(alt.datum.Cases > threshold, alt.value("white"), alt.value("black")),
    )
    return (heat + text).properties(title="2016 confusion matrix", height=300)


def calibration_chart(points: pd.DataFrame, title: str) -> alt.Chart:
    scale = alt.Scale(domain=[0, 1])
    ideal = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(strokeDash=[6, 4], color="gray")
        .encode(
            x=alt.X("x:Q", scale=scale, title="Mean model score"),
            y=alt.Y("y:Q", scale=scale, title="Observed fraction"),
        )
    )
    observed = (
        alt.Chart(points)
        .mark_line(point=True, color="#0072B2")
        .encode(
            x=alt.X("mean_predicted_probability:Q", scale=scale, title="Mean model score"),
            y=alt.Y("observed_fraction:Q", scale=scale, title="Observed fraction"),
            tooltip=[
                alt.Tooltip("mean_predicted_probability:Q", format=".1%", title="Mean score"),
                alt.Tooltip("observed_fraction:Q", format=".1%", title="Observed"),
            ],
        )
    )
    return (ideal + observed).properties(title=title, height=300)


@st.cache_data
def load_case_type_labels() -> dict[str, str]:
    """Return {canonical raw spelling: label} for case types with enough rows; spellings are merged."""
    frame = pd.read_csv(DISPOSAL_DATA_PATH, usecols=["type_name_s"], dtype=str).dropna()
    counts = frame["type_name_s"].str.strip().value_counts()
    keys = counts.index.map(normalise_case_type)
    totals = pd.Series(counts.to_numpy(), index=keys).groupby(level=0).sum()
    labels = {}
    for key in totals.sort_values(ascending=False).index:
        if totals[key] < MIN_CASE_TYPE_ROWS:
            continue
        canonical = counts[keys == key].index[0]
        labels[canonical] = CASE_TYPE_LABELS.get(key, canonical)
    return labels


def require_files(paths: list[Path]) -> None:
    missing = find_missing_artifacts(paths)
    if missing:
        st.error(
            "Required artifacts are missing. From the project root, run "
                "`python scripts/prepare_phase7_artifacts.py` and "
                "`python scripts/train_prediction_model.py`. Missing: "
            + ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        )
        st.stop()


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_metadata(path: str) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


@st.cache_data
def load_prediction_counts() -> pd.DataFrame:
    return pd.read_csv(PREDICTION_ACTIVITY_PATH, dtype={"key": str, "month": str})


def show_test_metrics() -> None:
    metrics = load_csv(str(REPORTS_DIR / "phase5_test_metrics_with_ci.csv"))
    metrics = metrics.loc[metrics["model"].isin(MODEL_NAMES)]
    metrics = metrics.loc[metrics["metric"].isin(METRIC_NAMES)]
    metrics["display_value"] = metrics.apply(
        lambda row: (
            f'{row["estimate"]:.1%} '
            f'[{row["ci_2_5"]:.1%}, {row["ci_97_5"]:.1%}]'
            if row["metric"] in PERCENT_METRICS
            else f'{row["estimate"]:.3f} '
            f'[{row["ci_2_5"]:.3f}, {row["ci_97_5"]:.3f}]'
        ),
        axis=1,
    )
    table = metrics.pivot(
        index="metric", columns="model", values="display_value"
    ).rename(index=METRIC_NAMES, columns=MODEL_NAMES)
    st.dataframe(table, width="stretch")
    st.caption(
        "2016 held-out cohort; brackets are district-cluster bootstrap 95% "
        "intervals (1,000 replicates). The Random Forest did not outperform the "
        "district prior on long-delay ranking or ordinal error."
    )


def show_confusion_and_calibration() -> None:
    confusion = load_csv(str(REPORTS_DIR / "phase5_test_band_confusion.csv"))
    calibration = load_csv(str(REPORTS_DIR / "phase5_test_calibration.csv"))
    confusion_models = confusion["model"].drop_duplicates().tolist()
    model = st.selectbox(
        "Evidence model",
        confusion_models,
        format_func=lambda value: MODEL_NAMES.get(value, value),
        key="evidence_model",
    )
    left, right = st.columns(2)
    with left:
        selected = confusion.loc[confusion["model"].eq(model)]
        matrix = selected.pivot(
            index="actual_band", columns="predicted_band", values="count"
        ).reindex(index=BAND_LABELS, columns=BAND_LABELS, fill_value=0)
        st.altair_chart(confusion_chart(matrix), width="stretch")
    with right:
        selected_calibration = calibration.loc[calibration["model"].eq(model)]
        band = st.selectbox(
            "Calibration band",
            BAND_LABELS,
            index=3,
            key="calibration_band",
            format_func=BAND_PLAIN_NAMES.get,
        )
        selected_calibration = selected_calibration.loc[
            selected_calibration["band"].eq(band)
        ].sort_values("mean_predicted_probability")
        st.altair_chart(
            calibration_chart(selected_calibration, f"2016 calibration: {BAND_PLAIN_NAMES[band]}"),
            width="stretch",
        )
        st.caption("The dashed line is perfect calibration: points on it mean predicted and observed rates match.")


def show_robustness() -> None:
    for title, filename, caption in (
        (
            "Temporal shift",
            "phase6_temporal_shift.csv",
            "2015 validation versus 2016 held-out test results.",
        ),
        (
            "Held-out districts",
            "phase6_geographic_metrics.csv",
            "Fixed-seed district holdout; unseen districts use the global-prior fallback.",
        ),
        (
            "Decided-only sensitivity",
            "phase6_pending_sensitivity.csv",
            "Refit and evaluation after removing cases without valid decision dates.",
        ),
        (
            "Transfer cohorts",
            "phase6_transfer_aggregates.csv",
            "Category-level aggregates only; s.498A is not exposed case by case.",
        ),
    ):
        st.markdown(f"**{title}**")
        st.dataframe(
            friendly_table(load_csv(str(REPORTS_DIR / filename))),
            hide_index=True,
            width="stretch",
        )
        st.caption(caption)


def show_prediction_metrics() -> None:
    metrics = load_csv(str(PHASE11_HELD_OUT_PATH))
    cohort = (
        "lockbox_2017_q1"
        if metrics["cohort"].eq("lockbox_2017_q1").any()
        else next(
            (value for value in metrics["cohort"] if str(value).startswith("test_")),
            None,
        )
    )
    if cohort is None:
        return
    test = metrics.loc[metrics["cohort"].eq(cohort)].set_index("model")
    if {"prediction_model", "historical_district_prior"}.issubset(test.index):
        model, prior = test.loc["prediction_model"], test.loc["historical_district_prior"]
        cohort_description = (
            "January–March 2017 lockbox (scored once)"
            if cohort == "lockbox_2017_q1"
            else "previously viewed held-out 2016 filings"
        )
        st.caption(
            f"How reliable is this? On {int(model['rows']):,} {cohort_description}, "
            f"the predicted band was exactly right {model['accuracy']:.0%} of the time "
            f"and within one band {model['within_one_band']:.0%} of the time "
            f"(district average: {prior['accuracy']:.0%} and {prior['within_one_band']:.0%}). "
            f"Long-delay PR-AUC was {model['long_delay_pr_auc']:.1%} vs "
            f"{prior['long_delay_pr_auc']:.1%} for the district average."
        )


def show_inputs(metadata: dict, case_labels: dict[str, str]) -> tuple[dict, dict] | None:
    """Render the case inputs; returns (shared, delay) inputs only when the form is submitted."""
    st.markdown(
        "Estimate how long a new NI Act s.138 (cheque-dishonour) complaint is likely "
        "to take, using only information known at filing: district, court, filing "
        "date and recent court activity."
    )
    district_names = metadata["district_names"]
    courts = metadata["courts"]
    district_code = st.selectbox(
        "District",
        sorted(courts),
        format_func=lambda code: f"{district_names.get(code, code)} ({code})",
        key="predict_district",
    )
    district_courts = sorted(
        courts[district_code], key=lambda option: -option["training_cases"]
    )
    court = st.selectbox(
        "Court",
        district_courts,
        format_func=lambda option: (
            f"{designation_label(option['judge_positions'][0])} Court {option['court_no']} "
            f"({option['training_cases']:,} past cases)"
        ),
        key="predict_court",
        help="Each court has one designation (for example JMFC), shown before its number.",
    )
    court_no = court["court_no"]
    with st.form("predict_form", border=True):
        left, right = st.columns(2)
        with left:
            filing_date = st.date_input(
                "Filing date",
                value=pd.Timestamp("2016-06-01").date(),
                min_value=pd.Timestamp("2013-01-01").date(),
                max_value=(pd.Timestamp.today() + pd.DateOffset(years=5)).date(),
                key="predict_filing_date",
                help="Court activity defaults update when you press Predict.",
            )
            case_type = st.selectbox(
                "Case type (optional)",
                [NOT_PROVIDED, *case_labels],
                format_func=lambda raw: (
                    "Not provided or not listed" if raw == NOT_PROVIDED else case_labels[raw]
                ),
                key="predict_case_type",
                help=CASE_TYPE_HELP,
            )
        workload = default_workload(
            load_prediction_counts(), district_code, court_no, pd.Timestamp(filing_date)
        )
        with right:
            district_load = st.number_input(
                "s.138 filings in this district in the previous 12 months",
                min_value=0,
                value=int(workload["district_filings_prev_12m"]),
                step=50,
                help="Pre-filled from the historical count for this district before the filing date.",
                key=f"district_load_{district_code}",
            )
            court_load = st.number_input(
                "s.138 filings in this court in the previous 12 months",
                min_value=0,
                value=int(workload["court_filings_prev_12m"]),
                step=10,
                help="Pre-filled from the historical count for this court before the filing date.",
                key=f"court_load_{district_code}_{court_no}",
            )
            with st.expander("Advanced: court activity"):
                st.caption(
                    "Pre-filled from the historical record before the filing date. "
                    "Edit a value only if you know the current figure."
                )
                district_decisions = st.number_input(
                    "District decisions in previous 12 months",
                    min_value=0,
                    value=int(workload["district_decisions_prev_12m"]),
                    step=25,
                    help="Cases decided in this district in the 12 months before filing.",
                    key=f"district_decisions_{district_code}",
                )
                court_decisions = st.number_input(
                    "Court decisions in previous 12 months",
                    min_value=0,
                    value=int(workload["court_decisions_prev_12m"]),
                    step=10,
                    help="Cases decided in this court in the 12 months before filing.",
                    key=f"court_decisions_{district_code}_{court_no}",
                )
                district_pending = st.number_input(
                    "District pending s.138 cases at filing",
                    min_value=0,
                    value=int(workload["district_pending_at_filing"]),
                    step=50,
                    help="Cases still pending in this district when this one was filed.",
                    key=f"district_pending_{district_code}",
                )
                court_pending = st.number_input(
                    "Court pending s.138 cases at filing",
                    min_value=0,
                    value=int(workload["court_pending_at_filing"]),
                    step=10,
                    help="Cases still pending in this court when this one was filed.",
                    key=f"court_pending_{district_code}_{court_no}",
                )
                district_rate_pct = st.number_input(
                    "District 1-year disposal rate (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(workload["district_1y_disposal_rate"]) * 100,
                    step=1.0,
                    help="Share of recent filings in this district decided within one year.",
                    key=f"district_rate_pct_{district_code}",
                )
                court_rate_pct = st.number_input(
                    "Court 1-year disposal rate (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(workload["court_1y_disposal_rate"]) * 100,
                    step=1.0,
                    help="Share of recent filings in this court decided within one year.",
                    key=f"court_rate_pct_{district_code}_{court_no}",
                )
            if not workload["from_history"]:
                st.caption(
                    "Court activity defaults come from the latest available reference month "
                    f"(filings available through {metadata['activity_last_filing_month']}); "
                    "court numbers or designations may have changed since then, so "
                    "the selected court's counts can be stale. Enter current numbers "
                    "if you know them."
                )
        submitted = st.form_submit_button("Predict", type="primary")

    previous = st.session_state.get("prediction")
    if previous and (previous["shared"]["dist_code"], previous["shared"]["court_no"]) != (
        district_code,
        court_no,
    ):
        st.caption("District or court changed. Press Predict to update the results.")
    if not submitted:
        return None

    shared_inputs = {
        "dist_code": district_code,
        "court_no": court_no,
        "judge_position": court["judge_positions"][0],
        "type_name_s": None if case_type == NOT_PROVIDED else case_type,
        "date_of_filing": pd.Timestamp(filing_date),
    }
    delay_inputs = {
        "dist_code": district_code,
        "court_no": court_no,
        "judge_position": court["judge_positions"][0],
        "filing_date": pd.Timestamp(filing_date),
        "district_filings_prev_12m": district_load,
        "court_filings_prev_12m": court_load,
        "district_decisions_prev_12m": district_decisions,
        "court_decisions_prev_12m": court_decisions,
        "district_pending_at_filing": district_pending,
        "court_pending_at_filing": court_pending,
        "district_1y_disposal_rate": district_rate_pct / 100,
        "court_1y_disposal_rate": court_rate_pct / 100,
    }
    return shared_inputs, delay_inputs


def show_delay_tab(metadata: dict, result: dict, delay_inputs: dict) -> None:
    district_code = delay_inputs["dist_code"]
    filing_date = delay_inputs["filing_date"]
    low, high = result["likely_range"]
    selected_decoding = metadata.get("selected_decoding", "median")
    columns = st.columns(2)
    columns[0].metric(
        "Predicted delay band", BAND_PLAIN_NAMES.get(result["selected_band"], result["selected_band"])
    )
    columns[1].metric(
        "Chance of taking over 2 years", f"{result['long_delay_probability']:.0%}"
    )
    low_name = BAND_PLAIN_NAMES.get(low, low)
    high_name = BAND_PLAIN_NAMES.get(high, high)
    st.markdown(
        f"About 80% of the probability falls between **{low_name}** and **{high_name}**."
        if low != high
        else f"About 80% of the probability falls in **{low_name}**."
    )

    district_name = str(metadata["district_names"].get(district_code, district_code)).title()
    prior_values = metadata["district_priors"].get(district_code)
    if prior_values is None:
        prior_values = metadata["global_prior"]
        prior_title = "Statewide average (2013–16)"
    else:
        prior_title = f"{district_name} average (2013–16)"
    model_probability = pd.Series(result["probabilities"], dtype=float)
    district_probability = pd.Series(prior_values, dtype=float)
    left, right = st.columns(2)
    with left:
        st.altair_chart(
            band_bar_chart(model_probability, "This prediction"), width="stretch"
        )
    with right:
        st.altair_chart(
            band_bar_chart(district_probability, prior_title), width="stretch"
        )

    st.markdown("**Simpler view: three bands**")
    simple = result["merged_band_probabilities"]["3-band"].rename(columns=SIMPLE_BAND_NAMES)
    st.dataframe(
        simple,
        hide_index=True,
        width="stretch",
        column_config={
            name: st.column_config.NumberColumn(name, format="percent")
            for name in SIMPLE_BAND_NAMES.values()
        },
    )
    merged_metrics = load_csv(str(PHASE11_MERGED_METRICS_PATH))
    three_band = merged_metrics.loc[
        merged_metrics["cohort"].eq("lockbox_2017_q1")
        & merged_metrics["band_scheme"].eq("3-band")
    ].set_index("model")["accuracy"]
    if {"prediction_model", "majority_prior"}.issubset(three_band.index):
        st.caption(
            f"On Jan–Mar 2017 filings the three-band view was exactly right "
            f"{three_band['prediction_model']:.0%} of the time; always predicting the most "
            f"common band gave {three_band['majority_prior']:.0%}. This view does not beat "
            "that baseline."
        )

    show_prediction_metrics()
    if pd.Timestamp(filing_date).year not in metadata["training_years"]:
        st.warning(
            "This filing date is outside the 2013–2016 training years. Court "
            "processes may have changed since then, so treat the estimate with "
            "extra caution."
        )
    with st.expander("How the predicted band is chosen"):
        rules = {
            "most_likely": "the band with the highest single probability",
            "median": "the first band where the cumulative probability reaches 50%",
        }
        st.markdown(
            f"The predicted band is {rules.get(selected_decoding, rules['median'])}. "
            "Probabilities are model estimates, not guarantees."
        )
        if result["secondary_band"] != result["selected_band"]:
            st.markdown(
                "The other rule would give "
                f"**{BAND_PLAIN_NAMES.get(result['secondary_band'], result['secondary_band'])}**."
            )


@st.cache_resource
def load_disposal_model():
    return load_disposal_artifacts()


def _disposal_artifacts() -> tuple[dict, dict]:
    required = [
        DISPOSAL_MODELS_DIR / "disposal_pipeline.joblib",
        DISPOSAL_MODELS_DIR / "evaluation_metrics.json",
        DISPOSAL_REPORTS_DIR / "model_comparison.csv",
        DISPOSAL_DATA_PATH,
    ]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        st.error(
            f"Missing disposal artifacts: {', '.join(missing)}. Run "
            "scripts/export_ni138_disposal.py and scripts/train_disposal_model.py."
        )
        st.stop()
    metrics = json.loads((DISPOSAL_MODELS_DIR / "evaluation_metrics.json").read_text())
    return load_disposal_model(), metrics


def show_disposal_tab(result: dict, artifacts: dict, metrics: dict) -> None:
    probabilities = pd.Series(result["probabilities"], dtype=float)
    groups = group_disposal_probabilities(result["probabilities"])
    top_group = groups.index[0]
    st.subheader(f"Most likely outcome: {top_group} ({groups.iloc[0]:.0%})")
    st.caption(
        f"For comparison, always predicting the most common category is right "
        f"{metrics['baseline_accuracy']:.0%} of the time; the model's accuracy on the 2016 "
        f"holdout is {metrics['accuracy']:.0%}."
    )
    st.altair_chart(group_bar_chart(groups), width="stretch")
    with st.expander("All 15 detailed categories"):
        details = pd.DataFrame(
            [
                {
                    "Category": DISPOSAL_DETAILS.get(label, (label.title(), ""))[0],
                    "Group": DISPOSAL_GROUP_OF.get(label, "Other / unclear"),
                    "Meaning": DISPOSAL_DETAILS.get(label, ("", ""))[1],
                    "Probability": probability,
                }
                for label, probability in probabilities.items()
            ]
        )
        st.dataframe(
            details,
            hide_index=True,
            width="stretch",
            column_config={
                "Probability": st.column_config.NumberColumn("Probability", format="percent"),
            },
        )
        st.caption(
            "Category meanings are interpretations of the raw court labels and are not yet "
            "checked against the DDL key."
        )
    st.markdown(
        "**Model confidence:** the most likely single category is "
        f"**{DISPOSAL_DETAILS.get(result['predicted_class'], (result['predicted_class'],))[0]}** "
        f"({result['confidence']:.0%}). The model's held-out macro F1 is only "
        f"{metrics['macro_f1']:.2f}, so treat this as a weak signal. Probabilities come from "
        f"{artifacts['config']['selected_model_name']} trained with class weights, so they "
        "are not calibrated frequencies."
    )


def show_disposal_evaluation() -> None:
    artifacts, metrics = _disposal_artifacts()
    st.subheader("Disposal model")
    st.warning(
        f"Reliability: on the 2016 chronological holdout the selected model reaches accuracy "
        f"{metrics['accuracy']:.1%} and macro F1 {metrics['macro_f1']:.2f} "
        f"(majority-class baseline: {metrics['baseline_accuracy']:.1%} / {metrics['baseline_macro_f1']:.2f}). "
        "It beats the baseline but is not reliable enough to inform decisions about individual cases."
    )
    with st.expander("Disposal model evaluation details"):
        comparison = load_csv(str(DISPOSAL_REPORTS_DIR / "model_comparison.csv"))
        split_names = {
            "stratified_random": "Random 80/20 split",
            "validation_2015": "Validation (2015)",
            "chronological_test_2016": "Holdout (2016)",
        }
        table = comparison[["split", "model", "rows", "accuracy", "macro_precision", "macro_recall",
                            "macro_f1", "weighted_f1"]].copy()
        table["split"] = table["split"].map(split_names)
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "split": "Evaluation", "model": "Model", "rows": st.column_config.NumberColumn("Cases"),
                "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
                "macro_precision": st.column_config.NumberColumn("Macro precision", format="percent"),
                "macro_recall": st.column_config.NumberColumn("Macro recall", format="percent"),
                "macro_f1": st.column_config.NumberColumn("Macro F1", format="percent"),
                "weighted_f1": st.column_config.NumberColumn("Weighted F1", format="percent"),
            },
        )
        st.caption(
            "Selection used macro F1 on 2015 validation. The 2016 holdout is the primary result; "
            "the random split is more optimistic because outcome labelling shifts over time."
        )
        selected = artifacts["config"]["selected_model"]
        confusion_path = DISPOSAL_REPORTS_DIR / f"confusion_chronological_test_2016_{selected}.png"
        if confusion_path.exists():
            st.image(str(confusion_path), caption="Confusion matrix, 2016 holdout (row-normalised)")
        importance_path = DISPOSAL_REPORTS_DIR / "feature_importance.csv"
        if importance_path.exists():
            importance = load_csv(str(importance_path))
            importance["Feature"] = importance["feature"].map(FEATURE_NAMES).fillna(importance["feature"])
            chart = (
                alt.Chart(importance)
                .mark_bar(color="#009E73")
                .encode(
                    y=alt.Y("Feature:N", sort="-x", title=None),
                    x=alt.X("importance:Q", axis=alt.Axis(format="%"), title="Share of total importance"),
                    tooltip=[alt.Tooltip("Feature:N"), alt.Tooltip("importance:Q", format=".1%")],
                )
                .properties(title="Feature importance (selected model)", height=220)
            )
            st.altair_chart(chart, width="stretch")
        st.markdown(
            "**Target:** decoded DDL `disp_name` (year-specific codes decoded with the DDL key) for "
            "cases filed 2010–2016 with a recorded disposition; labels with fewer than 500 rows were "
            "dropped, and no categories were merged. Some categories (e.g. closed, other, procedural) "
            "are administrative rather than final merits outcomes."
        )


def main() -> None:
    st.set_page_config(page_title="Indian Judiciary Delay Bands", page_icon="⚖️", layout="wide")
    require_files(
        [
            AGGREGATE_PATH,
            METADATA_PATH,
            PREDICTION_MODEL_PATH,
            PREDICTION_METADATA_PATH,
            PREDICTION_ACTIVITY_PATH,
            PHASE11_HELD_OUT_PATH,
            PHASE11_MERGED_METRICS_PATH,
            REPORTS_DIR / "phase5_test_metrics_with_ci.csv",
            REPORTS_DIR / "phase5_test_band_confusion.csv",
            REPORTS_DIR / "phase5_test_calibration.csv",
            REPORTS_DIR / "phase6_temporal_shift.csv",
            REPORTS_DIR / "phase6_geographic_metrics.csv",
            REPORTS_DIR / "phase6_pending_sensitivity.csv",
            REPORTS_DIR / "phase6_transfer_aggregates.csv",
        ]
    )
    aggregate = load_csv(str(AGGREGATE_PATH))
    metadata = load_metadata(str(METADATA_PATH))
    prediction_metadata = load_metadata(str(PREDICTION_METADATA_PATH))
    disposal_artifacts, disposal_metrics = _disposal_artifacts()

    st.title("⚖️ Indian Judiciary Case Delay and Disposal Prediction")
    st.caption(
        "Estimates for NI Act s.138 cheque-dishonour cases in Karnataka district courts, "
        "based on historical data."
    )
    st.info(
        "Predictions are statistical estimates with modest accuracy. Use them for research "
        "and planning context only, not for legal advice, case ranking, or decisions about "
        "the people involved."
    )
    st.markdown(
        "**How to use:** 1. Choose a district and court, then enter the filing date and case "
        "type. 2. Change the advanced court-activity figures only if you know them. "
        "3. Press **Predict** to see the results in the tabs below."
    )

    case_labels = load_case_type_labels()
    submitted = show_inputs(prediction_metadata, case_labels)
    if submitted is not None:
        shared, delay = submitted
        with st.spinner("Running both models..."):
            delay_result = predict_delay_band(
                load_model(str(PREDICTION_MODEL_PATH)),
                load_prediction_counts(),
                **delay,
                decoding=prediction_metadata.get("selected_decoding", "median"),
            )
            disposal_result = predict_disposal(disposal_artifacts["pipeline"], shared)
        st.session_state["prediction"] = {
            "shared": shared,
            "delay": delay,
            "delay_result": delay_result,
            "disposal_result": disposal_result,
        }
    prediction = st.session_state.get("prediction")

    if prediction is not None:
        shared = prediction["shared"]
        district_label = str(
            prediction_metadata["district_names"].get(shared["dist_code"], shared["dist_code"])
        ).title()
        raw_type = shared["type_name_s"]
        case_label = (
            case_labels.get(raw_type, raw_type).split(" (")[0] if raw_type else "Not provided"
        )
        st.markdown(
            f"**Results for:** {district_label} · {designation_label(shared['judge_position'])} "
            f"Court {shared['court_no']} · {case_label} · "
            f"Filed {shared['date_of_filing']:%d %b %Y}"
        )

    tabs = st.tabs(
        ["Summary", "Delay band", "Disposal outcome", "Historical context", "Reliability",
         "About & limitations"]
    )
    summary_tab, delay_tab, disposal_tab, history_tab, reliability_tab, about_tab = tabs
    if prediction is None:
        for tab in (summary_tab, delay_tab, disposal_tab):
            with tab:
                st.info(EMPTY_MESSAGE)
    else:
        with summary_tab:
            show_summary_tab(prediction["delay_result"], prediction["disposal_result"])
        with delay_tab:
            show_delay_tab(prediction_metadata, prediction["delay_result"], prediction["delay"])
        with disposal_tab:
            show_disposal_tab(prediction["disposal_result"], disposal_artifacts, disposal_metrics)
    with history_tab:
        show_history_tab(aggregate, metadata)
    with reliability_tab:
        show_reliability_tab()
    with about_tab:
        show_about_tab()
    st.caption(
        "Estimates only, not legal advice. Full data notes and limitations are in "
        "About & limitations."
    )


def show_summary_tab(delay_result: dict, disposal_result: dict) -> None:
    band_name = BAND_PLAIN_NAMES.get(delay_result["selected_band"], delay_result["selected_band"])
    groups = group_disposal_probabilities(disposal_result["probabilities"])
    st.markdown(
        f"**Likely delay:** {band_name} · "
        f"{delay_result['long_delay_probability']:.0%} chance of over 2 years · "
        f"**Most likely outcome:** {groups.index[0]} ({groups.iloc[0]:.0%})"
    )
    st.caption(
        "Open the other tabs for the full probabilities. The outcome model is weak (see "
        "Reliability), so treat both results as statistical estimates."
    )


def show_history_tab(aggregate: pd.DataFrame, metadata: dict) -> None:
    st.markdown(
        "Explore **historical aggregate** delay-band distributions. No case "
        "identifiers or case-level records are available in this app."
    )
    dimension_labels = {
        "overall": "Overall cohort",
        "district": "District",
        "filing_year": "Filing year",
        "filing_month": "Filing month",
    }
    available_dimensions = aggregate["dimension"].drop_duplicates().tolist()
    dimension = st.selectbox(
        "Break down by",
        available_dimensions,
        format_func=lambda value: dimension_labels[value],
    )
    dimension_rows = aggregate.loc[aggregate["dimension"].eq(dimension)]
    available_groups = sorted(dimension_rows["group_value"].unique())
    if len(available_groups) > 1:
        group_value = st.selectbox(
            "Historical group", available_groups, format_func=format_history_group
        )
    else:
        group_value = available_groups[0]
        st.markdown(f"**Historical group:** {format_history_group(group_value)}")
    selected = dimension_rows.loc[dimension_rows["group_value"].eq(group_value)].set_index(
        "band"
    ).reindex(BAND_LABELS)
    counts = selected["case_count"].fillna(0).astype(int)
    total_cases = int(selected["total_cases"].dropna().iloc[0])
    share = counts / total_cases
    st.altair_chart(
        band_bar_chart(
            share,
            f"Observed delay-band distribution: {format_history_group(group_value)}",
            counts=counts,
        ),
        width="stretch",
    )
    st.caption(
        f"Displayed group support: {total_cases:,}. Groups are omitted unless "
        f"they contain at least {metadata['minimum_group_support']} cases and "
        f"each non-zero band cell contains at least "
        f"{metadata['minimum_band_cell_support']} cases."
    )
    st.caption(
        "Each breakdown is a separate aggregate view; combinations such as "
        "district-by-year are intentionally unavailable to reduce small-cell disclosure."
    )
def show_reliability_tab() -> None:
    st.subheader("Delay models")
    st.markdown(
        "**Prediction model** (district, court, designation, filing date, and court track record)"
    )
    prediction_metrics = load_csv(str(PHASE11_HELD_OUT_PATH))
    displayed_metrics = prediction_metrics.loc[
        ~prediction_metrics["cohort"].str.startswith("cv_fold")
    ].copy()
    percent_columns = [
        "accuracy",
        "within_one_band",
        "macro_f1",
        "long_delay_pr_auc",
        "precision_at_10pct",
        "accuracy_ci_2_5",
        "accuracy_ci_97_5",
    ]
    displayed_metrics["cohort"] = displayed_metrics["cohort"].map(COHORT_LABELS).fillna(
        displayed_metrics["cohort"]
    )
    displayed_metrics["model"] = displayed_metrics["model"].map(MODEL_NAMES).fillna(
        displayed_metrics["model"]
    )
    friendly_names = {
        column: FRIENDLY_NAMES.get(column, column.replace("_", " ").capitalize())
        for column in displayed_metrics.columns
    }
    column_config = {}
    for column, name in friendly_names.items():
        if column in percent_columns:
            column_config[name] = st.column_config.NumberColumn(name, format="percent")
        elif column == "rows":
            column_config[name] = st.column_config.NumberColumn(name, format="%d")
        elif column in {"mean_absolute_band_distance", "rmse_bands"}:
            column_config[name] = st.column_config.NumberColumn(name, format="%.2f")
    st.dataframe(
        displayed_metrics.rename(columns=friendly_names),
        hide_index=True,
        width="stretch",
        column_config=column_config,
    )
    st.caption(
        "Model and decoding were selected using only expanding-quarter CV within "
        "2013–2015. The 2016 result is secondary and was viewed before the final check. "
        "The January–March 2017 result is the primary one-time test, scored after selection "
        "was frozen. The app model is refit on eligible 2013–2016 filings after selection."
    )
    st.markdown("**Original study** (district, filing month and year only)")
    show_test_metrics()
    with st.expander("Confusion matrix and calibration"):
        show_confusion_and_calibration()
    with st.expander("Robustness and sensitivity results"):
        show_robustness()
    show_disposal_evaluation()


def show_about_tab() -> None:
    st.subheader("Data, assumptions, and appropriate use")
    config = json.loads((DISPOSAL_MODELS_DIR / "training_config.json").read_text())
    dropped = ", ".join(config["dropped_rare_labels"])
    st.markdown(
        "- **Source and licence:** Development Data Lab (DDL) public judicial data, "
        "derived from eCourts; CC BY-NC-SA 4.0 (attribution, non-commercial use, "
        "share-alike). See the project data documentation.\n"
        "- **Delay model:** trained on 2013–2016 filings. Its inputs are district, court, "
        "designation, filing date, and court-activity figures. It does not use case type.\n"
        "- **Outcome model:** trained on filings from 2010–2016 that have a recorded "
        f"disposition. Selection used {config['selection_rule']}. The saved model was "
        f"fit on {config['saved_model_fit']}. Its percentages are shares of about "
        f"{config['cohort_rows']:,} eligible cases. Inputs are filing-time fields only: "
        "district, court, designation, case type, filing month and year.\n"
        f"- **Rare outcomes:** outcome labels with fewer than {config['min_class_rows']} "
        f"cases were dropped, not merged into other categories. Dropped labels: {dropped}.\n"
        "- **Case types:** case types with fewer than 500 rows are hidden from the dropdown. "
        "P.C.R. and pcr are merged. The recorded case type may partly reflect how a case "
        "ended, so the outcome model may be relying on information not known at filing. "
        "This is not yet verified against eCourts timing.\n"
        "- **Category meanings:** the plain-language category names and meanings are "
        "interpretations of the raw court labels. They are not yet checked against the DDL "
        "disposition key.\n"
        "- **Labels:** a missing valid decision date is treated as pending in band 4; the "
        "29 Feb 2020 cutoff is inferred, and the s.138 flag is approximate. The full "
        "1,095-day observation window is required for eligible labels.\n"
        "- **Limitations:** data are historical and anonymised; there is no verified "
        "court-type feature, and outcomes vary across time and districts. Court number and "
        "designation are assumed to be known at filing. No complete fairness assessment is "
        "possible from available fields.\n"
        "- **Appropriate use:** research, teaching, and indicative expected-delay estimates "
        "with their uncertainty shown. **Not for:** legal advice, ranking or triaging cases, "
        "resource allocation, or decisions affecting people.\n"
        "- **Outcome model reliability:** macro F1 is about 0.30, so it is a weak signal."
    )


if __name__ == "__main__":
    main()
