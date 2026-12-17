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
from delay_band.landmark import LANDMARK_DAYS, predict_landmark_delay
from delay_band.prediction import default_workload, predict_delay_band
from disposal_category.prediction import load_artifacts as load_disposal_artifacts
from disposal_category.prediction import predict_disposal
from shared_features import DISPOSAL_GROUPS, DISPOSAL_GROUP_OF

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
AGGREGATE_PATH = REPORTS_DIR / "app_safe_aggregate_counts.csv"
METADATA_PATH = MODELS_DIR / "historical_demo_metadata.json"
JOINT_MODELS_DIR = MODELS_DIR / "joint"
PREDICTION_MODEL_PATH = JOINT_MODELS_DIR / "delay_pipeline.joblib"
MODEL_METADATA_PATH = JOINT_MODELS_DIR / "model_metadata.json"
PREDICTION_ACTIVITY_PATH = JOINT_MODELS_DIR / "monthly_activity.csv"
LANDMARK_MODEL_PATH = JOINT_MODELS_DIR / "landmark_delay_pipeline.joblib"
LANDMARK_SELECTION_PATH = JOINT_MODELS_DIR / "landmark_delay_selection.json"
PHASE11_HELD_OUT_PATH = REPORTS_DIR / "phase11_held_out_metrics.csv"
PHASE11_MERGED_METRICS_PATH = REPORTS_DIR / "phase11_merged_band_metrics.csv"
JOINT_CV_PATH = REPORTS_DIR / "joint_modeling" / "cv_model_scores.csv"
JOINT_CV_ONLY_PATH = REPORTS_DIR / "joint_modeling" / "cv_only_model_scores.csv"
JOINT_SELECTED_SCORE_PATHS = (
    REPORTS_DIR / "joint_modeling" / "cv_oof_selected_scores.csv",
    REPORTS_DIR / "joint_modeling" / "cv_only_selected_scores.csv",
)
JOINT_2016_PATH = REPORTS_DIR / "joint_modeling" / "secondary_2016_scores.csv"

EMPTY_MESSAGE = "Enter case details and press Predict to see results."
FILING_TIME_MODE = "Filing-time"
LANDMARK_MODE = f"Early-stage ({LANDMARK_DAYS} days after filing)"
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
    if set(series.index).issubset(DISPOSAL_GROUPS):
        return series.reindex(DISPOSAL_GROUPS, fill_value=0.0).sort_values(ascending=False)
    grouped = series.groupby(
        lambda label: DISPOSAL_GROUP_OF.get(label, "Other")
    ).sum()
    return grouped.reindex(DISPOSAL_GROUPS, fill_value=0.0).sort_values(ascending=False)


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


def require_files(paths: list[Path]) -> None:
    missing = find_missing_artifacts(paths)
    if missing:
        st.error(
            "Required artifacts are missing. From the project root, run "
                "`python scripts/prepare_phase7_artifacts.py` and "
                "`python scripts/train_joint_models.py`. Missing: "
            + ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        )
        st.stop()


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def _cached_metadata(path: str, modified_ns: int) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def load_metadata(path: str) -> dict:
    return _cached_metadata(path, Path(path).stat().st_mtime_ns)


@st.cache_resource
def _cached_model(path: str, modified_ns: int):
    return joblib.load(path)


def load_model(path: str):
    return _cached_model(path, Path(path).stat().st_mtime_ns)


@st.cache_data
def _cached_prediction_counts(modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(PREDICTION_ACTIVITY_PATH, dtype={"key": str, "month": str})


def load_prediction_counts() -> pd.DataFrame:
    return _cached_prediction_counts(PREDICTION_ACTIVITY_PATH.stat().st_mtime_ns)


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
            f"Earlier frozen model (not the current exploratory refit): on "
            f"{int(model['rows']):,} {cohort_description}, "
            f"the predicted band was exactly right {model['accuracy']:.0%} of the time "
            f"and within one band {model['within_one_band']:.0%} of the time "
            f"(district average: {prior['accuracy']:.0%} and {prior['within_one_band']:.0%}). "
            f"Long-delay PR-AUC was {model['long_delay_pr_auc']:.1%} vs "
            f"{prior['long_delay_pr_auc']:.1%} for the district average."
        )


def show_inputs(metadata: dict) -> tuple[dict, dict, dict] | None:
    """Render shared case inputs and the selected prediction-time fields."""
    st.subheader("Case details")
    st.caption("Choose the court, prediction mode and filing date for your estimate.")
    district_names = metadata["district_names"]
    courts = metadata["courts"]
    location_col, court_col = st.columns(2)
    with location_col:
        district_code = st.selectbox(
            "District",
            sorted(courts),
            format_func=lambda code: f"{district_names.get(code, code)} ({code})",
            key="predict_district",
        )
    district_courts = sorted(
        courts[district_code], key=lambda option: -option["training_cases"]
    )
    with court_col:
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
    prediction_mode = st.radio(
        "Prediction mode",
        [FILING_TIME_MODE, LANDMARK_MODE],
        horizontal=True,
        key="prediction_mode",
    )
    filing_date = st.date_input(
        "Filing date",
        value=pd.Timestamp("2016-06-01").date(),
        min_value=pd.Timestamp("2013-01-01").date(),
        max_value=(pd.Timestamp.today() + pd.DateOffset(years=5)).date(),
        key="predict_filing_date",
        help="Court activity defaults update immediately when you change the date.",
    )
    activity = load_prediction_counts()
    workload = default_workload(
        activity, district_code, court_no, pd.Timestamp(filing_date)
    )
    activity_last_filing_month = activity.loc[
        activity["level"].eq("overall") & activity["filings"].gt(0), "month"
    ].max()
    filing_date_key = pd.Timestamp(filing_date).strftime("%Y-%m-%d")
    if pd.Timestamp(filing_date).year < 2013 or pd.Timestamp(filing_date).year > 2016:
        st.warning(
            "This date is outside the 2013–2016 training period. "
            "Future activity uses the latest available historical reference."
        )
    first_hearing_date = None
    pending_at_90_days = True
    if prediction_mode == LANDMARK_MODE:
        filing_day = pd.Timestamp(filing_date).date()
        first_hearing_date = st.date_input(
            "First hearing date (if already held)",
            value=None,
            min_value=filing_day,
            max_value=max(pd.Timestamp.today().date(), filing_day),
            key="landmark_first_hearing_date",
            help="A hearing after day 90 is treated as not yet listed at the landmark.",
        )
        pending_at_90_days = st.checkbox(
            f"Case still pending at {LANDMARK_DAYS} days",
            value=True,
            key="landmark_pending_at_90_days",
        )
        if not pending_at_90_days:
            st.warning("The early-stage model applies only when the case was still pending at day 90.")
            st.session_state.pop("prediction", None)
    with st.form("predict_form", border=True):
        st.markdown("**Court activity**")
        st.caption(
            (
                "Early-stage mode recalculates workload at day 90; filing-time "
                "activity overrides below are ignored."
                if prediction_mode == LANDMARK_MODE
                else f"Activity defaults use the filing date shown above "
                f"({pd.Timestamp(filing_date):%d %b %Y})."
            )
        )
        left, right = st.columns(2)
        with left:
            district_load = st.number_input(
                "s.138 filings in this district in the previous 12 months",
                min_value=0,
                value=int(workload["district_filings_prev_12m"]),
                step=50,
                help="Pre-filled from the historical count for this district before the filing date.",
                key=f"district_load_{district_code}_{filing_date_key}",
                disabled=prediction_mode == LANDMARK_MODE,
            )
        with right:
            court_load = st.number_input(
                "s.138 filings in this court in the previous 12 months",
                min_value=0,
                value=int(workload["court_filings_prev_12m"]),
                step=10,
                help="Pre-filled from the historical count for this court before the filing date.",
                key=f"court_load_{district_code}_{court_no}_{filing_date_key}",
                disabled=prediction_mode == LANDMARK_MODE,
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
                key=f"district_decisions_{district_code}_{filing_date_key}",
                disabled=prediction_mode == LANDMARK_MODE,
            )
            court_decisions = st.number_input(
                "Court decisions in previous 12 months",
                min_value=0,
                value=int(workload["court_decisions_prev_12m"]),
                step=10,
                help="Cases decided in this court in the 12 months before filing.",
                key=f"court_decisions_{district_code}_{court_no}_{filing_date_key}",
                disabled=prediction_mode == LANDMARK_MODE,
            )
            district_pending = st.number_input(
                "District pending s.138 cases at filing",
                min_value=0,
                value=int(workload["district_pending_at_filing"]),
                step=50,
                help="Cases still pending in this district when this one was filed.",
                key=f"district_pending_{district_code}_{filing_date_key}",
                disabled=prediction_mode == LANDMARK_MODE,
            )
            court_pending = st.number_input(
                "Court pending s.138 cases at filing",
                min_value=0,
                value=int(workload["court_pending_at_filing"]),
                step=10,
                help="Cases still pending in this court when this one was filed.",
                key=f"court_pending_{district_code}_{court_no}_{filing_date_key}",
                disabled=prediction_mode == LANDMARK_MODE,
            )
            district_rate_pct = st.number_input(
                "District 1-year disposal rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(workload["district_1y_disposal_rate"]) * 100,
                step=1.0,
                help="Share of recent filings in this district decided within one year.",
                key=f"district_rate_pct_{district_code}_{filing_date_key}",
                disabled=prediction_mode == LANDMARK_MODE,
            )
            court_rate_pct = st.number_input(
                "Court 1-year disposal rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(workload["court_1y_disposal_rate"]) * 100,
                step=1.0,
                help="Share of recent filings in this court decided within one year.",
                key=f"court_rate_pct_{district_code}_{court_no}_{filing_date_key}",
                disabled=prediction_mode == LANDMARK_MODE,
            )
        if not workload["from_history"] and prediction_mode == FILING_TIME_MODE:
            st.caption(
                "Court activity defaults come from the latest available reference month "
                f"(filings available through {activity_last_filing_month}); "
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
        "date_of_filing": pd.Timestamp(filing_date),
    }
    delay_inputs = {
        "dist_code": district_code,
        "court_no": court_no,
        "judge_position": court["judge_positions"][0],
        "filing_date": pd.Timestamp(filing_date),
    }
    if prediction_mode == FILING_TIME_MODE:
        delay_inputs.update(
            {
                "district_filings_prev_12m": district_load,
                "court_filings_prev_12m": court_load,
                "district_decisions_prev_12m": district_decisions,
                "court_decisions_prev_12m": court_decisions,
                "district_pending_at_filing": district_pending,
                "court_pending_at_filing": court_pending,
                "district_1y_disposal_rate": district_rate_pct / 100,
                "court_1y_disposal_rate": court_rate_pct / 100,
            }
        )
    mode_inputs = {
        "mode": prediction_mode,
        "first_hearing_date": first_hearing_date,
        "pending_at_90_days": pending_at_90_days,
    }
    return shared_inputs, delay_inputs, mode_inputs


def show_delay_tab(metadata: dict, result: dict, delay_inputs: dict) -> None:
    district_code = delay_inputs["dist_code"]
    filing_date = delay_inputs["filing_date"]
    low, high = result["likely_range"]
    merged = result["merged_band_probabilities"]["3-band"].iloc[0]
    columns = st.columns(2)
    columns[0].metric(
        "Predicted delay band",
        BAND_PLAIN_NAMES.get(result["selected_band"], result["selected_band"]),
    )
    columns[1].metric(
        "Chance of taking over 2 years", f"{result['long_delay_probability']:.0%}"
    )
    st.bar_chart(merged.rename(index=SIMPLE_BAND_NAMES), y_label="Probability")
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
    with st.expander("Detailed four-band probabilities and district comparison"):
        st.metric(
            "Predicted detailed band",
            BAND_PLAIN_NAMES.get(result["selected_band"], result["selected_band"]),
        )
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
    merged_metrics = load_csv(str(PHASE11_MERGED_METRICS_PATH))
    three_band = merged_metrics.loc[
        merged_metrics["cohort"].eq("lockbox_2017_q1")
        & merged_metrics["band_scheme"].eq("3-band")
    ].set_index("model")["accuracy"]
    if {"prediction_model", "majority_prior"}.issubset(three_band.index):
        st.caption(
            f"Historical one-time Jan–Mar 2017 result for the earlier frozen model: the "
            f"three-band view was exactly right "
            f"{three_band['prediction_model']:.0%} of the time; always predicting the most "
            f"common band gave {three_band['majority_prior']:.0%}. This is not a score for "
            "the exploratory post-lockbox model shown above; the lockbox was not rescored."
        )

    show_prediction_metrics()
    with st.expander("How the predicted band is chosen"):
        rules = {
            "most_likely": "the band with the highest single probability",
            "median": "the first band where the cumulative probability reaches 50%",
        }
        selected_decoding = metadata.get("selected_decoding", "median")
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
def _cached_disposal_model(grouped_modified_ns: int, detail_modified_ns: int):
    return load_disposal_artifacts(models_dir=JOINT_MODELS_DIR)


def load_disposal_model():
    return _cached_disposal_model(
        (JOINT_MODELS_DIR / "disposal_pipeline.joblib").stat().st_mtime_ns,
        (JOINT_MODELS_DIR / "disposal_detail_pipeline.joblib").stat().st_mtime_ns,
    )


def _disposal_artifacts() -> tuple[dict, dict]:
    if not JOINT_CV_PATH.exists() and not JOINT_CV_ONLY_PATH.exists():
        st.error("Missing joint CV results. Run the joint trainer to generate them.")
        st.stop()
    metadata = load_metadata(str(MODEL_METADATA_PATH))
    if metadata.get("version") != 1 or metadata.get("model_bundle") != "joint-filing-time-models":
        st.error("The shared model metadata version is unsupported. Retrain both models together.")
        st.stop()
    if metadata.get("target_protocol_version") != 2:
        st.error("The saved bundle uses an invalid disposal target. Retrain both models together with --cv-and-app.")
        st.stop()
    return load_disposal_model(), metadata


def show_disposal_tab(result: dict, metadata: dict) -> None:
    groups = group_disposal_probabilities(result["probabilities"])
    top_group = groups.index[0]
    st.subheader(f"Most likely outcome: {top_group} ({groups.iloc[0]:.0%})")
    st.caption(
        "Five pre-specified outcome groups. This is an exploratory post-lockbox model; "
        "its probabilities use isotonic calibration on internal training folds. The 2017 lockbox "
        "was not used or rescored."
    )
    st.altair_chart(group_bar_chart(groups), width="stretch")
    with st.expander("All 15 detailed categories"):
        detail_probabilities = result["detail_probabilities"]
        details = pd.DataFrame(
            [
                {
                    "Category": DISPOSAL_DETAILS.get(label, (label.title(), ""))[0],
                    "Group": DISPOSAL_GROUP_OF.get(label, "Other"),
                    "Meaning": DISPOSAL_DETAILS.get(label, ("", ""))[1],
                    "Probability": probability,
                }
                for label, probability in detail_probabilities.items()
            ]
        )
        details = details.sort_values("Probability", ascending=False)
        st.dataframe(
            details,
            hide_index=True,
            width="stretch",
            column_config={
                "Probability": st.column_config.NumberColumn("Probability", format="percent"),
            },
        )
        st.caption(
            "Detailed categories are a secondary view. Their meanings are "
            "interpretations of the raw court labels and have not been verified against the DDL key."
        )
    st.caption(
        f"Selected with expanding-quarter CV macro F1 ({metadata['disposal']['selected_candidate']}); "
        "historical aggregate evaluation is shown in Reliability."
    )


def show_disposal_evaluation(metadata: dict) -> None:
    st.subheader("Disposal model")
    st.warning(
        "Exploratory post-lockbox change, selected using expanding-quarter CV only. "
        "2016 is a previously viewed secondary test year, not a fresh lockbox; no 2017 Q1 "
        "labels were used or rescored."
    )
    with st.expander("Disposal model evaluation details"):
        cv_path = JOINT_CV_PATH if JOINT_CV_PATH.exists() else JOINT_CV_ONLY_PATH
        comparison = load_csv(str(cv_path))
        comparison = comparison.loc[comparison["target"].eq("disposal")]
        summary = (
            comparison.groupby("candidate", as_index=False)
            .agg(mean_macro_f1=("macro_f1", "mean"), mean_accuracy=("accuracy", "mean"))
            .sort_values("mean_macro_f1", ascending=False)
        )
        summary["selected"] = summary["candidate"].eq(metadata["disposal"]["selected_candidate"])
        st.dataframe(
            summary,
            hide_index=True,
            width="stretch",
            column_config={
                "candidate": "Candidate",
                "mean_macro_f1": st.column_config.NumberColumn("Mean CV macro F1", format="percent"),
                "mean_accuracy": st.column_config.NumberColumn("Mean CV accuracy", format="percent"),
                "selected": "Selected",
            },
        )
        st.caption(
            f"Fixed selection rule: {metadata['disposal']['selection_rule']}. "
            "Every fold is chronological and expands its training window."
        )
        st.markdown("**Previously viewed 2016 secondary test**")
        if JOINT_2016_PATH.exists():
            scores_2016 = load_csv(str(JOINT_2016_PATH))
            scores_2016 = scores_2016.loc[
                scores_2016["task"].eq("disposal")
                & scores_2016["split"].eq("secondary_2016")
            ].rename(columns={"candidate": "Model"})
            st.dataframe(
                scores_2016[["Model", "rows", "accuracy", "macro_f1"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "rows": st.column_config.NumberColumn("Cases"),
                    "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
                    "macro_f1": st.column_config.NumberColumn("Macro F1", format="percent"),
                },
            )
            recalls = load_csv(str(REPORTS_DIR / "joint_modeling" / "per_class_recall.csv"))
            recalls = recalls.loc[
                recalls["task"].eq("disposal")
                & recalls["split"].eq("secondary_2016")
                & recalls["candidate"].eq("selected_model")
            ]
            st.dataframe(recalls[["label", "recall"]], hide_index=True, width="stretch")
        else:
            st.info("No joint 2016 result is available. The interrupted run requires review; it has not been rescored.")
        st.markdown(
            "**Primary target:** five fixed groups (Verdict, Settled, Ended early, "
            "Moved elsewhere, Other). All 15 detailed labels remain available as a secondary view. "
            "Pending/no-disposition cases are excluded only from the disposal target."
        )


def main() -> None:
    st.set_page_config(page_title="Indian Judiciary Delay and Disposal", page_icon="⚖️", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1120px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        h1 { letter-spacing: -0.035em; }
        div[data-testid="stForm"] {
            border-radius: 0.75rem;
            padding: 1.25rem;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            font-weight: 600;
        }
        @media (max-width: 640px) {
            .block-container { padding-top: 1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    require_files(
        [
            AGGREGATE_PATH,
            METADATA_PATH,
            PREDICTION_MODEL_PATH,
            MODEL_METADATA_PATH,
            PREDICTION_ACTIVITY_PATH,
            LANDMARK_MODEL_PATH,
            LANDMARK_SELECTION_PATH,
            JOINT_MODELS_DIR / "disposal_pipeline.joblib",
            JOINT_MODELS_DIR / "disposal_detail_pipeline.joblib",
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
    landmark_selection = load_metadata(str(LANDMARK_SELECTION_PATH))
    disposal_artifacts, model_metadata = _disposal_artifacts()
    prediction_metadata = model_metadata["delay"]

    st.caption("RESEARCH TOOL  /  KARNATAKA DISTRICT COURTS")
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
    submitted = show_inputs(prediction_metadata)
    if submitted is not None:
        shared, delay, mode_inputs = submitted
        activity = load_prediction_counts()
        with st.spinner("Running both models..."):
            if mode_inputs["mode"] == LANDMARK_MODE:
                filing_time_result = predict_delay_band(
                    load_model(str(PREDICTION_MODEL_PATH)),
                    activity,
                    **delay,
                    decoding=prediction_metadata.get("selected_decoding", "median"),
                )
                landmark_case = pd.DataFrame(
                    [
                        {
                            **shared,
                            "date_first_list": mode_inputs["first_hearing_date"],
                        }
                    ]
                )
                delay_result = predict_landmark_delay(
                    load_model(str(LANDMARK_MODEL_PATH)),
                    landmark_case,
                    activity,
                    feature_columns=tuple(landmark_selection["feature_columns"]),
                    landmark_days=LANDMARK_DAYS,
                    decoding="median",
                )
                disposal_features = filing_time_result["features"]
            else:
                delay_result = predict_delay_band(
                    load_model(str(PREDICTION_MODEL_PATH)),
                    activity,
                    **delay,
                    decoding=prediction_metadata.get("selected_decoding", "median"),
                )
                disposal_features = delay_result["features"]
            disposal_result = predict_disposal(
                disposal_artifacts["pipeline"],
                disposal_features,
                detail_pipeline=disposal_artifacts["detail_pipeline"],
            )
        st.session_state["prediction"] = {
            "shared": shared,
            "delay": delay,
            "mode_inputs": mode_inputs,
            "delay_result": delay_result,
            "disposal_result": disposal_result,
            "landmark_selection": (
                landmark_selection if mode_inputs["mode"] == LANDMARK_MODE else None
            ),
        }
    prediction = st.session_state.get("prediction")

    if prediction is not None:
        shared = prediction["shared"]
        district_label = str(
            prediction_metadata["district_names"].get(shared["dist_code"], shared["dist_code"])
        ).title()
        st.markdown(
            f"**Results for:** {district_label} · {designation_label(shared['judge_position'])} "
            f"Court {shared['court_no']} · "
            f"Filed {shared['date_of_filing']:%d %b %Y}"
        )
        if prediction["mode_inputs"]["mode"] == LANDMARK_MODE:
            first_hearing = prediction["mode_inputs"]["first_hearing_date"]
            hearing_description = (
                "No first hearing date supplied"
                if first_hearing is None
                else f"First hearing date supplied: {first_hearing:%d %b %Y}"
            )
            st.caption(
                f"{LANDMARK_MODE}; the case was marked pending at the landmark. "
                f"{hearing_description}."
            )

    st.subheader("Results & insights")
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
            show_summary_tab(
                prediction["delay_result"],
                prediction["disposal_result"],
                prediction_metadata["selected_candidate"],
                prediction["landmark_selection"],
            )
        with delay_tab:
            show_delay_tab(prediction_metadata, prediction["delay_result"], prediction["delay"])
        with disposal_tab:
            show_disposal_tab(prediction["disposal_result"], model_metadata)
            if prediction["mode_inputs"]["mode"] == LANDMARK_MODE:
                st.caption(
                    "This disposal estimate remains filing-time; the early-stage CV gain "
                    "was not large enough to add a landmark disposal model."
                )
    with history_tab:
        show_history_tab(aggregate, metadata)
    with reliability_tab:
        show_reliability_tab(model_metadata)
    with about_tab:
        show_about_tab(model_metadata)


def delay_cv_accuracy(selected_candidate: str) -> tuple[float, float | None] | None:
    """Pooled out-of-fold CV accuracy of the selected delay model and the majority baseline."""
    path = next((path for path in JOINT_SELECTED_SCORE_PATHS if path.exists()), None)
    if path is None:
        return None
    scores = load_csv(str(path))
    delay = scores.loc[
        scores["task"].eq("delay") & scores["split"].eq("cv_oof_selected")
    ].set_index("candidate")["accuracy"]
    if selected_candidate not in delay.index:
        return None
    majority = delay.get("majority_prior")
    return float(delay[selected_candidate]), None if majority is None else float(majority)


def show_summary_tab(
    delay_result: dict,
    disposal_result: dict,
    selected_candidate: str,
    landmark_selection: dict | None = None,
) -> None:
    band_name = BAND_PLAIN_NAMES.get(delay_result["selected_band"], delay_result["selected_band"])
    groups = group_disposal_probabilities(disposal_result["probabilities"])
    delay_col, long_delay_col, outcome_col = st.columns(3)
    with delay_col:
        st.metric("Likely delay", band_name)
    with long_delay_col:
        st.metric("Chance of over 2 years", f"{delay_result['long_delay_probability']:.0%}")
    with outcome_col:
        st.metric("Most likely outcome", str(groups.index[0]))
        st.caption(f"{groups.iloc[0]:.0%} probability")
    if landmark_selection is not None:
        selected_metrics = landmark_selection["selected_metrics"]
        majority_metrics = landmark_selection["majority_prior_metrics"]
        st.caption(
            f"Early-stage reliability (pooled 2013–2015 CV, cases pending at day {LANDMARK_DAYS}): "
            f"accuracy {selected_metrics['accuracy']:.0%} vs majority baseline "
            f"{majority_metrics['accuracy']:.0%}; macro F1 {selected_metrics['macro_f1']:.0%} "
            f"vs {majority_metrics['macro_f1']:.0%}. Not an individual-case guarantee."
        )
    else:
        accuracy = delay_cv_accuracy(selected_candidate)
        if accuracy is not None:
            model_accuracy, majority_accuracy = accuracy
            baseline = (
                f"; always guessing the most common band was right {majority_accuracy:.0%}"
                if majority_accuracy is not None
                else ""
            )
            st.caption(
                f"Reliability: in 2013–2015 cross-validation the delay band was exactly right "
                f"about {model_accuracy:.0%} of the time{baseline}. Not an individual-case guarantee."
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
def show_reliability_tab(metadata: dict) -> None:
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
        "2013–2015. Current model changes are exploratory and post-lockbox; the 2016 result "
        "is previously viewed and secondary. "
        "The January–March 2017 result is the primary one-time test, scored after selection "
        "was frozen for the earlier model only. The lockbox has not been rescored, and its "
        "figures below do not evaluate the current exploratory refit."
    )
    st.markdown("**Original study** (district, filing month and year only)")
    show_test_metrics()
    with st.expander("Confusion matrix and calibration"):
        show_confusion_and_calibration()
    with st.expander("Robustness and sensitivity results"):
        show_robustness()
    show_disposal_evaluation(metadata)


def show_about_tab(metadata: dict) -> None:
    st.subheader("Data, assumptions, and appropriate use")
    disposal = metadata["disposal"]
    cohort = metadata["cohort"]
    st.markdown(
        "- **Source and licence:** Development Data Lab (DDL) public judicial data, "
        "derived from eCourts; CC BY-NC-SA 4.0 (attribution, non-commercial use, "
        "share-alike). See the project data documentation.\n"
        f"- **Shared cohort:** {cohort['eligible_rows']:,} valid, eligible 2013–2016 "
        "s.138 filings; mis-tagged M.V.C., G&W.C., O.S., Ex., Crl.A., Crl.Misc., CR, CMC, "
        "and CM.C. case types are excluded. "
        "Disposal training additionally requires a recorded outcome.\n"
        "- **Shared filing-time inputs:** district, court, designation, filing month/year, "
        "and court/district historical filings, decisions, pending caseload, and one-year "
        "disposal rates. Activity counts use months strictly before filing. Case type is "
        "excluded from both models because P.C.R. cases may be re-registered as C.C. after "
        "cognizance.\n"
        "- **Delay model:** refit on eligible 2013–2016 rows. The current model is an "
        "exploratory post-lockbox change, selected using expanding-quarter CV only; "
        "the historical 2017 Q1 result is not a score for this model.\n"
        "- **Disposal model:** five fixed primary groups; 15 detailed labels are a "
        f"secondary view. Selection rule: {disposal['selection_rule']}. Primary and "
        "detailed class probabilities use isotonic calibration on three chronological "
        "internal folds of each training set.\n"
        "- **Evaluation:** expanding-quarter chronological CV in 2013–2015; the 2016 "
        "result is a previously viewed secondary check. No random split is used for "
        "headline evaluation. District-cluster bootstrap intervals, calibration, "
        "per-class recall, and paired delay/outcome consistency are reported.\n"
        "- **Category meanings:** the plain-language category names and meanings are "
        "interpretations of the raw court labels and have not been independently verified "
        "against the DDL disposition key.\n"
        "- **Labels:** a missing valid decision date is treated as pending in band 4; the "
        "29 Feb 2020 cutoff is inferred, and the s.138 flag is approximate. The full "
        "1,095-day observation window is required for eligible labels.\n"
        "- **Limitations:** data are historical and anonymised; there is no verified "
        "court-type feature, and outcomes vary across time and districts. Court number and "
        "designation are assumed to be known at filing. No complete fairness assessment is "
        "possible from available fields.\n"
        "- **Appropriate use:** aggregate research and teaching only. **Not for:** legal "
        "advice, individual-case prediction, case ranking, triage, resource allocation, "
        "or decisions affecting people. Small groups are suppressed in aggregate views."
    )


if __name__ == "__main__":
    main()
