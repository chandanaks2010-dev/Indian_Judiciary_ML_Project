import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import PercentFormatter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from delay_band.app_data import find_missing_artifacts
from delay_band.config import BAND_LABELS
from delay_band.prediction import default_workload, predict_delay_band

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
AGGREGATE_PATH = REPORTS_DIR / "app_safe_aggregate_counts.csv"
METADATA_PATH = MODELS_DIR / "historical_demo_metadata.json"
PREDICTION_MODEL_PATH = MODELS_DIR / "prediction_pipeline.joblib"
PREDICTION_METADATA_PATH = MODELS_DIR / "prediction_metadata.json"
PREDICTION_ACTIVITY_PATH = MODELS_DIR / "prediction_monthly_activity.csv"
PHASE11_HELD_OUT_PATH = REPORTS_DIR / "phase11_held_out_metrics.csv"
PHASE11_MERGED_METRICS_PATH = REPORTS_DIR / "phase11_merged_band_metrics.csv"

MODEL_NAMES = {
    "random_forest": "Random Forest",
    "historical_district_prior": "Historical district prior",
    "majority_prior": "Majority prior",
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


def format_percentage_columns(
    frame: pd.DataFrame, columns: list[str] | pd.Index
) -> pd.DataFrame:
    display = frame.copy()
    for column in columns:
        if column in display:
            display[column] = display[column].map(
                lambda value: f"{value:.1%}" if pd.notna(value) else "—"
            )
    return display
METRIC_NAMES = {
    "macro_f1": "Macro F1 (higher is better)",
    "mean_absolute_band_distance": "Ordinal error (lower is better)",
    "long_delay_pr_auc": "Long-delay PR-AUC (higher is better)",
    "precision_at_10pct": "Precision at top 10% (higher is better)",
    "threshold_precision": "Locked-threshold precision",
    "threshold_recall": "Locked-threshold recall",
}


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
        fig, axis = plt.subplots(figsize=(6, 4))
        image = axis.imshow(matrix.to_numpy(), cmap="Blues")
        axis.set_xticks(range(len(BAND_LABELS)), BAND_LABELS, rotation=35, ha="right")
        axis.set_yticks(range(len(BAND_LABELS)), BAND_LABELS)
        axis.set_xlabel("Predicted band")
        axis.set_ylabel("Observed band")
        axis.set_title("2016 confusion matrix")
        for row in range(len(BAND_LABELS)):
            for column in range(len(BAND_LABELS)):
                axis.text(column, row, f"{matrix.iloc[row, column]:,}", ha="center", va="center")
        fig.colorbar(image, ax=axis, label="Aggregate case count")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        selected_calibration = calibration.loc[calibration["model"].eq(model)]
        band = st.selectbox(
            "Calibration band",
            BAND_LABELS,
            index=3,
            key="calibration_band",
        )
        selected_calibration = selected_calibration.loc[
            selected_calibration["band"].eq(band)
        ].sort_values("mean_predicted_probability")
        fig, axis = plt.subplots(figsize=(6, 4))
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal")
        axis.plot(
            selected_calibration["mean_predicted_probability"],
            selected_calibration["observed_fraction"],
            marker="o",
            label="Observed",
        )
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean model score", ylabel="Observed fraction")
        axis.set_title(f"2016 calibration: {band}")
        axis.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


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
            load_csv(str(REPORTS_DIR / filename)),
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


def show_prediction(metadata: dict) -> None:
    st.markdown(
        "Estimate how long a new NI Act s.138 (cheque-dishonour) complaint is likely "
        "to take, using only information known at filing: district, court, court "
        "designation, filing date and recent court activity."
    )
    district_names = metadata["district_names"]
    courts = metadata["courts"]
    district_codes = sorted(courts)
    first, second = st.columns(2)
    with first:
        district_code = st.selectbox(
            "District",
            district_codes,
            format_func=lambda code: f"{district_names.get(code, code)} ({code})",
            key="predict_district",
        )
        district_courts = sorted(
            courts[district_code], key=lambda option: -option["training_cases"]
        )
        court = st.selectbox(
            "Court number",
            district_courts,
            format_func=lambda option: (
                f"Court {option['court_no']} — {option['judge_positions'][0]} "
                f"({option['training_cases']:,} past cases)"
            ),
            key="predict_court",
        )
        judge_position = st.selectbox(
            "Court designation",
            court["judge_positions"],
            key="predict_designation",
        )
    with second:
        filing_date = st.date_input(
            "Filing date",
            value=pd.Timestamp("2016-06-01").date(),
            min_value=pd.Timestamp("2013-01-01").date(),
            max_value=(pd.Timestamp.today() + pd.DateOffset(years=5)).date(),
            key="predict_filing_date",
        )
        workload = default_workload(
            load_prediction_counts(), district_code, court["court_no"], pd.Timestamp(filing_date)
        )
        district_load = st.number_input(
            "s.138 filings in this district in the previous 12 months",
            min_value=0,
            value=int(workload["district_filings_prev_12m"]),
            step=50,
            key=f"district_load_{district_code}_{filing_date}",
        )
        court_load = st.number_input(
            "s.138 filings in this court in the previous 12 months",
            min_value=0,
            value=int(workload["court_filings_prev_12m"]),
            step=10,
            key=f"court_load_{district_code}_{court['court_no']}_{filing_date}",
        )
        with st.expander("Advanced: court activity"):
            override_district_decisions = st.checkbox(
                "Override district decisions in previous 12 months",
                key=f"override_district_decisions_{district_code}_{filing_date}",
            )
            district_decisions = st.number_input(
                "District decisions in previous 12 months",
                min_value=0,
                value=int(workload["district_decisions_prev_12m"]),
                step=25,
                key=f"district_decisions_{district_code}_{filing_date}",
            )
            override_court_decisions = st.checkbox(
                "Override court decisions in previous 12 months",
                key=f"override_court_decisions_{district_code}_{court['court_no']}_{filing_date}",
            )
            court_decisions = st.number_input(
                "Court decisions in previous 12 months",
                min_value=0,
                value=int(workload["court_decisions_prev_12m"]),
                step=10,
                key=f"court_decisions_{district_code}_{court['court_no']}_{filing_date}",
            )
            override_district_pending = st.checkbox(
                "Override district pending cases",
                key=f"override_district_pending_{district_code}_{filing_date}",
            )
            district_pending = st.number_input(
                "District pending s.138 cases at filing",
                min_value=0,
                value=int(workload["district_pending_at_filing"]),
                step=50,
                key=f"district_pending_{district_code}_{filing_date}",
            )
            override_court_pending = st.checkbox(
                "Override court pending cases",
                key=f"override_court_pending_{district_code}_{court['court_no']}_{filing_date}",
            )
            court_pending = st.number_input(
                "Court pending s.138 cases at filing",
                min_value=0,
                value=int(workload["court_pending_at_filing"]),
                step=10,
                key=f"court_pending_{district_code}_{court['court_no']}_{filing_date}",
            )
            override_district_rate = st.checkbox(
                "Override district 1-year disposal rate",
                key=f"override_district_rate_{district_code}_{filing_date}",
            )
            district_rate_pct = st.number_input(
                "District 1-year disposal rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(workload["district_1y_disposal_rate"]) * 100,
                step=1.0,
                key=f"district_rate_pct_{district_code}_{filing_date}",
            )
            court_rate_override = st.checkbox(
                "Override court 1-year disposal rate",
                key=f"override_court_rate_{district_code}_{court['court_no']}_{filing_date}",
            )
            court_rate_pct = st.number_input(
                "Court 1-year disposal rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(workload["court_1y_disposal_rate"]) * 100,
                step=1.0,
                key=f"court_rate_pct_{district_code}_{court['court_no']}_{filing_date}",
            )
            district_rate = district_rate_pct / 100
            court_rate = court_rate_pct / 100
        if not workload["from_history"]:
            st.caption(
                "Court activity defaults come from the latest available reference month "
                f"(filings available through {metadata['activity_last_filing_month']}); "
                "court numbers or designations may have changed since then, so "
                "the selected court's counts can be stale. Enter current numbers "
                "if you know them."
            )

    result = predict_delay_band(
        load_model(str(PREDICTION_MODEL_PATH)),
        load_prediction_counts(),
        dist_code=district_code,
        court_no=court["court_no"],
        judge_position=judge_position,
        filing_date=pd.Timestamp(filing_date),
        district_filings_prev_12m=district_load,
        court_filings_prev_12m=court_load,
        district_decisions_prev_12m=(
            district_decisions if override_district_decisions else None
        ),
        court_decisions_prev_12m=court_decisions if override_court_decisions else None,
        district_pending_at_filing=district_pending if override_district_pending else None,
        court_pending_at_filing=court_pending if override_court_pending else None,
        district_1y_disposal_rate=district_rate if override_district_rate else None,
        court_1y_disposal_rate=court_rate if court_rate_override else None,
        decoding=metadata.get("selected_decoding", "median"),
    )
    probabilities = result["probabilities"]
    low, high = result["likely_range"]
    selected_decoding = metadata.get("selected_decoding", "median")
    if result["secondary_band"] != result["selected_band"]:
        prediction_columns = st.columns(3)
        prediction_columns[0].metric(
            "Predicted delay band", result["selected_band"]
        )
        prediction_columns[1].metric(
            "Secondary decoding",
            result["secondary_band"],
            "median band" if selected_decoding == "most_likely" else "most likely band",
            delta_color="off",
        )
        prediction_columns[2].metric(
            "Chance of taking over 2 years",
            f"{result['long_delay_probability']:.0%}",
        )
    else:
        prediction_columns = st.columns(2)
        prediction_columns[0].metric(
            "Predicted delay band", result["selected_band"]
        )
        prediction_columns[1].metric(
            "Chance of taking over 2 years",
            f"{result['long_delay_probability']:.0%}",
        )
    st.markdown(
        f"About 80% of the probability falls between **{low}** and **{high}**."
        if low != high
        else f"About 80% of the probability falls in **{low}**."
    )
    st.markdown("**Simpler views**")
    for scheme, distribution in result["merged_band_probabilities"].items():
        st.markdown(f"*{scheme} probabilities*")
        display = distribution.copy()
        if PHASE11_MERGED_METRICS_PATH.exists():
            held_out = load_csv(str(PHASE11_MERGED_METRICS_PATH))
            selected = held_out.loc[
                held_out["cohort"].eq("lockbox_2017_q1")
                & held_out["band_scheme"].eq(scheme)
                & held_out["model"].eq("prediction_model")
            ]
            if not selected.empty:
                display.loc[0, "Held-out accuracy"] = selected["accuracy"].iloc[0]
        display = format_percentage_columns(
            display, list(display.select_dtypes(include="number").columns)
        )
        st.dataframe(display, hide_index=True, width="stretch")
    prior_values = metadata["district_priors"].get(district_code, metadata["global_prior"])
    model_probability = pd.Series(probabilities, index=BAND_LABELS, dtype=float)
    district_probability = pd.Series(prior_values, dtype=float).reindex(
        BAND_LABELS, fill_value=0
    )
    figure, axis = plt.subplots(figsize=(8, 3.8))
    positions = list(range(len(BAND_LABELS)))
    bar_width = 0.36
    model_bars = axis.bar(
        [position - bar_width / 2 for position in positions],
        model_probability.to_numpy(),
        bar_width,
        label="Model probability",
        color="#2878B5",
    )
    district_bars = axis.bar(
        [position + bar_width / 2 for position in positions],
        district_probability.to_numpy(),
        bar_width,
        label="District average (2013–16)",
        color="#2A9D8F",
    )
    for bars in (model_bars, district_bars):
        axis.bar_label(
            bars,
            labels=[f"{value:.1%}" for value in bars.datavalues],
            padding=2,
            fontsize=8,
        )
    axis.set_xticks(positions, BAND_LABELS)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Probability")
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    show_prediction_metrics()
    if pd.Timestamp(filing_date).year not in metadata["training_years"]:
        st.warning(
            "This filing date is outside the 2013–2016 training years. Court "
            "processes may have changed since then, so treat the estimate with "
            "extra caution."
        )
    st.caption(
        (
            "The primary prediction is the most-likely band (highest individual "
            "probability). "
            if selected_decoding == "most_likely"
            else "The primary prediction is the median band (first band with at least "
            "50% cumulative probability). "
        )
        + "Probabilities are model estimates, not guarantees. "
        "This is not legal advice and must not be used to rank or prioritise cases or "
        "to make decisions about the people involved."
    )


def main() -> None:
    st.set_page_config(page_title="Indian Judiciary Delay Bands", layout="wide")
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

    st.title("Indian Judiciary Delay Bands")
    st.info(
        "Predictions are estimates from historical 2013–2016 Karnataka data with "
        "modest accuracy. Use them for research and planning context, not legal "
        "advice, case ranking, or decisions about the people involved."
    )

    st.header("Predict delay band")
    show_prediction(prediction_metadata)

    st.header("Observed historical distributions")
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
    available_groups = sorted(
        aggregate.loc[aggregate["dimension"].eq(dimension), "group_value"].unique()
    )
    group_value = st.selectbox("Historical group", available_groups)
    selected = aggregate.loc[
        aggregate["dimension"].eq(dimension)
        & aggregate["group_value"].eq(group_value)
    ].set_index("band").reindex(BAND_LABELS)
    selected["case_count"] = selected["case_count"].fillna(0).astype(int)
    selected["share"] = selected["case_count"] / selected["total_cases"].iloc[0]
    figure, axis = plt.subplots(figsize=(8, 3.8))
    axis.bar(
        selected.index.astype(str),
        selected["share"],
        color=["#2878B5", "#2A9D8F", "#E9A23B", "#C94C4C"],
    )
    axis.set_ylim(0, max(0.6, float(selected["share"].max()) * 1.1))
    axis.set_ylabel("Share of cases")
    axis.set_title("Observed delay-band distribution")
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    total_cases = int(selected["total_cases"].iloc[0])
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

    st.header("Evaluation evidence")
    st.markdown(
        "**Prediction model** (district, court, designation, filing date, and court track record)"
    )
    prediction_metrics = load_csv(str(PHASE11_HELD_OUT_PATH))
    displayed_metrics = prediction_metrics.loc[
        ~prediction_metrics["cohort"].str.startswith("cv_fold")
    ].copy()
    displayed_metrics = format_percentage_columns(
        displayed_metrics,
        [
            "accuracy",
            "within_one_band",
            "macro_f1",
            "long_delay_pr_auc",
            "precision_at_10pct",
            "accuracy_ci_2_5",
            "accuracy_ci_97_5",
        ],
    )
    st.dataframe(
        displayed_metrics.round(3),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Model and decoding were selected using only expanding-quarter CV within "
        "2013–2015. The 2016 result is secondary and previously viewed; the January–"
        "March 2017 lockbox is the primary one-time result, scored after selection "
        "was frozen. The app model is refit on eligible 2013–2016 filings after "
        "selection."
    )
    st.markdown("**Original study** (district, filing month and year only)")
    show_test_metrics()
    with st.expander("Confusion matrix and calibration"):
        show_confusion_and_calibration()
    with st.expander("Robustness and sensitivity results"):
        show_robustness()

    st.header("Data, assumptions, and appropriate use")
    st.markdown(
        "- **Source and licence:** Development Data Lab (DDL) public judicial data, "
        "derived from eCourts; CC BY-NC-SA 4.0 (attribution, non-commercial use, "
        "share-alike). See the project data documentation.\n"
        "- **Coverage:** Karnataka district-court s.138 cases filed 2010–2018; "
        "this dashboard uses the eligible 2013–2016 core cohort and historical "
        "evaluation reports.\n"
        "- **Labels:** a missing valid decision date is treated as pending in "
        "band 4; the 29 Feb 2020 cutoff is inferred, and the s.138 flag is "
        "approximate. The full 1,095-day observation window is required for "
        "eligible labels.\n"
        "- **Limitations:** data are historical and anonymised; there is no "
        "verified court-type feature, and outcomes vary across time and districts. "
        "Court number and designation are assumed to be known at filing; case "
        "type is excluded because s.138 complaints are often re-registered after "
        "cognizance. No complete fairness assessment is possible from available fields.\n"
        "- **Appropriate use:** research, teaching, and indicative expected-delay "
        "estimates with their uncertainty shown. **Not for:** legal advice, ranking "
        "or triaging cases, resource allocation, or decisions affecting people."
    )


if __name__ == "__main__":
    main()
