import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from delay_band.app_data import find_missing_artifacts, validate_demo_inputs
from delay_band.config import BAND_LABELS
from delay_band.features import build_feature_frame

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
AGGREGATE_PATH = REPORTS_DIR / "app_safe_aggregate_counts.csv"
MODEL_PATH = MODELS_DIR / "historical_demo_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "historical_demo_metadata.json"

MODEL_NAMES = {
    "random_forest": "Random Forest",
    "historical_district_prior": "Historical district prior",
    "majority_prior": "Majority prior",
}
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
            "Required Phase 7 artifacts are missing. From the project root, run "
            "`python scripts/prepare_phase7_artifacts.py`. Missing: "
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


def show_test_metrics() -> None:
    metrics = load_csv(str(REPORTS_DIR / "phase5_test_metrics_with_ci.csv"))
    metrics = metrics.loc[metrics["model"].isin(MODEL_NAMES)]
    metrics = metrics.loc[metrics["metric"].isin(METRIC_NAMES)]
    metrics["display_value"] = metrics.apply(
        lambda row: (
            f'{row["estimate"]:.3f} '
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


def show_historical_demo(metadata: dict) -> None:
    st.markdown(
        "**Historical research demonstration—not a case prediction.** "
        "Inputs are synthetic cohort attributes only. Do not use the output to "
        "make decisions about a person, case, court, or docket."
    )
    st.caption(
        "Model trained on 2013–14 only. Its scores are not calibrated certainty; "
        "2015–16 demo years are outside the training period. The district prior "
        "is shown beside the model."
    )
    district_codes = sorted(metadata["district_names"])
    district_names = metadata["district_names"]
    columns = st.columns(3)
    with columns[0]:
        district_code = st.selectbox(
            "District",
            district_codes,
            format_func=lambda code: f"{district_names[code]} ({code})",
        )
    with columns[1]:
        filing_month = st.selectbox("Filing month", range(1, 13), format_func=lambda m: f"{m:02d}")
    with columns[2]:
        filing_year = st.selectbox("Historical filing year", metadata["demo_years"])

    validate_demo_inputs(
        district_code,
        filing_year,
        filing_month,
        allowed_districts=set(district_codes),
    )
    if filing_year not in metadata["training_years"]:
        st.warning(
            "This year is outside the model's training period. Treat these scores "
            "only as a historical research illustration."
        )

    features = build_feature_frame(
        pd.DataFrame(
            {
                "dist_code": [district_code],
                "date_of_filing": [pd.Timestamp(filing_year, filing_month, 1)],
            }
        )
    )
    model = load_model(str(MODEL_PATH))
    probabilities = model.predict_proba(features)[0]
    model_classes = model.named_steps["classifier"].classes_
    model_scores = pd.Series(probabilities, index=model_classes).reindex(BAND_LABELS)
    prior_values = metadata["district_priors"].get(
        district_code, metadata["global_prior"]
    )
    district_prior = pd.Series(prior_values).reindex(BAND_LABELS, fill_value=0)
    score_table = pd.DataFrame(
        {
            "Model score (not calibrated certainty)": model_scores,
            "2013–14 district prior": district_prior,
        }
    )
    st.metric(
        "Highest-scoring band (model only)",
        str(model_scores.idxmax()),
    )
    st.bar_chart(score_table)
    if district_code not in metadata["district_priors"]:
        st.caption(
            "District training support was below the disclosure threshold; the "
            "historical overall prior is shown as the baseline."
        )
    st.caption(
        "These scores describe a model output for historical feature combinations, "
        "not an estimate of an individual case's outcome."
    )


def main() -> None:
    st.set_page_config(page_title="Indian Judiciary Delay Bands", layout="wide")
    require_files(
        [
            AGGREGATE_PATH,
            MODEL_PATH,
            METADATA_PATH,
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

    st.title("Indian Judiciary Delay Bands")
    st.warning(
        "Research dashboard only—not an operational prediction or triage tool. "
        "The model did not reliably rank long-delay cases and must not be used "
        "to prioritize individual cases."
    )
    st.markdown(
        "Explore **historical aggregate** delay-band distributions and the "
        "evaluation evidence. No case identifiers or case-level records are "
        "available in this app."
    )

    st.header("Observed historical distributions")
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
    st.bar_chart(selected[["share"]])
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

    with st.expander("Optional historical model demonstration"):
        show_historical_demo(metadata)

    st.header("Evaluation evidence")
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
        "No complete fairness assessment is possible from available fields.\n"
        "- **Appropriate use:** classroom demonstration and exploratory aggregate "
        "research only. **Prohibited use:** individual case scoring, ranking, "
        "triage, resource allocation, legal advice, or decisions affecting people."
    )


if __name__ == "__main__":
    main()
