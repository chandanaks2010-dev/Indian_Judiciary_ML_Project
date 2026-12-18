"""Build the submission deck from saved reports without scoring held-out data."""
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = REPORTS / "presentation.pptx"


def add_slide(presentation: Presentation, title: str, bullets: list[str]):
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = title
    frame = slide.placeholders[1].text_frame
    frame.clear()
    for index, text in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = text
        paragraph.font.size = Pt(19)
        paragraph.font.color.rgb = RGBColor.from_string("17324D")
        paragraph.space_after = Pt(12)
    return slide


def main() -> None:
    scores = pd.read_csv(REPORTS / "joint_modeling" / "cv_only_selected_scores.csv")
    selected = scores.loc[
        ((scores["task"] == "delay") & (scores["candidate"] == "lightgbm"))
        | ((scores["task"] == "disposal") & (scores["candidate"] == "random_forest"))
    ].set_index("task")
    prior = scores.loc[
        (scores["task"] == "disposal") & (scores["candidate"] == "district_prior")
    ].iloc[0]
    historic = pd.read_csv(REPORTS / "phase11_held_out_metrics.csv")
    historic = historic.loc[historic["cohort"].eq("lockbox_2017_q1")].set_index("model")
    model = historic.loc["prediction_model"]
    district = historic.loc["historical_district_prior"]
    landmark = pd.read_csv(REPORTS / "landmark" / "landmark_90d_cv_comparison.csv")
    landmark_delay = landmark.loc[
        landmark["task"].eq("delay")
        & landmark["decoding"].eq("median")
        & landmark["model"].eq("C_plus_landmark_workload")
    ]

    deck = Presentation()
    deck.slide_width = Inches(13.333)
    deck.slide_height = Inches(7.5)
    add_slide(deck, "Filing-time delay and disposal prediction", [
        "PES UX25CS635A executive demo: Karnataka NI Act s.138 historical study",
        "Predict ordered delay bands and broad disposal outcomes before final court records are known",
        "Two supervised tasks: four delay classes and five nominal disposal groups",
        "Research and teaching system; not legal advice, individual prediction or case ranking",
    ])
    add_slide(deck, "Data and leakage-safe design", [
        "DDL eCourts-derived data, 2010–2018; inferred 29 February 2020 cutoff",
        "Complete follow-up required; missing decision dates are assumed pending",
        "Case type, outcome, decision and snapshot fields are excluded from predictors",
        "Court and district activity uses months strictly before the filing month",
        "Court designation availability at filing remains uncertain",
        "The cohort contains 103,330 eligible filings; recognised disposal rows require an outcome",
    ])
    add_slide(deck, "Design, baselines and selection", [
        "Expanding-quarter CV within 2013–2015; chronological calibration",
        "Delay: LightGBM, histogram boosting and ordinal HGB; median decoding",
        "Disposal: Random Forest, decision tree and LightGBM; nominal decoding",
        "Both compare majority and district priors; selected by mean fold macro-F1",
        "Current joint 2016 evaluation is unavailable; do not repeat the prior attempt",
        "Exact accuracy is reported with macro-F1, ordinal error and long-delay ranking",
    ])
    add_slide(deck, "Tuning and validation", [
        "Historical delay search: 40 configurations across four folds, with two decodings",
        "Delay grid varies learning rate, leaves, minimum leaf size and regularisation",
        "Supplementary disposal CV varies depth, minimum leaf size and tree count",
        "The post-selection disposal search is descriptive: frozen choices are unchanged",
        "Learning and validation curves are in the consolidated tuning notebook",
        "Later periods test earlier-trained models, avoiding random-time leakage",
    ])
    add_slide(deck, "Current joint models: pooled CV only", [
        f"Delay LightGBM: accuracy {selected.loc['delay', 'accuracy']:.3f}; macro-F1 {selected.loc['delay', 'macro_f1']:.3f}",
        f"Delay ordinal MAE {selected.loc['delay', 'mean_absolute_band_distance']:.3f}; long-delay PR-AUC {selected.loc['delay', 'long_delay_pr_auc']:.3f}",
        f"Disposal Random Forest: accuracy {selected.loc['disposal', 'accuracy']:.3f}; macro-F1 {selected.loc['disposal', 'macro_f1']:.3f}",
        f"Disposal district prior: accuracy {prior['accuracy']:.3f}; macro-F1 {prior['macro_f1']:.3f}",
        "CV predictions come from different fold fits; they are not independent test results",
        "The majority delay prior is 45.7% accurate, versus 45.0% for LightGBM: exact accuracy alone is weak",
        "Within-one-band accuracy is 72.5%, making ordinal distance more informative than exact delay accuracy",
    ])
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "Pooled CV accuracy: models and baselines"
    chart_data = CategoryChartData()
    chart_data.categories = ["Delay", "Disposal"]
    for label, candidates in (
        ("Selected", ("lightgbm", "random_forest")),
        ("District prior", ("district_prior", "district_prior")),
        ("Majority prior", ("majority_prior", "majority_prior")),
    ):
        chart_data.add_series(label, tuple(
            float(scores.loc[(scores["task"] == task) & (scores["candidate"] == candidate), "accuracy"].iloc[0])
            for task, candidate in zip(("delay", "disposal"), candidates, strict=True)
        ))
    chart = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(1.5), Inches(11), Inches(5), chart_data
    ).chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.value_axis.maximum_scale = 1.0
    chart.value_axis.minimum_scale = 0.0
    chart.value_axis.tick_labels.number_format = "0%"
    chart.plots[0].has_data_labels = True
    add_slide(deck, "Earlier model: saved 2017 lockbox only", [
        "This lockbox result belongs to the earlier Phase 11 model, not the current joint refit",
        f"Earlier LightGBM accuracy {model['accuracy']:.3f}; district prior {district['accuracy']:.3f}",
        f"Earlier LightGBM ordinal MAE {model['mean_absolute_band_distance']:.3f}; district prior {district['mean_absolute_band_distance']:.3f}",
        "The lockbox was scored once and was not rescored for this deck",
    ])
    if len(landmark_delay) != 1:
        raise ValueError("Expected one saved 90-day delay landmark CV result")
    landmark_line = f"90-day delay landmark pooled CV macro-F1 {landmark_delay.iloc[0]['macro_f1']:.3f}"
    add_slide(deck, "Robustness and the 90-day extension", [
        "Temporal folds, unseen-district and decided-only checks are exploratory",
        landmark_line,
        "The landmark applies only to cases still pending at day 90",
        "Disposal remains filing-time in the app; the landmark gain did not clear its gate",
        "Old data, uncertain labels and changing court practice limit generalisation",
        "Monitor missingness, class mix, calibration, per-class recall and district support",
    ])
    add_slide(deck, "Streamlit app: executive demonstration", [
        "1. Choose district, court, filing date and filing-time or 90-day prediction mode",
        "2. Enter the district/court filing workload; default values are based on the selected filing date",
        "3. Press Predict: Summary shows likely delay, over-two-year risk and most likely disposal group",
        "4. Delay band shows all four probabilities; Disposal outcome shows five primary and 15 detailed categories",
        "5. Historical context displays privacy-safe aggregate patterns; Reliability exposes metrics and limitations",
        "Demo rule: explain probabilities as research estimates, never as a case-level legal guarantee",
    ])
    add_slide(deck, "Recommendation and improvement roadmap", [
        "Current recommendation: research and education only; no legal advice or decisions about people",
        "Immediate: score the current joint refit once on a fresh future lockbox after choices are frozen",
        "Immediate: improve minority-class handling and verify the 15 detailed disposition labels",
        "Immediate: expose prediction confidence or uncertainty rather than only a likely class",
        "Medium-term: add unseen-district tests, drift monitoring and a formal model card",
        "Advanced: consider conformal sets, survival/duration models, hierarchical district effects and interpretable explanations",
        "Monitor missingness, class mix, calibration, per-class recall and district support",
        "Source: Development Data Lab judicial data, CC BY-NC-SA 4.0; Ash et al. (2025)",
    ])
    deck.save(OUTPUT)
    reopened = Presentation(OUTPUT)
    if len(reopened.slides) != 10:
        raise RuntimeError(f"Expected 10 slides, saved {len(reopened.slides)}")
    print(f"Saved {OUTPUT} ({len(reopened.slides)} slides)")


if __name__ == "__main__":
    main()
