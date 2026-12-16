"""Build the project presentation from saved aggregate reports."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PRESENTATION_PATH = REPORTS_DIR / "presentation.pptx"

NAVY = "#17324D"
BLUE = "#2878B5"
TEAL = "#2A9D8F"
GOLD = "#E9A23B"
RED = "#C94C4C"
GRAY = "#607080"
PALE = "#F2F6F8"
WHITE = "#FFFFFF"

MODEL_NAMES = {
    "random_forest": "Random Forest",
    "historical_district_prior": "District prior",
    "majority_prior": "Majority prior",
}
BAND_SHORT_NAMES = ["<= 1 year", "1-2 years", "2-3 years", "> 3 years*"]


def save_figures() -> dict[str, Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}

    distribution = pd.read_csv(REPORTS_DIR / "app_safe_aggregate_counts.csv")
    distribution = distribution.loc[distribution["dimension"].eq("overall")]
    distribution = distribution.set_index("band").reindex(
        ["1: <=1y", "2: 1-2y", "3: 2-3y", "4: >3y"]
    )
    shares = distribution["case_count"] / distribution["total_cases"]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    bars = axis.bar(BAND_SHORT_NAMES, shares, color=[BLUE, TEAL, GOLD, RED])
    axis.set_ylim(0, 0.6)
    axis.set_ylabel("Share of eligible core cohort")
    axis.set_title("Observed delay-band distribution, 2013-2016")
    axis.grid(axis="y", alpha=0.2)
    for bar, count, share in zip(
        bars, distribution["case_count"], shares, strict=True
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{count:,}\n{share:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    figure.tight_layout()
    paths["distribution"] = FIGURES_DIR / "phase9_distribution.png"
    figure.savefig(paths["distribution"], dpi=180, bbox_inches="tight")
    plt.close(figure)

    metrics = pd.read_csv(REPORTS_DIR / "phase5_test_metrics_point_estimates.csv")
    metrics = metrics.set_index("model").loc[
        ["random_forest", "historical_district_prior", "majority_prior"]
    ]
    panels = [
        ("macro_f1", "Macro-F1 (higher is better)"),
        ("mean_absolute_band_distance", "Ordinal error (lower is better)"),
        ("long_delay_pr_auc", "Long-delay PR-AUC (higher is better)"),
        ("precision_at_10%", "Precision at top 10% (higher is better)"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.3))
    colors = [BLUE, TEAL, GRAY]
    for axis, (metric, title) in zip(axes.flat, panels, strict=True):
        values = metrics[metric].to_numpy(dtype=float)
        bars = axis.bar(
            ["Forest", "District\nprior", "Majority\nprior"],
            values,
            color=colors,
        )
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=0.2)
        axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    figure.suptitle("2016 held-out cohort: model versus simple baselines")
    figure.tight_layout()
    paths["metrics"] = FIGURES_DIR / "phase9_test_metrics.png"
    figure.savefig(paths["metrics"], dpi=180, bbox_inches="tight")
    plt.close(figure)

    confusion = pd.read_csv(REPORTS_DIR / "phase5_test_band_confusion.csv")
    confusion = confusion.loc[confusion["model"].eq("random_forest")]
    confusion = confusion.pivot(
        index="actual_band", columns="predicted_band", values="count"
    ).reindex(
        index=["1: <=1y", "2: 1-2y", "3: 2-3y", "4: >3y"],
        columns=["1: <=1y", "2: 1-2y", "3: 2-3y", "4: >3y"],
        fill_value=0,
    )
    figure, axis = plt.subplots(figsize=(7, 5.5))
    image = axis.imshow(confusion.to_numpy(), cmap="Blues")
    axis.set_xticks(range(4), BAND_SHORT_NAMES, rotation=30, ha="right")
    axis.set_yticks(range(4), BAND_SHORT_NAMES)
    axis.set_xlabel("Predicted band")
    axis.set_ylabel("Observed band")
    axis.set_title("Random Forest confusion matrix (2016)")
    for row in range(4):
        for column in range(4):
            axis.text(
                column,
                row,
                f"{confusion.iloc[row, column]:,}",
                ha="center",
                va="center",
                color="white" if confusion.iloc[row, column] > confusion.to_numpy().max() / 2 else NAVY,
                fontsize=9,
            )
    figure.colorbar(image, ax=axis, label="Cases")
    figure.tight_layout()
    paths["confusion"] = FIGURES_DIR / "phase9_confusion_matrix.png"
    figure.savefig(paths["confusion"], dpi=180, bbox_inches="tight")
    plt.close(figure)

    importance = pd.read_csv(REPORTS_DIR / "phase5_permutation_importance.csv")
    importance = importance.sort_values("mean_macro_f1_drop")
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.barh(
        importance["feature"],
        importance["mean_macro_f1_drop"],
        xerr=importance["std_macro_f1_drop"],
        color=TEAL,
        alpha=0.9,
    )
    axis.axvline(0, color=NAVY, linewidth=0.8)
    axis.set_xlabel("Change in macro-F1 when feature is permuted")
    axis.set_title("Permutation importance (2016)")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    paths["importance"] = FIGURES_DIR / "phase9_feature_importance.png"
    figure.savefig(paths["importance"], dpi=180, bbox_inches="tight")
    plt.close(figure)

    temporal = pd.read_csv(REPORTS_DIR / "phase6_temporal_shift.csv")
    temporal = temporal.loc[temporal["metric"].eq("long_delay_pr_auc")]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for model, color in zip(
        ["random_forest", "historical_district_prior", "majority_prior"],
        [BLUE, TEAL, GRAY],
        strict=True,
    ):
        row = temporal.loc[temporal["model"].eq(model)].iloc[0]
        axis.plot(
            ["2015 validation", "2016 test"],
            [row["2015_validation"], row["2016_test"]],
            marker="o",
            linewidth=2,
            color=color,
            label=MODEL_NAMES[model],
        )
    axis.set_ylim(0.2, 0.55)
    axis.set_ylabel("Long-delay PR-AUC")
    axis.set_title("Temporal ranking performance")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    figure.tight_layout()
    paths["temporal"] = FIGURES_DIR / "phase9_temporal_shift.png"
    figure.savefig(paths["temporal"], dpi=180, bbox_inches="tight")
    plt.close(figure)

    phase11 = pd.read_csv(REPORTS_DIR / "phase11_held_out_metrics.csv")
    lockbox = phase11.loc[phase11["cohort"].eq("lockbox_2017_q1")].set_index("model")
    lockbox = lockbox.loc[
        ["prediction_model", "historical_district_prior", "majority_prior"]
    ]
    labels = ["LightGBM", "District\nprior", "Majority\nprior"]
    colors = [BLUE, TEAL, GRAY]
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for axis, column, title, ylabel, ylim in [
        (axes[0], "accuracy", "Exact accuracy", "Accuracy", (0, 0.65)),
        (
            axes[1],
            "mean_absolute_band_distance",
            "Ordinal MAE (lower is better)",
            "Mean absolute band distance",
            (0, 1.3),
        ),
    ]:
        bars = axis.bar(labels, lockbox[column], color=colors)
        axis.set_title(title, fontsize=11)
        axis.set_ylabel(ylabel, fontsize=9)
        axis.set_ylim(*ylim)
        axis.grid(axis="y", alpha=0.2)
        axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
    figure.suptitle("2017 Q1 lockbox (n=6,847): four-band results")
    figure.tight_layout()
    paths["phase11_lockbox"] = FIGURES_DIR / "phase11_lockbox_results.png"
    figure.savefig(paths["phase11_lockbox"], dpi=180, bbox_inches="tight")
    plt.close(figure)

    return paths


def add_text(
    slide,
    text: str,
    *,
    left: float,
    top: float,
    width: float,
    height: float,
    size: int = 18,
    color: str = NAVY,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
) -> None:
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.alignment = align
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = RGBColor.from_string(color.lstrip("#"))


def add_bullets(slide, bullets: list[str], *, left=0.75, top=1.55, width=5.5, height=5.1):
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    for index, text in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"- {text}"
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(19)
        paragraph.font.color.rgb = RGBColor.from_string(NAVY.lstrip("#"))
        paragraph.space_after = Pt(14)


def add_slide(prs: Presentation, title: str, section: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = RGBColor.from_string(WHITE.lstrip("#"))
    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.13)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = RGBColor.from_string(TEAL.lstrip("#"))
    stripe.line.fill.background()
    add_text(
        slide,
        section.upper(),
        left=0.65,
        top=0.32,
        width=4.5,
        height=0.28,
        size=10,
        color=TEAL,
        bold=True,
    )
    add_text(
        slide,
        title,
        left=0.65,
        top=0.62,
        width=12.0,
        height=0.72,
        size=27,
        color=NAVY,
        bold=True,
    )
    add_text(
        slide,
        "Karnataka NI Act s.138 delay-band study | Research only",
        left=0.65,
        top=7.12,
        width=10.5,
        height=0.18,
        size=9,
        color=GRAY,
    )
    add_text(
        slide,
        f"{len(prs.slides):02d}",
        left=12.05,
        top=7.08,
        width=0.55,
        height=0.25,
        size=10,
        color=GRAY,
        align=PP_ALIGN.RIGHT,
    )
    return slide


def add_image(slide, path: Path, *, left: float, top: float, width: float):
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def build_deck(figures: dict[str, Path]) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide = add_slide(prs, "Can filing-time features predict case-delay bands?", "Project overview")
    add_text(
        slide,
        "A retrospective study of Karnataka district-court NI Act s.138 cases",
        left=0.85,
        top=1.75,
        width=8.6,
        height=0.75,
        size=24,
        color=GRAY,
    )
    add_text(
        slide,
        "Original model: no reliable long-delay ranking gain over the district-rate baseline.",
        left=0.85,
        top=3.0,
        width=10.8,
        height=0.8,
        size=25,
        color=NAVY,
        bold=True,
    )
    add_text(
        slide,
        "Adding court and filing-workload features gives modest gains, used for an indicative, uncertainty-labelled prediction app. Never for ranking cases or decisions about people.",
        left=0.85,
        top=4.1,
        width=11.2,
        height=0.95,
        size=19,
        color=RED,
        bold=True,
    )
    add_text(
        slide,
        "103,833 eligible cases in the 2013-2016 core cohort",
        left=0.85,
        top=5.65,
        width=8.0,
        height=0.45,
        size=17,
        color=TEAL,
        bold=True,
    )

    slide = add_slide(prs, "Define the question before choosing a model", "Problem")
    add_bullets(
        slide,
        [
            "At filing, classify eventual delay into four ordered bands.",
            "Original inputs: district, filing month, and filing year.",
            "Prediction model adds court, designation, and recent filing workload.",
            "Compare against simple majority and historical district-rate baselines.",
            "Intended user: student, researcher, or planner wanting an indicative estimate.",
            "Not a verdict model, legal advice tool, or case-prioritization system.",
        ],
        width=6.0,
    )
    add_image(slide, figures["distribution"], left=7.0, top=1.7, width=5.55)
    add_text(
        slide,
        "*Band 4 also includes cases treated as pending when no valid decision date is recorded.",
        left=7.0,
        top=6.0,
        width=5.65,
        height=0.48,
        size=11,
        color=GRAY,
    )

    slide = add_slide(prs, "Data are useful, but the labels need caution", "Dataset")
    add_bullets(
        slide,
        [
            "DDL public judicial data derived from eCourts; Karnataka NI Act s.138 subset.",
            "237,027 flagged rows; 123,709 meet the eligibility/date checks.",
            "103,833 eligible cases in the 2013-2016 core; four classes are imbalanced.",
            "1,095-day follow-up required; cutoff 29 Feb 2020 is inferred.",
            "Missing decision dates are assumed pending; the s.138 text match is approximate.",
            "CC BY-NC-SA 4.0: attribution, non-commercial use, share-alike.",
        ],
        width=7.1,
        height=5.2,
    )
    add_text(
        slide,
        "Label proportions\n\n50.5%  |  <= 1 year\n19.3%  |  1-2 years\n9.9%    |  2-3 years\n20.4%  |  > 3 years / pending",
        left=8.1,
        top=2.0,
        width=4.2,
        height=3.0,
        size=21,
        color=NAVY,
        bold=True,
    )

    slide = add_slide(prs, "Evaluation follows time, not a random row split", "Experimental design")
    add_bullets(
        slide,
        [
            "Train: 2013-2014 (41,322 cases).",
            "Tune by expanding quarters in training years: 2013Q4, 2014Q2, 2014Q4.",
            "Validate: 2015 (25,710); choose threshold here.",
            "Final test: 2016 (36,801); held out from tuning.",
            "Separate robustness checks: unseen districts, transfer cohorts, pending-label sensitivity.",
        ],
        width=6.1,
        height=5.0,
    )
    add_text(
        slide,
        "Leakage controls",
        left=7.25,
        top=1.8,
        width=4.7,
        height=0.45,
        size=22,
        color=TEAL,
        bold=True,
    )
    add_text(
        slide,
        "Excluded: case ID, decision date, delay duration, band-derived fields, and case type (P.C.R. to C.C. re-registration happens after filing). Workload counts use earlier months only.",
        left=7.25,
        top=2.5,
        width=4.8,
        height=2.1,
        size=19,
        color=NAVY,
    )

    slide = add_slide(prs, "The selected model won on one objective, not every metric", "Models and tuning")
    add_bullets(
        slide,
        [
            "Compared logistic regression, Random Forest, HistGradientBoosting, and cumulative ordinal logistic.",
            "Baselines: majority class and historical district rates.",
            "28 tuned configurations across three expanding time folds.",
            "Selected by CV macro-F1: Random Forest, 0.262 (best ordinal MAE was HGB: 0.906).",
            "Selected RF: 100 trees, depth 12, leaf size 8, balanced_subsample, sqrt features.",
            "2015 threshold selected for the secondary long-delay view: 0.42052.",
        ],
        width=8.2,
        height=5.4,
    )
    add_text(
        slide,
        "The selection criterion matters: macro-F1 was the locked primary CV objective; ordinal error and ranking were still checked.",
        left=9.0,
        top=2.25,
        width=3.35,
        height=2.2,
        size=17,
        color=GRAY,
    )

    slide = add_slide(prs, "On 2016, the district prior ranked long delays better", "Held-out results")
    add_image(slide, figures["metrics"], left=1.0, top=1.45, width=8.2)
    add_text(
        slide,
        "Random Forest\nMacro-F1  0.223\nOrdinal error  1.342\nLong-delay PR-AUC  0.319\nPrecision@10%  0.344",
        left=9.55,
        top=2.05,
        width=3.1,
        height=3.0,
        size=17,
        color=NAVY,
        bold=True,
    )
    add_text(
        slide,
        "District prior: PR-AUC 0.369; Precision@10% 0.537; ordinal error 1.057. Bootstrap intervals are broad and overlap.",
        left=1.0,
        top=6.0,
        width=11.4,
        height=0.5,
        size=16,
        color=RED,
        bold=True,
    )

    slide = add_slide(prs, "Errors and calibration limit interpretation", "Error analysis")
    add_image(slide, figures["confusion"], left=0.75, top=1.55, width=5.65)
    add_image(slide, figures["importance"], left=6.8, top=1.8, width=5.55)
    add_text(
        slide,
        "Band 2 recall: 4.2%  |  Band 3 precision: 6.3%  |  Band 4 recall: 22.7%",
        left=0.95,
        top=6.2,
        width=11.4,
        height=0.4,
        size=17,
        color=RED,
        bold=True,
    )
    add_text(
        slide,
        "District code dominates permutation importance; filing year contributes ~0 and filing month is near zero. Calibration gaps are large for bands 1 and 3.",
        left=0.95,
        top=6.62,
        width=11.4,
        height=0.32,
        size=12,
        color=GRAY,
    )

    slide = add_slide(prs, "Robustness checks do not change the recommendation", "Robustness")
    add_image(slide, figures["temporal"], left=0.75, top=1.6, width=6.5)
    add_bullets(
        slide,
        [
            "2015 to 2016 RF macro-F1: 0.254 to 0.223.",
            "Held-out districts: RF ordinal error 1.552 vs prior 1.013.",
            "s.302 and s.498A transfer results are mixed; s.498A remains aggregate-only.",
            "Removing missing decision dates: district prior beats RF on macro-F1, ordinal error, and PR-AUC.",
        ],
        left=7.35,
        top=1.65,
        width=5.1,
        height=4.9,
    )

    slide = add_slide(prs, "Court and workload features add real signal", "Prediction model")
    add_bullets(
        slide,
        [
            "New filing-time inputs: court, designation, and district/court s.138 filings in the previous 12 months.",
            "CV ordinal MAE: 0.914 (district, month, year) → 0.844 with workload → 0.749 with court + workload.",
            "Case type would help more, but it leaks post-filing status, so it is excluded.",
            "HistGradientBoosting tuned on 4 hyperparameters: 24 configs, 72 fits, 253 s.",
            "Selected by CV ordinal MAE: learning rate 0.1, 31 leaves, min leaf 100, L2 0.",
            "Median-band decoding: first band reaching 50% cumulative probability.",
        ],
        width=6.3,
        height=5.3,
    )
    add_image(slide, FIGURES_DIR / "phase10_validation_learning_curves.png", left=7.0, top=2.0, width=5.8)

    slide = add_slide(prs, "Prediction model: modest, honest gains on 2016", "Prediction results")
    add_image(slide, FIGURES_DIR / "phase10_test_metrics.png", left=0.6, top=1.5, width=12.1)
    add_bullets(
        slide,
        [
            "vs district prior: macro-F1 0.255 vs 0.217; ordinal error 1.026 vs 1.057; PR-AUC 0.406 vs 0.369.",
            "Lower exact accuracy (0.440 vs 0.496) and precision@10% (0.519 vs 0.537); intervals overlap.",
            "Court identity dominates importance; no gain for unseen districts; CV to 2016 drift is clear.",
        ],
        left=0.75,
        top=4.75,
        width=11.9,
        height=2.2,
    )

    slide = add_slide(
        prs,
        "2017 lockbox: over 50%, but below simple priors",
        "Phase 11 primary test",
    )
    add_image(slide, figures["phase11_lockbox"], left=0.65, top=1.65, width=6.9)
    add_bullets(
        slide,
        [
            "Frozen by 2013-2015 CV: LightGBM, full track-record features, most-likely decoding.",
            "CV accuracy 0.551; ordinal MAE 0.858 vs 0.979 for the district prior.",
            "2017 Q1 exact accuracy: 0.523 vs 0.536 district and 0.534 majority.",
            "Lockbox ordinal MAE: 1.095 vs 1.048 district and 1.052 majority.",
            "Macro-F1 was higher than the district prior (0.270 vs 0.178); this does not change the primary result.",
            "95% district-cluster bootstrap interval for model accuracy: 0.451-0.577; intervals overlap.",
            "Selection searched only full track-record features; ablation did not show an accuracy gain.",
            "Scored once. Three-band and binary views are secondary, not replacements for the four-band target.",
        ],
        left=7.65,
        top=1.55,
        width=5.0,
        height=5.4,
    )

    slide = add_slide(prs, "Recommendation: indicative estimates, never decisions", "Ethics and use")
    add_text(
        slide,
        "DO",
        left=1.1,
        top=1.8,
        width=4.7,
        height=0.55,
        size=27,
        color=TEAL,
        bold=True,
    )
    add_bullets(
        slide,
        [
            "Show band probabilities, an 80% range, and the district average.",
            "State held-out accuracy and limitations beside every estimate.",
            "Monitor drift and re-evaluate on a later cohort with full follow-up.",
        ],
        left=1.1,
        top=2.4,
        width=4.9,
        height=3.6,
    )
    add_text(
        slide,
        "DO NOT",
        left=7.0,
        top=1.8,
        width=4.7,
        height=0.55,
        size=27,
        color=RED,
        bold=True,
    )
    add_bullets(
        slide,
        [
            "Rank, triage, or prioritize cases.",
            "Use for legal advice, resource allocation, or decisions about people.",
            "Treat probabilities as calibrated certainty or use the long-delay threshold as an alert.",
        ],
        left=7.0,
        top=2.4,
        width=4.9,
        height=3.6,
    )

    slide = add_slide(prs, "Live demo: predict a delay band, then show the evidence", "Presentation walkthrough")
    screenshot = REPORTS_DIR / "screenshots" / "prediction_result.png"
    if screenshot.is_file():
        add_image(slide, screenshot, left=0.6, top=1.6, width=7.0)
        add_bullets(
            slide,
            [
                "Pick district, court, and filing date.",
                "Read the predicted band, 80% range, and P(>2 years).",
                "Compare with the district average.",
                "Open evaluation evidence and robustness.",
                "Repeat: indicative only, not for decisions.",
            ],
            left=7.9,
            top=1.55,
            width=4.8,
            height=3.6,
        )
        add_text(
            slide,
            "DDL judicial data, derived from eCourts; CC BY-NC-SA 4.0.\nAsh et al. (2025), doi:10.1162/rest_a_01569.",
            left=7.9,
            top=5.45,
            width=4.7,
            height=0.9,
            size=12,
            color=GRAY,
        )
    else:
        add_bullets(
            slide,
            [
                "1. Choose a district, court, and filing date in the Predict form.",
                "2. Read the predicted band, 80% range, and chance of over two years.",
                "3. Compare with the district average and held-out accuracy.",
                "4. Open the metrics, confusion, calibration, and robustness sections.",
                "5. Repeat: indicative only, never for ranking or decisions about people.",
            ],
            left=0.9,
            top=1.65,
            width=7.1,
            height=4.7,
        )
        add_text(
            slide,
            "Data source: Development Data Lab judicial data, derived from eCourts. CC BY-NC-SA 4.0.\n\nAsh et al. (2025), Review of Economics and Statistics, doi:10.1162/rest_a_01569.",
            left=8.4,
            top=2.1,
            width=4.0,
            height=2.5,
            size=15,
            color=GRAY,
        )

    PRESENTATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(PRESENTATION_PATH)
    reopened = Presentation(PRESENTATION_PATH)
    if len(reopened.slides) != 13:
        raise RuntimeError(f"Expected 13 slides, saved {len(reopened.slides)}")
    print(f"Saved {PRESENTATION_PATH} with {len(reopened.slides)} slides")
    for name, path in figures.items():
        print(f"Saved {path}")


if __name__ == "__main__":
    build_deck(save_figures())
