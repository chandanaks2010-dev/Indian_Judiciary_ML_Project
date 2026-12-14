# Submission checklist

The rubric weights below are copied from the supplied course guidelines.
“Complete” means the project has an artifact or executed evidence addressing
the item; it is not a prediction of marks.

## Assessment rubric

| Component | Weight | Evidence | Status |
|---|---:|---|---|
| Problem formulation, intended user, dataset understanding | 10 | [Technical report](technical_report.md), [feasibility analysis](../docs/Case_Delay_Prediction_Feasibility.md), [data documentation](../data/README.md) | Complete |
| Data preparation, EDA, leakage-safe design | 15 | `notebooks/01_eda.ipynb`, `notebooks/02_experimental_design.ipynb`, `src/delay_band/labels.py`, temporal split tests | Complete |
| Baseline and comparative model development | 20 | `notebooks/03_baselines_and_models.ipynb`; majority and district priors, logistic regression, Random Forest, HistGradientBoosting, ordinal logistic | Complete |
| Tuning and validation strategy | 15 | `notebooks/04_tuning_and_validation.ipynb`, `reports/phase4_cv_results.csv`, `reports/phase4_validation_results.csv` | Complete |
| Evaluation, visualizations, error analysis, interpretation | 20 | `notebooks/05_final_evaluation_and_interpretation.ipynb`, Phase 5 CSVs and figures, [technical report](technical_report.md) | Complete |
| Robustness, ethics, limitations, practical recommendation | 10 | `notebooks/06_robustness_ethics_recommendation.ipynb`, Phase 6 CSVs, Phase 7 aggregate-only app | Complete |
| Code quality, reproducibility, report, presentation/demo | 10 | Executed notebooks, unit tests, pinned requirements, [README](../README.md), [report](technical_report.md), [presentation](presentation.pptx), live app | Complete; presenter must still deliver the demo |

## Expected final submission

- [x] Problem definition, target, intended and prohibited uses.
- [x] Dataset source, licence, processing, label assumptions, and data-quality notes.
- [x] Reproducible preprocessing and temporal validation pipeline.
- [x] Simple baselines, multiple classifiers, tuning budget and chosen parameters.
- [x] Held-out metrics, confusion matrix, calibration, feature interpretation,
  error analysis, and class-specific results.
- [x] Temporal, geographic, transfer, and pending-label robustness checks.
- [x] Recommendation, failure modes, limitations, and monitoring proposal.
- [x] Executed notebooks, tests, README, technical report, and ten-slide deck.
- [x] Aggregate dashboard for the live demonstration; no operational case
  scoring or ranked-case export.
- [x] Backup dashboard screenshots under `reports/screenshots/`.

The guidelines specify no report page count or presentation template. Confirm
any instructor-specific formatting or demo requirements before submission.
The actual grade is determined by the course assessor.
