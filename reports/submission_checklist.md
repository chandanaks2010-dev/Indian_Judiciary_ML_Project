# Submission checklist

This maps every requirement in the two supplied course documents to project
evidence: `docs/GL_project_guidelines_batch2 (1).pdf` (rubric and expected
submission) and the "Project expectations" section of
`docs/25_Advanced_ML_Project_Problem_Statements (1).pdf`. “Complete” means an
artifact or executed evidence exists; it is not a prediction of marks.

## General guidelines

| Requirement | Evidence | Status |
|---|---|---|
| Individual project, own demo | Single-author repository and app | Complete; presenter delivers demo |
| Listed or self-proposed problem; novelty encouraged | Self-proposed: [feasibility analysis](../docs/Case_Delay_Prediction_Feasibility.md). Novel parts: Indian court-delay target from DDL/eCourts data, leakage-safe filing-workload features, ordinal median-band decoding, and an uncertainty-labelled prediction app | Complete |
| Submission and demo date | Guideline date 12 Dec 2026; instructor-revised to this weekend (see [plan](../plan/Project_Plan.md)) | Confirm cutoff time |

## Assessment rubric (100 marks)

| Component | Weight | Evidence | Status |
|---|---:|---|---|
| Problem formulation, intended user, dataset understanding | 10 | [Technical report](technical_report.md) §1–2 and §10, [feasibility analysis](../docs/Case_Delay_Prediction_Feasibility.md), [data documentation](../data/README.md), notebook 07 introduction | Complete |
| Data preparation, EDA, leakage-safe design | 15 | Notebooks 01, 02 and 07 §1, including the workload leakage check and case-type exclusion evidence; `src/delay_band/labels.py`; split and workload tests | Complete |
| Baseline and comparative model development | 20 | Notebook 03: majority and district priors, logistic regression, Random Forest, HistGradientBoosting, ordinal logistic. Notebooks 07–08: feature-set ablation, HistGradientBoosting, LightGBM, and cumulative ordinal HGB | Phase 11 models complete; final search covered only the full track-record feature set, with the ablation gap documented |
| Tuning and validation strategy | 15 | Notebook 04 (28 configurations, 84 fits), notebook 07 §3–4, and notebook 08 (four 2013–2015 folds, two decodings per configuration, runtime logs). `reports/phase4_cv_results.csv`, `reports/phase10_tuning_results.csv`, `reports/phase11_tuning_results.csv` | Phase 11 selection frozen |
| Evaluation, visualizations, error analysis, interpretation | 20 | Notebooks 05, 07 and 08; Phase 11 CV/2016 confusion and calibration, per-band metrics, permutation importance, error slices, and learning/validation curves in `phase11_*` CSVs and figures | Phase 11 diagnostics complete on CV/previously viewed 2016 only; lockbox not rescored |
| Robustness, ethics, limitations, practical recommendation | 10 | Notebook 06 and notebook 07 §8–9; Phase 11 temporal CV/2016 comparison, held-out-district and decided-only checks in `phase11_robustness_diagnostics.csv`; [technical report](technical_report.md) §8–11 | Complete; Phase 11 feature-set selection limitation documented |
| Code quality, reproducibility, report, presentation/demo | 10 | Executed notebooks, focused leakage/model tests, pinned requirements, [README](../README.md), [report](technical_report.md), [presentation](presentation.pptx), live app | Phase 11 in progress |

## Expected final submission (guidelines §5)

- [x] Problem definition and scope, prediction target and intended decision
  (report §1, §10; notebook 07 introduction).
- [x] Dataset documentation, EDA and data-quality report (`data/README.md`,
  notebook 01).
- [x] Reproducible preprocessing and validation pipeline (`src/delay_band/`,
  `scripts/`, fixed seeds, pipelines fitted inside folds).
- [x] Baseline and comparative results with tuning evidence (notebooks 03, 04
  and 07).
- [x] Plots: learning/validation curves (`phase4_learning_curve.png`,
  `phase4_logistic_c_validation_curve.png`,
  `phase10_validation_learning_curves.png`); confusion matrices
  (`phase5_test_confusion_matrices.png`, `phase10_confusion_calibration.png`);
  feature interpretation (`phase9_feature_importance.png`,
  `phase10_permutation_importance.png`).
- [x] Error analysis and robustness/temporal/geographic/distribution-shift
  experiments (notebooks 05, 06 and 07).
- [x] Final recommendation: allowed and prohibited uses, failure modes, and a
  monitoring proposal (report §9–10; notebook 07 §9).
- [x] Phase 11 selection CV and a frozen candidate/decoding file
  (`reports/phase11_selected_config.json`).
- [x] One-time January–March 2017 lockbox results, clearly distinguished from
  the previously viewed 2016 secondary evaluation.
- [x] Phase 11 per-band confusion/calibration, permutation-importance,
  error-analysis, learning/validation curves, and non-lockbox robustness
  diagnostics (`scripts/phase11_diagnostics.py`; `reports/phase11_*` and
  `reports/figures/phase11_*`). The 2017 lockbox was not rescored.

## Project expectations (problem-statements document)

- [x] Intended user, decision, prediction-time information, and consequences
  of errors (report §1, §7, §10).
- [x] Documented public dataset with source, licence, limitations and target
  definition (DDL, CC BY-NC-SA 4.0; `data/README.md`).
- [x] Simple baseline and at least three approaches (two priors plus four
  model families).
- [x] At least three meaningful hyperparameters tuned, with search space,
  budget, best parameters and runtime (RF: 3; HGB: 3 in notebook 04 and 4 in
  notebook 07; `search_seconds` and `seconds` columns).
- [x] Imbalanced-class metrics: precision, recall, F1, PR-AUC and a
  threshold-specific confusion matrix (`phase5_test_binary_confusion.csv`,
  `phase10_test_binary_confusion.csv`, per-band tables).
- [x] Error analysis, feature interpretation, robustness, and ethical and
  operational limitations.
- [x] Executed notebooks, technical report, presentation/demo, and README;
  reproducible.

## Before submission

- [x] Recapture `reports/screenshots/` from the current app (prediction form).
- [x] Rebuild the deck with `python scripts/build_presentation.py` (13 slides).
- [ ] Confirm instructor-specific formatting, demo requirements, and the
  exact cutoff time.
- [x] Verify notebook 08, Phase 11 report/deck, and regenerated app artifacts
  match the saved Phase 11 CSVs.
