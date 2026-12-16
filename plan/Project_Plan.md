# Project Plan: Delay-Band Prediction for Cheque-Dishonour (NI Act s.138) Cases in Karnataka

Course: UX25CS635A Supervised Machine Learning - Classification (individual mini project).
Scope, target and data decisions are in [Case_Delay_Prediction_Feasibility.md](../docs/Case_Delay_Prediction_Feasibility.md); the data and its processing are in [data/README.md](../data/README.md).

**Deadline:** the guidelines list **12 Dec 2026**; the instructor-confirmed revised deadline is **this weekend** (reported 15 Dec 2026; exact cutoff time not recorded). The instructor has confirmed the third-party DDL (eCourts-derived) dataset is acceptable. DDL's CC BY-NC-SA 4.0 terms still apply. Phases are ordered by priority so a working, assessable project exists early; the Streamlit app and extensions come last.

## Rubric map (100 marks)

| Rubric component | Marks | Phases that produce the evidence |
|---|---:|---|
| Problem formulation, intended user and dataset understanding | 10 | 0, 1 |
| Data preparation, EDA and leakage-safe experimental design | 15 | 1, 2 |
| Baseline and comparative model development | 20 | 3 |
| Hyperparameter tuning and validation strategy | 15 | 4 |
| Evaluation, visualizations, error analysis and interpretation | 20 | 5 |
| Robustness, ethics, limitations and practical recommendation | 10 | 6 |
| Code quality, reproducibility, report and presentation | 10 | 0, 7, 8, 9 |

## Target repository layout

```
data/ni138_karnataka.csv      derived dataset (tracked), data/README.md
scripts/                      data extraction and labeling (done)
src/delay_band/               reusable code: data loading, features, splits, metrics, models
notebooks/                    01_eda.ipynb ... 05_robustness.ipynb (executed, with outputs)
models/                       saved fitted pipeline(s) and metadata (small files only)
reports/figures/              exported plots
reports/                      technical report, presentation
app/                          Streamlit app (single page: app.py)
docs/  plan/                  documentation and this plan
requirements.txt  README.md
```

## Phase 0: Setup and confirmations

- [x] Instructor confirmed the revised deadline is this weekend and the DDL dataset is acceptable. Confirm separately whether the Streamlit demo and ordinal/extension work are allowed.
- [x] Add pinned project dependencies and scaffold the reusable `src/delay_band` package. The active environment is Python 3.12.10 with the versions in `requirements.txt`.
- [x] Set the shared random seed in `src/delay_band/config.py`; `src/delay_band/data.py` loads the CSV with code columns preserved as strings and filters to `eligible == True`.

## Phase 1: Problem definition and EDA (notebook 01)

Goal: show the data is understood and the design is leakage-safe.

- [x] Restate the problem: user, decision, prediction time (filing), target (4 delay bands), what the model must not be used for.
- [x] Load `data/ni138_karnataka.csv`, apply `eligible == True` and 2013-2016 filings (103,833 rows expected; verified).
- [x] **Data-quality report:** missing and invalid dates, duplicates, the share of band 4 that has no decision date, dropped cases and why.
- [x] **Band balance** overall, by filing year, by district, case type, and judge/court designation. Keep all four initial bands; provisional 2013-2014 training years contain 3,840 or more examples per band. Reassess using the final training split in Phase 2.
- [x] **Feature audit:** value counts for district, court number, `judge_position`, `type_name_s`, filing month and year. Record timing decisions; court number and judge designation remain excluded pending verification that they are known at filing.
- [x] **Leakage audit:** confirm no post-filing field (`date_of_decision`, `delay_days`, `purpose_name`, `disp_name`, listing dates) is used as an input.
- [x] **Verify the s.138 flag:** manually reviewed a deterministic random sample of 50 flagged rows using decoded act/section text in the local DDL full CSV; all 50 supported NI Act s.138 (100% observed precision). This does not measure false negatives/recall.
- [x] Check the observation cutoff (decision counts by month) and report the evidence; Feb-to-Mar 2020 decisions fall from 355 to 145 (-59.2%), supporting an inferred—not documented—cutoff.

Outputs: executed [01_eda.ipynb](../notebooks/01_eda.ipynb), data-quality and feature decision tables, and plots in `reports/figures/`.

## Phase 2: Experimental design (notebook 02, `src/` code)

- [x] **Chronological split:** train 2013-2014 (41,322 rows), validate 2015 (25,710), test 2016 (36,801). Split by filing date; test labels remain untouched until Phase 5.
- [x] **Held-out-district split:** deterministic 20% group holdout (6 districts, 16,673 rows); no district appears on both sides.
- [x] **Out-of-scope transfer set:** 3,977 eligible s.302 and 4,547 eligible s.498A rows in 2013-2016, prepared with the same label-generation output and used for evaluation only. Keep s.498A results aggregate-only.
- [x] Feature pipeline in scikit-learn: safe default is district code, filing month and year; case type is an explicit optional feature pending filing-time verification; court number and judge position are excluded pending verification. Preprocessing is inside the model pipeline to fit within training folds only.
- [x] Metric helpers: macro-F1, per-band precision and recall, confusion matrix, mean absolute band distance, derived binary view (bands 1-2 vs 3-4) with average-precision PR-AUC, precision@k, recall@k at 5%, 10%, 20% (averaged within tied score groups), and one-vs-rest calibration.

Implementation and split checks are in [02_experimental_design.ipynb](../notebooks/02_experimental_design.ipynb), `src/delay_band/`, and `tests/test_phase2_design.py`. Local Phase 2 inputs are under `data/raw/` and are excluded from Git.

## Phase 3: Baselines and models (notebook 03)

- [x] **Baseline 1:** majority-band prior fitted on training years.
- [x] **Baseline 2:** training-only historical band distribution and long-delay rate per district, with global-prior fallback for unseen districts. A court-type baseline is deferred because no filing-time court-type field has been verified.
- [x] **Model A:** multinomial Logistic Regression.
- [x] **Model B:** Random Forest.
- [x] **Model C:** Gradient boosting (`HistGradientBoostingClassifier`).
- [x] **Ordinal-aware variant:** cumulative, balanced Logistic Regression (thresholds above bands 1, 2, and 3), compared with the nominal model.
- [x] Handle imbalance with class weights on Logistic Regression; compare weighted and unweighted variants.
- [x] Compare all on the 2015 validation set; retain the results table. The 2016 test labels remain untouched.

Outputs: executed [03_baselines_and_models.ipynb](../notebooks/03_baselines_and_models.ipynb), [phase3_validation_results.csv](../reports/phase3_validation_results.csv), and validation plots in `reports/figures/`.

**Initial validation finding:** balanced Logistic Regression led macro-F1 (0.237 vs 0.165 for the majority prior), but its mean absolute band distance was worse (1.374 vs 1.022). The majority prior led average-precision PR-AUC (0.322); no learned model exceeded it. Do not claim useful long-delay ranking from these untuned results.

Expected finding to test honestly: filing-time fields may carry limited signal, and a district-level baseline may be hard to beat.

## Phase 4: Tuning and validation (notebook 04)

- [x] Use expanding quarter folds within 2013-2014, validating on 2013Q4, 2014Q2, and 2014Q4. Every fold is strictly chronological and contains all four bands.
- [x] Tune Logistic Regression (`C`, class weight), Random Forest (`max_depth`, `min_samples_leaf`, class weight), HistGradientBoosting (`learning_rate`, `max_leaf_nodes`, `l2_regularization`), and cumulative ordinal Logistic Regression (`C`, class weight).
- [x] Record search spaces, 28 configurations / 84 CV fits, best parameters, and per-search runtime.
- [x] Add an expanding-fold learning curve and Logistic Regression C validation curve.
- [x] Select the candidate by training-period CV macro-F1 and choose the long-delay decision threshold on **2015 validation data only**. Selected candidate: nominal Random Forest (`max_depth=12`, `min_samples_leaf=8`, `class_weight=balanced_subsample`); selected threshold: 0.4205.

Outputs: executed [04_tuning_and_validation.ipynb](../notebooks/04_tuning_and_validation.ipynb), [phase4_cv_results.csv](../reports/phase4_cv_results.csv), [phase4_validation_results.csv](../reports/phase4_validation_results.csv), and learning/validation curves in `reports/figures/`.

**Tuning finding:** Random Forest led expanding-fold macro-F1 (0.262; historical district prior 0.240), but its CV ordinal MAE (1.157) was worse than both historical district (0.906) and majority prior (0.903). On 2015, Random Forest macro-F1 was 0.254 and ordinal MAE 1.290. Long-delay PR-AUC was 0.329 and precision@10% was 0.365, modestly above majority prior (0.322 for both); this is preliminary validation evidence, not proof of useful ranking. The validation-selected threshold 0.4205 had precision 0.335 and recall 0.940 on the same 2015 data, so its reported F1 is optimistic by construction. Keep the 2016 test labels untouched for Phase 5.

## Phase 5: Final evaluation and interpretation (notebook 05)

- [x] Refit the locked Random Forest on 2013-2014 and evaluate on the 2016 test partition after model and threshold selection were complete. No test-based model changes were made.
- [x] Compare with majority and historical district priors; report classification, ordinal, long-delay, top-k and per-band metrics with 1,000 district-cluster bootstrap intervals.
- [x] Save band and binary confusion matrices, precision@k/recall@k curves, and one-vs-rest calibration results.
- [x] **Error analysis:** aggregate performance by district, `judge_position` proxy, case type, filing month and band; document common confusions and large-error transitions without exporting case IDs.
- [x] **Interpretation:** validation-set permutation importance and training-only Logistic Regression coefficients; note that associations are not causal.

Outputs: executed [05_final_evaluation_and_interpretation.ipynb](../notebooks/05_final_evaluation_and_interpretation.ipynb), final metric/interval tables and error-analysis CSVs under `reports/`, and test plots under `reports/figures/`.

**Final test finding:** on 36,801 eligible 2016 cases, the selected Random Forest achieved macro-F1 0.223 (district prior 0.217; majority prior 0.163), but ordinal MAE was worse (1.342 vs 1.057 and 1.087). Long-delay PR-AUC was 0.319 (district prior 0.369; majority prior 0.327), and precision@10% was 0.344 (district prior 0.537; majority prior 0.327). District-cluster confidence intervals overlap broadly; this does not establish a reliable ranking advantage. At the locked 0.4205 threshold, precision was 0.328 and recall 0.902. District code dominated validation permutation importance; filing month/year contributed little in that diagnostic. Large errors include 7,324 band-1 cases predicted as band 3 and 4,300 band-4 cases predicted as band 1.

**Data limitation:** the export has no direct `court_type` field. `judge_position` is only a retrospective court-designation proxy, and its availability at filing is not established; `type_name_s` is case type. The group slices are descriptive, not model inputs. The validation threshold and class-4 pending assumption remain limitations.

## Phase 6: Robustness, ethics and recommendation

- [x] **Temporal shift:** compare the already-locked 2015 validation and 2016 test results for the same model trained on 2013-2014.
- [x] **Geographic shift:** fixed-seed 20% district holdout (6 districts, 16,673 rows), with unseen-district global-prior fallback.
- [x] **Out-of-scope transfer:** evaluate s.302 and s.498A separately; save category-level aggregates only.
- [x] **Label sensitivity:** refit and evaluate after removing rows without a decision date from both the 2013-2014 training and 2016 evaluation cohorts.
- [x] Ethics and limitations: data age, approximate s.138 flag, pending assumption, inferred cutoff, anonymised data, district performance variation, and valid/invalid uses documented.
- [x] **Recommendation and monitoring proposal:** aggregate research use only, release-based drift checks by year/district, and retraining only after label and shift review.

Outputs: executed [06_robustness_ethics_recommendation.ipynb](../notebooks/06_robustness_ethics_recommendation.ipynb) and aggregate CSVs `phase6_temporal_shift.csv`, `phase6_geographic_metrics.csv`, `phase6_transfer_aggregates.csv`, and `phase6_pending_sensitivity.csv` under `reports/`.

**Robustness finding:** Random Forest macro-F1 fell from 0.254 in 2015 to 0.223 in 2016, while ordinal MAE rose from 1.290 to 1.342. The district prior's 2016 long-delay PR-AUC and precision@10% (0.369 and 0.537) exceeded the Random Forest (0.319 and 0.344). On held-out districts, Random Forest macro-F1 was 0.239 vs 0.169 for the priors, but MAE was worse (1.552 vs 1.013); both priors fall back to the same global rate for unseen districts. Transfer was not stronger than the baselines: s.302 Random Forest macro-F1 / PR-AUC were 0.204 / 0.292, and s.498A aggregate values were 0.172 / 0.393. In the decided-only sensitivity test (38,956 training and 27,971 2016 rows), Random Forest macro-F1 / MAE / PR-AUC were 0.183 / 1.164 / 0.114, compared with 0.197 / 0.574 / 0.146 for the district prior. These shifts reinforce that this model is not suitable for individual-case ranking or operational triage.

**Recommendation:** no deployment for individual case scoring, ranking, delay, or prioritization. If retained, restrict use to exploratory aggregate planning with human review, explicit uncertainty, support thresholds, and regular checks of band prevalence, per-band recall, long-delay ranking, calibration, district support, and data-field coverage. The current data has no verified court-type feature or protected-group information, so neither court-type analysis nor a complete fairness assessment is possible.

**Supplementary binary-model experiment:** the direct bands-3/4 Random Forest reached expanding-fold average precision 0.3713 and precision@10% 0.4469, slightly below the historical district-rate baseline (0.3740 and 0.4672). Logistic Regression and HistGradientBoosting were lower. This 2013-2014-only CV experiment did not overcome the ranking limitation; it did not use 2015 or 2016, and it is not a new final evaluation. See [exploratory_binary_long_delay.ipynb](../notebooks/exploratory_binary_long_delay.ipynb) and the `exploratory_binary_*.csv` reports.

## Phase 7: Historical prediction demo and aggregate dashboard

The app remains **one page in one file** (`app/app.py`) but is not an operational case-scoring tool. Make the aggregate historical dashboard primary; if a **Predict** control is required for demonstration, label it a non-actionable historical research demo and show the model beside its district-prior baseline.

- [x] `models/`: save the fitted Phase 4 Random Forest pipeline and training-only metadata; the app does not train.
- [x] `app/app.py`, one page:
  1. Browse overall, district, filing-year, or filing-month aggregates. Groups need at least 100 cases and every non-zero band cell at least 30; district-by-period intersections are intentionally unavailable.
  2. Optional historical demo accepts district, filing month, and 2013-2016 filing year only. It rejects unsupported inputs; no names, case IDs, court number, judge, or unverified court type.
  3. Show all four model scores beside the 2013-14 district prior with an explicit historical-only notice; do not rank cases, generate docket lists, or imply calibrated certainty.
  4. Evidence section includes Phase 5 test metrics and intervals, confusion/calibration plots, Phase 6 robustness results, and explicit limitations.
  5. Footer documents the DDL source/licence, 2010-2018 source coverage, pending-label/cutoff assumptions, and intended/prohibited uses.
- [x] No batch upload or ranked-case export. The app loads only the disclosure-screened aggregate CSV, model, metadata, and aggregate reports; no row-level case data or input logging. s.498A remains aggregate-only.
- [x] Run with `streamlit run app/app.py`; tested dashboard rendering and demo in the browser, support suppression and invalid-year validation in unit tests, and explicit missing-artifact messaging.

Outputs: `app/app.py`, `src/delay_band/app_data.py`, `scripts/prepare_phase7_artifacts.py`, `reports/app_safe_aggregate_counts.csv`, and the `models/historical_demo_*` artifacts. Run the preparation script from the project root after placing `data/ni138_karnataka.csv` locally.

## Phase 8: Reproducibility and code quality

- [x] Reusable feature, split, baseline, model, metric, data, and label logic is in `src/delay_band/`; tests cover label boundaries, split leakage/chronology, and metrics.
- [x] Verified all seven notebooks have every code cell executed and no recorded cell errors; fixed seeds are used for stochastic analyses. No commit was created.
- [x] Root `README.md` documents the problem, source/licence, setup, notebooks, app, results, and limitations.
- [x] `requirements.txt` pins tested packages, including the test runner and presentation generator.

## Phase 9: Report and presentation

- [x] Technical report covers the problem, data, EDA, design, models, tuning, results, error analysis, robustness, ethics, recommendation, and limitations.
- [x] Presentation generated from saved report data (now twelve slides, including the Phase 10 prediction model); includes demo steps, and three app screenshots are kept for backup.
- [x] Submission checklist maps the project artifacts to the rubric and expected final submission.

Outputs: [README.md](../README.md), [technical_report.md](../reports/technical_report.md), [presentation.pptx](../reports/presentation.pptx), [submission_checklist.md](../reports/submission_checklist.md), and `reports/screenshots/`. Rebuild the deck and figures with `python scripts/build_presentation.py`.

## Phase 10: Prediction model extension

- [x] Add outcome-free workload features (district and court s.138 filings in the previous 12 full months) plus court and court designation; exclude case type because P.C.R.-to-C.C. re-registration can leak post-filing information (80–84% of P.C.R. cases end within a year vs 22–29% of C.C.).
- [x] Feature ablation and a 4-hyperparameter HistGradientBoosting search (`learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`; 24 configurations, 72 fits, 253 s) on 2013-2014 CV only, selected by ordinal MAE with median-band decoding. Selected 0.1 / 31 / 100 / 0. Validation and learning curves included.
- [x] Score a 2013-2014 fit once on 2015 and 2016 with 1,000 district-cluster bootstrap intervals, per-band metrics, band and threshold confusion matrices, calibration, permutation importance, error analysis, and temporal/geographic/decided-only robustness. Refit the app model on 2013-2016.
- [x] Replace the app's historical demo with a **Predict delay band** form: predicted (median) band, most likely band, chance of more than two years, 80% band range, district average, and held-out accuracy.
- [x] Tests for the no-leakage workload window, median decoding, band range, and workload defaults/overrides (`tests/test_prediction.py`).

Outputs: executed [07_prediction_model.ipynb](../notebooks/07_prediction_model.ipynb), `src/delay_band/prediction.py`, `scripts/train_prediction_model.py`, `models/prediction_*`, `reports/prediction_model_metrics.csv`, `reports/phase10_*.csv`, and `reports/figures/phase10_*.png`. The Phase 10 metrics and `models/prediction_filing_counts.csv` are retained as historical artifacts; the current app uses `models/prediction_monthly_activity.csv`.

**Finding:**
- **2016 vs district prior:** macro-F1 0.255 vs 0.217, ordinal error 1.026 vs 1.057, long-delay PR-AUC 0.406 vs 0.369. Precision@10% is slightly lower (0.519 vs 0.537), as is exact accuracy (0.440 vs 0.496). Bootstrap intervals overlap.
- **Unseen districts:** no advantage over the global prior.
- **Long-delay threshold:** the 2015-selected threshold flags almost every 2016 case, so it is not an alert rule.
- **Drivers:** court identity dominates importance.
- **Status:** the 2016 cohort was already used, so this is supporting rather than final evidence.

## Phase 11: Accuracy improvements (implemented; selection limitation documented)

Detailed, pre-specified plan: [Phase11_Accuracy_Improvement_Plan.md](Phase11_Accuracy_Improvement_Plan.md). It covers the decoding choice, leakage-safe court track-record features, 2013-2015 CV, LightGBM and ordinal models, merged-band views, RMSE in bands, and a one-time untouched Jan-Mar 2017 lockbox test.

- [x] Add monthly activity, month-strict court/district track-record features, both decoding methods, 2013-2015 fold support, and the alternative model-family interfaces with focused leakage and model tests.
- [x] Update the prediction form for selectable decoding, track-record defaults/overrides, and merged probability views.
- [x] Run notebook 08 selection CV and freeze the selected configuration before scoring the lockbox.
- [x] Score 2016 and the untouched January-March 2017 lockbox once; record metrics and uncertainty without further tuning.
- [x] Complete Phase 11 report, README, checklist, presentation, screenshots, and app artifact regeneration from saved results.
- [x] Generate per-band confusion/calibration, 2016 error slices, permutation importance, learning/validation curves, and held-out-district/decided-only diagnostics from CV and previously viewed 2016 data; do not rescore the lockbox.

**Current status:** the 2017 lockbox was scored once after CV selection was frozen. The selected model exceeded 50% exact accuracy but trailed both simple priors on exact accuracy and ordinal error; the report records this without further tuning. CV/2016 diagnostics and the 13-slide presentation are generated. Final tuning searched only the full track-record feature set; a separate fixed-model ablation favored Phase 10 features, so Phase 11 does not establish an accuracy gain from the added features. This limitation is documented and did not trigger post-lockbox retuning. Phase 10 results and report Section 10 remain unchanged.

## Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Filing-time features give weak signal (near the baseline) | Report honestly; it still satisfies the comparison. Add filing-month and court features; try the binary long-delay view, which is easier. |
| A band is too small in the training years | Merge bands (for example 2 and 3) and document it. |
| The pending assumption is wrong | Sensitivity analysis in phase 6. |
| Instructor does not accept third-party data | Fallback topics are in the topics document; judgment text classification would need new data collection. |
| Time runs short | Preserve baselines, tuning, error analysis, robustness, and the final recommendation. Cut optional demo polish first; never imply that the model is suitable for individual-case prediction or triage. |

## Suggested order of work

1. Phase 0, then phase 1 (EDA).
2. Phases 2 to 5 as one continuous modelling block.
3. Phase 6, then the report draft.
4. Phase 7 (app), phase 8, then the final report and presentation.
