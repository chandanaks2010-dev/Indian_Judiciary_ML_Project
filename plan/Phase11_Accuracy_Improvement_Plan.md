# Phase 11 Plan: Improving Prediction Accuracy (Steps 1–5)

Status: **approved; implementation in progress.** Implementation follows this document. Any deviation is
recorded in the "Changes from plan" section at the end. That record is part of keeping the
protocol pre-specified.

Related documents: [Project_Plan.md](Project_Plan.md) (Phases 0–10),
[technical_report.md](../reports/technical_report.md) (Section 10 describes the current
prediction model), and [07_prediction_model.ipynb](../notebooks/07_prediction_model.ipynb).

## 1. Why this phase

The Phase 10 prediction model (HistGradientBoosting with district, court, designation,
filing month/year and 12-month filing workload, median-band decoding) scores:

| 2016 test | Prediction model | District prior | Majority prior |
|---|---:|---:|---:|
| Exact accuracy | 0.440 | 0.496 | 0.484 |
| Within one band | 0.702 | 0.681 | 0.673 |
| Macro-F1 | 0.255 | 0.217 | 0.163 |
| Ordinal MAE (lower is better) | 1.026 | 1.057 | 1.087 |

Exact accuracy is below both simple baselines. There are two main reasons:

1. **Decoding choice:** median-band decoding minimises band distance, not exact hits.
2. **Missing signal:** the model knows *which* court and how busy it has been, but not how
   fast that court has actually been disposing of cases.

**Goal:** raise exact-band accuracy above the simple baselines, ideally above 50%, without
weakening leakage safety, ordinal quality, or the evaluation protocol.

**Non-goal:** hitting a number by tuning against held-out labels. If the final test result is
below 50%, it is reported as is.

## 2. Guardrails that keep the course guidelines intact

| Guideline / expectation | How Phase 11 respects it |
|---|---|
| Leakage-safe experimental design | New features use only information dated before the filing date. A unit test enforces this. Case type stays excluded. |
| Baseline and ≥3 comparative approaches | Majority and district priors, plus HistGradientBoosting, LightGBM, and a cumulative ordinal HGB model. |
| Tune ≥3 meaningful hyperparameters; record search space, budget, best parameters, runtime | Grids per family with ≥3 hyperparameters each. The notebook saves every configuration's CV scores and runtime. |
| Metrics chosen for the decision context; imbalanced metrics | Accuracy, within-one-band, macro-F1, per-band precision/recall/F1, ordinal MAE, **RMSE in bands**, long-delay PR-AUC, precision@10%, threshold confusion matrix. |
| Plots: learning/validation curves, confusion matrix, feature interpretation | Regenerated for the selected Phase 11 model. |
| Error analysis and robustness / temporal / geographic shift | Same suite as notebook 07, plus a new untouched 2017 test cohort. |
| Recommendation, failure modes, monitoring | Updated in the notebook, report and app. |
| Reproducible; executed notebook, report, presentation, README | Executed `notebooks/08_accuracy_improvements.ipynb`, script, tests, pinned requirements, and updated docs and deck. |

### Protocol rules (fixed before any Phase 11 run)

1. **Selection rule (pre-specified):** choose the candidate with the highest **mean CV exact
   accuracy**. It must also have mean CV ordinal MAE **no higher than the district prior's
   CV ordinal MAE**. Break ties (within 0.002 accuracy) by macro-F1. A candidate is the
   combination of feature set, model family, hyperparameters, and decoding rule.
2. **Selection data:** expanding-quarter cross-validation inside **2013–2015** filings only.
   The validation quarters are 2014Q2, 2014Q4, 2015Q2 and 2015Q4. Each fold trains only on
   filings strictly before its validation quarter.
3. **Untouched final test ("lockbox"):** eligible filings from **January–March 2017**
   (6,847 cases; outside the 2013–2016 core and never used by any notebook, script, or
   report). It is scored **once**, after the model, decoding and band scheme are frozen. The
   result is reported whatever it is.
4. **Secondary test:** 2016 (36,801 cases). It is reported for continuity but labelled as
   previously viewed (notebooks 05 and 07).
5. **No silent overwrite:** Phase 10 results, figures and the technical report's Section 10
   remain. Phase 11 adds new sections and files.
6. **4-band target stays primary.** Merged-band views (step 5) are reported separately and
   labelled clearly.

Known lockbox caveats, to state in the report: the band mix differs from earlier years
(band 3 is 1.9% and band 4 is 28.3%, compared with 9.9% and 20.4% in the core). Follow-up for
these filings ends right at the inferred 29 Feb 2020 cutoff. The cohort covers only three
months, so seasonality matters.

## 3. Step-by-step design

### Step 1. Decoding: most-likely band vs median band

- Add `most_likely_band(probabilities)` (argmax) to `src/delay_band/prediction.py`, next to
  the existing `median_band`.
- Evaluate every model candidate under both decodings in CV; the decoding choice is part of
  the candidate.
- **App:** the headline is whichever decoding the selection rule picks. The other is shown
  as a secondary line, e.g. "Median band (minimises band distance): 2: 1–2y".
- **Expected effect:** about 3–4 points more exact accuracy (the earlier 2013–14 CV comparison
  gave 57.0% vs 53.2%), at some cost in ordinal MAE and long-delay recall.

### Step 2. Court and district track-record features (leakage-safe)

All features are computed at **monthly granularity** for filing month *M*. They use only
months strictly before *M*, so any event in the filing month itself is excluded. Inputs come
from all flagged s.138 rows (eligible or not). A decision counts only if it is valid (on or
after filing and on or before the cutoff); invalid decision dates are ignored.

A new monthly activity table (replacing `monthly_filing_counts`) is computed for each
level (district, court), key and calendar month:

| Column | Meaning | Indexed by |
|---|---|---|
| `filings` | Cases filed | filing month |
| `decisions` | Valid decisions | decision month |
| `decided_within_1y` | Cases decided within 365 days of filing | filing month |

Derived features for filing month *M* (for both the court and the district):

| Feature | Definition | Why it is known at filing |
|---|---|---|
| `*_filings_prev_12m` (existing) | Σ filings in months M−12…M−1 | Filings before M |
| `*_decisions_prev_12m` | Σ decisions in months M−12…M−1 | Decisions before M |
| `*_pending_at_filing` | Σ filings before M − Σ decisions before M | Only uses events before M; a decision always follows its filing |
| `*_1y_disposal_rate` | Σ `decided_within_1y` ÷ Σ `filings` over filing months M−24…M−13 | A case filed by the end of M−13 resolves its 1-year outcome by the end of M−1 |

- **Smoothing:** the court rate is shrunk towards the district rate with weight m = 20
  pseudo-cases. The district rate is shrunk towards the overall rate from the same months.
  With no history, the rate falls back to the shrinkage target.
- **Known limitation:** the data start in 2010, so 2013 backlog counts omit pre-2010 cases.
  Only s.138 cases are counted, not the court's whole docket.
- **App:** defaults come from the stored monthly activity table. For filing dates after the
  data end, it uses the last available reference month, as the workload defaults already
  do. An "Advanced: court activity" expander lets the user override backlog, recent
  decisions, and the 1-year disposal rate.
- **Tests (`tests/test_prediction.py`):**
  - a decision dated in the filing month or later never changes the features;
  - the disposal rate ignores cohorts whose 1-year outcome is not yet observable;
  - pending = earlier filings − earlier decisions on a hand-built example;
  - shrinkage falls back to the district rate when a court has no history.

### Step 3. Training window

- Extend `expanding_quarter_splits` with an `allowed_years` keyword. The default stays
  `TRAINING_YEARS`, so existing callers and tests are unaffected.
- **Selection CV:** 2013–2015 data with validation quarters 2014Q2, 2014Q4, 2015Q2 and
  2015Q4. That is four folds instead of three, with the later folds closer to 2016/2017.
- **Final evaluation fit:** train on 2013–2015, then score 2016 (secondary) and the
  2017 lockbox (primary, once).
- **App model:** refit on all eligible 2013–2016 filings (as now). The lockbox is not used
  for training.

### Step 4. Model families and ordinal loss

| Family | Implementation | Hyperparameter grid (≥3 tuned) |
|---|---|---|
| HistGradientBoosting | existing pipeline | `learning_rate` {0.05, 0.1}, `max_leaf_nodes` {31, 63}, `min_samples_leaf` {50, 200}, `l2_regularization` {0, 1} — 16 configurations |
| LightGBM (new pinned dependency `lightgbm==4.7.0`) | `LGBMClassifier` on the same ordinal-encoded inputs, categorical columns declared | `learning_rate` {0.05, 0.1}, `num_leaves` {31, 63}, `min_child_samples` {50, 200}, `reg_lambda` {0, 1} — 16 configurations |
| Cumulative ordinal HGB | existing `CumulativeOrdinalClassifier` extended with an optional preprocessor factory, so it can use the prediction feature set | `learning_rate` {0.05, 0.1}, `max_leaf_nodes` {31, 63}, `min_samples_leaf` {50, 200} — 8 configurations |

- Each configuration is scored under both decodings, on 4 folds.
- **Budget:** about 160 fits plus about 96 binary ordinal fits. Runtime is logged for every
  configuration; the estimate is 20–35 minutes.
- **Optional:** isotonic probability calibration fitted inside each CV training fold, kept
  only if it improves CV accuracy under the same rule.
- **CatBoost:** not used (a large install), and recorded in the report as not tried.

### Step 5. Merged-band views (secondary)

- Derived by **summing the selected model's 4-band probabilities**, so no extra model is
  trained:
  - **3-band:** ≤1y / 1–3y / >3y.
  - **Binary:** ≤1y vs >1y.
- Report accuracy, macro-F1 and the baselines (majority and district prior, merged the same
  way) on CV, 2016 and the lockbox.
- **App:** a small "Simpler view" table showing the merged-band probabilities and each view's
  held-out accuracy.
- **Labelling:** reported as easier, coarser questions that answer different questions.
  They are never presented as the 4-band accuracy.

### Also: RMSE in bands

`rmse_bands = sqrt(mean((band_index_true − band_index_pred)²))` for every model and baseline,
in CV, on 2016 and on the lockbox. RMSE on days is **not** reported: about 61% of band-4 cases
have no decision date, so their delay in days is unknown, and survival modelling is outside
this phase.

## 4. Evaluation of the selected model (notebook 08)

1. **Protocol cell:** states the selection rule and lockbox rule before any computation.
2. **Feature ablation (CV):** Phase 10 features vs + track record (court only, district only,
   both), using a fixed default HGB.
3. **Decoding comparison (CV)** for each family.
4. **Tuning tables per family,** with runtime; the selected candidate is printed and saved to
   `reports/phase11_selected_config.json`.
5. **Validation curve** (main capacity parameter) and **learning curve** (fraction of each
   training window).
6. **2016 (secondary) and 2017 lockbox (primary):**
   - accuracy, within-one-band, macro-F1, ordinal MAE, RMSE in bands, PR-AUC, precision@10%;
   - 1,000-replicate district-cluster bootstrap intervals;
   - comparison with both priors, the Phase 10 model, and the original Random Forest.
7. **Per-band** precision/recall/F1, **band confusion matrix**, and a **threshold confusion
   matrix** (long-delay threshold selected on the 2015Q4 CV fold), plus **calibration**.
8. **Permutation importance** on the last CV validation quarter (2015Q4).
9. **Error analysis** by district, designation and filing month, plus large-error
   transitions.
10. **Robustness:**
    - temporal (CV → 2016 → 2017);
    - unseen districts (20% district holdout);
    - decided-only labels;
    - sensitivity to the smoothing weight m ∈ {5, 20, 50}, reported but not used for
      selection.
11. **Merged-band results and RMSE tables.**
12. **Recommendation, failure modes, monitoring.**

All outputs are prefixed `phase11_` under `reports/` and `reports/figures/`.

## 5. Code changes

| File | Change |
|---|---|
| `requirements.txt` | Add `lightgbm==4.7.0` (done). |
| `src/delay_band/prediction.py` | Monthly activity table, track-record features with shrinkage, `most_likely_band`, configurable model builder (HGB/LGBM/ordinal), predict helper returning both decodings and the merged-band probabilities, and defaults and overrides for the new features. |
| `src/delay_band/splits.py` | `allowed_years` keyword for `expanding_quarter_splits` (backward compatible). |
| `src/delay_band/models.py` | Optional preprocessor factory for `CumulativeOrdinalClassifier` (backward compatible). |
| `scripts/train_prediction_model.py` | Read `reports/phase11_selected_config.json`, refit the frozen candidate on eligible 2013–2016 rows for the app, and save the model, metadata, and full-history monthly activity artifact. It does not evaluate or score the lockbox. |
| `app/app.py` | Headline decoding, secondary decoding line, advanced court-activity inputs, the "Simpler view" merged-band table, and a reliability caption from the lockbox results. |
| `tests/test_prediction.py` | Leakage, shrinkage, decoding, and merged-band tests. |
| `notebooks/08_accuracy_improvements.ipynb` | New executed notebook (Section 4). |

## 6. Documentation and presentation

- **README:** notebook 08 in the run order, Phase 11 results table, and lockbox explanation.
- **Technical report:** new Section 11 (method, protocol, results with intervals, merged
  bands, RMSE, limitations); abstract updated; Section 10 kept as the Phase 10 record.
- **Project plan:** Phase 11 checklist and finding, linking to this document.
- **Submission checklist:** notebook 08 evidence added to the rubric rows.
- **Presentation:** a Phase 11 slide (method and lockbox result), updated results and demo
  slides, and recaptured screenshots.

## 7. Acceptance criteria

- [x] All Phase 11 choices are traceable to CV results in notebook 08, and the lockbox is
      scored exactly once (asserted in the notebook).
- [x] Leakage tests pass, and the full `python -m pytest` suite passes.
- [x] Notebook 08 ran top to bottom with no errors and is saved with outputs.
- [x] The app runs, shows both decodings, the merged view and overrides, and has no exceptions.
- [x] Docs, report, checklist and deck match the saved CSVs.
- [x] The lockbox accuracy is reported as is, whatever the outcome.
- [x] Per-band confusion/calibration, 2016 error slices, permutation importance,
      learning/validation curves, and held-out-district/decided-only diagnostics
      are generated from CV and previously viewed 2016 data; do not score the
      lockbox again.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Accuracy may remain below 50% or trail simple priors on the lockbox | Report honestly; show within-one-band and merged views as distinct secondary results. |
| Argmax decoding collapses to mostly band 1 | The MAE constraint in the selection rule; per-band recall is reported. |
| Track-record features leak future outcomes | Month-strict windows, observable-cohort rule for the disposal rate, and unit tests. |
| Lockbox is small and seasonal (Q1 only) | Bootstrap intervals; compare with 2016 Q1 as context. |
| Tuning runtime | Small grids, timing logged; reduce grids before reducing folds. |
| New dependency install issues | LightGBM is already installed and pinned; HGB remains a fallback family. |

## 9. Order of work

1. Code: activity table, features, decoding, splits/ordinal extensions, tests.
2. Notebook 08 up to model selection (CV only).
3. Freeze the selected configuration, then score 2016 and the lockbox once.
4. Script, app, docs, deck, screenshots.

## Changes from plan

- The final tuning search covered only the full track-record feature set, rather than tuning across feature-set alternatives as originally intended. A separate fixed-HistGradientBoosting, median-decoding ablation averaged 0.496 accuracy with Phase 10 features and 0.483 with full track-record features. This ablation was diagnostic, not part of selection, and was not used to retune after observing the lockbox. The frozen model is unchanged; the Phase 11 feature set is not shown to improve accuracy.
- Supplementary per-band confusion/calibration, 2016 error slices, permutation importance, learning/validation curves, and decided-only and held-out-district checks have now been generated by `scripts/phase11_diagnostics.py` using 2013–2015 CV and previously viewed 2016 data only. The 2017 lockbox was not evaluated again. Re-run this script independently; do not rerun notebook 08's guarded held-out cell.
- The app-training script reads full event history to produce month-level activity data; it does not use 2017 Q1 labels for fitting, tuning, evaluation, or prediction scoring. All feature values remain strictly prior to each filing month. Future workload defaults now use the final observed 12-month filing window (filings end in December 2018), not later decision activity; the values are historical proxies and can be overridden.
