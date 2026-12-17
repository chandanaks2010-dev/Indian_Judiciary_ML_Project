# Indian Judiciary Case Analysis and Prediction Using Supervised Machine Learning: Case Delay and Disposal Category Classification

The project has two independent modules over Karnataka NI Act s.138 cases from
the Development Data Lab (DDL) judicial data:

1. **Case Delay Prediction** (original module, unchanged): four ordered
   delay bands. Described in the sections below.
2. **Case Disposal Category Prediction** (new): 15-class classification of the
   recorded disposal category. See [Case disposal category prediction](#case-disposal-category-prediction).

Both modules are shown on the single page of the Streamlit app
(`streamlit run app\app.py`) with one shared input form and a single Predict
button that runs both models (case type is used by the disposal model only).
Results appear in tabs: Summary, Delay band, Disposal outcome, Historical
context, Reliability, and About & limitations.

## Project question (delay module)

Can filing-time information help classify the eventual delay band of eligible
Karnataka district-court Negotiable Instruments Act s.138 cases? The target has
four ordered bands: up to one year, one to two years, two to three years, and
over three years (including cases treated as pending at the observation
cutoff). This is a retrospective supervised-learning study, not a deployed
prediction service.

The final recommendation for the original study model is **not to score,
rank, triage, or prioritize individual cases**. A later
[prediction model](#delay-band-prediction) adds court and workload features
and gives indicative per-filing delay estimates with their uncertainty shown.
It is still not legal advice and must not be used for case ranking or
decisions about people.

## Data and licence

The project uses a derived Karnataka subset of the Development Data Lab (DDL)
public judicial data, itself derived from eCourts records. The project data
documentation describes the source, derivation, eligibility rules, columns,
and data-quality limitations: [data/README.md](data/README.md).

The source and derived data are under **CC BY-NC-SA 4.0**: attribution,
non-commercial use, and share-alike are required. Cite Ash et al. (2025),
“In-Group Bias in the Indian Judiciary: Evidence from 5 Million Criminal
Cases,” *Review of Economics and Statistics*,
[doi:10.1162/rest_a_01569](https://doi.org/10.1162/rest_a_01569).
The main file is expected at `data/ni138_karnataka.csv` for local analysis.
Redistribute it only with the required attribution and licence terms; the
original large archives and intermediate files are not included.

## Environment setup (Windows)

Use Python 3.12 or newer:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Run the focused project tests (no editable install needed; `pyproject.toml`
adds `src` to the test path):

```powershell
python -m pytest
```

## Reproduce the analysis

Run notebooks from the repository root, in order:

1. `notebooks/01_eda.ipynb` — data audit and exploratory analysis
2. `notebooks/02_experimental_design.ipynb` — prediction-time features and
   leakage-safe splits
3. `notebooks/03_baselines_and_models.ipynb` — baseline and model comparison
4. `notebooks/04_tuning_and_validation.ipynb` — time-aware tuning and threshold
   selection
5. `notebooks/05_final_evaluation_and_interpretation.ipynb` — locked 2016 test
   evaluation, errors, calibration, and interpretation
6. `notebooks/06_robustness_ethics_recommendation.ipynb` — temporal,
   geographic, transfer, and label-sensitivity analyses
7. `notebooks/exploratory_binary_long_delay.ipynb` — supplementary
   training-period-only binary experiment
8. `notebooks/07_prediction_model.ipynb` — prediction model: feature
   ablation, tuning, learning/validation curves, held-out evaluation with
   intervals, confusion/calibration, permutation importance, error analysis,
   robustness, and recommendation
9. `notebooks/08_accuracy_improvements.ipynb` — pre-specified 2013–2015
   selection CV, decoding comparison, court track-record features, and a
   guarded one-time 2017 Q1 lockbox evaluation

The notebooks are checked in with executed outputs. They use fixed seeds where
randomness is involved. Phase 11 uses 2013–2015 CV for selection, reports 2016
only as previously viewed, and reserves January–March 2017 for a one-time
final evaluation after the candidate and decoding are frozen.

Reusable source code is in `src/delay_band/`. `scripts/build_labels.py` uses
the tested label helper in `src/delay_band/labels.py`. Rebuilding the original
large DDL-derived files requires the downloads and intermediate data described
in [data/README.md](data/README.md).

## Launch the app

With `data/ni138_karnataka.csv` available locally, prepare the disclosure-
screened aggregate counts and train the prediction model:

```powershell
python scripts\prepare_phase7_artifacts.py
```

Notebook 08 has already completed its one-time 2017 lockbox scoring. Do not
rerun its held-out cell or run the notebook top-to-bottom again; that would
score the reserved cohort a second time. The saved Phase 11 tables are the
record of that evaluation. To rebuild only the app artifact from the frozen
selection:

```powershell
python scripts\train_prediction_model.py
streamlit run app\app.py
```

The app has a **Predict delay band** form, followed by historical aggregates
and the evaluation evidence. The aggregate views load aggregated reports, not
case-level records. They support separate overall, district, filing-year, and
filing-month views; district-by-period intersections are intentionally
unavailable. Groups with fewer than 100 cases or any non-zero band cell below
30 are suppressed.

## Delay-band prediction

The current app model is refit by `scripts/train_prediction_model.py` from the
frozen Phase 11 selection. It uses LightGBM on eligible 2013–2016 rows and the
filing-time inputs in `src/delay_band/prediction.py`:

- district, court (district + court number), and court designation;
- filing month and year;
- district and court filings and valid decisions in the previous 12 full
  calendar months, pending caseload, and a smoothed 1-year disposal rate
  calculated from fully observable earlier filing cohorts.

Case type is excluded because s.138 complaints are often re-registered (for
example P.C.R. to C.C.) after cognizance, which would leak post-filing
information. The model reports the **median band** (the earliest band with at
least 50% cumulative probability), the most likely band, the probability of a
delay over two years, and an 80% band range. The selected most-likely decoder
is the headline; the other decoder is also shown. Features for each filing
exclude the filing month and every later month. The app-training script uses
full history to build monthly activity but does not fit, tune, evaluate, or
score on 2017 Q1 labels. User-facing probabilities and accuracy-style metrics
are shown as percentages; saved evaluation files retain their decimal values.

The earlier HistGradientBoosting app model and its 2013–2014 selection are
retained as Phase 10 evidence in
[07_prediction_model.ipynb](notebooks/07_prediction_model.ipynb) and report
Section 10; they are not the current app model.

## Phase 11 accuracy improvements

Phase 11 adds decision history, pending caseload, and smoothed 1-year disposal
rates for districts and courts. Each event is counted only in months before a
filing; disposal rates use fully observable older filing cohorts. The app
supports median and most-likely decoding, shows both, accepts advanced court
activity overrides, and derives 3-band and binary probabilities by summing the
four-band output.

Selection is fixed to expanding-quarter CV within 2013–2015. The chosen model
must have mean ordinal MAE no worse than the district prior; near-ties in exact
accuracy (within 0.002) are broken by macro-F1. 2016 is secondary and has
already been viewed. The 6,847 eligible January–March 2017 filings are reserved
as the lockbox and was scored once after selection was frozen. The results are
recorded below; the cohort must not be rescored.
Band 3 is only 1.9% of that cohort, versus 9.9% in the core; band 4 is 28.3%,
versus 20.4%. The cohort is seasonal and its follow-up ends at the inferred
29 February 2020 cutoff.

The Phase 11 notebook and result tables are in
[`notebooks/08_accuracy_improvements.ipynb`](notebooks/08_accuracy_improvements.ipynb)
and `reports/phase11_*.csv`. The frozen LightGBM candidate uses
`learning_rate=0.1`, `num_leaves=31`, `min_child_samples=50`,
`reg_lambda=0.0`, full track-record features, and most-likely decoding. It was selected using 2013–2015
CV only: mean exact accuracy was 0.551, with ordinal MAE 0.858 versus 0.979
for the district prior. The search compared 40 parameter configurations
(596 seconds of logged configuration runtime).

On the one-time 2017 Q1 lockbox, the model's exact accuracy was 0.523, below
the district prior (0.536) and majority prior (0.534). Its ordinal MAE
(1.095) and RMSE (1.706) were also worse than both priors. Macro-F1 (0.270),
long-delay PR-AUC (0.356), and precision@10% (0.428) were higher than the
district prior, but these gains do not change the primary exact-accuracy and
ordinal-error result. The 95% district-cluster bootstrap interval for model
accuracy was 0.451–0.577. The model exceeded 50% accuracy, but did not beat
the simple priors on that metric. 2016 remains a secondary, previously viewed
evaluation, not a fresh test.

| Cohort / view | Model | Accuracy | Macro-F1 | Ordinal MAE | RMSE |
|---|---|---:|---:|---:|---:|
| 2016 secondary, 4 bands | Phase 11 LightGBM | 0.493 | 0.269 | 1.021 | 1.568 |
| 2016 secondary, 4 bands | District prior | 0.487 | 0.170 | 1.078 | 1.641 |
| 2017 Q1 lockbox, 4 bands | Phase 11 LightGBM | 0.523 | 0.270 | 1.095 | 1.706 |
| 2017 Q1 lockbox, 4 bands | District prior | 0.536 | 0.178 | 1.048 | 1.667 |
| 2017 Q1 lockbox, 4 bands | Majority prior | 0.534 | 0.174 | 1.052 | 1.671 |
| 2017 Q1 lockbox, 3 bands | Phase 11 LightGBM | 0.506 | 0.348 | — | — |
| 2017 Q1 lockbox, 2 bands | Phase 11 LightGBM | 0.563 | 0.538 | — | — |

The 3-band and binary figures are secondary views derived from the same
four-band probabilities; they do not replace the four-band result. The
following Phase 10 results are retained as historical evidence.

The selected model's supplementary diagnostics use only 2013–2015
out-of-fold predictions and the previously viewed 2016 cohort: per-band
confusion and calibration, 2016 error slices, permutation importance,
learning/validation curves, a decided-only sensitivity, and a held-out-district
check. They do not rescore the 2017 lockbox. The 2013–2015 pooled CV accuracy
was 0.551; the 2016 secondary accuracy was 0.493. The held-out-district
diagnostic reached 0.535 accuracy, and the decided-only 2016 sensitivity
reached 0.613 on 27,971 cases; the latter is conditional on cases with an
observed decision and is not comparable to the full 2016 cohort. Matched
baselines show the model did not lead: held-out-district accuracy was 0.535
for both district and pooled priors, while decided-only 2016 accuracy was
0.617 for the district prior and 0.637 for the pooled prior. The per-fold
CV district prior was also less accurate than the pooled prior (0.298–0.415
versus 0.461–0.601); local historical class distributions did not reliably
transfer to later cohorts.

One selection limitation remains: the final tuning search covered only the
full track-record feature set. A separate fixed-HistGradientBoosting,
median-decoding ablation averaged 0.496 accuracy with Phase 10 features and
0.483 with all track-record features. This diagnostic was not part of the
frozen selection rule and was not used to retune after seeing the lockbox;
therefore Phase 11 does not establish that the additional track-record
features improve accuracy.

### Phase 10 follow-up results (historical)

| Cohort | Model | Accuracy | Within one band | Macro-F1 | Ordinal error ↓ | Long-delay PR-AUC | Precision@10% |
|---|---|---:|---:|---:|---:|---:|---:|
| 2013–14 CV | Prediction model | 0.546 | 0.804 | 0.366 | 0.740 | 0.535 | 0.691 |
| 2013–14 CV | District prior | 0.536 | 0.725 | 0.240 | 0.906 | 0.374 | 0.467 |
| 2016 test | Prediction model | 0.440 | 0.702 | 0.255 | 1.026 | 0.406 | 0.519 |
| 2016 test | District prior | 0.496 | 0.681 | 0.217 | 1.057 | 0.369 | 0.537 |
| 2016 test | Original Random Forest | — | — | 0.223 | 1.342 | 0.319 | 0.344 |

On 2016 the prediction model beats the district prior and the original Random
Forest on macro-F1, ordinal error, within-one-band accuracy, and long-delay
PR-AUC. It is slightly below the district prior on exact accuracy and
precision@10%. District-cluster bootstrap intervals overlap. It is no better
than the global prior for districts unseen in training. The 2015-selected
long-delay threshold flags almost every case on 2016, so it is not a usable
alert rule. Performance drops from CV to later years. The 2016 cohort was
already used for the original study, so treat these results as supporting
evidence, not a new final claim.
Court number and designation are assumed to be known at filing. Filing
activity ends in December 2018, even though decision activity continues later.
For later filing dates, the app uses the final observed 12-month filing window
as its default workload and lets the user enter current values; these defaults
are historical proxies, not current workload estimates.

## Main results

On the held-out 2016 cohort (36,801 eligible cases), the selected Random Forest
had macro-F1 **0.223**, compared with **0.217** for the historical district
prior and **0.163** for the majority prior. However, Random Forest ordinal
error was worse (**1.342** vs **1.057** for the district prior), as were
long-delay PR-AUC (**0.319** vs **0.369**) and precision at the top 10%
(**0.344** vs **0.537**). Confidence intervals are broad and overlap. The
model did not establish a reliable long-delay ranking advantage.

See the [technical report](reports/technical_report.md) and
[project plan](plan/Project_Plan.md) for the full methods, tuning evidence,
error analysis, robustness results, and recommendation.

## Case disposal category prediction

**Objective.** Predict the recorded disposal category of an NI s.138 case at
filing time. Code: `src/disposal_category/`; scripts: `scripts/audit_disposal_dataset.py`,
`scripts/export_ni138_disposal.py`, `scripts/train_disposal_model.py`; tests:
`tests/test_disposal.py`. The delay code is not modified.

**Dataset audit** ([reports/disposal/dataset_audit.md](reports/disposal/dataset_audit.md)).
`disp_name`, `purpose_name`, `date_of_filing` and `date_of_decision` exist only in
the intermediate DDL Parquet (`karnataka_labeled.parquet`), not in the tracked
`data/ni138_karnataka.csv`. The NI s.138 subset has 237,027 rows, no duplicates, and
26 columns. `disp_name` is a numeric code whose meaning changes by year: 42 codes
decode to 33 labels via DDL `disp_name_key.csv` (join on year + code).
`purpose_name` has 1,400 codes (526 labels) and 1,735 missing values.

**Target.** The decoded `disp_name` label, for eligible cases (filed with at
least 3 years of follow-up, valid dates) with a recorded disposition. Excluded: the
`disposition var missing` placeholder (pending cases, 99.8% without decision date)
and 17 labels with fewer than 500 eligible rows (abated, compounded,
plea bargaining, probation, etc.), which are dropped and **not merged**. No legally
different categories were combined. The result is 105,845 cases and 15 classes
([class distribution](reports/disposal/class_distribution.csv)): closed (28.1%),
dismissed, transferred, other, compromise, referred to lok adalat, allowed,
withdrawn, procedural, reject, convicted, acquitted, disposed-otherwise, committed,
settled. Several (closed, other, procedural, transferred) are administrative rather
than merits outcomes, and compromise/settled overlap in meaning.

**Features and cutoff.** The prediction cutoff is case filing. Inputs: district,
court number, court type (judge position), case type, filing month and year.
Excluded: `disp_name`, `purpose_name` (the latest stage of the case), decision and
listing dates, `delay_days`/`band`, `cino`. The delay module treats case type as
possibly post-filing information (cases are re-registered after cognizance), so
the disposal model's case-type feature has that same caveat. A later cutoff (for
example after the first hearing) is not supported: the data only has first, last
and next listing dates and the final purpose.

**Methodology.** One-hot encoding (rare categories grouped, unseen values handled),
median/constant imputation, fixed seed 42, class weights for imbalance (SMOTE not
used: with only a few categorical filing-time features, synthetic minority rows
would be arbitrary combinations of categories). Untuned fixed hyperparameters for
Decision Tree, Random Forest and LightGBM, plus a majority-class baseline. Two
protocols: a stratified random 80/20 split, and a chronological one (fit on
filings up to 2014, validate on 2015 to **select by macro F1**, refit up to 2015 and
report on 2016). The saved model is the selected one refit on filings up to 2015.

**Results** (actual values from `reports/disposal/model_comparison.csv`):

| Split | Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Chronological 2016 | Decision Tree | 0.392 | 0.246 | 0.398 |
| Chronological 2016 | Random Forest | 0.442 | 0.271 | 0.435 |
| Chronological 2016 | **LightGBM (selected)** | 0.458 | 0.296 | 0.451 |
| Chronological 2016 | Majority baseline | 0.347 | 0.034 | 0.179 |
| Stratified random | Decision Tree | 0.383 | 0.332 | 0.401 |
| Stratified random | Random Forest | 0.469 | 0.393 | 0.472 |
| Stratified random | LightGBM | 0.485 | 0.413 | 0.492 |
| Stratified random | Majority baseline | 0.281 | 0.029 | 0.123 |

LightGBM had the best validation macro F1 (0.315 vs 0.276 and 0.255) and is
selected. Precision, recall, confusion matrices (CSV and PNG) and per-class
classification reports for all models are in `reports/disposal/`; the saved model,
preprocessing, feature list, class labels, metrics, confusion matrix and training
configuration are in `models/disposal/`.

**Interpretation.** The model clearly beats the baseline but is weak (macro F1
0.30). The stratified split is much more optimistic than the chronological one,
so the chronological result is the honest estimate. Recall is reasonable for
`closed`, `other`, `allowed`, `committed` and `procedural`, which likely
reflect court- and period-specific recording practice, but near zero for
`reject`, `convicted`, `dismissed` and `compromise`. Feature importance is spread over
district, filing month, court number and year, which supports the view that the
model learns recording patterns more than case merits. Probabilities are not
calibrated. This module cannot be used for legal advice or to predict real outcomes.

**Reproduce.**

```powershell
python scripts\audit_disposal_dataset.py   # needs DDL Parquet + keys_csv
python scripts\export_ni138_disposal.py    # writes data\ni138_disposal.csv
python scripts\train_disposal_model.py     # trains, compares, saves
python -m pytest
streamlit run app\app.py
```

The two data scripts default to `~\Downloads\ddl_justice_data\`; pass the Parquet
and key paths as arguments to override them. `data/ni138_disposal.csv` contains
only filing-time attributes and the decoded label.

### Comparison of the two modules

| | Delay | Disposal |
|---|---|---|
| Target | 4 ordered delay bands | 15 unordered disposal categories |
| Features | district, court, designation, filing date, court activity | district, court no., court type, case type, filing month/year |
| Main model | LightGBM | LightGBM |
| Evaluation | 2016: accuracy 0.493 (LightGBM, secondary), macro F1 0.269 | 2016: accuracy 0.458, macro F1 0.296 |
| Baseline | district prior: macro F1 0.170 | majority class: macro F1 0.034 |

The numbers are not directly comparable (different class counts and baselines).
Screenshots: delay [prediction](reports/screenshots/prediction_result.png) and
[dashboard](reports/screenshots/dashboard_overview.png); disposal
![Disposal module](reports/screenshots/disposal_prediction.png)

## Key limitations and safe use

- Disposal module: weak filing-time signal, noisy and partly administrative labels,
  the pending cases are excluded (so it only describes cases that reached a
  recorded disposition), rare outcomes (e.g. compounded) are dropped, and recorded
  labels depend on court practice and period.

- The data cover cases filed in 2010–2018; the core modelling cohort is
  2013–2016. Historical performance does not establish current performance.
- The 29 February 2020 cutoff is inferred. A missing valid decision date is
  treated as pending in band 4; this assumption is uncertain.
- The s.138 label is based on inconsistent act/section text and is approximate.
- Court type is not available, and case-type timing is unverified, so case
  type is not used. Court number and designation are used by the prediction
  model on the assumption that they are known at filing; judge identity is
  never used. A complete fairness assessment is not possible from the
  available fields.
- Predictions must not be used for legal advice, case ranking, triage,
  resource allocation, or decisions affecting people.

## Submission files

- [Technical report](reports/technical_report.md)
- [Presentation](reports/presentation.pptx), generated by
  `scripts/build_presentation.py`
- [Submission checklist](reports/submission_checklist.md)
- [Executed notebooks](notebooks/)
- [Data documentation](data/README.md)
