# Indian Judiciary Case Analysis and Prediction Using Supervised Machine Learning: Case Delay and Disposal Category Classification

The project has two linked prediction tasks over Karnataka NI Act s.138 cases from
the Development Data Lab (DDL) judicial data:

1. **Case delay:** four ordered delay bands.
2. **Disposal outcome:** five fixed outcome groups, with 15 detailed recorded
   labels retained as a secondary view.

Both tasks share one eligible 2013–2016 cohort definition, one filing-time
feature builder, expanding-quarter cross-validation, and one shared artifact
version. The Streamlit app (`streamlit run app\app.py`) has one input form and
one Predict button; **case type is excluded from both models**.
Results appear in tabs: Summary, Delay band, Disposal outcome, Historical
context, Reliability, and About & limitations.

The current joint refit is an **exploratory post-lockbox change**. It is
selected using 2013–2015 CV; 2016 is not scored because a prior attempt has
unknown status. The January–March 2017 lockbox was already used once for the
earlier frozen model; it is never re-scored for the changes described here.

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

For notebooks, tests, and the presentation builder, install the development
extras instead (they include `requirements.txt`):

```powershell
python -m pip install -r requirements-dev.txt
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

With both tracked NI s.138 CSVs available locally, prepare the disclosure-
screened aggregate counts:

```powershell
python scripts\prepare_phase7_artifacts.py
```

Notebook 08 has already completed its one-time 2017 lockbox scoring. Do not
rerun its held-out cell or run that notebook top-to-bottom. The joint trainer
uses only the shared 2013–2016 cohort, chooses candidates using expanding-
quarter CV in 2013–2015, and does not score 2016. It
reuses an existing frozen selection and logs each fold, fit, and bootstrap
stage with timings. The random forest has 150 trees and isotonic calibration
fits three models per fold, so training can still take substantial time.
Before any one-time 2016 evaluation, the trainer writes
`reports/joint_modeling/secondary_2016_started.json`. The current CV-and-app
run bypasses that evaluation and does not score 2016. The prior 2016 attempt
is marked unknown in
`reports/joint_modeling/secondary_2016_prior_attempt_unknown.json`; do not
repeat it.
To rebuild CV evidence without scoring 2016 or fitting app models, run
`python scripts\train_joint_models.py --cv-only`. It writes separate
`cv_only_*` reports and retains any frozen selection.
To also refit both app models without scoring 2016, use
`python scripts\train_joint_models.py --cv-and-app`. The app reports that the
joint 2016 result is unavailable when no saved result exists.
The 2017 Q1 lockbox labels are not used or scored by the joint trainer.

```powershell
python scripts\train_joint_models.py
streamlit run app\app.py
```

Both legacy training commands (`train_prediction_model.py` and
`train_disposal_model.py`) now delegate to this joint trainer. It writes one
`models/joint/model_metadata.json` bundle manifest only after fitting both app
models. Historical dashboard views use aggregate reports only; they support
separate overall, district, filing-year, and filing-month breakdowns.
Groups with fewer than 100 cases or any non-zero band cell below 30 are
suppressed.

## Delay-band prediction

The joint app models use the same eligible 2013–2016 rows and filing-time
inputs in `src/shared_features.py`:

- district, court (district + court number), and court designation;
- filing month and year;
- district and court filings and valid decisions in the previous 12 full
  calendar months, pending caseload, and a smoothed 1-year disposal rate
  calculated from fully observable earlier filing cohorts.

Case type is excluded from **both** tasks because s.138 complaints are often re-registered (for
example P.C.R. to C.C.) after cognizance, which would leak post-filing
information. The app's predicted band uses **median decoding** (the first
band where cumulative probability reaches 50%), matching the joint evaluation,
and also shows the most likely band when it differs and an 80%
band range. The app leads with merged three-band probabilities and the
probability of a delay over two years. Probabilities use isotonic calibration
fitted within training folds. Features for each filing exclude the filing month
and every later month. The app-training script uses
full history to build monthly activity but does not fit, tune, evaluate, or
score on 2017 Q1 labels. User-facing probabilities and accuracy-style metrics
are shown as percentages; saved evaluation files retain their decimal values.

This app model is an exploratory post-lockbox refit. Use its merged three-band
view and probability of taking over two years as the simple delay summary.
The historical 2017 lockbox figures refer only to the earlier frozen model;
they are not performance estimates for this changed app model.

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

The primary disposal target has five groups fixed before the new CV results:
**Verdict**, **Settled**, **Ended early**, **Moved elsewhere**, and **Other**.
The 15 previously modelled detailed labels are retained as a secondary app
view. Pending/no-disposition cases are excluded from this target only. The
case-type feature is removed: P.C.R. filings may be re-registered as C.C.
after cognizance, and the project's prior audit found sharply different
one-year outcome rates (80–84% for P.C.R. vs 22–29% for C.C.).

**Shared cohort and inputs.** Both tasks use eligible, valid 2013–2016 s.138
filings and exclude mis-tagged M.V.C., G&W.C., O.S., Ex., Crl.A.,
Crl.Misc., CR, and CMC case types (including spelling variants).
Disposal training additionally requires a recorded outcome among the 15
pre-specified detailed labels; pending and the 17 labels listed in the
[dataset audit](reports/disposal/dataset_audit.md) are excluded, not merged. Both feature
matrices are produced by `src/shared_features.py`: district, court, court
designation, filing month/year, and month-strict district/court filing,
decision, pending-caseload, and one-year disposal-rate history. Decision dates,
purpose, hearing/listing dates, outcome labels, case type, and identifiers are
never model inputs.

**Evaluation protocol.** Both models use the same expanding-quarter
cross-validation folds within 2013–2015. Before the corrected CV run, the
selection rule is highest mean CV macro F1 (candidate-name tie-break). For
delay this differs from the earlier Phase 11 rule and does not guarantee
ordinal quality; within-one-band accuracy, ordinal error, and long-delay
PR-AUC are also reported. The evaluated and displayed delay decoder is the
median band. 2016 was designated as a secondary,
previously viewed test year. District-prior and majority-prior baselines are
reported on the same folds. Primary probabilities are isotonic calibrated
using three chronological (`TimeSeriesSplit`) internal folds within each outer
CV training set. Reports include per-class recall,
calibration curves, district-cluster bootstrap intervals, and paired
delay/outcome consistency checks, including the share of Ended early/Verdict
predictions whose delay-band predictions contradict the expected direction.
No random split is used for headline results.

The corrected reports include [CV scores](reports/joint_modeling/cv_only_model_scores.csv),
[selected out-of-fold scores](reports/joint_modeling/cv_only_selected_scores.csv),
[per-class recall](reports/joint_modeling/cv_only_per_class_recall.csv),
[calibration curves](reports/joint_modeling/cv_only_calibration_curves.csv),
[cluster-bootstrap intervals](reports/joint_modeling/cv_only_bootstrap_intervals.csv),
and [cross-task consistency](reports/joint_modeling/cv_only_cross_task_consistency.csv).
The older 2010–2016 case-type model artifacts and results are historical only;
they are not estimates for this leakage-controlled model.

**Correction.** The previous joint CV incorrectly mapped pending and rare
outcomes into Other; its selection and results are invalid and archived under
`reports/joint_modeling/superseded_pending_target/`. The corrected protocol
was fixed before re-running CV, but is post-results exploratory work, not a
fresh independent test. Its detailed-label accuracy cannot be directly
compared with the historical case-type model's 2016 accuracy of 0.458 because
the target, cohort, features, and evaluation period differ.

**Candidate-set update.** The selection made with unweighted LightGBM,
most-likely decoding, and stratified calibration folds is archived under
`reports/joint_modeling/superseded_most_likely_selection/`. The current
candidate set adds class-weighted LightGBM and a cumulative-ordinal model, and
uses median decoding and chronological calibration folds.

**Corrected exploratory CV:** pooled five-group disposal accuracy is 0.488
and macro F1 is 0.244, versus 0.474 and 0.254 for the district prior.
Detailed-label accuracy is 0.279 and macro F1 is 0.146. The selected delay
model's pooled accuracy is 0.450 and macro F1 is 0.261; its majority baseline
accuracy is 0.457. Of cases predicted Ended early, 65.3% were predicted to
take at most one year; Verdict and combined disagreement results are
suppressed for small cells. These are CV results, not lockbox results.

**Early-stage landmark experiment (exploratory, CV-only; 2016/2017 not scored).**
The default 90-day cohort includes only cases still pending at day 90. A uses
filing-time features, B adds whether and when the first listing occurred by
the landmark, and C adds court/district workload recalculated from months
strictly before the landmark month. A listing after the landmark is treated as
not yet listed; a pre-filing listing date remains missing. The same
expanding-quarter folds within 2013–2015 compare A/B/C with district and
majority priors. Snapshot fields (`date_last_list`, `date_next_list`,
`purpose_name`), outcome/decision fields, delay targets and case type are not
features. No early-stage app mode is added unless the added information yields
a consistent, meaningful CV gain over A. In the 90-day run, C improved delay
median-decoding accuracy by 3.2 points and macro-F1 by 2.7 points over A;
macro-F1 improved in 8 of 9 folds. For disposal, C improved accuracy by 1.3
points and macro-F1 by 1.1 points. Pooled scores, per-class recall, and
fold-level results are recorded in
`reports/landmark/landmark_90d_cv_comparison.csv` and
`reports/landmark/landmark_90d_cv_folds.csv`.
The delay gain clears the gate, so the app has an optional early-stage delay
mode; filing-time remains the default. It asks for the first hearing date and
whether the case was still pending at day 90. Its pooled CV accuracy/macro-F1
are 0.351/0.346, versus 0.221/0.090 for the majority prior. Disposal remains
a filing-time estimate because its CV gain did not clear the same threshold.

The interrupted joint 2016 evaluation has no saved report and its completion
status is unknown. It has not been repeated; no 2016 score for the joint model
is claimed. The app bundle is refit on 2013–2016 and therefore cannot be
evaluated on that same training period as a holdout.

**Reproduce.**

```powershell
python scripts\audit_disposal_dataset.py   # needs DDL Parquet + keys_csv
python scripts\export_ni138_disposal.py    # writes data\ni138_disposal.csv
python scripts\export_first_listing.py    # writes data\ni138_first_listing.csv
python scripts\landmark_experiment.py     # 90-day CV only; 2016/2017 not scored
python scripts\train_joint_models.py --cv-and-app  # refits without scoring 2016
python -m pytest
streamlit run app\app.py
```

The two data scripts default to `~\Downloads\ddl_justice_data\`; pass the Parquet
and key paths as arguments to override them. The joint training script freezes
its CV selection and refuses to score 2016 a second time. It does not use
2017 Q1 lockbox labels for fitting, evaluation, or scoring. Both legacy training commands delegate
to the joint script. A single `models/joint/model_metadata.json` records the shared
model version and cohort.

### Comparison of the two modules

| | Delay | Disposal |
|---|---|---|
| Target | 4 ordered delay bands | 5 fixed groups; 15 detailed labels secondary |
| Cohort | Shared eligible 2013–2016 cohort | Same cohort, recorded outcomes only |
| Features | Shared district, court, designation, filing date and track-record inputs | Same shared filing-time inputs; no case type |
| Evaluation | Expanding-quarter CV; previously viewed 2016 secondary | Same expanding-quarter CV and 2016 secondary |
| Calibration | Isotonic within training folds | Isotonic within training folds for five primary groups |

This joint refit is exploratory and post-lockbox; its CV and 2016 results do
not replace or modify the one-time 2017 lockbox results for the earlier model.
Screenshots: delay [prediction](reports/screenshots/prediction_result.png) and
[dashboard](reports/screenshots/dashboard_overview.png); disposal
![Disposal module](reports/screenshots/disposal_prediction.png)

## Key limitations and safe use

- Disposal module: weak filing-time signal, noisy and partly administrative labels,
  pending cases and the pre-specified rare recorded labels are excluded, so it
  only describes modeled recorded dispositions; recorded labels depend
  on court practice and period.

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
