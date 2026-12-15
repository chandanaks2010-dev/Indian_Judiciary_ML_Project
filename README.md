# Karnataka Judiciary Case-Delay Bands

## Project question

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

Run notebook 08 once to freeze the Phase 11 selection and score its guarded
lockbox cell. Then fit the app artifact from that frozen configuration:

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

`scripts/train_prediction_model.py` trains a HistGradientBoosting model
(`src/delay_band/prediction.py`) on filing-time inputs:

- district, court (district + court number), and court designation;
- filing month and year;
- s.138 filings in the same district and court in the 12 full calendar months
  before the filing month (workload; uses no outcomes).

Case type is excluded because s.138 complaints are often re-registered (for
example P.C.R. to C.C.) after cognizance, which would leak post-filing
information. The model reports the **median band** (the earliest band with at
least 50% cumulative probability), the most likely band, the probability of a
delay over two years, and an 80% band range. Feature set and hyperparameters
were chosen with 2013–2014 expanding-quarter CV only, using lowest CV ordinal
MAE. The search covered `learning_rate`, `max_leaf_nodes`,
`min_samples_leaf` and `l2_regularization`: 24 configurations, 72 fits, 253 s.
It selected 0.1 / 31 / 100 / 0. A 2013–2014 fit was then scored once on 2015
and 2016. The saved app model is refit on all eligible 2013–2016 filings. See
[07_prediction_model.ipynb](notebooks/07_prediction_model.ipynb).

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
as the untouched lockbox and must be scored only after selection is saved.
Band 3 is only 1.9% of that cohort, versus 9.9% in the core; band 4 is 28.3%,
versus 20.4%. The cohort is seasonal and its follow-up ends at the inferred
29 February 2020 cutoff.

The Phase 11 notebook and result tables are in
[`notebooks/08_accuracy_improvements.ipynb`](notebooks/08_accuracy_improvements.ipynb)
and `reports/phase11_*.csv`. The lockbox result is reported as observed, even
if it is below the project's target.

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
Court number and designation are assumed to be known at filing. For dates
after 2018, the app defaults workload to the last available 12 months and
lets the user enter current values.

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

## Key limitations and safe use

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
