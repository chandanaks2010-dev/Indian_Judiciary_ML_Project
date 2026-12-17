# Filing-Time Features and Case-Delay Bands in Karnataka

**Technical report · 15 December 2026**  
**Project type:** individual supervised classification study  
**Recommendation:** aggregate research only; no individual-case scoring or
triage

## Abstract

This project studies whether a small set of fields available at filing can
classify the eventual delay band of Karnataka district-court cases flagged as
Negotiable Instruments Act s.138 matters. The derived DDL dataset includes
237,027 flagged cases, of which 123,709 meet the project’s follow-up and date
validity requirements. The core 2013–2016 cohort contains 103,833 eligible
cases. Experiments use district, filing month, and filing year; case
identifiers, decision dates, delay duration, and other post-filing information
are excluded from predictors.

The Random Forest selected by expanding-window cross-validation achieved
macro-F1 0.223 on the held-out 2016 cohort, slightly above the historical
district prior (0.217). It was worse on ordinal error (1.342 vs 1.057),
long-delay PR-AUC (0.319 vs 0.369), and precision in the top 10% (0.344 vs
0.537). Error, calibration, temporal, geographic, transfer, and pending-label
sensitivity analyses do not demonstrate a dependable long-delay ranking
advantage. The project therefore recommends an aggregate-first dashboard for
classroom and exploratory use only. A follow-up model adds court and recent
filing-workload features. Tuned on 2013–2014 CV, it reaches 2016 macro-F1
0.255, ordinal error 1.026, and long-delay PR-AUC 0.406, beating the district
prior on all three, though intervals overlap. It powers an indicative,
uncertainty-labelled prediction form (Section 10). Phase 11's frozen LightGBM
model achieves 0.523 exact accuracy on the one-time 2017 Q1 lockbox, but does
not beat the district or majority prior on exact accuracy or ordinal error.
This result does not establish a reliable individual-case prediction benefit.

After that one-time evaluation, a separate joint delay/disposal refit was
specified as exploratory post-lockbox work. It uses only expanding-quarter
cross-validation in 2013–2015 for selection and a previously viewed 2016
secondary check. It does not revise or rescore the 2017 lockbox.

## 1. Problem and intended use

The research question is: **At filing, can verified filing-time fields help
classify an eligible Karnataka NI Act s.138 case into one of four eventual
delay bands?** This is a classification target, not a verdict, legal outcome,
or recommendation about how a court should handle a particular case.

The intended audience is a student or researcher reviewing historical
aggregate patterns and model limitations. A tempting application would be
prioritizing cases expected to take longer, but evaluation did not show a
reliable ranking gain over a simple historical district-rate baseline. The
project explicitly rejects operational case scoring, docket ranking, triage,
resource allocation, or decisions affecting people.

## 2. Dataset and label construction

### Source and scope

The dataset is a derived subset of the Development Data Lab (DDL) public
judicial data, derived from eCourts. It contains Karnataka district-court
cases whose act/section text was matched to Negotiable Instruments Act s.138.
The source and derived data are licensed CC BY-NC-SA 4.0. The source,
processing steps, fields, and licensing are documented in
[data/README.md](../data/README.md).

| Cohort | Eligible cases |
|---|---:|
| All flagged s.138 rows (2010–2018) | 237,027 |
| Eligible after follow-up and invalid-date checks | 123,709 |
| 2013 core year | 15,572 |
| 2014 core year | 25,750 |
| 2015 validation year | 25,710 |
| 2016 held-out test year | 36,801 |
| **2013–2016 core total** | **103,833** |

### Target and follow-up

Valid decision delay is the number of days from filing to a decision on or
before the inferred observation cutoff of 29 February 2020. A decision before
filing or after the cutoff is marked invalid. The four target bands are:

| Band | Delay definition |
|---|---|
| 1 | 0–365 days |
| 2 | 366–730 days |
| 3 | 731–1,095 days |
| 4 | More than 1,095 days, or no valid decision date (assumed pending) |

The label helper enforces the inclusive boundaries and eligibility rules.
Cases must have a complete 1,095-day observation window; recent filings are
not treated as valid band-4 examples merely because no decision is recorded.
There are 544 invalid decision dates across the derived file. The cutoff is
inferred from a change in decision volumes, not an official DDL observation
date. A missing decision date is only an assumption of pending status, not
proof that a case remained pending.

### Core-cohort distribution

| Band | Cases | Share |
|---|---:|---:|
| 1: up to 1 year | 52,402 | 50.5% |
| 2: 1–2 years | 20,000 | 19.3% |
| 3: 2–3 years | 10,259 | 9.9% |
| 4: over 3 years / assumed pending | 21,172 | 20.4% |

![Observed delay-band distribution](figures/phase9_distribution.png)

The target is imbalanced, particularly in band 3. In the full derived file,
64,172 decision dates are missing; approximately 61% of eligible band-4
observations are cases without a valid decision date. The s.138 flag is an
approximate regex match over inconsistent act/section text; a positive-only
manual sample does not estimate false negatives.

## 3. Exploratory analysis and data-quality decisions

The data documentation and EDA notebooks examine case counts over time,
districts, missing dates, invalid decision dates, eligibility, and band
balance. Important decisions carried into the modelling work are:

- Filter to eligible rows before using the target.
- Use only district code, filing month, and filing year as the base
  predictors. These are known at filing and are not derived from the outcome.
- Exclude DDL case IDs and all decision-time or outcome-derived fields.
- Do not use court number, judge position, or case-type labels: their
  availability at filing is not verified. There is no direct court-type field.
- Treat the data as anonymised historical research data, not a current
  operational feed.

## 4. Experimental design

### Temporal partitions

| Use | Filing period | Cases | Role |
|---|---|---:|---|
| Training | 2013–2014 | 41,322 | Fit candidate and selected models |
| Validation | 2015 | 25,710 | Select the long-delay threshold and compare candidates |
| Final test | 2016 | 36,801 | One held-out evaluation; not used for tuning |

Tuning uses expanding-quarter folds within 2013–2014, validating on 2013Q4,
2014Q2, and 2014Q4. Temporal and district splits are disjoint. A fixed
random seed is used for stochastic algorithms and geographic splits. The 2015
and 2016 outcomes must not be reused to tune new variants.

### Baselines and candidate models

The comparisons include a majority-class prior, a historical district-rate
prior with a global fallback for unseen districts, logistic regression,
Random Forest, HistGradientBoosting, and a cumulative ordinal logistic model.
All model preprocessing is part of the estimator pipeline and is fitted
within training folds.

## 5. Tuning and model selection

The hyperparameter search evaluated 28 configurations over three expanding
time folds. Search spaces and the selected cross-validation results are:

| Candidate | Search space | Configurations | Best CV macro-F1 | Ordinal MAE at best macro-F1 |
|---|---|---:|---:|---:|
| Nominal logistic | `C` ∈ {0.1, 1, 10}; class weight ∈ {none, balanced} | 6 | 0.240 | 0.890 |
| Random Forest | depth ∈ {12, unlimited}; leaf size ∈ {2, 8}; class weight ∈ {none, balanced_subsample} | 8 | **0.262** | 1.157 |
| HistGradientBoosting | learning rate ∈ {0.05, 0.1}; leaves ∈ {15, 31}; L2 ∈ {0, 1} | 8 | 0.248 | **0.906** |
| Cumulative ordinal logistic | `C` ∈ {0.1, 1, 10}; class weight ∈ {none, balanced} | 6 | 0.241 | 0.887 |

The Random Forest was selected by the pre-specified CV macro-F1 objective, not
because it minimized ordinal error. Its selected values were `max_depth=12`,
`min_samples_leaf=8`, and `class_weight=balanced_subsample`, with 100 trees
and `max_features=sqrt`. The validation-selected long-delay threshold was
0.42052 on 2015; this threshold is reported for evaluation evidence and is
not used as a decision rule in the dashboard.

## 6. Final held-out results

The 2016 cohort was evaluated once after model selection. Long-delay PR-AUC
uses bands 3–4 as positive. Precision@10% is the share of actual long-delay
cases among the top-scored 10% under that model’s ranking.

| Model | Macro-F1 ↑ | Mean absolute band distance ↓ | Long-delay PR-AUC ↑ | Precision@10% ↑ | Recall@10% |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.223 | 1.342 | 0.319 | 0.344 | 0.105 |
| Historical district prior | 0.217 | **1.057** | **0.369** | **0.537** | **0.164** |
| Majority prior | 0.163 | 1.087 | 0.327 | 0.327 | 0.100 |

![2016 held-out model comparison](figures/phase9_test_metrics.png)

District-cluster bootstrap 95% intervals (1,000 replicates) for the Random
Forest were 0.163–0.267 for macro-F1, 1.157–1.446 for ordinal error,
0.230–0.483 for long-delay PR-AUC, and 0.224–0.532 for precision@10%.
Intervals are broad and overlap the district-prior intervals. The small
macro-F1 difference does not establish a reliable model advantage. The
district baseline outperformed the Random Forest on the two metrics most
relevant to long-delay ranking and had lower ordinal error.

At the threshold selected on 2015, the Random Forest’s 2016 precision was
0.328 and recall 0.902. High recall came with low precision; this is not a
useful individual-case decision rule.

## 7. Error analysis and interpretation

| Band | Random Forest precision | Random Forest recall |
|---|---:|---:|
| 1: up to 1 year | 0.462 | 0.425 |
| 2: 1–2 years | 0.184 | 0.042 |
| 3: 2–3 years | 0.063 | 0.273 |
| 4: over 3 years / assumed pending | 0.366 | 0.227 |

Band 2 is rarely recovered, while band 3 has very low precision. The largest
confusion was actual band 1 predicted as band 3 (7,324 cases); another
important error was actual band 4 predicted as band 1 (4,300 cases). This
reinforces that a single overall accuracy score would hide consequential
errors.

![Random Forest 2016 confusion matrix](figures/phase9_confusion_matrix.png)

Permutation importance showed the model relied primarily on district code
(macro-F1 drop 0.0192 when permuted). Filing year had zero measured drop and
filing month’s mean drop was slightly negative (-0.0004). Importance is
predictive association, not causal explanation. Calibration was uneven: mean
absolute calibration gaps were about 0.21 for bands 1 and 3, compared with
0.05 for band 2 and 0.03 for band 4. The predicted class scores should not be
presented as calibrated certainty.

![Permutation importance](figures/phase9_feature_importance.png)

## 8. Robustness and sensitivity

### Temporal shift

From 2015 validation to 2016 test, Random Forest macro-F1 fell from 0.254 to
0.223, ordinal error rose from 1.290 to 1.342, and precision@10% fell from
0.365 to 0.344. The district prior’s 2016 long-delay PR-AUC and precision@10%
were 0.369 and 0.537, compared with 0.319 and 0.344 for the Random Forest.

### Geographic holdout

On six held-out districts (16,673 cases), Random Forest macro-F1 was 0.239
versus 0.169 for the priors. However, its ordinal error was 1.552 versus
1.013 for the priors. The prior baselines used a global fallback for unseen
districts. No consistent advantage is demonstrated across metrics.

### Transfer and pending-label sensitivity

| Cohort | Model | Rows | Macro-F1 | Ordinal error | Long-delay PR-AUC | Precision@10% |
|---|---|---:|---:|---:|---:|---:|
| IPC s.302 | Random Forest | 3,977 | 0.204 | 1.328 | 0.292 | 0.285 |
| IPC s.302 | District prior | 3,977 | 0.207 | 0.999 | 0.274 | 0.254 |
| IPC s.498A | Random Forest | 4,547 | 0.172 | 1.440 | 0.393 | 0.393 |
| IPC s.498A | District prior | 4,547 | 0.199 | 1.211 | 0.407 | 0.441 |

Transfer results are aggregate-only; s.498A is not reported or exposed
case-by-case. The binary bands-3/4 experiment also failed to beat the
historical district-rate baseline in training-period CV: Random Forest
average precision 0.3713 and precision@10% 0.4469, versus 0.3740 and 0.4672
for the baseline.

After excluding cases without valid decision dates from training and 2016
evaluation, the Random Forest achieved macro-F1 0.183, ordinal error 1.164,
and long-delay PR-AUC 0.114. The district prior achieved 0.197, 0.574, and
0.146 respectively. This sensitivity analysis changes both the population
and target interpretation; it does not eliminate the other limitations.

![Temporal long-delay ranking comparison](figures/phase9_temporal_shift.png)

## 9. Ethics, limitations, and recommendation

**Recommendation:** do not use the original Random Forest for individual case
scoring, ranking, triage, delay estimates, resource allocation, or decisions
affecting people. The later prediction model (Section 10) may give indicative
per-filing delay estimates with visible uncertainty. It must still not be used
for legal advice, case ranking, triage, or decisions affecting people.

Key limitations:

- Historical data end in 2018 and do not establish current court processes or
  performance.
- The cutoff is inferred; missing decision dates are treated as pending.
- The s.138 extraction is approximate; false negatives are not estimated by
  the positive-only manual audit.
- Feature coverage is limited to filing-time district, year, and month.
  Court type is unavailable, case type timing is unverified, and protected
  group fields are not available for a complete fairness analysis.
- The model’s long-delay ranking is weaker than a simple district-rate
  baseline; class-level errors and calibration are poor.

The aggregate dashboard suppresses any grouping with fewer than 100
observations and any group containing a non-zero band cell below 30. It does
not offer district-by-period intersections, case identifiers, uploads, or
ranked exports. The app's prediction form (Section 10) scores one filing at a
time. It shows the model's probabilities beside the district average, together
with held-out accuracy and an explicit not-for-decisions notice.

If future research is approved, require a new, later filing cohort with
complete 1,095-day follow-up before making a new test claim. Recheck
eligibility, label quality, district support, prevalence, per-band recall,
calibration, ranking metrics, and feature availability. Human review and a
documented use policy would still be required.

## 10. Prediction model extension

The original feature set (district, filing month, filing year) carries little
signal. A follow-up model adds filing-time inputs that do not depend on any
outcome:

- court (district + court number) and court designation (`judge_position`);
- s.138 filings in the same district and the same court during the 12 full
  calendar months before the filing month (workload). These counts use all
  flagged filings, eligible or not, and never include the filing month itself.

Case type (`type_name_s`) was tested but excluded. s.138 complaints are often
registered as P.C.R. and re-registered as C.C. after cognizance, so the
recorded type may reflect what happened after filing. The data support this:
80–84% of P.C.R.-registered core cases ended within a year, compared with
22–29% of C.C. cases. Court number and designation are assumed to be known at
filing, but this has not been verified. All analysis is in
`notebooks/07_prediction_model.ipynb`.

### Feature ablation and tuning (2013–2014 CV only)

Every candidate uses **median-band decoding**: the earliest band whose
cumulative probability reaches 50%. The table shows mean CV results across the
three expanding-quarter folds.

| Candidate | Macro-F1 ↑ | Ordinal MAE ↓ | Long-delay PR-AUC ↑ | Precision@10% ↑ |
|---|---:|---:|---:|---:|
| Majority prior | 0.176 | 0.903 | 0.270 | 0.270 |
| District prior | 0.240 | 0.906 | 0.374 | 0.467 |
| District, month, year | 0.240 | 0.914 | 0.350 | 0.354 |
| + workload | 0.296 | 0.844 | 0.439 | 0.583 |
| + court + designation | 0.339 | 0.768 | 0.527 | 0.660 |
| **Selected: + court + designation + workload** | **0.356** | **0.749** | **0.535** | **0.690** |
| Reference only: + case type (leaky, not used) | 0.380 | 0.694 | 0.574 | 0.667 |

The HistGradientBoosting search tuned four hyperparameters:

- `learning_rate` ∈ {0.05, 0.1}
- `max_leaf_nodes` ∈ {15, 31, 63}
- `min_samples_leaf` ∈ {20, 100}
- `l2_regularization` ∈ {0, 1}

Other settings were fixed at 300 iterations with no class weighting. The
search ran 24 configurations × 3 folds = 72 fits in 253 seconds. The rule,
set in advance, was lowest mean CV ordinal MAE, with ties broken by macro-F1.
The selected settings are `learning_rate=0.1`, `max_leaf_nodes=31`,
`min_samples_leaf=100`, `l2_regularization=0`, giving CV ordinal MAE 0.740 and
macro-F1 0.366. The top five configurations lie within 0.007 MAE of each
other, so the choice is not sensitive. The notebook includes a validation
curve over `max_leaf_nodes` and an expanding-window learning curve
(`figures/phase10_validation_learning_curves.png`).

### Held-out results (fit 2013–2014)

| Cohort | Model | Accuracy | Within one band | Macro-F1 ↑ | Ordinal error ↓ | Long-delay PR-AUC ↑ | Precision@10% ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| 2015 validation | Prediction model | 0.411 | **0.712** | **0.257** | **0.995** | **0.413** | **0.563** |
| 2015 validation | District prior | **0.469** | 0.640 | 0.195 | 1.104 | 0.316 | 0.294 |
| 2016 test | Prediction model | 0.440 | **0.702** | **0.255** | **1.026** | **0.406** | 0.519 |
| 2016 test | District prior | **0.496** | 0.681 | 0.217 | 1.057 | 0.369 | **0.537** |

![Prediction model 2016 metrics](figures/phase10_test_metrics.png)

On 2016 the model beats the district prior and the original Random Forest
(macro-F1 0.223, ordinal error 1.342, PR-AUC 0.319, precision@10% 0.344) on
macro-F1, ordinal error, within-one-band accuracy, and long-delay PR-AUC. It
is slightly below the district prior on exact accuracy and precision@10%.
District-cluster bootstrap 95% intervals (1,000 replicates) for the model are:

- macro-F1: 0.215–0.270
- ordinal error: 0.857–1.290
- PR-AUC: 0.294–0.546
- precision@10%: 0.335–0.678

All of these overlap the district prior's intervals, so the improvement is
modest and not established with confidence.

**Per band (2016):**

| Band | Precision | Recall |
|---|---:|---:|
| 1 | 0.535 | 0.798 |
| 2 | 0.140 | 0.085 |
| 3 | 0.098 | 0.092 |
| 4 | 0.342 | 0.121 |

The model leans towards band 1. The largest error is 4,969 band-4 cases
predicted as band 1.

The long-delay threshold selected on 2015 (F1-optimal) flags almost every 2016
case: recall 0.985, precision 0.327. It is therefore **not** usable as an
alert rule, and the app does not use it.

![Prediction model confusion and calibration](figures/phase10_confusion_calibration.png)

**Interpretation.** On 2015, permutation importance measured as the increase
in ordinal MAE ranks the features:

1. court: +0.106
2. district filing workload: +0.026
3. district: +0.017
4. court workload: +0.004

Filing month, filing year, and designation contribute almost nothing. Courts
differ substantially in how quickly they dispose of s.138 cases. This is an
association, not a causal effect.

### Robustness

- **Temporal:** CV ordinal MAE 0.740 → 1.026 in 2016, and macro-F1 0.366 →
  0.255. A clear shift.
- **Geographic:** on six districts unseen in training (2015–2016, 11,154
  cases), the model matched the global prior (MAE 1.074 vs 1.074; PR-AUC
  0.310 vs 0.339). Its gains depend on having seen the court before.
- **Decided-only labels:** after removing cases without a valid decision date,
  2016 MAE was 0.557 vs 0.574 for the district prior, and PR-AUC 0.146 vs
  0.146. Part of the long-delay signal comes from assumed-pending cases.

### Use in the app

The app model is refit on all eligible 2013–2016 filings. It shows the
selected decoding, the alternate band when it differs, P(>2 years), an 80%
band range, the district average, and held-out accuracy. Filing activity ends
in December 2018 even though decision activity continues later. For later
filing dates, workload defaults to the final observed 12-month filing window
and can be overridden; these are historical proxies, not current estimates.
Monitoring follows Section 9: per release, recheck prevalence, ordinal MAE,
per-band recall, PR-AUC, calibration, the share of unseen courts, and workload
drift. The former Phase 10 metrics and filing-count files
(`reports/prediction_model_metrics.csv` and
`models/prediction_filing_counts.csv`) are retained as historical artifacts;
the current app uses `models/prediction_monthly_activity.csv` instead.
Additional Phase 10 evidence remains in `reports/phase10_*.csv`.

## 11. Accuracy improvements (Phase 11)

Phase 11 retains the four-band target and adds filing-time track records at
district and court level: previous-12-month decisions, pending s.138 caseload,
and a smoothed share of cases decided within one year. Activity in the filing
month or later is excluded. The 1-year rate uses only filing cohorts 13–24
months earlier; court rates are shrunk toward the district rate with 20
pseudo-cases, and district rates toward the overall rate from the same
observable cohorts. Case type remains excluded.

The pre-specified selection rule chooses the candidate with highest mean exact
accuracy across expanding-quarter CV on 2013–2015, provided its mean ordinal
MAE is no worse than the district prior's. Candidates within 0.002 accuracy
are ordered by macro-F1. The four validation quarters are 2014Q2, 2014Q4,
2015Q2 and 2015Q4. HistGradientBoosting, LightGBM and cumulative ordinal HGB
are compared under median and most-likely decoding; 2016 is secondary and
previously viewed.

The primary final test is the 6,847 eligible January–March 2017 filings,
scored once only after the selected configuration is frozen. The cohort is
seasonal and has a different band mix (1.9% band 3 and 28.3% band 4, versus
9.9% and 20.4% in the 2013–2016 core); follow-up ends at the inferred
29 February 2020 cutoff. The lockbox result is reported as observed, regardless
of whether it meets the project's target.

Forty configurations were logged across the three model families, under both
decoders, with 596 seconds of total configuration runtime. The frozen
LightGBM configuration is `learning_rate=0.1`, `num_leaves=31`,
`min_child_samples=50`, and `reg_lambda=0.0`, using most-likely decoding.
Across the four CV folds it achieved exact accuracy 0.551, macro-F1 0.338,
ordinal MAE 0.858, and band RMSE 1.399. The corresponding district-prior
means were 0.356, 0.215, 0.979, and 1.353. Thus the chosen model satisfied
the pre-specified CV MAE constraint while improving CV exact accuracy.
The historical district prior was less accurate than the pooled prior in all
four folds (0.298–0.415 versus 0.461–0.601). These priors use
median-band decoding of their training probabilities, so the pooled baseline
is not necessarily the single most frequent class. The result is consistent
with district-specific historical distributions being less representative
of later validation cohorts; the local prior should not be assumed to
outperform the pooled baseline.

The final tuning search covered only the full track-record feature set, so
feature-set choice was not part of the frozen selection. A separate
fixed-HistGradientBoosting, median-decoding ablation averaged 0.496 exact
accuracy with Phase 10 features and 0.483 with the full track-record features.
Because this ablation was diagnostic rather than part of model selection, it
does not establish that the additional features improve accuracy; the frozen
candidate was not changed after the lockbox was observed.

| Evaluation | Model | Accuracy | Within one band | Macro-F1 | Ordinal MAE | RMSE |
|---|---|---:|---:|---:|---:|---:|
| 2016 secondary, previously viewed | LightGBM | 0.493 | 0.692 | 0.269 | 1.021 | 1.568 |
| 2016 secondary, previously viewed | District prior | 0.487 | 0.676 | 0.170 | 1.078 | 1.641 |
| 2017 Q1 lockbox, n=6,847 | LightGBM | 0.523 | 0.669 | 0.270 | 1.095 | 1.706 |
| 2017 Q1 lockbox, n=6,847 | District prior | 0.536 | 0.698 | 0.178 | 1.048 | 1.667 |
| 2017 Q1 lockbox, n=6,847 | Majority prior | 0.534 | 0.697 | 0.174 | 1.052 | 1.671 |

The model's 95% district-cluster bootstrap interval for lockbox accuracy is
0.451–0.577; the district-prior interval is 0.473–0.577. For ordinal MAE,
the model's interval is 0.895–1.354 and the district prior's is 0.884–1.269.
The model therefore exceeds 50% exact accuracy, but its point accuracy is
1.24 percentage points below the district prior and 1.08 points below the
majority prior; its ordinal MAE and RMSE are also worse than both. Macro-F1
(0.270 vs 0.178 for the district prior), long-delay PR-AUC (0.356 vs 0.349),
and precision@10% (0.428 vs 0.365) are higher, but do not reverse the primary
result. The bootstrap intervals overlap, so the observed point differences
should not be interpreted as conclusive evidence of superiority or inferiority.

Aggregating the four-band probabilities gives 0.506 accuracy for the 3-band
view (district prior 0.522) and 0.563 for the binary view (district prior
0.511). These coarser targets are secondary and do not replace the four-band
result. The selected configuration, tuning evidence, held-out metrics, and
merged-band results are recorded in `reports/phase11_selected_config.json`
and `reports/phase11_*.csv`; the executed analysis is
`notebooks/08_accuracy_improvements.ipynb`. Phase 10 results in Section 10
remain unchanged.

Supplementary diagnostics were generated without evaluating the 2017
lockbox again. The pooled 2013–2015 out-of-fold predictions (n=25,130) had
accuracy 0.551, macro-F1 0.340, ordinal MAE 0.858 and band RMSE 1.399. The
previously viewed 2016 cohort (n=36,801) had accuracy 0.493, macro-F1 0.269,
ordinal MAE 1.021 and RMSE 1.568. Per-band confusion counts and calibration,
2016 error slices, permutation importance, and learning/validation curves
are saved under `reports/phase11_*` and `reports/figures/phase11_*`.

Two additional robustness checks use non-lockbox data and compare the model
with district and overall-majority priors trained on the same rows. On a
random 20% held-out-district split of 2013–2015 (n=9,400 across six districts),
the model, district prior, and pooled prior all achieved 0.535 accuracy. The
district prior falls back to the training-set overall distribution for these
unseen districts. On this split, ordinal MAE was 0.920 for the model and
0.919 for both priors. Training only on 2013–2015 cases with an observed
decision and evaluating only decided 2016 cases yielded accuracy 0.613 for
the model, 0.617 for the district prior, and 0.637 for the pooled prior
(n=27,971); ordinal MAE was 0.530, 0.477, and 0.483, respectively. These
priors use median-band decoding and are trained on the same decided-only
training rows. This is a selected, decided-case population and should not be
compared directly with the full 2016 cohort. The diagnostics script is
`scripts/phase11_diagnostics.py`; run it independently, not by repeating the
one-time lockbox cell.

## 12. Reproducibility and artifacts

The notebooks are saved with all code cells executed and no recorded cell
errors. The analysis uses fixed random seeds where stochastic procedures are
involved. Reusable split, feature, metric, baseline, and label logic is in
`src/delay_band/`; the label rules have focused boundary tests. Run tests with
`python -m pytest` from the repository root.

Primary analysis notebooks:

- `notebooks/01_eda.ipynb` through `notebooks/06_robustness_ethics_recommendation.ipynb`
- `notebooks/07_prediction_model.ipynb` (prediction model, Section 10)
- `notebooks/08_accuracy_improvements.ipynb` (Phase 11)
- `notebooks/exploratory_binary_long_delay.ipynb` (supplementary)

Detailed CSV evidence is under `reports/` (Phase 3–6 metrics, confusion,
calibration, errors, and robustness). Refit both current app models together
with `python scripts/train_joint_models.py`; it does not recompute or rescore
the 2017 Q1 lockbox. Do not rerun notebook 08's lockbox cell. The prediction
logic and no-leakage activity rule are tested in `tests/test_prediction.py`.

## 13. Joint post-lockbox modeling update (exploratory)

The two tasks now use one shared eligible, valid 2013–2016 s.138 cohort and the
same filing-time feature builder in `src/shared_features.py`. The cohort helper
drops M.V.C., G&W.C., O.S., Ex., Crl.A., Crl.Misc., CR, and CMC case types
including spelling variants. The disposal target additionally excludes
pending/no-disposition rows and the 17 rare labels in the original dataset
audit; the delay target retains
eligible pending cases as its longest-delay band. Case type is excluded from
both tasks because P.C.R. cases may be re-registered as C.C. after cognizance.

Both feature matrices contain district, court, court designation, filing
month/year, and the same month-strict district/court filing, decision, pending
caseload, and one-year disposal-rate history. Decision dates, purpose,
hearing/listing dates, outcome labels, identifiers, and case type are forbidden
inputs. Track-record features only count events dated before the filing month.

The primary disposal target is five pre-specified groups: Verdict, Settled,
Ended early, Moved elsewhere, and Other. The 15 previously modelled labels are
retained as a secondary detail view. Primary group and detailed probabilities,
as well as delay probabilities, are isotonic calibrated within each outer CV
training set using three chronological `TimeSeriesSplit` folds. Selection uses
the fixed rule **highest mean
expanding-quarter CV macro F1**, with candidate-name tie-breaks. Both tasks use
the same expanding-quarter folds within 2013–2015, district-prior and
majority-prior baselines, per-class recall, calibration tables, and
district-cluster bootstrap intervals. Paired out-of-fold predictions check
whether Ended early aligns with a <=1-year delay and Verdict with a >2-year
delay; the report also records the share of those predictions that disagree
with those directional expectations.

The prior 2016 attempt status is unknown, so the current trainer uses CV-only
selection and refits the app bundle without scoring 2016. The 2017 Q1 lockbox
labels are not used for fitting, evaluation, or scoring. These are
exploratory post-lockbox changes, not a new delay-model headline or an
independent later test. The earlier lockbox result remains unchanged: the original model trailed
the district prior on exact accuracy (0.523 vs 0.536) and ordinal MAE (1.095 vs
1.048).

The original joint CV results and selection were invalid because pending and
rare outcomes were mapped to Other. They are archived under
`reports/joint_modeling/superseded_pending_target/` and must not be used as
evidence. The corrected target and selection rule were fixed before the new
CV run, but this remains exploratory post-results work. The previous
case-type model's 0.458 accuracy was measured on 2016, so cohort, input, and
evaluation-period changes prevent a direct comparison or causal attribution.
The corrected delay selection uses macro F1 and median decoding, unlike the
previous Phase 11 rule; ordinal quality is reported separately.
Corrected pooled CV five-group disposal accuracy is 0.488 and macro F1 is
0.244, versus 0.474 and 0.254 for the district prior. Detailed-label accuracy
is 0.279 and macro F1 is 0.146. The selected delay model's pooled accuracy is
0.450 and macro F1 is 0.261; the majority prior's accuracy is 0.457. Of
predicted Ended early cases, 65.3% are predicted to take at most one year;
Verdict and combined disagreement results are suppressed for small cells.
The interrupted joint 2016 run produced no saved report and whether it began
scoring is unknown. The joint model was not rescored on 2016; the app models
were refit using 2013–2016, not evaluated on those training rows.

Generated evidence is under `reports/joint_modeling/`: fold scores,
selected out-of-fold scores, per-class recall,
calibration curves, district-bootstrap intervals, and cross-task consistency.
Both legacy training entry points delegate to the joint trainer so the app
models cannot be intentionally refit independently. The single
`models/joint/model_metadata.json` manifest identifies the shared cohort,
features, selection rule, task labels, and app artifact versions. App delay output leads with its merged
three-band probabilities and >2-year probability; the detailed four-band view
remains secondary. The app retains the appropriate-use restrictions and the
dataset's CC BY-NC-SA 4.0 licence.

## 14. Early-stage landmark experiment

**Exploratory, CV-only; 2016/2017 not scored.** This experiment asks whether
information available 90 days after filing improves estimates for cases that
are still pending then. The identical 2013–2015 expanding-quarter folds
compare five predictors: A, filing-time features; B, A plus first-listing
timing observed by the landmark; C, B plus court/district workload recomputed
at the landmark; and district-prior and majority-prior baselines.

The pending cohort excludes cases with a valid decision on or before the
landmark. A listing after the landmark is encoded as not yet listed, while a
listing dated before filing remains missing. Workload features include only
calendar months strictly before the landmark month. Last/next listing dates,
current purpose, disposal/decision fields, delay targets and case type are
excluded. The 2016 cohort and 2017 Q1 lockbox are neither evaluated nor scored.
The C delay result clears the mode gate: its pooled macro-F1 improvement is
2.7 points and it beats A in 8 of 9 folds. The app therefore offers an
optional early-stage **delay-only** mode, with filing-time as the default.
Disposal stays filing-time because its gain is smaller and less consistent.

The 90-day pending cohort contains 53,920 of 66,655 eligible 2013–2015 filings
(80.9%). Across the nine expanding-quarter folds, there are 43,694 pooled
delay predictions and 38,179 disposal predictions. The delay table uses the
app's median decoder; the CSV also contains argmax results.

| Delay model | Accuracy | Macro-F1 | Within one band | Ordinal MAE | Recall <=1y | Recall 1–2y | Recall 2–3y | Recall >3y |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: filing time | 0.319 | 0.319 | 0.725 | 1.013 | 0.232 | 0.416 | 0.525 | 0.256 |
| B: plus first listing | 0.347 | 0.343 | 0.752 | 0.951 | 0.312 | 0.402 | 0.485 | 0.275 |
| C: plus landmark workload | 0.351 | 0.346 | 0.751 | 0.950 | 0.320 | 0.410 | 0.517 | 0.252 |
| District prior | 0.264 | 0.186 | 0.741 | 1.032 | 0.219 | 0.745 | 0.033 | 0.029 |
| Majority prior | 0.221 | 0.090 | 0.765 | 1.014 | 0.000 | 1.000 | 0.000 | 0.000 |

| Disposal model | Accuracy | Macro-F1 | Recall Verdict | Recall Settled | Recall Ended early | Recall Moved elsewhere | Recall Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: filing time | 0.435 | 0.387 | 0.179 | 0.315 | 0.385 | 0.610 | 0.570 |
| B: plus first listing | 0.436 | 0.387 | 0.233 | 0.303 | 0.456 | 0.460 | 0.589 |
| C: plus landmark workload | 0.448 | 0.398 | 0.245 | 0.297 | 0.472 | 0.477 | 0.607 |
| District prior | 0.443 | 0.259 | 0.000 | 0.048 | 0.830 | 0.136 | 0.425 |
| Majority prior | 0.419 | 0.118 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |

Delay C beats A by 3.2 accuracy points and 2.7 macro-F1 points; its
macro-F1 is higher in 8 of 9 folds (B is higher in 7 of 9). C's disposal
gain is smaller: 1.3 accuracy points and 1.1 macro-F1 points over A.
In the app, the selected C delay model has pooled accuracy/macro-F1 of
0.351/0.346, compared with 0.221/0.090 for the majority prior. The mode
requires the user to confirm the case is pending at day 90 and optionally
enter the first hearing date; the disposal prediction remains a filing-time
estimate.
Fold-level metrics are saved in
`reports/landmark/landmark_90d_cv_folds.csv`; pooled scores and both delay
decoders are in `reports/landmark/landmark_90d_cv_comparison.csv`.

## References

1. Development Data Lab, [Judicial Data](https://www.devdatalab.org/judicial-data),
   data derived from eCourts; CC BY-NC-SA 4.0.
2. Ash, Asher, Bhowmick, Bhupatiraju, Chen, Devi, Goessmann, Novosad, and
   Siddiqi (2025), “In-Group Bias in the Indian Judiciary: Evidence from
   5 Million Criminal Cases,” *Review of Economics and Statistics*,
   [doi:10.1162/rest_a_01569](https://doi.org/10.1162/rest_a_01569).
3. UX25CS635A Supervised Machine Learning – Classification, project
   guidelines and sample problem statements, supplied course PDFs in `docs/`.

## Appendix: App backup screenshots

Static screenshots of the local app, kept as a backup for the live demo.

![Prediction form](screenshots/dashboard_overview.png)

![Prediction result beside the district average](screenshots/prediction_result.png)

![Aggregate chart and evaluation evidence](screenshots/dashboard_chart.png)
