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
classroom and exploratory use only.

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

**Recommendation:** do not deploy the model for individual case scoring,
ranking, triage, delay estimates, resource allocation, or decisions affecting
people. If retained, use the app only for classroom demonstration and
exploratory aggregate research with visible uncertainty and disclosure
thresholds.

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
ranked exports. The optional demo uses only synthetic combinations of
historical district, month, and year, compares model scores to the district
prior, rejects unsupported years, and clearly warns that it is not a case
prediction.

If future research is approved, require a new, later filing cohort with
complete 1,095-day follow-up before making a new test claim. Recheck
eligibility, label quality, district support, prevalence, per-band recall,
calibration, ranking metrics, and feature availability. Human review and a
documented use policy would still be required.

## 10. Reproducibility and artifacts

The notebooks are saved with all code cells executed and no recorded cell
errors. The analysis uses fixed random seeds where stochastic procedures are
involved. Reusable split, feature, metric, baseline, and label logic is in
`src/delay_band/`; the label rules have focused boundary tests. Run tests with
`python -m pytest` after installing the project as described in the root
README.

Primary analysis notebooks:

- `notebooks/01_eda.ipynb` through `notebooks/06_robustness_ethics_recommendation.ipynb`
- `notebooks/exploratory_binary_long_delay.ipynb` (supplementary)

Detailed CSV evidence is under `reports/` (Phase 3–6 metrics, confusion,
calibration, errors, and robustness). The project plan records remaining
submission work.

## References

1. Development Data Lab, [Judicial Data](https://www.devdatalab.org/judicial-data),
   data derived from eCourts; CC BY-NC-SA 4.0.
2. Ash, Asher, Bhowmick, Bhupatiraju, Chen, Devi, Goessmann, Novosad, and
   Siddiqi (2025), “In-Group Bias in the Indian Judiciary: Evidence from
   5 Million Criminal Cases,” *Review of Economics and Statistics*,
   [doi:10.1162/rest_a_01569](https://doi.org/10.1162/rest_a_01569).
3. UX25CS635A Supervised Machine Learning – Classification, project
   guidelines and sample problem statements, supplied course PDFs in `docs/`.

## Appendix: Dashboard backup screenshots

These are static screenshots of the local aggregate app, captured for the
presentation backup. Model scores in the optional demo are synthetic
historical illustrations, not individual-case predictions.

![Dashboard overview](screenshots/dashboard_overview.png)

![Aggregate chart and evaluation evidence](screenshots/dashboard_chart.png)

![Historical demo scores beside the district prior](screenshots/historical_demo.png)
