# Case-Delay Prediction: Project Scope, Data and Feasibility

## Verdict

**Case-delay prediction is a realistic supervised ML classification project, and the data pilot passed.** The selected scope is **cheque dishonour (NI Act s.138) cases in Karnataka district courts**, using the Development Data Lab (DDL) dataset derived from eCourts. The data has been downloaded and inspected (section 9): 123,709 eligible s.138 cases, with all four delay bands well populated. The project is more meaningful than simply reading a case-type label because it estimates a future event from information available at filing.

The question is: **How long is a newly filed cheque-dishonour case likely to take to be disposed of, expressed as a delay band?** (up to 1 year, 1-2 years, 2-3 years, over 3 years). The simpler question "will it remain pending beyond two years?" is obtained by merging the bands and is reported as a secondary view.

This is an educational prediction for evaluating whether historical patterns can support court-planning research. It must not be used to prioritize or disadvantage individual litigants, predict guilt, promise a disposal date, or replace judicial judgment.

## 1. Historical data availability

| Source | What was verified | Limitation |
|---|---|---|
| [eCourts Services: Case Status](https://services.ecourts.gov.in/ecourtindia_v6/casestatus/index) | The official portal supports searches for pending and disposed cases and access to individual case histories. | Searches use CAPTCHA. An official bulk case-level download or API was **not verified**. Do not bypass access controls. |
| [National Judicial Data Grid (NJDG)](https://njdg.ecourts.gov.in/) | The official dashboard reports aggregate pending cases, age bands, institution, and disposal. | Aggregate dashboard counts do not supply individual case-level rows and labels for this project. |
| [Development Data Lab: Judicial Data](https://www.devdatalab.org/judicial-data) | The research organization describes approximately **81 million lower-court case records from 2010-2018**, obtained from the Indian eCourts platform. **Used in this project:** the cases, acts_sections and keys files were downloaded and inspected (section 9). | This is a **third-party publication of official-source data**, not a direct official judiciary download. |
| [Development Data Lab: All Cases Metadata](https://docs.google.com/spreadsheets/d/e/2PACX-1vSkFghNxGjLxIAsjvUPkW8IV2AF1vf2KOQV93vMhB0TD3CBT13gah1LczI8W0d3Eom1zPcroBuPQ-uy/pub?output=csv) | The metadata describes case-level observations filed during 2010-2018 and yearly files. | Confirmed by the pilot, with the data-quality caveats in section 9. |

Development Data Lab describes filing, registration, hearing, and decision dates in the underlying eCourts information and states that its public data is anonymized. Its dataset page lists a **CC BY-NC-SA 4.0** license for non-commercial use; the derived file in `data/` is shared under the same licence with attribution (see [data/README.md](../data/README.md)).

**Important distinction:** If the requirement is data downloaded **directly from an official judiciary website**, feasibility remains uncertain. A public research dataset derived from official eCourts records is used here; confirm with the instructor that this is acceptable.

**Verified by the pilot:** the file format (CSV), usable fields, observation cutoff (inferred as about 29 Feb 2020), missing values, pending-case coverage and class balance. A deterministic random review of 50 flagged cases found 50/50 visibly supported by decoded act/section text (100% observed precision in this sample). **Still unverified:** the meaning of a missing decision date (assumed to be a pending case), the regex's false-negative rate/recall, and DDL's own documentation of the cutoff.

## 2. Proposed project

### Title

**Predicting the Delay Band of Newly Filed Cheque-Dishonour (NI Act s.138) Cases in Karnataka**

The core task is **multi-class ordinal classification of the delay band at filing**. [Section 4](#4-scope-and-extensions) adds ranking of long-delay cases under a review-capacity limit, and [section 5](#5-streamlit-demo-app) describes a Streamlit demo.

### Intended user and decision

A court-planning researcher examines historical, aggregate patterns and investigates which districts and court types may need further administrative study. Predictions are research estimates, not decisions about individual cases.

### Illustrative input and output

The following is fictional; it is not a real case or an actual model prediction.

| Input available at filing | Example |
|---|---|
| District | A selected Karnataka district |
| Court and case type | A magistrate court, case type `c.c.` |
| Filing year and month | March 2015 |

**Illustrative output:** `Most likely band: 1-2 years` with a probability for each band (for example 35% / 40% / 10% / 15%)

Only use fields present in the data file and verifiably available at filing. For example, a court or judge designation should be used only if it was known at the chosen prediction time (to be checked in EDA for `court_no` and `judge_position`). Do not use personal names, inferred gender or religion, or fields selected merely because they are available in a retrospective record.

### Target definition

The label is the **delay band**: the time from filing to disposal, in ordered bands. These starting bands are frozen unless EDA on the **training period only** shows a band is too small:

| Band | Time from filing to disposal |
|---|---|
| 1 | Up to 365 days |
| 2 | 366-730 days |
| 3 | 731-1095 days |
| 4 | More than 1095 days (open-ended) |

Merge bands rather than invent new ones if needed. Eligibility and labeling rules, as implemented in `scripts/build_labels.py`:

- **Eligible:** only cases filed at least 1095 days before the observation cutoff (inferred as 29 Feb 2020), with a valid decision date or none. This lets every band, including the open-ended top band, be verified.
- **Band 1-3:** decided within the stated window.
- **Band 4:** decided after 1095 days, or no valid decision date (**assumed still pending**; see the caveat below).
- **Excluded (ineligible):** filed too recently for the full window, or the decision date is invalid (before filing or after the cutoff). The counts are in section 9.
- **Why not days:** a case's exact duration is unknown while it is pending (censoring). Training only on disposed cases would favour fast cases and underestimate delay, so pending cases with sufficient follow-up are included.
- **Derived binary view:** bands 1-2 versus bands 3-4 give "pending beyond two years", which is reported as a secondary result and used for top-k ranking.

**Caveat:** a missing decision date is **not automatically proof that a case remained pending**; it could also be a data gap. About 61% of eligible band-4 s.138 cases have no decision date, so run a sensitivity check without them.

Filing and decision dates are used to construct labels and splits. A future decision date, disposal outcome, later hearings, `purpose_name`, `disp_name`, listing dates, and other post-filing information must **not** be input features.

## 3. How the model could be practically useful

These are **plausible research and planning uses, not demonstrated benefits**. Each depends on the model beating simple baselines on unseen later-period cases, which has not been tested. A model built only from filing-time fields (district, court, case type, filing period) may turn out to be weak; report that honestly if so.

| Use | Who | How the prediction helps | Caution |
|---|---|---|---|
| **Aggregate workload planning** | Court-planning researcher or administrator | Estimate what share of *incoming* cheque-dishonour filings in each district and court is likely to stay pending beyond two years, to inform where extra judge time, staff or special benches might be studied. | Use aggregated results, not single predictions. |
| **Case-flow review prioritization (top-k)** | Registry or case-management office | With limited review capacity (for example, the riskiest 10% of new filings), rank filings so administrative attention, such as early service-of-notice follow-up or date scheduling, goes where delay is most likely. | Administrative follow-up only. Must never change how a litigant is treated or the merits of a case. |
| **Expected-versus-observed benchmarking** | Researcher | Compare a district's actual long-pending share with the share expected for its mix of courts and filing years, to find districts that merit closer study. | A gap is a prompt for investigation, not proof of poor performance; unobserved factors confound it. |
| **Backlog forecasting inputs** | Planner | Combine predicted long-pending shares with expected filing volumes to project the future pending stock under stated assumptions. | Assumes stable conditions; the data covers 2010-2018. |
| **Drift monitoring** | Model owner | Track whether predicted and actual delay shares diverge across years or districts, and trigger retraining. | Needs ongoing labeled data. |

**Not valid uses:** telling a litigant when their case will end, deprioritizing any person's case, assessing individual judges or lawyers, or predicting outcomes or guilt.

**Why this is more useful than hearing-load or case-category classification:** it targets a recognised planning problem (delay), uses fields that exist in the public data, and yields a ranked list that someone could act on within a capacity limit.

## 4. Scope and extensions

### Case-type scope

The study is restricted to **one case type: cheque dishonour (NI Act s.138) in Karnataka**. The model is trained only on this category; the others are used only as out-of-scope robustness tests. A narrow scope gives more consistent features and results that are easier to interpret. The case-type choice was made after the pilot showed enough cases in every band; it was not tuned on test-period results.

| Role | Category | How identified | Notes |
|---|---|---|---|
| **Main scope** (selected) | Cheque dishonour, NI Act s.138 | Act and section text (regex) | The only category the model is trained and tuned on. 123,709 eligible Karnataka cases. |
| **Robustness test only** | IPC s.302; IPC s.498A | Act and section text (regex) | Not trained on. Used to test whether a model trained on s.138 transfers (train on s.138, test on these). Both are small (about 5,000 eligible cases each), and s.498A is sensitive, so report aggregates only. |

Other categories considered (civil property, motor accident claims, matrimonial, execution, sexual offences) are listed in the [topic analysis](Indian_Judiciary_ML_Project_Topics.md) and are out of scope.

### Core (the version to build first)

1. **Delay-band classifier:** predict the band at filing time for **NI s.138 cases in Karnataka**, using 2013-2016 filings as the core period. Compare nominal multi-class classifiers with at least one ordinal-aware approach (for example a cumulative or "is the case beyond band k?" set of binary classifiers).
2. **Top-k "stuck-case" ranking:** from the predicted band probabilities, rank filings by the probability of being in the long-delay bands (bands 3-4) and report **precision@k and recall@k** at fixed review capacities (for example 5%, 10%, 20%), plus PR-AUC and a threshold-specific confusion matrix for the derived binary view. Compare with a historical-rate baseline ranking.
3. **Generalization tests:** a later-period holdout (temporal shift); a held-out-district test, training on some Karnataka districts and testing on others (keep each district entirely on one side); and an out-of-scope transfer check, training on s.138 and testing on s.302 and s.498A (expect weaker results).

### Extensions (only after the core works)

| Extension | Target or addition | Condition |
|---|---|---|
| **Time-to-disposal modelling** (beyond bands) | Regression or survival-style estimate of days, which handles pending (censored) cases correctly; not classification, so use only if the instructor accepts it | Reliable observation-cutoff dates. |
| **Fast-disposal view** | A separate "disposed within 90 days" target | Enough early disposals; the label is valid only with sufficient follow-up. |
| **Other case types or states** | Repeat the pipeline for another category or state | Verified category identification and enough cases per band. |
| **Text additions** | Orders or judgment text, and later Hindi-English text | A separately verified labeled text source. |

### Not in scope

Judgment-outcome prediction and crime-related prediction are ethically sensitive and highly leakage-prone. **Hearing-load prediction** is infeasible with this data: the DDL files are one row per case, with no hearing-level table or hearing count.

## 5. Streamlit demo app

The app's **main purpose is to take a case's filing-time details as input and show the classified delay band.** It is a **single page in a single file**: input and result at the top, supporting evidence below. The assessed work remains the notebook, experiments and analysis. Keep the model pipeline separate from the UI: the notebook or a training script saves a fitted scikit-learn pipeline, and the app only loads and applies it.

| Section (top to bottom) | Contents |
|---|---|
| **Input panel** | A form for the filing-time fields used by the model (district, court, case type, filing month and year) and a Predict button. |
| **Result** | The predicted delay band as a headline, a horizontal **probability bar chart** for the four bands, and a plain sentence (for example "most likely 1-2 years; about X% chance of more than 2 years"), labelled "research estimate". It must show a range of bands, not a promised date. |
| **Context chart** | The **observed** band distribution of past cases with the same district and case type, with the case count, so the prediction can be compared with history. Flag it when the count is small. |
| **How reliable is this?** (tabs or expanders) | Baseline versus model metrics, band confusion matrix heatmap, feature-importance chart, and the later-period, held-out-district and transfer results. |
| **Footer notice** | Intended use, the 2010-2018 data age, the invalid uses listed in section 3, and the need for human review. |
| **Optional extra** | Batch CSV upload with a downloadable list ranked by long-delay probability. Build only if time allows. |

Design rules: use only features available at filing; never show or accept litigant names; do not display individual-case "predictions" as determinations; validate inputs; and avoid storing inputs. The app should be runnable from the README with a documented command.

## 6. Why use ML?

Compare ML against simple alternatives rather than assuming it is better:

1. A majority-band baseline.
2. A transparent historical-rate or rule-based baseline (for example the most common band for each district and court, using only outcomes known before each prediction date).
3. At least three classifiers, such as Logistic Regression, Random Forest, and Gradient Boosting, plus an ordinal-aware variant.

ML may capture combinations of filing-time factors that simple rules miss. If the simple baseline performs as well as or better than ML on unseen cases, that is a valid and useful finding.

## 7. Proposed evaluation and leakage controls

- **Data and period:** use `data/ni138_karnataka.csv`, eligible rows only, 2013-2016 filings (103,833 cases).
- **Proposed chronological split** (confirm in EDA): train on 2013-2014 filings, validate on 2015, test on 2016. Training labels must have been observable before the validation or test prediction dates, which the 1095-day eligibility rule ensures for these years against the 2020 cutoff.
- Keep duplicate and connected case records together where they can be identified. Fit preprocessing and any resampling within training folds only.
- Report **macro-F1, per-band precision and recall, and a band confusion matrix**, plus an ordinal error such as mean absolute band distance (predicting band 3 for a band-4 case is a smaller error than predicting band 1). For the derived binary view and top-k ranking, report PR-AUC, precision@k, recall@k and a threshold-specific confusion matrix. Examine calibration of the band probabilities, and select any threshold on validation data, not the final test set.
- Tune at least three meaningful hyperparameters and record the search space, validation method, evaluation budget, best settings, and runtime.
- Examine errors and performance across Karnataka districts, court types and filing periods. Test temporal shift (later-period holdout) and geographic shift (held-out districts).
- Document selection bias, missing dates, the pending assumption, the approximate s.138 identification, historical coverage, and the age of the 2010-2018 data. Historical performance does not establish present-day reliability.

## 8. Fit with the project guidelines

The [mini-project guidelines](../GL_project_guidelines_batch2%20(1).pdf) describe an individual supervised classification project and allow a new problem statement. The [sample problem statements](../25_Advanced_ML_Project_Problem_Statements%20(1).pdf) specify a baseline, at least three suitable approaches, hyperparameter tuning, meaningful metrics, interpretation, robustness, ethics, and reproducible deliverables.

This topic can **potentially address all 100% of the assessment rubric** now that the data pilot has passed, provided the work below is completed. This is potential coverage, **not an assessed grade or a claim that the project is already compliant**.

| Assessment component | Weight | Required project evidence |
|---|---:|---|
| Problem formulation, intended user and dataset understanding | 10% | Define the prediction point, target, researcher, source, limitations, and dataset. |
| Data preparation, EDA and leakage-safe experimental design | 15% | Audit dates, status, missing data, band balance, duplicates, follow-up, and temporal splits. |
| Baseline and comparative model development | 20% | Compare a simple baseline and at least three suitable classifiers, including an ordinal-aware variant. |
| Hyperparameter tuning and validation strategy | 15% | Tune at least three meaningful parameters and document the search and validation. |
| Evaluation, visualizations, error analysis and interpretation | 20% | Report appropriate classification metrics, confusion matrix, errors, and feature interpretation. |
| Robustness, ethics, limitations and practical recommendation | 10% | Evaluate shift and discuss privacy, bias, historical coverage, and appropriate use. |
| Code quality, reproducibility, report and presentation | 10% | Submit the executed notebook, reproducible pipeline, README, report, and presentation/demo. |
| **Total** | **100%** | **Actual marks depend on the completed and assessed work.** |

The guidelines list **12 December 2026** as the original submission and demonstration date. The instructor has confirmed a revised deadline of **this weekend** (reported 15 December 2026; exact cutoff time not recorded) and accepted the DDL eCourts-derived dataset. The dataset's CC BY-NC-SA 4.0 terms still apply.

## 9. Pilot findings (Karnataka, from the downloaded DDL files)

The processing steps are documented in [data/README.md](../data/README.md). The scripts are in [scripts/](../scripts): [check_state_codes.py](../scripts/check_state_codes.py), [extract_karnataka.py](../scripts/extract_karnataka.py), [extract_karnataka_acts.py](../scripts/extract_karnataka_acts.py), [build_labels.py](../scripts/build_labels.py) and [export_ni138.py](../scripts/export_ni138.py). The yearly files are CSV, not Stata.

| Check | Finding |
|---|---|
| **Karnataka identification** | `state_code` = `03` (CNR prefix `KA` in `cino`). **8,125,126** Karnataka cases for 2010-2018, in **30 districts**; about 0.5M (2010) to 1.1M (2018) per filing year. No duplicate `ddl_case_id`. |
| **Fields** | Filing date, decision date, first, last and next listing dates, district, court number, `judge_position`, and numeric `type_name`, `purpose_name`, `disp_name`. Act and section are in a separate `acts_sections` file. No per-hearing table, so **hearing-load prediction is infeasible**. |
| **Pending cases included?** | Yes. The share without a decision date rises with recency (about 4% for 2010 filings, 13% for 2015, 40% for 2018), consistent with pending cases being in the data. A missing decision date is still not proof of pending status; treat it as pending only where the cutoff allows. |
| **Observation cutoff** | Decisions run to about **February 2020** and drop sharply in March 2020 (COVID), so the effective cutoff is roughly early 2020. Filings through about **2016** can then be observed for the full 1095 days. This is an inference; confirm in the paper's data section. |
| **Data quality** | About 27,000 Karnataka decision dates in the first pass were corrupt (before filing, or years like 5015), and the filing-to-decision gap has extreme values. These are handled by explicit cleaning rules (invalid dates make a case ineligible). |

### Case-type results

Eligible means the full 1095-day window was observed before the cutoff of about 29 Feb 2020. Act and section are free text (for example `U/S 138 of N.I Act`), so categories are found with regexes and are **approximate**: some cases will be missed or misassigned. The yearly `type_name` key is year-specific and must be joined on year and code. About 33,700 cases with impossible decision dates (before filing or after the cutoff) were excluded as ineligible.

| Category | Eligible cases | Up to 1y | 1-2y | 2-3y | Over 3y | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **NI s.138** | 123,709 | 48.2% | 19.6% | 10.2% | 22.0% | **Good main scope.** Large, all four bands well populated, all 30 districts present (Bengaluru about 30k; the smallest district only 31 cases). |
| IPC s.302 | 4,928 | 61.0% | 9.8% | 5.9% | 23.2% | Small; bands 2-3 have under 500 cases. Use as comparison only, or merge bands. |
| IPC s.498A | 5,381 | 46.6% | 12.2% | 7.3% | 33.9% | Small; same caution. Sensitive, so report aggregates only. |
| All other cases | 5,953,625 | 59.5% | 13.7% | 7.7% | 19.1% | Broader comparison group. |

Notes and caveats:
- **Filing years are uneven.** NI s.138 eligible cases per filing year: about 4,000 (2010), 3,600 (2011), 5,500 (2012), 15,600 (2013), 25,700 (2014 and 2015), 36,800 (2016), 6,800 (2017, partial window). The early years are thin and may reflect eCourts coverage and not true filings, so the data may suit 2013-2016 best.
- **Band 4 is mostly pending cases** (61% of s.138 band-4 cases have no decision date). This relies on assuming a missing decision date means still pending at the cutoff, which is not verified. Run a sensitivity check without them.
- **s.138 flag spot-check:** 50 randomly sampled flagged rows were checked against decoded act/section text from the local full CSV; all 50 visibly supported the label. This estimates precision only within the flagged sample and does not check missed s.138 cases.
- **Band mix shifts across years** (for s.138, band 1 rises from about 25% in 2010 to about 50% in 2013), so a later-period holdout will show distribution shift.
- `type_name` decodes to court-case types such as C.C. and P.C.R. for s.138 cases, which suits a filing-time feature. Whether `purpose_name` is filing-time is doubtful (it is the last listed purpose), so exclude it.

**Decision:** the project scope is **NI s.138 in Karnataka only**, with 2013-2016 filings as the core period. s.302, s.498A and "all other cases" are used only for out-of-scope transfer tests, not for training.

Not features: party and advocate gender columns are dropped at extraction, and `cino`, `ddl_case_id`, the decision date, `disp_name`, `purpose_name` and listing dates after filing are not allowed as inputs (post-filing information).

## 10. Next step

1. If raw DDL data remains available, sample non-flagged Karnataka cases to assess possible s.138 false negatives; also check the observation cutoff and missing-decision interpretation against DDL documentation.
2. Build the baselines (majority band, most common band per district and court type) and classifiers using the leakage-safe chronological design and held-out-district test.
3. Build the Streamlit demo after the model is saved.

The data pilot **passed** for NI s.138 in Karnataka; the caveats in section 9 (approximate s.138 flag, pending assumption, inferred cutoff) must be carried into the report.
