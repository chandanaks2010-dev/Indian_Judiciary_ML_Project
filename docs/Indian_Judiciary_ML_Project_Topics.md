# Indian Judiciary ML Project: Combined Topic Analysis

## Project requirements

The [mini-project guidelines](../GL_project_guidelines_batch2%20(1).pdf) describe an **individual supervised classification project** and allow a new, student-proposed problem. The [sample problem statements](../25_Advanced_ML_Project_Problem_Statements%20(1).pdf) ask for a documented dataset, a simple baseline, at least three suitable approaches, tuning of at least three meaningful hyperparameters, evaluation, error analysis, interpretation, robustness testing, and reproducible submissions.

The guidelines list **12 December 2026** as the original submission and demonstration date. The instructor has confirmed a revised deadline of **this weekend** (reported 15 December 2026; exact cutoff time not recorded) and accepted the DDL eCourts-derived dataset. The dataset's CC BY-NC-SA 4.0 terms still apply.

## Why consider classification and ML?

The course guidelines identify the project as supervised machine learning for **classification**. Classification means assigning an input to one of a defined set of categories. It can describe either an existing document or a future event:

| Problem | Prediction time and input | Predicted class | What it means |
|---|---|---|---|
| Judgment subject classification | After publication: judgment text | `Service law` or `Tax law` | Organizes an existing document; it does **not** predict a court decision. |
| Case-delay prediction | At filing: only verified filing-time fields | A delay band such as `Under 1 year`, `1-2 years`, `2-3 years` or `Over 3 years` | Predicts which ordered time band a future disposal will fall in, within a defined follow-up window. |

**Classification does not automatically require ML.** If the answer is already present in the input, such as a `Criminal Appeal` heading, simple code can read it. Keyword rules can also be effective where labels are not explicit. ML may help with varied wording or combinations of factors, but its value must be demonstrated, not assumed.

For any chosen topic, compare a simple rule, historical-rate, or majority-class baseline against at least three appropriate ML approaches on the same unseen test data. Remove direct target clues and future information. If simple rules perform equally well or better, report that honestly; model comparison is still useful for the course.

## Combined comparison: original and proposed ideas

All examples are **fictional illustrations**, not real cases, verified legal labels, or model predictions. Source numbers refer to the sources below; [6] is a third-party research dataset derived from eCourts, not an official judiciary download. A relevant public website does not, by itself, establish that a usable labeled dataset or bulk download is available.

| Topic | Example input | Example output | Suitability and key challenge | Possible official source |
|---|---|---|---|---|
| **Indian Judgment Topic Tagging** | `The employee challenges a government department's decision to terminate their appointment.` | `Service law` | **Good.** Useful for research organization. Subjects can overlap; verify or manually create labels. | [1], [2] |
| **Legal Provision / Section Classification** | `The dispute concerns access to information held by a public authority.` | `Right to Information Act` | **Moderate to hard.** Judgments can discuss several provisions; define the target and remove direct label clues where appropriate. | [1], [2] |
| **Judgment vs. Interim Order Classification** | `Until the next hearing, the parties shall maintain the existing position regarding the property.` | `Interim order` | **Good conditional choice.** Verify document-type labels and test without direct headings. | [1], [2], [3] |
| **Case Category Classification** | `The appellant challenges the conviction and sentence imposed by the trial court.` | `Criminal appeal` | **Conditional alternative.** If a heading states the case type, simple code may suffice. Verify labels independently, remove direct clues, and group related cases when splitting. | [1], [2] |
| **Precedent Treatment Classification** | `The facts of the earlier decision are materially different, so that decision does not apply here.` | `Distinguished` | **Hard but distinctive.** Requires accurately labeled passages, context, and possibly legal review. | [1], [2] |
| **Legal Document Routing for Research** | `The petitioner disputes an income tax assessment issued by the authorities.` | `Tax law research collection` | **Good.** Similar to topic tagging; define a routing taxonomy and manual-review option. | [1], [2] |
| **Hindi-English Legal Text Classification** | `The employee challenges the termination of their appointment.` | `Service law` | **Ambitious.** Compare languages only if enough comparable labeled documents exist in both; keep translations of the same case in one split. | [1], [2] |
| **Indian Court Case Prediction** | Filing-time case category and other verified filing-time fields | `Most likely band: 2-3 years` | **Selected project, data pilot passed.** Requires case-level filing and follow-up data; pending cases are labelled only with sufficient follow-up. Aggregate NJDG figures alone are insufficient. | [3], [4], [6] |
| **Legal Document Classification** | Published judgment text concerning an appeal against a conviction | `Criminal appeal` | **Good.** Broad category that includes case-type, subject, and document-type classification; select one clear target. | [1], [2] |
| **Court Judgment Outcome Prediction** | Case information available **before** the court decides | `Appeal allowed` | **Hard and sensitive.** Requires reliable pre-decision inputs and labels. Do not use the full final judgment as input. | [1], [2], [3] |
| **Crime Classification** | An anonymized description of an alleged stolen bicycle | `Theft-related allegation` | **Possible but challenging.** Find suitable incident text and verified labels; an allegation is not proof of guilt. | [1], [3]; suitable incident-level labels are unverified |
| **E-governance Complaint Categorization** | `My pension has not been credited for three months.` | `Pension` | Practical NLP, but **not a judiciary project**. Public labeled complaint text is unverified; aggregate counts are not enough. | [5] |
| **Dissent and Concurrence Detection** | Judgment text containing a judge's disagreement with the majority | `Dissent present` | **Moderate to hard.** Requires verified labels and enough examples. A concurrence is not the same as a dissent. | [1], [2] |
| **Court-Order Action Classification** | `Issue notice to the respondent and list the matter next month.` | `Notice issued` | **Moderate.** Orders may contain several actions; create and verify consistent labels. | [1], [3] |
| **Cause-List Purpose Classification** | Text describing why a matter is listed | `Final hearing` | **Conditional.** Needs consistent labeled listings; remove a purpose field if it directly states the target. | [3] |
| **Cause-List Workload Classification** | Earlier court-day information available before a listing date | `High listed-case workload` | **Hard.** Requires dated historical listings, a defined threshold, and time-aware evaluation. | [3] |
| **Court-Level Backlog Classification** | Earlier court-level aggregate snapshots | `High future backlog` | **Hard.** Requires consistent historical snapshots and a documented threshold; one dashboard snapshot is insufficient. | [4] |
| **Retrospective Judgment Disposition Classification** | Published judgment text with the outcome-bearing portion excluded | `Dismissed` | **Hard.** Different from pre-decision prediction: outcome clues can still appear elsewhere in the judgment. | [1], [2] |

These are simplified snippets. The proposed judgment-classification model would use extracted document text, not just one sentence. For prediction tasks, input fields must genuinely be available at the prediction time.

### Additional topic ideas (not yet evaluated)

These were proposed after the comparison above. Data access and labels are **unverified** for all of them.

| Topic | Target | Suitability and key challenge |
|---|---|---|
| **Fast-disposal prediction** | Disposed within 90 days, from filing-time fields | A more balanced variant of case-delay prediction; label valid only with enough follow-up. |
| **Cheque-bounce (NI Act s.138) case delay** | Pending beyond one or two years | The delay pipeline on a narrow case family; the family may be too small after filtering. |
| **Offence-category classification from act and section** | Violent, property, economic, other | Easy, but a lookup table may match the model; weak as a main project. |
| **Hearing-load prediction** | Many hearings versus few | **Deferred.** The public eCourts-derived data appears to be one row per case, with no verified hearing counts. Revisit only if hearing-level data is found. |
| **Date-record error detection** | Inconsistent dates in a record | Labels would be rule-based or synthetic; weak as supervised learning. |
| **Rhetorical-role labelling of judgment sentences** | Facts, arguments, reasoning, ruling and so on | Best text option if published labels (for example SemEval-2023 LegalEval) are usable; harder than the delay project. |
| **Consumer-commission order sector classification** | Banking, insurance, real estate and so on | Clear label, but public bulk access is unverified. |
| **Central Information Commission (RTI) decision classification** | Exemption section cited or appeal type | Narrow labels; access and label quality unverified. |
| **Operative-order sentence detector** | Whether a sentence states the court's direction | Labels would need to be created or found. |
| **OCR and scan-quality classification of court PDFs** | Clean text, poor OCR, scanned | A pipeline tool with little legal content; weak for a judiciary project. |

Ranking of these additions: cheque-bounce delay, then rhetorical-role labelling, then consumer-commission sector classification. Avoid judgment-outcome and crime prediction as an initial project.

## How much does a topic satisfy the guidelines?

**A reliable compliance percentage cannot be assigned from a topic idea alone.** The rubric awards marks for the dataset, experiments, results, and deliverables—not just the title. No project implementation or labeled dataset has yet been evaluated, so percentages such as “80% compliant” would be unsupported.

The selected case-delay prediction project is **potentially capable of addressing all 100% of the rubric**, provided every required component is completed (the data pilot has passed). This is coverage of possible assessment areas, **not an achieved score or guaranteed grade**.

| Guideline assessment component | Weight | What the recommended project must demonstrate |
|---|---:|---|
| Problem formulation, intended user and dataset understanding | 10% | Define the researcher, filing-time prediction, delay-band target, source, limitations, and dataset. |
| Data preparation, EDA and leakage-safe experimental design | 15% | Audit dates, status, follow-up, class balance, duplicates, case grouping, and mature-label temporal splitting. |
| Baseline and comparative model development | 20% | Compare a simple or historical-rate baseline with at least three suitable classifiers. |
| Hyperparameter tuning and validation strategy | 15% | Tune at least three meaningful hyperparameters using training/validation data; report the search and runtime. |
| Evaluation, visualizations, error analysis and interpretation | 20% | Report appropriate classification metrics, confusion matrix, errors, and feature interpretation. |
| Robustness, ethics, limitations and practical recommendation | 10% | Test later-period or other relevant shift; address privacy, shortcuts, limitations, and human review. |
| Code quality, reproducibility, report and presentation | 10% | Deliver an executed notebook, reproducible pipeline, README, report, and presentation/demo. |
| **Total** | **100%** | **Actual marks depend on completed and assessed work.** |

The other classification ideas can also potentially cover this rubric, but their feasibility differs. **Judgment topic tagging, document routing, and judgment-vs-order classification** are reasonable alternatives if their labels are more accessible. **Outcome prediction, precedent treatment, and multilingual classification** have greater data, labeling, or leakage challenges. Complaint categorization falls outside the judiciary focus.

## Selected project

**Case-delay prediction** is the selected project. Its aim is to predict at filing the **delay band** (up to 1 year, 1-2, 2-3, over 3 years) of a newly filed **cheque-dishonour (NI Act s.138) case in Karnataka**, not to predict a verdict or decide how a case should be handled. The scope adds top-k ranking of long-delay cases under a review-capacity limit, later-period, held-out-district and out-of-scope transfer tests, later extensions (time-to-disposal, other case types), and a Streamlit demo app. See the [case-delay feasibility analysis](Case_Delay_Prediction_Feasibility.md) for the practical uses, data findings, target, limitations, and validation plan, and [data/README.md](../data/README.md) for how the data was obtained and processed.

This recommendation was checked with a **data pilot on Karnataka** (see section 9 of the feasibility analysis). The selected scope is **cheque dishonour (NI Act s.138) cases in Karnataka**, using the Development Data Lab dataset derived from eCourts. If direct official-only downloads are required, the suitability of this third-party publication must be confirmed with the instructor. A fallback is judgment subject tagging, while testing whether simple rules suffice.

## Sources and limitations

1. [Supreme Court and High Court judgments and orders portal](https://judgments.ecourts.gov.in/index.php): public judgment search. It returned a temporary error during this review.
2. [Supreme Court judgments search](https://scr.sci.gov.in/scrsearch/): an official alternative for searching judgments.
3. [eCourts Services](https://services.ecourts.gov.in/): public case status, orders, and cause-list access. Some searches require a CAPTCHA; do not bypass access controls.
4. [National Judicial Data Grid](https://njdg.ecourts.gov.in/): aggregate statistics, including pending cases, age bands, institution, and disposal. A snapshot is not a longitudinal case-level dataset.
5. [CPGRAMS public dashboard](https://pgportal.gov.in/darpgdashboard): aggregate government grievance statistics, not evidence that individual complaint texts and labels are publicly downloadable.
6. [Development Data Lab judicial data](https://www.devdatalab.org/judicial-data): a third-party public research dataset derived from eCourts records, described as covering approximately 81 million cases in 2010-2018. It is not a direct judiciary download. The publisher lists a CC BY-NC-SA 4.0 non-commercial license. It was used for this project; see [data/README.md](../data/README.md) for what was downloaded and how it was processed.

For any chosen source, record URLs, access dates, usage terms or license, selection method, fields, missing data, and limitations. Public visibility alone does not establish a license or permission for bulk collection.
