# Data

`ni138_karnataka.csv` is a derived subset of the Development Data Lab (DDL) public judicial data: Karnataka district-court cases (state code 03) whose act/section text indicates Negotiable Instruments Act s.138 (cheque dishonour), filed 2010-2018.

- **Rows:** 237,027, one per case (`ddl_case_id` is unique). **Eligible for modelling:** 123,709 (`eligible == True`).
- **Source:** https://www.devdatalab.org/judicial-data (cases, acts_sections and keys files), derived from the eCourts platform.
- **Licence:** CC BY-NC-SA 4.0. This derived file is shared under the same licence: attribution required, non-commercial use only, share-alike.
- **Citation:** Ash, Asher, Bhowmick, Bhupatiraju, Chen, Devi, Goessmann, Novosad, Siddiqi (2025), "In-Group Bias in the Indian Judiciary: Evidence from 5 Million Criminal Cases", Review of Economics and Statistics, doi:10.1162/rest_a_01569.
- **Anonymisation:** DDL states the public data is anonymised. Party and advocate gender, court case numbers (`cino`), listing dates, `purpose_name`, `disp_name` and raw act/section text were dropped from this file.

## How the data was obtained and processed

**1. Download (manual, 14 Dec 2026).** From the DDL "Data download" folder (Dropbox, linked from the dataset page) I downloaded `cases.tar.gz` (nine yearly files `cases_2010.csv` to `cases_2018.csv`, one row per case across all Indian states, about 16 GB uncompressed), `acts_sections.tar.gz` (act and section per case, 3.6 GB uncompressed), and `keys/keys.tar.gz` (code-to-name lookup tables). Access was through a browser; no CAPTCHA or access control was bypassed. The files are not in this repository.

**2. Identify Karnataka.** DDL's numeric `state_code` was matched against the two-letter state prefix of the court case number (`cino`) in the 2018 file. `state_code` `03` corresponds to prefix `KA` (1,101,515 cases in 2018).

**3. Extract Karnataka cases** with `scripts/extract_karnataka.py`. The archive is streamed in chunks and only `state_code == "03"` rows are kept: **8,125,126 cases** (2010-2018, 30 districts, no duplicate `ddl_case_id`). Party and advocate gender columns are not kept. Dates are parsed to datetimes; impossible values (for example year 5015) become empty.

**4. Extract Karnataka acts** with `scripts/extract_karnataka_acts.py`: the acts file is streamed and rows whose `ddl_case_id` starts with `03-` are kept: 7,254,188 cases (about 89% of Karnataka cases have act information; the rest cannot be assigned a case type from the act and so are not flagged as s.138).

**5. Decode, flag and label** with `scripts/build_labels.py`:
- Join cases with acts on `ddl_case_id`, and decode act, section, case type (joined on **year and code**, because the type key changes by year) and district names using the keys files.
- **Flag s.138 cases** by regex on the lower-cased act and section text: the text must mention the Negotiable Instruments Act (for example `negotiable`, `N.I. Act`) **and** `138`. 237,027 Karnataka cases match. Free-text act and section fields are inconsistent, so this is approximate.
- **Clean decision dates:** a decision date earlier than filing, or later than the cutoff of 29 Feb 2020, is treated as invalid (`bad_decision_date`). The cutoff was inferred as the last month with normal decision volume before the sharp COVID-period drop.
- **Define eligibility:** a case is `eligible` if it was filed at least 1095 days before the cutoff and its decision date is not invalid.
- **Compute `delay_days` and `band`** as described in the column table. A case with no valid decision date is placed in band 4 (assumed still pending).

**6. Export** with `scripts/export_ni138.py`: keep only s.138 cases and the 13 columns in this file. The process fields `cino`, `purpose_name`, `disp_name`, the listing dates, party and advocate gender, and the raw act and section text are dropped.

Result: 8,125,126 Karnataka cases -> 237,027 s.138 cases -> **123,709 eligible** -> 103,833 in the 2013-2016 core period.

To reproduce, download the three DDL files and run the extraction, labeling, and export scripts from the project root in the order above. The verified state code `03` is hard-coded in the extraction scripts. `extract_karnataka.py` takes the path of `cases.tar.gz` as an argument (default `~/Downloads/cases.tar.gz`); `extract_karnataka_acts.py` and `build_labels.py` expect `data/acts_sections.tar.gz` and the unpacked keys in `data/keys_csv/`.

## Local Phase 2 data

The project uses the following local-only files under `data/raw/`; `.gitignore` excludes them so they are not committed:

- `ni138_karnataka_full.csv` (55 MB): decoded act/section fields for the 50-case s.138 flag audit.
- `karnataka_labeled.parquet` (176 MB): DDL-derived labeled Karnataka cases, used to prepare the transfer cohort.
- `transfer_evaluation.csv` (0.32 MB): 8,524 eligible 2013-2016 s.302/s.498A rows, with no case identifiers. Regenerate it with `python scripts/prepare_transfer_data.py` after placing the labeled Parquet file at `data/raw/karnataka_labeled.parquet`.

The transfer CSV contains row-level inputs and labels for local evaluation only; report s.498A results as aggregates. The original multi-gigabyte DDL archives are needed only to rebuild the intermediate labeled Parquet from source.

## Columns

The roles below describe the source file. In the current joint models,
case-type fields are used only for cohort filtering and are **not features**;
decision and outcome fields are never direct model inputs. Workload features
use only strictly earlier event months and fully observable older cohorts.

Read the code columns as strings (for example `pandas.read_csv(..., dtype={"ddl_case_id": str, "dist_code": str, "court_no": str, "type_name": str})`); `dist_code` and `court_no` have leading zeros (`01`), which pandas would otherwise drop.

| Column | Type | Role | Description |
|---|---|---|---|
| `ddl_case_id` | string | Identifier | DDL case ID, format `SS-DD-CC-NNNNNNNNNNYYYY` (state, district, court, serial, year). Unique per case. For deduplication and splitting only; **not a feature**. |
| `dist_code` | string | Feature | DDL district code within Karnataka (30 districts). |
| `district_name` | string | Feature | District name decoded from `dist_code` (for example `BELAGAVI`, `BENGALURU`). Same information as `dist_code`; use one of them. |
| `court_no` | string | Feature | Court number within the district (34 distinct values). Only unique together with `dist_code`. May be assigned after filing in some courts; check before use. |
| `judge_position` | string | Feature (check) | Designation of the presiding judge's court, for example `principal civil judge` (23 values). The court may have changed after filing, so confirm it is known at filing. |
| `type_name` | string | Audit only | Numeric case-type code (128 values). Its meaning changes by year; excluded from predictors. |
| `type_name_s` | string | Cohort filter, not a feature | Case-type label for that year, for example `c.c.`, `p.c.r.`, `crl.a` (32 values). |
| `date_of_filing` | datetime | Feature source and label anchor | Filing date, 2010-01-01 to 2018-12-31. Use only to derive filing month, filing year and for chronological splits. |
| `date_of_decision` | datetime | **Label source, not a feature** | Raw decision date from eCourts. Empty (64,172 rows) when there is none, so possibly still pending. Contains impossible values (before filing, or after the observation cutoff); see `bad_decision_date`. |
| `delay_days` | float | **Label source, not a feature** | Days from filing to decision, computed only from valid decision dates (on or after filing and on or before 2020-02-29). Empty (64,716 rows) when the decision date is missing or invalid. |
| `band` | string | **Target** | Delay band: `1: <=1y` (0-365 days), `2: 1-2y` (366-730), `3: 2-3y` (731-1095), `4: >3y` (over 1095 days, or no valid decision date, treated as still pending). 117,944 / 30,732 / 13,041 / 75,310 rows across all 237,027 rows. |
| `eligible` | boolean | Filter | `True` if filed at least 1095 days before the cutoff (2020-02-29) and the decision date is not invalid, so the full window was observed. **Use `band` only where `eligible` is `True`.** |
| `bad_decision_date` | boolean | Quality flag | `True` (544 rows) if a decision date exists but is before filing or after the cutoff. These cases are ineligible. |

## Using the file correctly

- **Filter first:** `df = df[df.eligible]`. For ineligible rows, `band` is still filled in, but it is **not a valid label**: recent filings that have simply not been decided yet end up in `4: >3y`.
- **Core period:** 2013-2016 filings (103,833 eligible rows), because earlier years have few cases and later years have an incomplete follow-up window.
- **Pending assumption:** a missing decision date is treated as "still pending at the cutoff". This is not verified; run a sensitivity check without those cases (they are about 61% of the eligible `4: >3y` rows).
- **Leakage:** a case's own `date_of_decision`, `delay_days` and `band` are never inputs. Aggregate historical activity may use earlier decisions only under the month-strict, fully observed-cohort rules.
- **Cutoff:** 2020-02-29 is inferred from the month decision counts drop sharply (COVID), not from DDL documentation.
- **Approximate flag:** the s.138 flag comes from regex matching of free-text act/section fields, so some cases are missed or misclassified.
- **Manual flag audit:** a reproducible random sample of 50 flagged cases (`random_state=42`) from `data/raw/ni138_karnataka_full.csv` was checked against decoded act/section text on 15 Dec 2026. All 50 visibly supported NI Act s.138 (100% observed precision in this sample). This positive-only sample does not estimate recall or rule out false negatives; the flag remains approximate.
- Derived columns are created by `scripts/build_labels.py` using the reusable,
  boundary-tested `src/delay_band/labels.py` helper (1095-day window).

The 55 MB full CSV used for the flag audit is kept locally at `data/raw/ni138_karnataka_full.csv` and is ignored by Git. The larger original archives and intermediate files are not stored in the repository. To regenerate all data, download the DDL files into `data/` and run the scripts in `scripts/`.
