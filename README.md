# Karnataka Judiciary Case-Delay Bands

## Project question

Can filing-time information help classify the eventual delay band of eligible
Karnataka district-court Negotiable Instruments Act s.138 cases? The target has
four ordered bands: up to one year, one to two years, two to three years, and
over three years (including cases treated as pending at the observation
cutoff). This is a retrospective supervised-learning study, not a deployed
prediction service.

The final recommendation is **not to score, rank, triage, or prioritize
individual cases**. The aggregate dashboard is for classroom demonstration
and exploratory research only.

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

Run the focused project tests:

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

The notebooks are checked in with executed outputs. They use fixed seeds where
randomness is involved. Do not use the 2015 validation or 2016 test labels to
tune new models; a new final performance claim requires a later cohort with
complete follow-up.

Reusable source code is in `src/delay_band/`. `scripts/build_labels.py` uses
the tested label helper in `src/delay_band/labels.py`. Rebuilding the original
large DDL-derived files requires the downloads and intermediate data described
in [data/README.md](data/README.md).

## Launch the aggregate dashboard

With `data/ni138_karnataka.csv` available locally, prepare its disclosure-
screened aggregate counts and the historical-only demo artifact:

```powershell
python scripts\prepare_phase7_artifacts.py
streamlit run app\app.py
```

The app loads aggregated reports and model artifacts, not case-level records.
It supports separate overall, district, filing-year, and filing-month views;
district-by-period intersections are intentionally unavailable. Groups with
fewer than 100 cases or any non-zero band cell below 30 are suppressed. The
optional demo uses synthetic combinations of district, month, and historical
year; it is not an individual-case prediction.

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
- Court number, judge, and unverified case-type timing are not used as
  predictors. Court-type coverage and a complete fairness assessment are not
  possible from the available fields.
- The model must not be used for individual case scoring, ranking, triage,
  resource allocation, legal advice, or decisions affecting people.

## Submission files

- [Technical report](reports/technical_report.md)
- [Presentation](reports/presentation.pptx), generated by
  `scripts/build_presentation.py`
- [Submission checklist](reports/submission_checklist.md)
- [Executed notebooks](notebooks/)
- [Data documentation](data/README.md)
