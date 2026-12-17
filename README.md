# Karnataka NI Act s.138: delay and disposal classification

This PES UX25CS635A individual project studies two filing-time questions for
Karnataka cheque-dishonour cases: **four ordered delay bands** and **five
nominal disposal groups**. It is an educational research demonstration, not
legal advice or a tool to rank, triage or decide individual cases.

The Development Data Lab (DDL) judicial dataset is derived from eCourts and
licensed **CC BY-NC-SA 4.0**. Cite Ash et al. (2025),
[doi:10.1162/rest_a_01569](https://doi.org/10.1162/rest_a_01569). See
[data documentation](data/README.md) for source, licensing and construction.
The shared eligible 2013–2016 cohort has 103,330 cases; 88,082 have a
recognised recorded disposal group. Missing decisions are assumed pending
for delay; missing or excluded outcomes are not mapped to a disposal group.

## Setup

Use Python 3.12 or newer on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python -m pytest
```

The three derived CSVs in `data\` are tracked. Rebuilding them from DDL's
original archives requires separate downloads and the extraction scripts
described in the data documentation; the archives and local transfer data
are not included.

## Reproduce and inspect

Read or execute these notebooks in order:

1. [Problem, data and EDA](notebooks/01_problem_data_eda.ipynb).
2. [Design and baselines](notebooks/02_design_baselines.ipynb).
3. [Tuning and validation](notebooks/03_tuning_validation.ipynb).
4. [Evaluation and interpretation](notebooks/04_evaluation_interpretation.ipynb).
5. [Robustness, ethics and recommendation](notebooks/05_robustness_ethics.ipynb).

They display saved evidence without scoring held-out cases. To execute all
five from the project root:

```powershell
Get-ChildItem notebooks\*.ipynb | ForEach-Object {
    python -m jupyter nbconvert --to notebook --execute --inplace $_.FullName
    if ($LASTEXITCODE -ne 0) { throw "Notebook execution failed: $($_.Name)" }
}
```

The checked-in `reports\joint_modeling\submission_cv_*.csv` files contain
supplementary 2013–2015-only diagnostics. To reproduce them, run:

```powershell
$env:PYTHONPATH = "src"
python -m submission_evidence
```

This can take substantial time; it does not change frozen selections or app
models. The disposal hyperparameter comparison is exploratory and does not
select a replacement model. If rerun values differ, report the changed values.
The separate landmark experiment can be reproduced with
`python scripts\landmark_experiment.py`; it also uses 2013–2015 CV only.

The `reports\phase11_*` files come from the earlier delay model's frozen
Phase 11 protocol; `scripts\phase11_diagnostics.py` regenerates only the
supplementary 2013–2015 and previously viewed 2016 diagnostics. It never
scores the 2017 lockbox.

To refit the existing joint bundle without scoring 2016, if needed, use
`python scripts\train_joint_models.py --cv-and-app`. This is expensive and can
change regenerated artifacts; it is not required to run the notebooks or app.
Do **not** run the trainer's default held-out evaluation. A prior joint 2016
attempt may have started, no result was saved, and it must not be repeated.
The earlier 2017 Q1 lockbox was scored once; its saved Phase 11 numbers belong
to the earlier model, not to the subsequent joint refit. Never rescore it.

```powershell
streamlit run app\app.py
python scripts\build_presentation.py
```

## Results

Current joint model, pooled out-of-fold predictions from 2013–2015 CV:

| Task | Model | Rows | Accuracy | Macro-F1 | Other |
|---|---|---:|---:|---:|---|
| Delay | LightGBM | 54,883 | 0.450 | 0.261 | ordinal MAE 0.943; long-delay PR-AUC 0.398 |
| Disposal | Random Forest | 49,326 | 0.488 | 0.244 | district-prior macro-F1 0.254 |

These are exploratory CV results, not joint 2016 or 2017 test scores.
Selection uses **mean fold macro-F1**, not pooled macro-F1. See
[saved scores](reports/joint_modeling/cv_only_selected_scores.csv),
[technical report](reports/technical_report.md), and
[rubric checklist](reports/submission_checklist.md).

The **earlier Phase 11** delay model scored 0.523 accuracy and 1.095 ordinal
MAE on the one-time 2017 Q1 lockbox; its district prior scored 0.536 and
1.048. These saved numbers do not estimate the changed current model.

## Leakage controls and limitations

Both filing-time models exclude case type, identifiers, last/next listing
snapshots, outcome labels, decision fields and delay targets. Case type is
used only for cohort filtering. District/court workload and disposal-rate
history use events strictly before the filing month and fully observable
older filing cohorts. Tests cover these exclusions and temporal boundaries.

The NI s.138 text match is approximate; the observation cutoff is inferred,
not official. Missing decision dates can reflect data gaps, and court or
designation at filing needs independent verification. Data are old, minority
classes are difficult, district shifts matter, and protected-attribute fairness
cannot be established. Monitor data coverage, class mix, calibration,
per-class recall and drift before considering any retraining.

The optional **90-day landmark** is a distinct later prediction time for
cases still pending at day 90. Its first-listing information is not a
filing-time input; only the delay extension cleared the app's CV gate.

## Project history

The original delay study used 2013–2014 training, 2015 validation and a 2016
test. Phase 10 expanded court/workload features; Phase 11 added track-record
features and scored the 2017 lockbox once. The later joint delay/disposal
refit is exploratory post-lockbox work, with revised target filtering,
median delay decoding and chronological calibration. Earlier joint CV
mapped pending and unrecognised outcomes to Other and was invalid; a further
superseded selection used most-likely decoding, unweighted LightGBM and
stratified calibration. Neither set is current evidence. The preserved
unknown-2016 marker does not authorise another evaluation.
