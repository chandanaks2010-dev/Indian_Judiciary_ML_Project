"""Train and compare disposal-category classifiers on Karnataka NI s.138 cases.

Usage: python scripts/train_disposal_model.py
Requires data/ni138_disposal.csv (scripts/export_ni138_disposal.py).
Protocol:
  A. Stratified random 80/20 split (all filing years), for all models.
  B. Chronological: fit <=2014 and validate on 2015 (model selection by macro F1),
     then refit <=2015 and report the 2016 holdout. The selected model's refit is saved.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disposal_category import config as cfg
from disposal_category.data import load_disposal_data, select_modelling_cohort
from disposal_category.evaluation import evaluate_predictions, feature_importance, scalar_metrics
from disposal_category.features import build_feature_frame, build_model_pipeline
from disposal_category.models import MODEL_NAMES, build_baseline, build_estimators
from disposal_category.prediction import PIPELINE_FILE


def fit_and_score(estimator, x_train, y_train, x_test, y_test, labels):
    pipeline = build_model_pipeline(clone(estimator)).fit(x_train, y_train)
    return pipeline, evaluate_predictions(y_test, pipeline.predict(x_test), labels)


def plot_confusion(matrix: pd.DataFrame, title: str, path: Path) -> None:
    normalised = matrix.div(matrix.sum(axis=1).replace(0, 1), axis=0)
    figure, axis = plt.subplots(figsize=(10, 8.5))
    image = axis.imshow(normalised.values, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(matrix)), matrix.columns, rotation=60, ha="right", fontsize=8)
    axis.set_yticks(range(len(matrix)), matrix.index, fontsize=8)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(title + " (row-normalised)")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main() -> None:
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_disposal_data()
    cohort, counts_before, dropped = select_modelling_cohort(data)
    cohort = cohort.reset_index(drop=True)
    features = build_feature_frame(cohort)
    target = cohort[cfg.TARGET_COLUMN]
    labels = sorted(target.unique())
    year = features["filing_year"]

    distribution = target.value_counts().rename_axis("disposal_category").reset_index(name="rows")
    distribution["share"] = distribution["rows"] / distribution["rows"].sum()
    distribution.to_csv(cfg.REPORTS_DIR / "class_distribution.csv", index=False)
    print(f"cohort rows {len(cohort):,}; classes {len(labels)}; dropped rare labels: {dropped}")

    estimators = {**build_estimators(), "majority_baseline": build_baseline()}
    names = {**MODEL_NAMES, "majority_baseline": "Majority-class baseline"}
    rows, results = [], {}

    # A. Stratified random split
    x_tr, x_te, y_tr, y_te = train_test_split(
        features, target, test_size=cfg.RANDOM_TEST_SIZE, stratify=target, random_state=cfg.RANDOM_STATE
    )
    for key, estimator in estimators.items():
        _, result = fit_and_score(estimator, x_tr, y_tr, x_te, y_te, labels)
        results[("stratified_random", key)] = result
        print("stratified", key, round(result["macro_f1"], 4), flush=True)

    # B. Chronological protocol
    train_a, val = year <= cfg.TRAIN_END_YEAR, year == cfg.VALIDATION_YEAR
    train_b, test = year <= cfg.VALIDATION_YEAR, year == cfg.TEST_YEAR
    fitted = {}
    for key, estimator in estimators.items():
        _, result = fit_and_score(estimator, features[train_a], target[train_a], features[val], target[val], labels)
        results[("validation_2015", key)] = result
        pipeline, result = fit_and_score(
            estimator, features[train_b], target[train_b], features[test], target[test], labels
        )
        results[("chronological_test_2016", key)] = result
        fitted[key] = pipeline
        print("chronological", key, round(result["macro_f1"], 4), flush=True)

    for (split, key), result in results.items():
        rows.append({"split": split, "model": names[key], "model_key": key, **scalar_metrics(result)})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(cfg.REPORTS_DIR / "model_comparison.csv", index=False)

    for (split, key), result in results.items():
        if key == "majority_baseline":
            continue
        result["confusion_matrix"].to_csv(cfg.REPORTS_DIR / f"confusion_{split}_{key}.csv")
        result["classification_report"].to_csv(cfg.REPORTS_DIR / f"classification_report_{split}_{key}.csv")
        plot_confusion(result["confusion_matrix"], f"{names[key]} - {split}",
                       cfg.REPORTS_DIR / f"confusion_{split}_{key}.png")

    # Selection: macro F1 on the 2015 validation year (models only, not the baseline).
    candidates = comparison[(comparison.split == "validation_2015") & comparison.model_key.isin(MODEL_NAMES)]
    best = candidates.sort_values(["macro_f1", "weighted_f1"], ascending=False).iloc[0]["model_key"]
    pipeline = fitted[best]
    importance = feature_importance(pipeline)
    if importance is not None:
        importance.to_csv(cfg.REPORTS_DIR / "feature_importance.csv", index=False)

    test_result = results[("chronological_test_2016", best)]
    baseline_test = results[("chronological_test_2016", "majority_baseline")]
    selected_metrics = scalar_metrics(test_result)
    selected_metrics["baseline_macro_f1"] = baseline_test["macro_f1"]
    selected_metrics["baseline_accuracy"] = baseline_test["accuracy"]

    joblib.dump(pipeline, cfg.MODELS_DIR / PIPELINE_FILE, compress=3)
    joblib.dump(pipeline.named_steps["preprocessor"], cfg.MODELS_DIR / "preprocessor.joblib", compress=3)
    (cfg.MODELS_DIR / "feature_list.json").write_text(json.dumps(list(cfg.FEATURES), indent=2))
    (cfg.MODELS_DIR / "class_labels.json").write_text(json.dumps(labels, indent=2))
    test_result["confusion_matrix"].to_csv(cfg.MODELS_DIR / "confusion_matrix.csv")
    (cfg.MODELS_DIR / "evaluation_metrics.json").write_text(json.dumps(selected_metrics, indent=2))
    config = {
        "selected_model": best,
        "selected_model_name": MODEL_NAMES[best],
        "selection_rule": "highest macro F1 on 2015 validation (fit on filing years <=2014)",
        "saved_model_fit": f"filing years <={cfg.VALIDATION_YEAR}; reported holdout is {cfg.TEST_YEAR}",
        "random_state": cfg.RANDOM_STATE,
        "prediction_cutoff": "case filing (only filing-time attributes)",
        "features": list(cfg.FEATURES),
        "forbidden_features": list(cfg.FORBIDDEN_FEATURES),
        "min_class_rows": cfg.MIN_CLASS_ROWS,
        "dropped_rare_labels": dropped,
        "excluded_no_disposition_label": cfg.NO_DISPOSITION_LABEL,
        "cohort_rows": int(len(cohort)),
        "imbalance_handling": "class_weight (balanced); SMOTE not used",
        "estimator_params": {k: v.get_params() for k, v in build_estimators().items() if k == best},
        "train_rows_saved_model": int(train_b.sum()),
        "test_rows_2016": int(test.sum()),
    }
    (cfg.MODELS_DIR / "training_config.json").write_text(json.dumps(config, indent=2, default=str))
    print("selected", best, {k: round(v, 4) for k, v in selected_metrics.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
