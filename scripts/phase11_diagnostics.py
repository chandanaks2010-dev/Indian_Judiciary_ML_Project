"""Generate Phase 11 diagnostics from 2013-2016 only; never score the lockbox."""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
matplotlib.use("Agg")

from delay_band.baselines import HistoricalBandBaseline
from delay_band.config import BAND_LABELS, DATA_PATH, RANDOM_STATE
from delay_band.data import DATE_COLUMNS, STRING_COLUMNS
from delay_band.metrics import align_probabilities, long_delay_metrics
from delay_band.prediction import (
    PREDICTION_FEATURE_COLUMNS,
    build_prediction_features,
    build_prediction_pipeline,
    median_band,
    most_likely_band,
    monthly_activity_table,
)
from delay_band.splits import expanding_quarter_splits

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
VALIDATION_QUARTERS = ("2014Q2", "2014Q4", "2015Q2", "2015Q4")
CORE_CV_YEARS = (2013, 2014, 2015)


def decode(probabilities: np.ndarray, method: str) -> np.ndarray:
    if method == "median":
        return median_band(probabilities)
    if method == "most_likely":
        return most_likely_band(probabilities)
    raise ValueError(f"Unsupported frozen decoding rule: {method}")


def score(truth: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray) -> dict:
    band_order = {label: index for index, label in enumerate(BAND_LABELS)}
    distances = np.asarray(
        [band_order[actual] - band_order[pred] for actual, pred in zip(truth, predicted, strict=True)]
    )
    ranking = long_delay_metrics(truth, probabilities)
    return {
        "rows": len(truth),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(
            f1_score(
                truth,
                predicted,
                labels=list(BAND_LABELS),
                average="macro",
                zero_division=0,
            )
        ),
        "within_one_band": float(np.mean(np.abs(distances) <= 1)),
        "mean_absolute_band_distance": float(np.mean(np.abs(distances))),
        "rmse_bands": float(np.sqrt(np.mean(distances**2))),
        "long_delay_pr_auc": float(ranking["pr_auc"]),
        "precision_at_10pct": float(ranking["precision_at_10%"]),
    }


def aligned_predict(model, features: pd.DataFrame) -> np.ndarray:
    return align_probabilities(model.predict_proba(features), model.classes_)


def record_confusion(
    rows: list[dict], cohort: str, truth: np.ndarray, predicted: np.ndarray
) -> None:
    matrix = confusion_matrix(truth, predicted, labels=list(BAND_LABELS))
    for actual_index, actual in enumerate(BAND_LABELS):
        for predicted_index, prediction in enumerate(BAND_LABELS):
            rows.append(
                {
                    "cohort": cohort,
                    "actual_band": actual,
                    "predicted_band": prediction,
                    "count": int(matrix[actual_index, predicted_index]),
                }
            )


def main() -> None:
    selected_path = REPORTS_DIR / "phase11_selected_config.json"
    if not selected_path.is_file():
        raise FileNotFoundError(f"Frozen Phase 11 config not found: {selected_path}")
    config = json.loads(selected_path.read_text(encoding="utf-8"))
    if config.get("feature_set") != "full_track_record":
        raise ValueError("Diagnostics expect the frozen full_track_record feature set")

    raw = pd.read_csv(
        DATA_PATH,
        dtype={column: "string" for column in STRING_COLUMNS},
        parse_dates=list(DATE_COLUMNS),
    )
    historical = raw.loc[
        raw["date_of_filing"].lt(pd.Timestamp("2017-01-01"))
    ].copy()
    del raw
    development = historical.loc[historical["eligible"]].copy()
    cv_data = development.loc[
        development["date_of_filing"].dt.year.isin(CORE_CV_YEARS)
    ].reset_index(drop=True)
    secondary = development.loc[
        development["date_of_filing"].dt.year.eq(2016)
    ].reset_index(drop=True)
    if cv_data.empty or secondary.empty:
        raise ValueError("Expected eligible 2013-2015 CV and 2016 secondary rows")
    if development["date_of_filing"].dt.year.max() > 2016:
        raise RuntimeError("Diagnostics must not include any 2017 or later filings")

    activity = monthly_activity_table(historical)
    cv_features = build_prediction_features(cv_data, activity)
    secondary_features = build_prediction_features(secondary, activity)
    folds = expanding_quarter_splits(
        cv_data,
        min_training_quarters=3,
        validation_quarters=VALIDATION_QUARTERS,
        allowed_years=CORE_CV_YEARS,
    )
    fold_predictions: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    fold_rows: list[dict] = []
    confusion_rows: list[dict] = []
    baseline_rows: list[dict] = []
    for fold_number, (train_positions, valid_positions) in enumerate(folds, start=1):
        train = cv_data.iloc[train_positions]
        valid = cv_data.iloc[valid_positions]
        y_train = train["band"].astype(str).to_numpy()
        truth = valid["band"].astype(str).to_numpy()
        estimator = build_prediction_pipeline(
            family=config["family"],
            model_params=config["model_params"],
        )
        estimator.fit(cv_features.iloc[train_positions], y_train)
        probabilities = aligned_predict(estimator, cv_features.iloc[valid_positions])
        predicted = decode(probabilities, config["decoding"])
        quarter = VALIDATION_QUARTERS[fold_number - 1]
        fold_predictions.append((fold_number, truth, predicted, probabilities))
        fold_rows.append(
            {
                "fold": fold_number,
                "validation_quarter": quarter,
                "model": str(config["family"]),
                **score(truth, predicted, probabilities),
            }
        )
        record_confusion(confusion_rows, f"CV {quarter}", truth, predicted)

        district_model = HistoricalBandBaseline().fit(
            train[["dist_code"]], y_train
        )
        district_probabilities = district_model.predict_proba(valid[["dist_code"]])
        majority_rates = (
            train["band"]
            .astype(str)
            .value_counts(normalize=True)
            .reindex(BAND_LABELS, fill_value=0)
            .to_numpy()
        )
        majority_probabilities = np.tile(majority_rates, (len(valid), 1))
        for model_name, baseline_probabilities in (
            ("historical_district_prior", district_probabilities),
            ("majority_prior", majority_probabilities),
        ):
            baseline_prediction = median_band(baseline_probabilities)
            baseline_rows.append(
                {
                    "fold": fold_number,
                    "validation_quarter": quarter,
                    "model": model_name,
                    **score(truth, baseline_prediction, baseline_probabilities),
                }
            )

    pd.DataFrame(fold_rows).to_csv(
        REPORTS_DIR / "phase11_cv_fold_metrics.csv", index=False
    )
    pd.DataFrame(baseline_rows).to_csv(
        REPORTS_DIR / "phase11_cv_baselines.csv", index=False
    )
    cv_truth = np.concatenate([entry[1] for entry in fold_predictions])
    cv_predicted = np.concatenate([entry[2] for entry in fold_predictions])
    cv_probabilities = np.concatenate([entry[3] for entry in fold_predictions])
    cv_metrics = score(cv_truth, cv_predicted, cv_probabilities)
    record_confusion(confusion_rows, "CV pooled", cv_truth, cv_predicted)

    final_model = build_prediction_pipeline(
        family=config["family"],
        model_params=config["model_params"],
    )
    train = development.loc[
        development["date_of_filing"].dt.year.isin(CORE_CV_YEARS)
    ].reset_index(drop=True)
    train_features = build_prediction_features(train, activity)
    final_model.fit(train_features, train["band"].astype(str).to_numpy())
    secondary_probabilities = aligned_predict(final_model, secondary_features)
    secondary_truth = secondary["band"].astype(str).to_numpy()
    secondary_predictions = decode(secondary_probabilities, config["decoding"])
    secondary_metrics = score(
        secondary_truth, secondary_predictions, secondary_probabilities
    )
    pd.DataFrame(
        [
            {"cohort": "2013-2015 expanding CV", **cv_metrics},
            {"cohort": "2016 secondary previously viewed", **secondary_metrics},
        ]
    ).to_csv(REPORTS_DIR / "phase11_temporal_diagnostics.csv", index=False)
    record_confusion(
        confusion_rows, "2016 secondary", secondary_truth, secondary_predictions
    )
    pd.DataFrame(confusion_rows).to_csv(
        REPORTS_DIR / "phase11_confusion_matrices.csv", index=False
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        secondary_truth,
        secondary_predictions,
        labels=list(BAND_LABELS),
        zero_division=0,
    )
    pd.DataFrame(
        {
            "band": BAND_LABELS,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    ).to_csv(REPORTS_DIR / "phase11_2016_per_band_metrics.csv", index=False)
    calibration_rows: list[dict] = []
    for band_index, band in enumerate(BAND_LABELS):
        scores = secondary_probabilities[:, band_index]
        bin_count = min(10, max(1, pd.Series(scores).nunique()))
        bin_ids = pd.qcut(
            scores, q=bin_count, labels=False, duplicates="drop"
        )
        calibration_frame = pd.DataFrame(
            {
                "predicted_probability": scores,
                "observed_fraction": secondary_truth == band,
                "bin": bin_ids,
            }
        )
        for bin_id, group in calibration_frame.groupby("bin", dropna=True):
            calibration_rows.append(
                {
                    "band": band,
                    "bin": int(bin_id),
                    "mean_predicted_probability": float(
                        group["predicted_probability"].mean()
                    ),
                    "observed_fraction": float(
                        group["observed_fraction"].mean()
                    ),
                    "rows": len(group),
                }
            )
    calibration_frame = pd.DataFrame(calibration_rows)
    calibration_frame.to_csv(
        REPORTS_DIR / "phase11_2016_calibration.csv", index=False
    )

    slice_rows: list[dict] = []
    for column, slice_type in (
        ("dist_code", "district"),
        ("judge_position", "court_designation"),
    ):
        for label, positions in secondary.groupby(column, dropna=False).indices.items():
            if len(positions) < 30:
                continue
            indices = np.asarray(positions)
            slice_rows.append(
                {
                    "slice_type": slice_type,
                    "slice": str(label),
                    **score(
                        secondary_truth[indices],
                        secondary_predictions[indices],
                        secondary_probabilities[indices],
                    ),
                }
            )
    for label, positions in secondary.groupby(
        secondary["date_of_filing"].dt.month
    ).indices.items():
        indices = np.asarray(positions)
        slice_rows.append(
            {
                "slice_type": "filing_month",
                "slice": str(label),
                **score(
                    secondary_truth[indices],
                    secondary_predictions[indices],
                    secondary_probabilities[indices],
                ),
            }
        )
    pd.DataFrame(slice_rows).to_csv(
        REPORTS_DIR / "phase11_2016_error_slices.csv", index=False
    )

    robustness_rows: list[dict] = []

    def append_robustness_comparisons(
        analysis: str,
        training_rows: pd.DataFrame,
        evaluation_rows: pd.DataFrame,
        truth: np.ndarray,
    ) -> None:
        target = training_rows["band"].astype(str).to_numpy()
        district_baseline = HistoricalBandBaseline().fit(
            training_rows[["dist_code"]], target
        )
        district_probabilities = district_baseline.predict_proba(
            evaluation_rows[["dist_code"]]
        )
        overall_rates = (
            training_rows["band"]
            .astype(str)
            .value_counts(normalize=True)
            .reindex(BAND_LABELS, fill_value=0)
            .to_numpy()
        )
        majority_probabilities = np.tile(
            overall_rates, (len(evaluation_rows), 1)
        )
        for model_name, probabilities in (
            ("historical_district_prior", district_probabilities),
            ("majority_prior", majority_probabilities),
        ):
            robustness_rows.append(
                {
                    "analysis": analysis,
                    "model": model_name,
                    "train_rows": len(training_rows),
                    **score(truth, median_band(probabilities), probabilities),
                }
            )

    decided_train = train.loc[train["date_of_decision"].notna()].reset_index(
        drop=True
    )
    decided_secondary = secondary.loc[
        secondary["date_of_decision"].notna()
    ].reset_index(drop=True)
    if decided_train.empty or decided_secondary.empty:
        raise ValueError("Decided-only sensitivity requires training and 2016 cases")
    decided_model = build_prediction_pipeline(
        family=config["family"],
        model_params=config["model_params"],
    )
    decided_model.fit(
        build_prediction_features(decided_train, activity),
        decided_train["band"].astype(str).to_numpy(),
    )
    decided_probabilities = aligned_predict(
        decided_model, build_prediction_features(decided_secondary, activity)
    )
    decided_truth = decided_secondary["band"].astype(str).to_numpy()
    decided_prediction = decode(decided_probabilities, config["decoding"])
    robustness_rows.append(
        {
            "analysis": "decided_only_2016_secondary",
            "model": str(config["family"]),
            "train_rows": len(decided_train),
            **score(decided_truth, decided_prediction, decided_probabilities),
        }
    )
    append_robustness_comparisons(
        "decided_only_2016_secondary", decided_train, decided_secondary, decided_truth
    )

    group_split = GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=RANDOM_STATE
    )
    geographic_train_positions, geographic_test_positions = next(
        group_split.split(train, groups=train["dist_code"])
    )
    geographic_train = train.iloc[geographic_train_positions]
    geographic_test = train.iloc[geographic_test_positions]
    if set(geographic_train["dist_code"]) & set(geographic_test["dist_code"]):
        raise RuntimeError("Geographic diagnostic split contains overlapping districts")
    geographic_model = build_prediction_pipeline(
        family=config["family"],
        model_params=config["model_params"],
    )
    geographic_model.fit(
        build_prediction_features(geographic_train, activity),
        geographic_train["band"].astype(str).to_numpy(),
    )
    geographic_probabilities = aligned_predict(
        geographic_model,
        build_prediction_features(geographic_test, activity),
    )
    geographic_truth = geographic_test["band"].astype(str).to_numpy()
    geographic_prediction = decode(geographic_probabilities, config["decoding"])
    robustness_rows.append(
        {
            "analysis": "held_out_districts_2013_2015",
            "model": str(config["family"]),
            "train_rows": len(geographic_train),
            "held_out_districts": geographic_test["dist_code"].nunique(),
            **score(
                geographic_truth, geographic_prediction, geographic_probabilities
            ),
        }
    )
    append_robustness_comparisons(
        "held_out_districts_2013_2015",
        geographic_train,
        geographic_test,
        geographic_truth,
    )
    pd.DataFrame(robustness_rows).to_csv(
        REPORTS_DIR / "phase11_robustness_diagnostics.csv", index=False
    )

    train_positions, valid_positions = folds[-1]
    last_fold_model = build_prediction_pipeline(
        family=config["family"],
        model_params=config["model_params"],
    )
    last_fold_model.fit(
        cv_features.iloc[train_positions],
        cv_data.iloc[train_positions]["band"].astype(str).to_numpy(),
    )
    importance = permutation_importance(
        last_fold_model,
        cv_features.iloc[valid_positions],
        cv_data.iloc[valid_positions]["band"].astype(str).to_numpy(),
        scoring="accuracy",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": PREDICTION_FEATURE_COLUMNS,
            "mean_accuracy_drop": importance.importances_mean,
            "std_accuracy_drop": importance.importances_std,
        }
    ).sort_values("mean_accuracy_drop", ascending=False)
    importance_frame.to_csv(
        REPORTS_DIR / "phase11_permutation_importance.csv", index=False
    )

    learning_rows: list[dict] = []
    ordered_train = cv_data.iloc[train_positions].sort_values("date_of_filing")
    ordered_train_features = cv_features.loc[ordered_train.index]
    validation = cv_data.iloc[valid_positions]
    validation_features = cv_features.iloc[valid_positions]
    y_validation = validation["band"].astype(str).to_numpy()
    for fraction in (0.25, 0.5, 0.75, 1.0):
        sample_size = max(1, int(len(ordered_train) * fraction))
        sample = ordered_train.iloc[:sample_size]
        sample_features = ordered_train_features.iloc[:sample_size]
        estimator = build_prediction_pipeline(
            family=config["family"],
            model_params=config["model_params"],
        )
        estimator.fit(sample_features, sample["band"].astype(str).to_numpy())
        train_probabilities = aligned_predict(estimator, sample_features)
        valid_probabilities = aligned_predict(estimator, validation_features)
        learning_rows.extend(
            [
                {
                    "training_fraction": fraction,
                    "evaluation": "training",
                    **score(
                        sample["band"].astype(str).to_numpy(),
                        decode(train_probabilities, config["decoding"]),
                        train_probabilities,
                    ),
                },
                {
                    "training_fraction": fraction,
                    "evaluation": "2015Q4 validation",
                    **score(
                        y_validation,
                        decode(valid_probabilities, config["decoding"]),
                        valid_probabilities,
                    ),
                },
            ]
        )
    learning_frame = pd.DataFrame(learning_rows)
    learning_frame.to_csv(
        REPORTS_DIR / "phase11_learning_curve.csv", index=False
    )

    tuning = pd.read_csv(REPORTS_DIR / "phase11_tuning_results.csv")
    selected_family = str(config["family"])
    selected_decoder = str(config["decoding"])
    selected_rows = tuning.loc[
        tuning["family"].eq(selected_family)
        & tuning["feature_set"].eq("full_track_record")
        & tuning["decoding"].eq(selected_decoder)
    ].copy()
    selected_rows["params"] = selected_rows["model_params"].map(json.loads)
    parameter_names = {
        "hist_gradient_boosting": "max_leaf_nodes",
        "lightgbm": "num_leaves",
        "cumulative_ordinal_hgb": "max_leaf_nodes",
    }
    capacity_parameter = parameter_names[selected_family]
    selected_rows[capacity_parameter] = selected_rows["params"].map(
        lambda values: values[capacity_parameter]
    )
    validation_curve = selected_rows.groupby(capacity_parameter, as_index=False).agg(
        mean_accuracy=("accuracy", "mean"),
        mean_ordinal_mae=("mean_absolute_band_distance", "mean"),
    )
    validation_curve.insert(0, "parameter", capacity_parameter)
    validation_curve.to_csv(
        REPORTS_DIR / "phase11_validation_curve.csv", index=False
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion(confusion_rows)
    plot_learning_curve(learning_frame)
    plot_validation_curve(validation_curve, capacity_parameter)
    plot_importance(importance_frame)
    plot_calibration(calibration_frame)
    print(
        "Phase 11 diagnostics completed using 2013-2015 CV and the previously "
        "viewed 2016 cohort only; no 2017 filings were included and no lockbox "
        "labels were evaluated."
    )
    print(f"CV metrics: {cv_metrics}")
    print(f"2016 secondary metrics: {secondary_metrics}")


def plot_confusion(rows: list[dict]) -> None:
    data = pd.DataFrame(rows)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, cohort in zip(
        axes, ("CV pooled", "2016 secondary"), strict=True
    ):
        selected = data.loc[data["cohort"].eq(cohort)]
        matrix = selected.pivot(
            index="actual_band", columns="predicted_band", values="count"
        ).reindex(index=BAND_LABELS, columns=BAND_LABELS, fill_value=0)
        axis.imshow(matrix.to_numpy(), cmap="Blues")
        axis.set_xticks(range(4), ("1", "2", "3", "4"))
        axis.set_yticks(range(4), ("1", "2", "3", "4"))
        axis.set_xlabel("Predicted band")
        axis.set_ylabel("Actual band")
        axis.set_title(cohort)
        for row in range(4):
            for column in range(4):
                axis.text(
                    column,
                    row,
                    f"{matrix.iloc[row, column]:,}",
                    ha="center",
                    va="center",
                )
    figure.suptitle("Phase 11 selected model: four-band confusion counts")
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "phase11_confusion_matrix.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_learning_curve(data: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for evaluation, group in data.groupby("evaluation"):
        axis.plot(
            group["training_fraction"],
            group["accuracy"],
            marker="o",
            label=evaluation,
        )
    axis.set_xlabel("Fraction of 2015Q4 fold training data")
    axis.set_ylabel("Exact accuracy")
    axis.set_ylim(0, 1)
    axis.set_title("Phase 11 LightGBM learning curve (2015Q4 fold)")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "phase11_learning_curve.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_validation_curve(data: pd.DataFrame, parameter: str) -> None:
    figure, accuracy_axis = plt.subplots(figsize=(7, 4.5))
    accuracy_axis.plot(
        data[parameter],
        data["mean_accuracy"],
        marker="o",
        color="#2878B5",
        label="CV exact accuracy",
    )
    accuracy_axis.set_xlabel(parameter)
    accuracy_axis.set_ylabel("CV exact accuracy")
    accuracy_axis.set_ylim(0, 1)
    accuracy_axis.grid(alpha=0.2)
    error_axis = accuracy_axis.twinx()
    error_axis.plot(
        data[parameter],
        data["mean_ordinal_mae"],
        marker="s",
        color="#C94C4C",
        label="CV ordinal MAE",
    )
    error_axis.set_ylabel("CV ordinal MAE")
    accuracy_axis.set_title(f"Phase 11 validation curve ({parameter})")
    lines = accuracy_axis.lines + error_axis.lines
    accuracy_axis.legend(lines, [line.get_label() for line in lines], frameon=False)
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "phase11_validation_curve.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_importance(data: pd.DataFrame) -> None:
    selected = data.head(12).sort_values("mean_accuracy_drop")
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.barh(
        selected["feature"],
        selected["mean_accuracy_drop"],
        xerr=selected["std_accuracy_drop"],
        color="#2A9D8F",
    )
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Decrease in 2015Q4 accuracy after permutation")
    axis.set_title("Phase 11 selected-model permutation importance")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "phase11_permutation_importance.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_calibration(data: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(8, 7))
    for axis, band in zip(axes.flat, BAND_LABELS, strict=True):
        selected = data.loc[data["band"].eq(band)].sort_values(
            "mean_predicted_probability"
        )
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
        axis.plot(
            selected["mean_predicted_probability"],
            selected["observed_fraction"],
            marker="o",
            color="#2878B5",
        )
        axis.set_title(band)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Mean predicted probability")
        axis.set_ylabel("Observed fraction")
        axis.grid(alpha=0.2)
    figure.suptitle("2016 secondary calibration (quantile bins)")
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "phase11_2016_calibration.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
