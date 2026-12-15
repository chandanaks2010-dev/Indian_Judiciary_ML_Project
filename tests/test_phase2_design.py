import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from delay_band.config import BAND_LABELS
from delay_band.baselines import HistoricalBandBaseline
from delay_band.data import load_transfer_dataset
from delay_band.features import build_feature_frame, build_preprocessor, build_model_pipeline
from delay_band.metrics import (
    calibration_table,
    classification_metrics,
    long_delay_metrics,
    select_long_delay_threshold,
)
from delay_band.models import CumulativeOrdinalClassifier
from delay_band.splits import (
    chronological_split,
    expanding_quarter_splits,
    held_out_group_split,
)


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date_of_filing": pd.to_datetime(
                [
                    "2013-01-01",
                    "2014-02-01",
                    "2015-03-01",
                    "2016-04-01",
                    "2013-05-01",
                    "2014-06-01",
                    "2015-07-01",
                    "2016-08-01",
                ]
            ),
            "dist_code": ["01", "01", "02", "03", "02", "03", "04", "04"],
            "type_name_s": ["c.c.", "c.c.", "p.c.r.", "crl.a"] * 2,
            "eligible": [True] * 8,
            "band": list(BAND_LABELS) * 2,
        }
    )


class PhaseTwoSplitTests(unittest.TestCase):
    def test_chronological_split_assigns_years_without_overlap(self) -> None:
        frame = make_frame()
        split = chronological_split(frame)
        years = frame.date_of_filing.dt.year
        self.assertEqual(set(years.loc[split.train]), {2013, 2014})
        self.assertEqual(set(years.loc[split.validation]), {2015})
        self.assertEqual(set(years.loc[split.test]), {2016})
        self.assertFalse(set(split.train).intersection(split.validation))
        self.assertFalse(set(split.train).intersection(split.test))
        self.assertFalse(set(split.validation).intersection(split.test))

    def test_chronological_split_rejects_ineligible_rows(self) -> None:
        frame = make_frame()
        frame.loc[0, "eligible"] = False
        with self.assertRaisesRegex(ValueError, "eligible rows"):
            chronological_split(frame)

    def test_held_out_split_keeps_districts_disjoint_and_reproducible(self) -> None:
        frame = pd.concat([make_frame()] * 4, ignore_index=True)
        first = held_out_group_split(frame, test_size=0.25, random_state=17)
        second = held_out_group_split(frame, test_size=0.25, random_state=17)
        self.assertFalse(set(first.train_groups).intersection(first.test_groups))
        self.assertEqual(first.test_groups, second.test_groups)
        self.assertEqual(len(first.test_groups), 1)


class PhaseFourTuningTests(unittest.TestCase):
    def test_expanding_quarter_splits_are_disjoint_and_chronological(self) -> None:
        frame = pd.DataFrame(
            {
                "date_of_filing": pd.to_datetime(
                    [
                        "2013-01-01",
                        "2013-04-01",
                        "2013-07-01",
                        "2013-10-01",
                        "2014-01-01",
                        "2014-04-01",
                    ]
                )
            }
        )
        folds = expanding_quarter_splits(
            frame,
            min_training_quarters=2,
            validation_quarters=("2013Q3", "2014Q1"),
        )

        self.assertEqual(len(folds), 2)
        previous_train_size = 0
        for train_positions, validation_positions in folds:
            train_dates = frame.iloc[train_positions]["date_of_filing"]
            validation_dates = frame.iloc[validation_positions]["date_of_filing"]
            self.assertFalse(set(train_positions).intersection(validation_positions))
            self.assertLess(train_dates.max(), validation_dates.min())
            self.assertGreater(len(train_positions), previous_train_size)
            previous_train_size = len(train_positions)

    def test_expanding_quarter_splits_reject_validation_years(self) -> None:
        frame = make_frame()
        with self.assertRaisesRegex(ValueError, "allowed years only"):
            expanding_quarter_splits(frame)

    def test_expanding_quarter_splits_accept_explicit_later_training_years(self) -> None:
        frame = pd.DataFrame(
            {
                "date_of_filing": pd.to_datetime(
                    [
                        "2013-01-01",
                        "2013-04-01",
                        "2013-07-01",
                        "2014-04-01",
                        "2014-10-01",
                        "2015-04-01",
                        "2015-10-01",
                    ]
                )
            }
        )

        folds = expanding_quarter_splits(
            frame,
            min_training_quarters=3,
            validation_quarters=("2014Q2", "2014Q4", "2015Q2", "2015Q4"),
            allowed_years=(2013, 2014, 2015),
        )

        self.assertEqual(len(folds), 4)


class PhaseTwoFeatureTests(unittest.TestCase):
    def test_preprocessor_handles_unseen_categories(self) -> None:
        frame = make_frame()
        features = build_feature_frame(frame, include_case_type=True)
        preprocessor = build_preprocessor(include_case_type=True)
        transformed_train = preprocessor.fit_transform(features.iloc[:4])
        transformed_unseen = preprocessor.transform(
            build_feature_frame(
                pd.DataFrame(
                    {
                        "date_of_filing": pd.to_datetime(["2016-09-01"]),
                        "dist_code": ["99"],
                        "type_name_s": ["unseen"],
                    }
                ),
                include_case_type=True,
            )
        )
        self.assertEqual(transformed_train.shape[1], transformed_unseen.shape[1])
        self.assertTrue(np.isfinite(transformed_unseen).all())

    def test_case_type_is_not_used_by_default(self) -> None:
        features = build_feature_frame(make_frame())
        self.assertNotIn("type_name_s", features.columns)
        with self.assertRaisesRegex(ValueError, "type_name_s"):
            build_feature_frame(make_frame().drop(columns="type_name_s"), include_case_type=True)

    def test_model_pipeline_contains_preprocessor_and_estimator(self) -> None:
        pipeline = build_model_pipeline(DummyClassifier(strategy="most_frequent"))
        self.assertEqual(set(pipeline.named_steps), {"preprocessor", "classifier"})

    def test_cumulative_ordinal_classifier_returns_valid_probabilities(self) -> None:
        frame = make_frame()
        features = build_feature_frame(frame)
        model = CumulativeOrdinalClassifier(random_state=7).fit(features, frame["band"])
        probabilities = model.predict_proba(features)
        self.assertEqual(probabilities.shape, (len(frame), len(BAND_LABELS)))
        self.assertTrue((probabilities >= 0).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_transfer_loader_validates_and_keeps_identifier_free_inputs(self) -> None:
        transfer_rows = pd.DataFrame(
            {
                "category": ["IPC s.302", "IPC s.498A"],
                "dist_code": ["01", "02"],
                "type_name_s": ["crl.a", "crl.m"],
                "date_of_filing": ["2013-01-01", "2016-12-01"],
                "band": [BAND_LABELS[0], BAND_LABELS[3]],
            }
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "transfer.csv"
            transfer_rows.to_csv(path, index=False)
            loaded = load_transfer_dataset(path)

        self.assertEqual(len(loaded), 2)
        self.assertFalse({"ddl_case_id", "cino"}.intersection(loaded.columns))

    def test_transfer_loader_rejects_case_identifiers(self) -> None:
        transfer_rows = pd.DataFrame(
            {
                "category": ["IPC s.302"],
                "dist_code": ["01"],
                "type_name_s": ["crl.a"],
                "date_of_filing": ["2013-01-01"],
                "band": [BAND_LABELS[0]],
                "ddl_case_id": ["excluded"],
            }
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "transfer.csv"
            transfer_rows.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "unsupported columns"):
                load_transfer_dataset(path)


class PhaseTwoMetricTests(unittest.TestCase):
    def test_classification_metrics_include_ordered_error(self) -> None:
        actual = np.array(BAND_LABELS)
        predicted = np.array([BAND_LABELS[0], BAND_LABELS[2], BAND_LABELS[2], BAND_LABELS[1]])
        metrics = classification_metrics(actual, predicted)
        self.assertEqual(metrics["confusion_matrix"].shape, (4, 4))
        self.assertAlmostEqual(metrics["mean_absolute_band_distance"], 0.75)
        self.assertEqual(list(metrics["per_band"].index), list(BAND_LABELS))

    def test_long_delay_metrics_and_calibration(self) -> None:
        actual = np.array(BAND_LABELS * 2)
        probabilities = np.tile([0.6, 0.2, 0.1, 0.1], (8, 1)).astype(float)
        probabilities[2] = [0.1, 0.1, 0.5, 0.3]
        probabilities[3] = [0.1, 0.1, 0.2, 0.6]
        metrics = long_delay_metrics(actual, probabilities)
        self.assertIn("pr_auc", metrics)
        self.assertIn("precision_at_10%", metrics)
        self.assertEqual(metrics["confusion_matrix"].shape, (2, 2))
        calibration = calibration_table(actual, probabilities, n_bins=3)
        self.assertEqual(set(calibration["band"]), set(BAND_LABELS))
        self.assertTrue(calibration["observed_fraction"].between(0, 1).all())

    def test_top_k_metrics_average_tied_scores(self) -> None:
        actual = np.array(BAND_LABELS * 2)
        constant_probabilities = np.tile([0.6, 0.1, 0.2, 0.1], (8, 1))
        metrics = long_delay_metrics(actual, constant_probabilities)
        self.assertAlmostEqual(metrics["precision_at_10%"], 0.5)
        self.assertAlmostEqual(metrics["recall_at_10%"], 0.125)

    def test_long_delay_threshold_uses_best_validation_f1(self) -> None:
        actual = np.array(BAND_LABELS)
        probabilities = np.array(
            [
                [0.9, 0.0, 0.1, 0.0],
                [0.8, 0.0, 0.2, 0.0],
                [0.3, 0.0, 0.7, 0.0],
                [0.1, 0.0, 0.9, 0.0],
            ]
        )

        selection = select_long_delay_threshold(actual, probabilities)

        self.assertAlmostEqual(selection["threshold"], 0.7)
        self.assertEqual(selection["f1"], 1.0)
        self.assertEqual(selection["precision"], 1.0)
        self.assertEqual(selection["recall"], 1.0)

    def test_historical_baseline_falls_back_to_train_prior(self) -> None:
        train = pd.DataFrame({"dist_code": ["01", "01", "02"]})
        baseline = HistoricalBandBaseline().fit(
            train,
            [BAND_LABELS[0], BAND_LABELS[0], BAND_LABELS[1]],
        )
        evaluation = pd.DataFrame({"dist_code": ["01", "99"]})
        probabilities = baseline.predict_proba(evaluation)
        self.assertEqual(probabilities[0, 0], 1.0)
        self.assertAlmostEqual(probabilities[1, 0], 2 / 3)
        self.assertAlmostEqual(probabilities[1, 1], 1 / 3)


if __name__ == "__main__":
    unittest.main()
