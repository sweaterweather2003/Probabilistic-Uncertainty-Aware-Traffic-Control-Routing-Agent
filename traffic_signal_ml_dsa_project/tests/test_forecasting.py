import csv
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ml.dataset import discover_flow_datasets, load_flow_series
from ml.forecasting import load_or_train, train
from ml.network_forecasting import (
    AdaptiveConformalCalibrator,
    ApproachArrivalForecaster,
    load_pems_splits,
)


class MultiDatasetForecastingTests(unittest.TestCase):
    def _write_sensor_csv(self, path, values):
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["sensor_001", "sensor_002"])
            writer.writerows(zip(values, values))

    def test_discovery_includes_traffic_data_and_excludes_edge_or_report_csvs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_sensor_csv(root / "sensors.csv", range(30))
            (root / "roads.csv").write_text(
                "from,to,cost\n1,2,3.0\n", encoding="utf-8"
            )
            (root / "vehicle_report.csv").write_text(
                "step,vehicle_id,path\n1,2,1 - 2\n", encoding="utf-8"
            )

            self.assertEqual(
                [path.name for path in discover_flow_datasets(root)],
                ["sensors.csv"],
            )

    def test_network_logs_are_split_by_run_and_intersection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "network_log.csv"
            with path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(
                    ["run_id", "step", "intersection", "queue_north", "queue_east",
                     "queue_south", "queue_west"]
                )
                for run_id in ("run-a", "run-b"):
                    for step in range(20):
                        writer.writerow([run_id, step, "A", step, 0, 0, 0])

            sequences = load_flow_series(path)

            self.assertEqual(len(sequences), 2)
            self.assertTrue(all(len(values) == 20 for _, values in sequences))
            self.assertTrue(
                all(np.array_equal(values, np.arange(20) / 4) for _, values in sequences)
            )

    def test_malformed_log_row_is_reported_without_discarding_the_whole_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "network_log.csv"
            with path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(
                    ["run_id", "step", "queue_north", "queue_east", "queue_south",
                     "queue_west"]
                )
                for step in range(20):
                    writer.writerow(["run-a", step, step, 0, 0, 0])
                csv_file.write(
                    "run-a,20,20,0,0,0run-b,0,1,0,0,0\n"
                )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sequences = load_flow_series(path)

            self.assertTrue(
                any(
                    "Skipped 1 malformed CSV record" in str(item.message)
                    for item in caught
                )
            )
            self.assertIn(
                "Repair or exclude this file",
                str(caught[0].message),
            )
            self.assertEqual(len(sequences), 1)
            self.assertEqual(len(sequences[0][1]), 20)

    def test_training_uses_all_sibling_datasets_and_reports_holdout_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_values = np.arange(180, dtype=float) + 10
            second_values = 1000 + 2 * np.arange(180, dtype=float)
            first_path = root / "first.csv"
            self._write_sensor_csv(first_path, first_values)
            self._write_sensor_csv(root / "second.csv", second_values)
            model_dir = root / "models"
            model_dir.mkdir()

            with patch("ml.forecasting.MODEL_DIR", model_dir):
                model, metrics, saved_path = train(
                    first_path,
                    model_name="historical_average",
                    lookback=4,
                )

            expected_names = ("first.csv", "second.csv")
            self.assertEqual(model.training_dataset_names, expected_names)
            self.assertEqual(metrics["datasets"], list(expected_names))
            self.assertEqual(set(metrics["per_dataset"]["test"]), set(expected_names))
            self.assertGreater(metrics["train_samples"], 0)
            self.assertGreater(metrics["validation_samples"], 0)
            self.assertGreater(metrics["test_samples"], 0)
            self.assertIn("assessment", metrics["fit_diagnostics"])
            self.assertTrue(saved_path.exists())

            train_target_end = 4 + int(0.70 * (len(first_values) - 4))
            expected_training_mean = float(np.mean(first_values[4:train_target_end]))
            self.assertAlmostEqual(
                model.normalizers["first.csv"]["mean"],
                expected_training_mean,
            )
            restored = load_or_train(
                first_path,
                model_name="historical_average",
                lookback=4,
            )
            self.assertAlmostEqual(
                restored.predict_online([first_values[-4]] * 4),
                model.predict_online([first_values[-4]] * 4),
            )

    def test_pems_forecaster_uses_chronological_splits_and_converts_simulation_units(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "PEMS04.npz"
            time = np.arange(120, dtype=float)
            values = np.stack(
                [
                    20 + sensor * 5 + time * 0.1 + np.sin(time / (4 + sensor))
                    for sensor in range(4)
                ],
                axis=1,
            )[:, :, None]
            np.savez_compressed(path, data=values)

            splits, datasets = load_pems_splits(
                path,
                lookback=5,
                max_samples_per_dataset=200,
            )
            forecaster = ApproachArrivalForecaster(n_estimators=8).fit_pems(
                path,
                max_samples_per_dataset=200,
            )

        self.assertEqual(datasets[0]["name"], "PEMS04.npz")
        self.assertEqual(datasets[0]["train_end_time_index"], 84)
        self.assertEqual(datasets[0]["validation_end_time_index"], 102)
        self.assertEqual(splits["train"][0].shape, (200, 5))
        self.assertEqual(splits["validation"][0].shape, (72, 5))
        self.assertEqual(splits["calibration"][0].shape, (72, 5))
        self.assertTrue(forecaster.pems_trained)
        self.assertGreater(forecaster.pems_validation_samples, 0)
        self.assertGreaterEqual(forecaster.pems_validation_mae, 0)
        self.assertEqual(forecaster.calibration_blocks, 8)

        forecaster.set_simulation_reference(0.5)
        calibrator = forecaster.new_adaptive_calibrator()
        self.assertEqual(len(calibrator.scores), forecaster.calibration_blocks)
        self.assertEqual(
            len(calibrator.residuals),
            forecaster.pems_calibration_samples,
        )
        prediction, lower, upper = forecaster.predict_interval(
            [0.0] * 5 + [0.0] * 7
        )
        self.assertTrue(np.isfinite([prediction, lower, upper]).all())
        self.assertGreaterEqual(lower, 0)
        self.assertLessEqual(lower, prediction)
        self.assertGreaterEqual(upper, prediction)

    def test_optional_pems_test_split_is_separate_from_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "PEMS04.npz"
            time = np.arange(120, dtype=float)
            values = np.stack(
                [
                    20 + sensor * 5 + time * 0.1 + np.sin(time / (4 + sensor))
                    for sensor in range(4)
                ],
                axis=1,
            )[:, :, None]
            np.savez_compressed(path, data=values)

            splits, datasets = load_pems_splits(
                path,
                lookback=5,
                max_samples_per_dataset=500,
                include_test_split=True,
            )
            forecaster = ApproachArrivalForecaster(n_estimators=8).fit_pems(
                path,
                max_samples_per_dataset=500,
                include_test_split=True,
            )

        self.assertEqual(
            set(splits),
            {"train", "validation", "calibration", "test"},
        )
        self.assertEqual(datasets[0]["train_end_time_index"], 72)
        self.assertEqual(datasets[0]["validation_end_time_index"], 90)
        self.assertEqual(datasets[0]["calibration_end_time_index"], 102)
        self.assertEqual(len(splits["calibration"][1]), 48)
        self.assertEqual(len(splits["test"][1]), 72)
        self.assertEqual(forecaster.pems_calibration_samples, 48)
        self.assertEqual(forecaster.pems_test_samples, 72)

    def test_adaptive_conformal_expands_after_an_uncovered_observation(self):
        calibrator = AdaptiveConformalCalibrator(
            initial_scores=[1.0, 2.0],
            target_miscoverage=0.05,
            adaptation_rate=0.01,
        )
        _, lower, upper = calibrator.predict_interval(0.0)

        self.assertFalse(calibrator.observe(0.0, 50.0, lower, upper))
        prediction, next_lower, next_upper = calibrator.predict_interval(0.0)

        self.assertEqual(prediction, 0.0)
        self.assertLess(calibrator.adaptive_miscoverage, 0.05)
        self.assertGreater(next_upper - next_lower, upper - lower)
        self.assertEqual(calibrator.observations, 1)
        self.assertEqual(calibrator.empirical_coverage, 0.0)

    def test_adaptive_conformal_validates_configuration(self):
        with self.assertRaisesRegex(ValueError, "Target miscoverage"):
            AdaptiveConformalCalibrator(target_miscoverage=1.0)
        with self.assertRaisesRegex(ValueError, "Adaptation rate"):
            AdaptiveConformalCalibrator(adaptation_rate=0.0)


if __name__ == "__main__":
    unittest.main()
