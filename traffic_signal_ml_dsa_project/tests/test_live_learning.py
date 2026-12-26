import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import joblib
import numpy as np

from config import SimulationConfig
from ml.dataset import aggregate_flow, load_flow_csv
from ml.forecasting import model_cache_path
from ml.metrics import LOCAL_OCCUPANCY_THRESHOLDS, congestion_metrics
from ml.online_learning import OnlineQueueLearner
from simulation.simulator import TrafficSimulator as LegacyTrafficSimulator
from simulation.traffic_simulator import TrafficSimulator


class OnlineQueueLearnerTests(unittest.TestCase):
    def test_legacy_simulator_import_uses_supported_engine(self):
        self.assertIs(LegacyTrafficSimulator, TrafficSimulator)

    def test_pems_npz_loads_flow_channel_not_edge_costs(self):
        archive = np.load("data/PEMS04.npz")
        expected = archive["data"][:, :, 0].mean(axis=1)

        frame = load_flow_csv("data/PEMS04.npz")
        actual = aggregate_flow(frame)

        self.assertEqual(frame.shape, (16992, 307))
        self.assertAlmostEqual(float(actual[0]), float(expected[0]))

    def test_pems_edge_csv_is_rejected_as_training_history(self):
        with self.assertRaisesRegex(ValueError, "road-edge list"):
            load_flow_csv("data/PEMS04.csv")

    def test_pems_model_cache_is_separate_from_legacy_models(self):
        self.assertEqual(
            model_cache_path("data/PEMS04.npz").name,
            "random_forest_PEMS04_h1_lb12.joblib",
        )

    def test_congestion_metrics_report_matrix_and_high_gini(self):
        metrics = congestion_metrics(
            [0.1, 0.2, 0.7, 0.9],
            [0.1, 0.2, 0.7, 0.9],
            [1 / 3, 2 / 3],
            ["low", "medium", "high"],
        )

        self.assertEqual(metrics["confusion_matrix"], [[2, 0, 0], [0, 0, 0], [0, 0, 2]])
        self.assertEqual(metrics["high_congestion_gini"], 1.0)
        self.assertEqual(metrics["macro_f1"], 2 / 3)
        self.assertEqual(metrics["f1"]["low"], 1.0)
        self.assertEqual(metrics["f1"]["medium"], 0.0)
        self.assertEqual(metrics["f1"]["high"], 1.0)

    def test_local_occupancy_thresholds_separate_medium_and_near_capacity(self):
        metrics = congestion_metrics(
            [0.2, 0.7, 0.95],
            [0.2, 0.7, 0.95],
            LOCAL_OCCUPANCY_THRESHOLDS,
            ["low", "medium", "high"],
        )

        self.assertEqual(metrics["confusion_matrix"], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["high_congestion_gini"], 1.0)

    def test_model_trains_and_reloads_saved_state(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "online_model.joblib"
            learner = OnlineQueueLearner(model_path)

            for index in range(16):
                features = [index / 20, 0.1, 0.2, 0.3, 0.2, 1.0, 0.5]
                local_occupancy = (0.1, 0.65, 0.95)[index % 3]
                learner.observe(
                    features,
                    index % 8,
                    queue_capacity=8,
                    congestion_target=local_occupancy,
                    previous_queue=(index - 1) % 8,
                )

            self.assertTrue(learner.trained)
            self.assertIsNotNone(learner.predict(features, queue_capacity=8))
            self.assertEqual(learner.samples_seen, 16)
            self.assertIsNotNone(learner.mean_absolute_error)
            metrics = learner.rolling_congestion_metrics
            self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), 8)
            self.assertIsNotNone(metrics["high_congestion_gini"])
            self.assertIn("f1", metrics)
            self.assertGreaterEqual(metrics["macro_f1"], 0)
            run_metrics = learner.run_metrics
            self.assertEqual(run_metrics["evaluated_samples"], 8)
            self.assertGreaterEqual(run_metrics["mae"], 0)
            self.assertGreaterEqual(run_metrics["rmse"], 0)
            self.assertEqual(
                run_metrics["baselines"]["evaluated_samples"],
                8,
            )
            summary = learner.terminal_summary()
            self.assertIn("Same-window baselines", summary)
            self.assertIn("fresh model trained during this game", summary)
            self.assertIn("Prequential test", summary)
            self.assertIn("Last scored queue forecast", summary)
            self.assertIn(
                "Peak-local-occupancy confusion matrix",
                summary,
            )
            learner.finish_run()
            self.assertIn("Completed-run queue MAE history", learner.terminal_summary())
            learner.save()

            restored = OnlineQueueLearner(model_path)
            self.assertTrue(restored.trained)
            self.assertEqual(restored.samples_seen, 16)
            self.assertEqual(restored.run_history, learner.run_history)
            self.assertIn("Run 1:", restored.terminal_summary())
            self.assertEqual(restored.rolling_congestion_metrics, metrics)
            self.assertAlmostEqual(
                restored.predict(features, queue_capacity=8),
                learner.predict(features, queue_capacity=8),
            )

    def test_queue_model_learns_the_change_from_the_previous_queue(self):
        learner = OnlineQueueLearner(load_existing=False)
        learner.trained = True
        features = [0.1, 0.2, 0.3]

        with patch.object(
            learner.model,
            "predict",
            return_value=np.asarray([0.0]),
        ), patch.object(learner.model, "partial_fit") as update_model:
            learner.observe(
                features,
                next_queue=12,
                queue_capacity=20,
                previous_queue=10,
            )

        trained_target = update_model.call_args.args[1]
        self.assertAlmostEqual(float(trained_target[0]), 0.1)
        self.assertAlmostEqual(
            float(update_model.call_args.args[0][0, -1]),
            np.log1p(0.5) / np.sqrt(4),
        )

    def test_large_queue_features_train_without_parameter_divergence(self):
        with tempfile.TemporaryDirectory() as directory:
            learner = OnlineQueueLearner(
                Path(directory) / "online_model.joblib",
                load_existing=False,
            )
            queue_capacity = 1200
            features = [75.0] * 269
            for index in range(1200):
                previous_queue = 9000 + index * 2
                queue_change = 4 if index % 2 else -3
                learner.observe(
                    features,
                    next_queue=previous_queue + queue_change,
                    queue_capacity=queue_capacity,
                    previous_queue=previous_queue,
                )

            self.assertTrue(learner.trained)
            self.assertTrue(np.isfinite(learner.model.coef_).all())
            self.assertLess(
                float(np.max(np.abs(learner.model.coef_))),
                learner.MAX_STABLE_PARAMETER,
            )
            prepared, _, _ = learner._prepare_features(
                features,
                queue_capacity,
                previous_queue=previous_queue,
            )
            candidate_queue = previous_queue + float(
                learner.model.predict(prepared)[0]
            ) * queue_capacity
            self.assertGreater(candidate_queue, queue_capacity)
            self.assertIsNone(learner.checkpoint_reset_reason)

    def test_old_feature_checkpoint_resets_model_but_keeps_run_history(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "online_model.joblib"
            learner = OnlineQueueLearner(model_path, load_existing=False)
            for index in range(8):
                learner.observe(
                    [0.1, 0.2, 0.3],
                    next_queue=index,
                    queue_capacity=20,
                    previous_queue=max(0, index - 1),
                )
            learner.run_history = [
                {
                    "run_number": 1,
                    "evaluated_samples": 1,
                    "active_mae": 1.0,
                    "candidate_mae": 2.0,
                    "persistence_mae": 1.0,
                    "moving_average_mae": 1.0,
                    "feature_version": 1,
                }
            ]
            learner.save()
            saved = joblib.load(model_path)
            saved["feature_version"] = 1
            joblib.dump(saved, model_path)

            restored = OnlineQueueLearner(model_path)

            self.assertFalse(restored.trained)
            self.assertEqual(restored.samples_seen, 0)
            self.assertEqual(restored.run_history, learner.run_history)
            self.assertIn("older feature format", restored.checkpoint_reset_reason)

    def test_queue_forecast_can_exceed_nominal_capacity(self):
        learner = OnlineQueueLearner(load_existing=False)
        learner.trained = True
        learner._run_candidate_queue_errors.extend([0.1] * 32)
        learner._run_persistence_queue_errors.extend([2.0] * 32)
        learner._run_moving_average_queue_errors.extend([1.0] * 32)

        with patch.object(
            learner.model,
            "predict",
            return_value=np.asarray([0.1]),
        ), patch.object(learner.model, "partial_fit"):
            learner.observe(
                [0.1, 0.2],
                next_queue=28,
                queue_capacity=20,
                previous_queue=25,
            )

        self.assertEqual(learner.last_scored_queue_candidate_prediction, 27.0)

    def test_queue_predictor_uses_candidate_only_after_beating_baselines(self):
        learner = OnlineQueueLearner(load_existing=False)
        learner.trained = True
        learner._run_candidate_queue_errors.extend([0.5] * 32)
        learner._run_persistence_queue_errors.extend([1.0] * 32)
        learner._run_moving_average_queue_errors.extend([0.8] * 32)

        with patch.object(
            learner.model,
            "predict",
            return_value=np.asarray([0.1]),
        ):
            prediction = learner.predict(
                [0.1, 0.2],
                queue_capacity=20,
                previous_queue=5,
            )

        self.assertEqual(learner._selected_queue_predictor(), "online_model")
        self.assertAlmostEqual(prediction, 7.0)

        learner._run_candidate_queue_errors.extend([2.0] * 32)
        learner._run_persistence_queue_errors.extend([0.1] * 32)
        learner._run_moving_average_queue_errors.extend([0.9] * 32)
        self.assertEqual(learner._selected_queue_predictor(), "persistence")
        with patch.object(
            learner.model,
            "predict",
            return_value=np.asarray([0.1]),
        ):
            prediction = learner.predict(
                [0.1, 0.2],
                queue_capacity=20,
                previous_queue=5,
            )
        self.assertEqual(prediction, 5.0)

    def test_metrics_separate_active_queue_predictor_from_model_candidate(self):
        learner = OnlineQueueLearner(load_existing=False)
        learner.trained = True
        learner._run_candidate_queue_errors.extend([2.0] * 32)
        learner._run_persistence_queue_errors.extend([0.1] * 32)
        learner._run_moving_average_queue_errors.extend([1.0] * 32)

        with patch.object(
            learner.model,
            "predict",
            return_value=np.asarray([0.1]),
        ), patch.object(learner.model, "partial_fit"):
            learner.observe(
                [0.1, 0.2],
                next_queue=5,
                queue_capacity=20,
                previous_queue=5,
            )

        metrics = learner.run_metrics
        self.assertEqual(metrics["selected_predictor"], "persistence")
        self.assertEqual(metrics["mae"], 0.0)
        self.assertEqual(metrics["candidate_mae"], 2.0)

    def test_fresh_learner_ignores_existing_checkpoint_without_loading_it(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "online_model.joblib"
            persisted = OnlineQueueLearner(model_path)
            for index in range(10):
                persisted.observe(
                    [index / 10, 0.2, 0.3],
                    index,
                    queue_capacity=20,
                    previous_queue=max(0, index - 1),
                )
            persisted.save()

            fresh = OnlineQueueLearner(model_path, load_existing=False)

            self.assertFalse(fresh.loaded_from_checkpoint)
            self.assertFalse(fresh.trained)
            self.assertEqual(fresh.samples_seen, 0)
            self.assertIsNone(fresh.predict([0.1, 0.2, 0.3], queue_capacity=20))

    def test_concurrent_checkpoint_saves_use_distinct_temporary_files(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "online_model.joblib"
            learners = [OnlineQueueLearner(model_path) for _ in range(2)]
            learners[0].samples_seen = 11
            learners[1].samples_seen = 22

            with ThreadPoolExecutor(max_workers=2) as executor:
                list(executor.map(lambda learner: learner.save(), learners))

            restored = OnlineQueueLearner(model_path)
            self.assertIn(restored.samples_seen, {11, 22})
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])
            self.assertEqual(list(Path(directory).glob(".*.tmp")), [])

    def test_checkpoint_save_propagates_permission_error_and_cleans_temp_file(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "online_model.joblib"
            learner = OnlineQueueLearner(model_path)

            with patch.object(Path, "replace", side_effect=PermissionError("file is locked")):
                with self.assertRaisesRegex(PermissionError, "file is locked"):
                    learner.save()

            self.assertEqual(list(Path(directory).glob(".*.tmp")), [])

    def test_arrivals_vary_around_configured_mean(self):
        simulator = TrafficSimulator(SimulationConfig(seed=21, arrivals_per_step=4))
        arrivals = [simulator._sample_arrivals() for _ in range(5000)]

        self.assertAlmostEqual(sum(arrivals) / len(arrivals), 4.0, delta=0.15)

if __name__ == "__main__":
    unittest.main()