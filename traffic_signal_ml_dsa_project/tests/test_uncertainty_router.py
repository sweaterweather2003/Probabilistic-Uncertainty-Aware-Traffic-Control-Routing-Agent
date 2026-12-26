import tempfile
import unittest
from pathlib import Path

from ml.uncertainty_router import TrafficForecastRouter
from ml.decision_trace import DecisionTrace
from simulation.network_simulator import (
    NetworkSimulationConfig,
    NetworkTrafficSimulator,
)


class FakeForecaster:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict_intervals(self, feature_rows):
        return [
            (
                self.prediction,
                self.prediction - 1,
                self.prediction + 1,
            )
            for _ in feature_rows
        ]


class AlwaysEscalate:
    def should_escalate(self, features):
        return True


class TrafficForecastRouterTests(unittest.TestCase):
    def test_fit_predict_and_save_load(self):
        features = [
            {"prediction": 0.0, "uncertainty": 10.0},
            {"prediction": 1.0, "uncertainty": 8.0},
            {"prediction": 9.0, "uncertainty": 2.0},
            {"prediction": 10.0, "uncertainty": 0.0},
        ]
        labels = [0.0, 0.0, 1.0, 1.0]

        router = TrafficForecastRouter(threshold=0.5).fit(features, labels)

        low = float(router.predict_probability(features[0])[0])
        high = float(router.predict_probability(features[-1])[0])
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "router.joblib"
            router.save(path)
            loaded = TrafficForecastRouter.load(path)
            self.assertEqual(loaded.feature_names, router.feature_names)
            self.assertAlmostEqual(
                float(loaded.predict_probability(features[-1])[0]),
                high,
            )

    def test_simulator_uses_reference_forecaster_after_escalation(self):
        config = NetworkSimulationConfig(
            steps=1,
            arrivals_per_step=0,
        )
        simulator = NetworkTrafficSimulator(
            config,
            lane_forecaster=FakeForecaster(1.0),
            forecast_router=AlwaysEscalate(),
            reference_lane_forecaster=FakeForecaster(8.0),
        )

        simulator.reset()

        self.assertTrue(
            all(
                prediction == 8.0
                for prediction in simulator.current_forecast.values()
            )
        )
        self.assertTrue(
            all(
                uncertainty == 1.0
                for uncertainty in simulator.current_forecast_uncertainty.values()
            )
        )

    def test_simulator_writes_decision_and_outcome_trace(self):
        config = NetworkSimulationConfig(
            steps=1,
            arrivals_per_step=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            trace_path = Path(directory) / "trace.jsonl"
            trace = DecisionTrace(trace_path, pipeline="agentic")
            simulator = NetworkTrafficSimulator(
                config,
                lane_forecaster=FakeForecaster(1.0),
                forecast_router=AlwaysEscalate(),
                reference_lane_forecaster=FakeForecaster(8.0),
                decision_trace=trace,
            )

            simulator.reset()
            simulator.step("uncertainty_spillback")

            records = [
                __import__("json").loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]
            trace.close()
            self.assertTrue(any(row["kind"] == "decision" for row in records))
            self.assertTrue(any(row["kind"] == "outcome" for row in records))
            self.assertTrue(
                all(row["pipeline"] == "agentic" for row in records)
            )

    def test_active_trace_pairs_rf_and_agentic_from_same_state(self):
        config = NetworkSimulationConfig(
            steps=1,
            arrivals_per_step=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            trace_path = Path(directory) / "active.jsonl"
            trace = DecisionTrace(trace_path, pipeline="active")
            simulator = NetworkTrafficSimulator(
                config,
                lane_forecaster=FakeForecaster(1.0),
                forecast_router=AlwaysEscalate(),
                reference_lane_forecaster=FakeForecaster(8.0),
                decision_trace=trace,
            )

            simulator.reset()
            simulator.step("uncertainty_spillback")

            records = [
                __import__("json").loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]
            trace.close()
            decisions = [
                row for row in records if row["kind"] == "decision"
            ]
            outcomes = [
                row for row in records if row["kind"] == "outcome"
            ]
            self.assertEqual(
                {row["pipeline"] for row in decisions},
                {"rf", "agentic"},
            )
            self.assertEqual(
                {row["pipeline"] for row in outcomes},
                {"rf", "agentic"},
            )
            self.assertTrue(
                all(row["source"] == "pygame" for row in records)
            )
            rf_outcome = next(
                row for row in outcomes if row["pipeline"] == "rf"
            )
            agentic_outcome = next(
                row for row in outcomes if row["pipeline"] == "agentic"
            )
            self.assertEqual(rf_outcome["selected_prediction"], 1.0)
            self.assertEqual(agentic_outcome["selected_prediction"], 8.0)
            self.assertEqual(rf_outcome["actual"], agentic_outcome["actual"])

if __name__ == "__main__":
    unittest.main()
