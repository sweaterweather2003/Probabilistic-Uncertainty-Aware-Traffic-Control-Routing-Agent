from pathlib import Path
from collections import deque
import os
import tempfile
import time

import joblib
import numpy as np
from sklearn.linear_model import SGDRegressor

from ml.metrics import LOCAL_OCCUPANCY_THRESHOLDS, congestion_metrics


def _format_table(headers, rows):
    """Format a small terminal table with aligned columns."""
    widths = [
        max(len(str(header)), *(len(str(row[index])) for row in rows))
        for index, header in enumerate(headers)
    ]

    def render(values):
        return " | ".join(
            str(value).ljust(width)
            for value, width in zip(values, widths)
        )

    separator = "-+-".join("-" * width for width in widths)
    lines = [render(headers), separator]
    lines.extend(render(row) for row in rows)
    return "\n".join(lines)


class OnlineQueueLearner:
    WARMUP_SAMPLES = 8
    SAVE_INTERVAL = 10
    METRIC_WINDOW = 500
    PREDICTOR_SELECTION_WINDOW = 100
    PREDICTOR_SELECTION_MIN_SAMPLES = 32
    FEATURE_VERSION = 2
    MAX_STABLE_PARAMETER = 10_000.0

    def __init__(self, model_path=None, load_existing=True):
        self.model_path = Path(model_path) if model_path else (
            Path(__file__).resolve().parents[1]
            / "models_saved"
            / "interactive_queue_sgd.joblib"
        )
        self.model = self._build_model()
        self.loaded_from_checkpoint = False
        self.checkpoint_reset_reason = None
        self.samples_seen = 0
        self.evaluated_samples = 0
        self.absolute_error_sum = 0.0
        self.active_evaluated_samples = 0
        self.active_absolute_error_sum = 0.0
        self.trained = False
        self.last_observed_queue = None
        self.last_observed_congestion = None
        self.feature_count = None
        self._warmup_features = []
        self._warmup_targets = []
        self.congestion_model = self._build_model()
        self.congestion_trained = False
        self._congestion_warmup_features = []
        self._congestion_warmup_targets = []
        self._metric_actual = deque(maxlen=self.METRIC_WINDOW)
        self._metric_predicted = deque(maxlen=self.METRIC_WINDOW)
        self._metric_candidate_predicted = deque(maxlen=self.METRIC_WINDOW)
        self._selection_congestion_actual = deque(
            maxlen=self.PREDICTOR_SELECTION_WINDOW
        )
        self._selection_congestion_candidate = deque(
            maxlen=self.PREDICTOR_SELECTION_WINDOW
        )
        self._selection_congestion_persistence = deque(
            maxlen=self.PREDICTOR_SELECTION_WINDOW
        )
        self._baseline_queue_history = deque(maxlen=4)
        self.run_history = []
        self._reset_run_metrics()

        if load_existing and self.model_path.exists():
            saved = joblib.load(self.model_path)
            self.loaded_from_checkpoint = True
            saved_feature_version = saved.get("feature_version", 1)
            has_local_congestion_model = "congestion_model" in saved
            self.model = saved["model"]
            self.samples_seen = saved["samples_seen"]
            self.evaluated_samples = saved["evaluated_samples"]
            self.absolute_error_sum = saved["absolute_error_sum"]
            self.active_evaluated_samples = saved.get(
                "active_evaluated_samples", 0
            )
            self.active_absolute_error_sum = saved.get(
                "active_absolute_error_sum", 0.0
            )
            self.trained = saved["trained"]
            self.last_observed_queue = saved.get("last_observed_queue")
            self.last_observed_congestion = saved.get(
                "last_observed_congestion"
            )
            self._warmup_features = saved["warmup_features"]
            self._warmup_targets = saved["warmup_targets"]
            self.run_history = saved.get("run_history", [])
            self.feature_count = saved.get("feature_count")
            if self.feature_count is None and self._warmup_features:
                self.feature_count = len(self._warmup_features[0])
            self.congestion_model = saved.get(
                "congestion_model", self._build_model()
            )
            self.congestion_trained = saved.get("congestion_trained", False)
            self._congestion_warmup_features = saved.get(
                "congestion_warmup_features", []
            )
            self._congestion_warmup_targets = saved.get(
                "congestion_warmup_targets", []
            )
            if has_local_congestion_model:
                self._metric_actual.extend(saved.get("metric_actual", []))
                self._metric_predicted.extend(saved.get("metric_predicted", []))
                self._metric_candidate_predicted.extend(
                    saved.get(
                        "metric_candidate_predicted",
                        saved.get("metric_predicted", []),
                    )
                )
            if (
                saved_feature_version != self.FEATURE_VERSION
                or self._model_is_unstable(self.model)
                or self._model_is_unstable(self.congestion_model)
            ):
                feature_count = (
                    self.feature_count
                    or getattr(self.model, "n_features_in_", 0)
                    or 0
                )
                self._reset_for_new_feature_space(feature_count)
                self.checkpoint_reset_reason = (
                    "The saved learner used an older feature format or "
                    "unstable parameters; its model was reset for stable "
                    "retraining. Past run scores were retained."
                )

    def _build_model(self):
        return SGDRegressor(
            loss="squared_error",
            penalty="l2",
            alpha=0.0005,
            learning_rate="constant",
            eta0=0.001,
            random_state=42,
        )

    def _model_is_unstable(self, model):
        coefficients = getattr(model, "coef_", None)
        intercept = getattr(model, "intercept_", None)
        if coefficients is None or not coefficients.size or intercept is None:
            return False
        return (
            not np.isfinite(coefficients).all()
            or not np.isfinite(intercept).all()
            or np.max(np.abs(coefficients)) > self.MAX_STABLE_PARAMETER
            or np.max(np.abs(intercept)) > self.MAX_STABLE_PARAMETER
        )

    def _reset_unstable_models(self, feature_count):
        reset_messages = []
        if self.trained and self._model_is_unstable(self.model):
            self.model = self._build_model()
            self.trained = False
            self._warmup_features.clear()
            self._warmup_targets.clear()
            reset_messages.append("queue regressor")
        if self.congestion_trained and self._model_is_unstable(
            self.congestion_model
        ):
            self.congestion_model = self._build_model()
            self.congestion_trained = False
            self._congestion_warmup_features.clear()
            self._congestion_warmup_targets.clear()
            reset_messages.append("congestion regressor")
        if reset_messages:
            self.feature_count = feature_count
            self.checkpoint_reset_reason = (
                "Numerically unstable "
                + " and ".join(reset_messages)
                + " reset and began warm-up again."
            )

    def _reset_run_metrics(self):
        self.run_samples_seen = 0
        self.run_evaluated_samples = 0
        self.run_absolute_error_sum = 0.0
        self.run_candidate_absolute_error_sum = 0.0
        self.run_squared_error_sum = 0.0
        self.run_actual_sum = 0.0
        self.run_actual_squared_sum = 0.0
        self._run_metric_actual = []
        self._run_metric_predicted = []
        self._run_metric_candidate_predicted = []
        self._run_selection_congestion_actual = []
        self._run_selection_congestion_candidate = []
        self._run_selection_congestion_persistence = []
        self._run_candidate_queue_errors = deque(
            maxlen=self.PREDICTOR_SELECTION_WINDOW
        )
        self._run_persistence_queue_errors = deque(
            maxlen=self.PREDICTOR_SELECTION_WINDOW
        )
        self._run_moving_average_queue_errors = deque(
            maxlen=self.PREDICTOR_SELECTION_WINDOW
        )
        self.last_scored_queue_prediction = None
        self.last_scored_queue_candidate_prediction = None
        self.last_scored_queue_actual = None
        self.last_scored_queue_predictor = None
        self._run_finalized = False
        self.run_persistence_absolute_error_sum = 0.0
        self.run_persistence_squared_error_sum = 0.0
        self.run_moving_average_absolute_error_sum = 0.0
        self.run_moving_average_squared_error_sum = 0.0
        self.run_baseline_active_absolute_error_sum = 0.0
        self.run_baseline_candidate_absolute_error_sum = 0.0
        self.run_baseline_evaluated_samples = 0

    def start_new_run(self):
        self.finish_run()
        self._reset_run_metrics()
        self._baseline_queue_history.clear()
        self.last_observed_queue = None
        self.last_observed_congestion = None

    def finish_run(self):
        if self._run_finalized:
            return
        metrics = self.run_metrics
        if metrics is not None:
            baselines = metrics["baselines"]
            run_number = (
                self.run_history[-1]["run_number"] + 1
                if self.run_history
                else 1
            )
            self.run_history.append(
                {
                    "run_number": run_number,
                    "evaluated_samples": metrics["evaluated_samples"],
                    "active_mae": metrics["mae"],
                    "candidate_mae": metrics["candidate_mae"],
                    "persistence_mae": baselines.get("persistence_mae"),
                    "moving_average_mae": baselines.get("moving_average_mae"),
                    "feature_version": self.FEATURE_VERSION,
                }
            )
        self._run_finalized = True

    def _reset_for_new_feature_space(self, feature_count):
        self.model = self._build_model()
        self.loaded_from_checkpoint = False
        self.samples_seen = 0
        self.evaluated_samples = 0
        self.absolute_error_sum = 0.0
        self.active_evaluated_samples = 0
        self.active_absolute_error_sum = 0.0
        self.trained = False
        self.last_observed_queue = None
        self.last_observed_congestion = None
        self._warmup_features = []
        self._warmup_targets = []
        self.congestion_model = self._build_model()
        self.congestion_trained = False
        self._congestion_warmup_features = []
        self._congestion_warmup_targets = []
        self._metric_actual.clear()
        self._metric_predicted.clear()
        self._metric_candidate_predicted.clear()
        self._selection_congestion_actual.clear()
        self._selection_congestion_candidate.clear()
        self._selection_congestion_persistence.clear()
        self._baseline_queue_history.clear()
        self._reset_run_metrics()
        self.feature_count = feature_count

    def _coerce_features(self, features):
        features = np.asarray(features, dtype=float).reshape(1, -1)
        expected = getattr(self.model, "n_features_in_", None)
        if expected is None:
            expected = self.feature_count or features.shape[1]
        if features.shape[1] != expected:
            self._reset_for_new_feature_space(features.shape[1])
            return features
        self.feature_count = expected
        return features

    def _prepare_features(
        self,
        features,
        queue_capacity,
        previous_queue=None,
        previous_congestion=None,
    ):
        values = np.asarray(features, dtype=float).reshape(1, -1)
        if previous_queue is None:
            previous_queue = self.last_observed_queue
        if previous_congestion is None:
            previous_congestion = self.last_observed_congestion
        normalized_previous_queue = (
            0.0
            if previous_queue is None
            else float(previous_queue) / max(1, queue_capacity)
        )
        values = np.concatenate(
            (values, [[normalized_previous_queue]]),
            axis=1,
        )
        values = np.sign(values) * np.log1p(np.abs(values))
        values /= np.sqrt(max(1, values.shape[1]))
        features = self._coerce_features(values)
        self._reset_unstable_models(features.shape[1])
        return (
            features,
            previous_queue,
            previous_congestion,
        )

    def _selected_queue_predictor(self):
        if (
            len(self._run_candidate_queue_errors)
            < self.PREDICTOR_SELECTION_MIN_SAMPLES
        ):
            return "persistence"
        candidate_mae = float(np.mean(self._run_candidate_queue_errors))
        persistence_mae = float(np.mean(self._run_persistence_queue_errors))
        moving_average_mae = float(
            np.mean(self._run_moving_average_queue_errors)
        )
        if candidate_mae < min(persistence_mae, moving_average_mae):
            return "online_model"
        if moving_average_mae < persistence_mae:
            return "moving_average"
        return "persistence"

    def _selected_congestion_predictor(self):
        if (
            len(self._selection_congestion_actual)
            < self.PREDICTOR_SELECTION_MIN_SAMPLES
        ):
            return "persistence"
        candidate_metrics = congestion_metrics(
            self._selection_congestion_actual,
            self._selection_congestion_candidate,
            LOCAL_OCCUPANCY_THRESHOLDS,
            ["low", "medium", "high"],
        )
        persistence_metrics = congestion_metrics(
            self._selection_congestion_actual,
            self._selection_congestion_persistence,
            LOCAL_OCCUPANCY_THRESHOLDS,
            ["low", "medium", "high"],
        )
        return (
            "congestion_model"
            if candidate_metrics["macro_f1"] > persistence_metrics["macro_f1"]
            else "persistence"
        )

    @property
    def mean_absolute_error(self):
        if not self.active_evaluated_samples:
            return None
        return self.active_absolute_error_sum / self.active_evaluated_samples

    @property
    def candidate_mean_absolute_error(self):
        if not self.evaluated_samples:
            return None
        return self.absolute_error_sum / self.evaluated_samples

    @property
    def rolling_congestion_metrics(self):
        if not self._metric_actual:
            return None
        return congestion_metrics(
            self._metric_actual,
            self._metric_predicted,
            LOCAL_OCCUPANCY_THRESHOLDS,
            ["low", "medium", "high"],
        )

    @property
    def rolling_candidate_congestion_metrics(self):
        if not self._metric_actual:
            return None
        return congestion_metrics(
            self._metric_actual,
            self._metric_candidate_predicted,
            LOCAL_OCCUPANCY_THRESHOLDS,
            ["low", "medium", "high"],
        )

    @property
    def run_metrics(self):
        if not self.run_evaluated_samples:
            return None
        mean_actual = self.run_actual_sum / self.run_evaluated_samples
        total_sum_squares = (
            self.run_actual_squared_sum
            - self.run_evaluated_samples * mean_actual**2
        )
        r2 = (
            1.0 - self.run_squared_error_sum / total_sum_squares
            if total_sum_squares > 0
            else None
        )
        return {
            "evaluated_samples": self.run_evaluated_samples,
            "mae": self.run_absolute_error_sum / self.run_evaluated_samples,
            "candidate_mae": (
                self.run_candidate_absolute_error_sum
                / self.run_evaluated_samples
            ),
            "rmse": (
                self.run_squared_error_sum / self.run_evaluated_samples
            ) ** 0.5,
            "r2": r2,
            "selected_predictor": self._selected_queue_predictor(),
            "selection_samples": len(self._run_candidate_queue_errors),
            "congestion": (
                congestion_metrics(
                    self._run_metric_actual,
                    self._run_metric_predicted,
                    LOCAL_OCCUPANCY_THRESHOLDS,
                    ["low", "medium", "high"],
                )
                if self._run_metric_actual
                else None
            ),
            "candidate_congestion": (
                congestion_metrics(
                    self._run_metric_actual,
                    self._run_metric_candidate_predicted,
                    LOCAL_OCCUPANCY_THRESHOLDS,
                    ["low", "medium", "high"],
                )
                if self._run_metric_actual
                else None
            ),
            "congestion_selection_samples": len(
                self._run_selection_congestion_actual
            ),
            "congestion_candidate_selection_metrics": (
                congestion_metrics(
                    self._run_selection_congestion_actual,
                    self._run_selection_congestion_candidate,
                    LOCAL_OCCUPANCY_THRESHOLDS,
                    ["low", "medium", "high"],
                )
                if self._run_selection_congestion_actual
                else None
            ),
            "congestion_persistence_selection_metrics": (
                congestion_metrics(
                    self._run_selection_congestion_actual,
                    self._run_selection_congestion_persistence,
                    LOCAL_OCCUPANCY_THRESHOLDS,
                    ["low", "medium", "high"],
                )
                if self._run_selection_congestion_actual
                else None
            ),
            "selected_congestion_predictor": (
                self._selected_congestion_predictor()
            ),
            "congestion_samples": len(self._run_metric_actual),
            "baselines": self._run_baseline_metrics(),
        }

    def _run_baseline_metrics(self):
        count = self.run_baseline_evaluated_samples
        if not count:
            return {}
        persistence_mae = (
            self.run_persistence_absolute_error_sum / count
        )
        moving_average_mae = (
            self.run_moving_average_absolute_error_sum / count
        )
        return {
            "evaluated_samples": count,
            "persistence_mae": persistence_mae,
            "persistence_rmse": (
                self.run_persistence_squared_error_sum / count
            ) ** 0.5,
            "moving_average_mae": moving_average_mae,
            "moving_average_rmse": (
                self.run_moving_average_squared_error_sum / count
            ) ** 0.5,
            "mae_skill_vs_persistence": (
                1.0
                - self.run_baseline_active_absolute_error_sum
                / count
                / persistence_mae
                if persistence_mae > 0
                else None
            ),
            "mae_skill_vs_moving_average": (
                1.0
                - self.run_baseline_active_absolute_error_sum
                / count
                / moving_average_mae
                if moving_average_mae > 0
                else None
            ),
            "candidate_mae_skill_vs_persistence": (
                1.0
                - self.run_baseline_candidate_absolute_error_sum
                / count
                / persistence_mae
                if persistence_mae > 0
                else None
            ),
            "candidate_mae_skill_vs_moving_average": (
                1.0
                - self.run_baseline_candidate_absolute_error_sum
                / count
                / moving_average_mae
                if moving_average_mae > 0
                else None
            ),
        }

    def terminal_summary(self):
        metrics = self.run_metrics
        lines = [
            "",
            "=== Online queue learner: this game ===",
        ]
        training_state = (
            "continued from a persisted checkpoint"
            if self.loaded_from_checkpoint
            else "fresh model trained during this game"
        )
        lines.append(
            _format_table(
                ("Run detail", "Value"),
                (
                    ("Observations ingested", str(self.run_samples_seen)),
                    ("Training state", training_state),
                    (
                        "Queue-model warm-up observations",
                        str(self.run_samples_seen - self.run_evaluated_samples),
                    ),
                    (
                        "Peak-local classifier warm-up observations",
                        str(self.run_samples_seen - len(self._run_metric_actual)),
                    ),
                    (
                        "Evaluation",
                        "prequential; prediction scored before observation updated model",
                    ),
                ),
            )
        )
        if self.checkpoint_reset_reason:
            lines.append(f"Model stability notice: {self.checkpoint_reset_reason}")
        if self.last_scored_queue_prediction is not None:
            active_miss = abs(
                self.last_scored_queue_prediction
                - self.last_scored_queue_actual
            )
            candidate_miss = abs(
                self.last_scored_queue_candidate_prediction
                - self.last_scored_queue_actual
            )
            lines.append(
                f"Last scored queue forecast: "
            )
            lines.append(
                _format_table(
                    ("Forecast", "Vehicles", "Miss"),
                    (
                        (
                            f"Active ({self.last_scored_queue_predictor})",
                            f"{self.last_scored_queue_prediction:.1f}",
                            f"{active_miss:.1f}",
                        ),
                        (
                            "Candidate",
                            f"{self.last_scored_queue_candidate_prediction:.1f}",
                            f"{candidate_miss:.1f}",
                        ),
                        ("Actual", f"{self.last_scored_queue_actual:.1f}", "-"),
                    ),
                )
            )
        if metrics is None:
            lines.append("No post-warm-up predictions were available to score.")
        else:
            r2_text = f"{metrics['r2']:.4f}" if metrics["r2"] is not None else "n/a"
            lines.append("Prequential test")
            lines.append(
                _format_table(
                    ("Metric", "Value"),
                    (
                        ("Evaluated predictions", str(metrics["evaluated_samples"])),
                        ("Active MAE", f"{metrics['mae']:.4f} vehicles"),
                        ("Candidate MAE", f"{metrics['candidate_mae']:.4f} vehicles"),
                        ("RMSE", f"{metrics['rmse']:.4f} vehicles"),
                        ("R2", r2_text),
                        (
                            "Active queue predictor",
                            f"{metrics['selected_predictor']} "
                            f"(selection window n={metrics['selection_samples']})",
                        ),
                    ),
                )
            )
            baselines = metrics["baselines"]
            if baselines:
                persistence_skill = baselines["mae_skill_vs_persistence"]
                moving_average_skill = baselines[
                    "mae_skill_vs_moving_average"
                ]
                persistence_skill_text = (
                    f"{persistence_skill:.4f}"
                    if persistence_skill is not None
                    else "n/a"
                )
                moving_average_skill_text = (
                    f"{moving_average_skill:.4f}"
                    if moving_average_skill is not None
                    else "n/a"
                )
                candidate_persistence_skill = baselines[
                    "candidate_mae_skill_vs_persistence"
                ]
                candidate_moving_average_skill = baselines[
                    "candidate_mae_skill_vs_moving_average"
                ]
                candidate_persistence_text = (
                    f"{candidate_persistence_skill:.4f}"
                    if candidate_persistence_skill is not None
                    else "n/a"
                )
                candidate_moving_average_text = (
                    f"{candidate_moving_average_skill:.4f}"
                    if candidate_moving_average_skill is not None
                    else "n/a"
                )
                lines.append("Same-window baselines")
                lines.append(
                    _format_table(
                        ("Predictor", "MAE", "RMSE"),
                        (
                            (
                                "Persistence",
                                f"{baselines['persistence_mae']:.4f}",
                                f"{baselines['persistence_rmse']:.4f}",
                            ),
                            (
                                "5-step moving average",
                                f"{baselines['moving_average_mae']:.4f}",
                                f"{baselines['moving_average_rmse']:.4f}",
                            ),
                        ),
                    )
                )
                lines.append("MAE skill (positive is better)")
                lines.append(
                    _format_table(
                        ("Predictor", "vs persistence", "vs moving average"),
                        (
                            (
                                "Active",
                                persistence_skill_text,
                                moving_average_skill_text,
                            ),
                            (
                                "Candidate",
                                candidate_persistence_text,
                                candidate_moving_average_text,
                            ),
                        ),
                    )
                )
            congestion = metrics["congestion"]
            if congestion is not None:
                lines.append(
                    "Peak-local-occupancy confusion matrix "
                    f"(n={metrics['congestion_samples']}; "
                    "actual rows, predicted columns)"
                )
                confusion_matrix = congestion["confusion_matrix"]
                lines.append(
                    _format_table(
                        ("Actual", "Predicted low", "Predicted medium", "Predicted high"),
                        (
                            tuple(["Low"] + [str(value) for value in confusion_matrix[0]]),
                            tuple(
                                ["Medium"] + [str(value) for value in confusion_matrix[1]]
                            ),
                            tuple(
                                ["High"] + [str(value) for value in confusion_matrix[2]]
                            ),
                        ),
                    )
                )
                gini = congestion["high_congestion_gini"]
                gini_text = (
                    f"{gini:.4f}"
                    if gini is not None
                    else "n/a (requires both high and non-high actual samples)"
                )
                class_rows = []
                for class_name in ("low", "medium", "high"):
                    class_rows.append(
                        (
                            class_name,
                            f"{congestion['precision'][class_name]:.4f}",
                            f"{congestion['recall'][class_name]:.4f}",
                            f"{congestion['f1'][class_name]:.4f}",
                            str(congestion["support"][class_name]),
                        )
                    )
                lines.append(
                    _format_table(
                        ("Congestion", "Precision", "Recall", "F1", "Support"),
                        class_rows,
                    )
                )
                lines.append(
                    _format_table(
                        ("Congestion metric", "Value"),
                        (
                            ("Macro F1", f"{congestion['macro_f1']:.4f}"),
                            ("High-congestion ROC Gini", gini_text),
                        ),
                    )
                )
                candidate_congestion = metrics["candidate_congestion"]
                selection_candidate = metrics[
                    "congestion_candidate_selection_metrics"
                ]
                selection_persistence = metrics[
                    "congestion_persistence_selection_metrics"
                ]
                if candidate_congestion is not None:
                    lines.append(
                        _format_table(
                            ("Congestion predictor", "Macro F1"),
                            (
                                (
                                    f"Active ({metrics['selected_congestion_predictor']})",
                                    f"{congestion['macro_f1']:.4f}",
                                ),
                                (
                                    "Candidate",
                                    f"{candidate_congestion['macro_f1']:.4f}",
                                ),
                            ),
                        )
                    )
                if (
                    selection_candidate is not None
                    and selection_persistence is not None
                ):
                    lines.append(
                        "Congestion selection comparison on "
                        f"n={metrics['congestion_selection_samples']}"
                    )
                    lines.append(
                        _format_table(
                            ("Congestion predictor", "Macro F1"),
                            (
                                (
                                    "Candidate",
                                    f"{selection_candidate['macro_f1']:.4f}",
                                ),
                                (
                                    "Persistence",
                                    f"{selection_persistence['macro_f1']:.4f}",
                                ),
                            ),
                        )
                    )
        if self.run_history:
            lines.append(
                "Completed-run queue MAE history "
                "(candidate/active; lower is better):"
            )
            history_rows = []
            for run in self.run_history[-5:]:
                feature_version = run.get("feature_version")
                version_text = (
                    f"features v{feature_version}"
                    if feature_version is not None
                    else "legacy features"
                )
                history_rows.append(
                    (
                        f"Run {run['run_number']}:",
                        str(run["evaluated_samples"]),
                        f"{run['candidate_mae']:.4f}",
                        f"{run['active_mae']:.4f}",
                        version_text,
                    )
                )
            lines.append(
                _format_table(
                    ("Run", "Predictions", "Candidate MAE", "Active MAE", "Features"),
                    history_rows,
                )
            )
            if len(self.run_history) > 1:
                previous_run, latest_run = self.run_history[-2:]
                if (
                    previous_run.get("feature_version")
                    == latest_run.get("feature_version")
                ):
                    candidate_change = (
                        latest_run["candidate_mae"]
                        - previous_run["candidate_mae"]
                    )
                    active_change = (
                        latest_run["active_mae"] - previous_run["active_mae"]
                    )
                    lines.append(
                        "MAE change vs previous run "
                        "(negative is better)"
                    )
                    lines.append(
                        _format_table(
                            ("Predictor", "MAE change"),
                            (
                                ("Candidate", f"{candidate_change:+.4f} vehicles"),
                                ("Active", f"{active_change:+.4f} vehicles"),
                            ),
                        )
                    )
                else:
                    lines.append(
                        "MAE change omitted: feature versions differ, so "
                        "these runs are not directly comparable."
                    )
            lines.append(
                "Run-to-run error is not guaranteed to decrease; compare "
                "runs with the same demand, controller, topology, and seed."
            )
        lines.append(
            "The live model updates during the game, so this is not a fixed "
            "offline train/test split."
        )
        return "\n".join(lines) + "\n"

    def observe(
        self,
        features,
        next_queue,
        queue_capacity,
        congestion_target=None,
        previous_queue=None,
        previous_congestion=None,
    ):
        capacity = max(1, int(queue_capacity))
        features, previous_queue, previous_congestion = self._prepare_features(
            features,
            capacity,
            previous_queue,
            previous_congestion,
        )
        next_queue = float(next_queue)
        queue_level_target = next_queue / capacity
        target = (
            queue_level_target
            if previous_queue is None
            else (next_queue - float(previous_queue)) / capacity
        )
        congestion_target = (
            queue_level_target
            if congestion_target is None
            else float(congestion_target)
        )
        congestion_target = max(0.0, min(1.0, congestion_target))
        self.samples_seen += 1
        self.run_samples_seen += 1
        history = list(self._baseline_queue_history)
        if previous_queue is not None:
            previous_queue = float(previous_queue)
            baseline_history = history + [previous_queue]
            persistence_prediction = previous_queue
            moving_average_prediction = sum(baseline_history) / len(
                baseline_history
            )
        else:
            persistence_prediction = None
            moving_average_prediction = None

        if self.trained:
            normalized_prediction = float(self.model.predict(features)[0])
            candidate_prediction = (
                normalized_prediction * capacity
                if previous_queue is None
                else float(previous_queue) + normalized_prediction * capacity
            )
            candidate_prediction = max(0.0, candidate_prediction)
            candidate_error = candidate_prediction - next_queue
            selected_predictor = self._selected_queue_predictor()
            if selected_predictor == "online_model" or previous_queue is None:
                active_prediction = candidate_prediction
                active_predictor = "online_model"
            elif selected_predictor == "moving_average":
                active_prediction = moving_average_prediction
                active_predictor = "moving_average"
            else:
                active_prediction = persistence_prediction
                active_predictor = "persistence"
            active_error = active_prediction - next_queue
            self.last_scored_queue_prediction = active_prediction
            self.last_scored_queue_candidate_prediction = candidate_prediction
            self.last_scored_queue_actual = next_queue
            self.last_scored_queue_predictor = active_predictor
            self.absolute_error_sum += abs(candidate_error)
            self.run_candidate_absolute_error_sum += abs(candidate_error)
            self.active_absolute_error_sum += abs(active_error)
            self.active_evaluated_samples += 1
            self.run_absolute_error_sum += abs(active_error)
            self.run_squared_error_sum += active_error**2
            self.run_actual_sum += next_queue
            self.run_actual_squared_sum += next_queue**2
            self.evaluated_samples += 1
            self.run_evaluated_samples += 1
            if persistence_prediction is not None:
                persistence_error = persistence_prediction - next_queue
                moving_average_error = moving_average_prediction - next_queue
                self._run_candidate_queue_errors.append(abs(candidate_error))
                self._run_persistence_queue_errors.append(
                    abs(persistence_error)
                )
                self._run_moving_average_queue_errors.append(
                    abs(moving_average_error)
                )
                self.run_persistence_absolute_error_sum += abs(
                    persistence_error
                )
                self.run_persistence_squared_error_sum += (
                    persistence_error**2
                )
                self.run_moving_average_absolute_error_sum += abs(
                    moving_average_error
                )
                self.run_moving_average_squared_error_sum += (
                    moving_average_error**2
                )
                self.run_baseline_active_absolute_error_sum += abs(active_error)
                self.run_baseline_candidate_absolute_error_sum += abs(
                    candidate_error
                )
                self.run_baseline_evaluated_samples += 1
            self.model.partial_fit(features, np.asarray([target]))
        else:
            self._warmup_features.append(features[0].tolist())
            self._warmup_targets.append(target)
            if len(self._warmup_targets) >= self.WARMUP_SAMPLES:
                self.model.partial_fit(
                    np.asarray(self._warmup_features),
                    np.asarray(self._warmup_targets),
                )
                self._warmup_features.clear()
                self._warmup_targets.clear()
                self.trained = True

        if self.congestion_trained:
            candidate_congestion_prediction = float(
                np.clip(self.congestion_model.predict(features)[0], 0.0, 1.0)
            )
            selected_congestion_predictor = (
                self._selected_congestion_predictor()
            )
            congestion_prediction = (
                candidate_congestion_prediction
                if selected_congestion_predictor == "congestion_model"
                or previous_congestion is None
                else float(previous_congestion)
            )
            self._metric_actual.append(congestion_target)
            self._metric_predicted.append(congestion_prediction)
            self._metric_candidate_predicted.append(
                candidate_congestion_prediction
            )
            self._run_metric_actual.append(congestion_target)
            self._run_metric_predicted.append(congestion_prediction)
            self._run_metric_candidate_predicted.append(
                candidate_congestion_prediction
            )
            if previous_congestion is not None:
                self._selection_congestion_actual.append(congestion_target)
                self._selection_congestion_candidate.append(
                    candidate_congestion_prediction
                )
                self._selection_congestion_persistence.append(
                    float(previous_congestion)
                )
                self._run_selection_congestion_actual.append(
                    congestion_target
                )
                self._run_selection_congestion_candidate.append(
                    candidate_congestion_prediction
                )
                self._run_selection_congestion_persistence.append(
                    float(previous_congestion)
                )
            self.congestion_model.partial_fit(
                features,
                np.asarray([congestion_target]),
            )
        else:
            self._congestion_warmup_features.append(features[0].tolist())
            self._congestion_warmup_targets.append(congestion_target)
            if len(self._congestion_warmup_targets) >= self.WARMUP_SAMPLES:
                self.congestion_model.partial_fit(
                    np.asarray(self._congestion_warmup_features),
                    np.asarray(self._congestion_warmup_targets),
                )
                self._congestion_warmup_features.clear()
                self._congestion_warmup_targets.clear()
                self.congestion_trained = True

        self._reset_unstable_models(features.shape[1])
        if previous_queue is not None:
            self._baseline_queue_history.append(previous_queue)
        self.last_observed_queue = next_queue
        self.last_observed_congestion = congestion_target

        if self.samples_seen % self.SAVE_INTERVAL == 0:
            self.save()

    def predict(
        self,
        features,
        queue_capacity,
        previous_queue=None,
        previous_congestion=None,
    ):
        capacity = max(1, int(queue_capacity))
        features, previous_queue, _ = self._prepare_features(
            features,
            capacity,
            previous_queue,
            previous_congestion,
        )
        if not self.trained:
            return None
        normalized_prediction = float(self.model.predict(features)[0])
        candidate_prediction = (
            normalized_prediction * capacity
            if previous_queue is None
            else float(previous_queue) + normalized_prediction * capacity
        )
        candidate_prediction = max(0.0, candidate_prediction)
        selected_predictor = self._selected_queue_predictor()
        if selected_predictor == "online_model" or previous_queue is None:
            return candidate_prediction
        if selected_predictor == "moving_average":
            history = list(self._baseline_queue_history) + [
                float(previous_queue)
            ]
            return sum(history) / len(history)
        return float(previous_queue)

    def save(self):
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor, temporary_name = tempfile.mkstemp(
            dir=self.model_path.parent,
            prefix=f".{self.model_path.name}.",
            suffix=".tmp",
        )
        os.close(file_descriptor)
        temporary_path = Path(temporary_name)
        try:
            joblib.dump(
                {
                    "feature_version": self.FEATURE_VERSION,
                    "model": self.model,
                    "samples_seen": self.samples_seen,
                    "evaluated_samples": self.evaluated_samples,
                    "absolute_error_sum": self.absolute_error_sum,
                    "active_evaluated_samples": self.active_evaluated_samples,
                    "active_absolute_error_sum": self.active_absolute_error_sum,
                    "last_observed_queue": self.last_observed_queue,
                    "last_observed_congestion": self.last_observed_congestion,
                    "feature_count": self.feature_count,
                    "run_history": self.run_history,
                    "trained": self.trained,
                    "warmup_features": self._warmup_features,
                    "warmup_targets": self._warmup_targets,
                    "congestion_model": self.congestion_model,
                    "congestion_trained": self.congestion_trained,
                    "congestion_warmup_features": self._congestion_warmup_features,
                    "congestion_warmup_targets": self._congestion_warmup_targets,
                    "metric_actual": list(self._metric_actual),
                    "metric_predicted": list(self._metric_predicted),
                    "metric_candidate_predicted": list(
                        self._metric_candidate_predicted
                    ),
                },
                temporary_path,
                compress=3,
            )
            for attempt in range(3):
                try:
                    temporary_path.replace(self.model_path)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.05 * (2**attempt))
        finally:
            temporary_path.unlink(missing_ok=True)