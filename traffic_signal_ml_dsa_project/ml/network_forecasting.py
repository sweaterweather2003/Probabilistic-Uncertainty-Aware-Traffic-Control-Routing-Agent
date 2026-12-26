from __future__ import annotations

from collections import deque
from math import ceil
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ml.dataset import load_flow_csv


PEMS_TRAIN_FRACTION = 0.70
PEMS_VALIDATION_FRACTION = 0.15
DEFAULT_MAX_SAMPLES_PER_DATASET = 50_000
PEMS_CALIBRATION_BLOCK_STEPS = 12


class AdaptiveConformalCalibrator:
    """Online interval recalibration with delayed target feedback."""

    def __init__(
        self,
        initial_scores=(),
        initial_residuals=(),
        target_miscoverage=0.05,
        adaptation_rate=0.01,
        max_scores=256,
    ):
        if not 0 < target_miscoverage < 1:
            raise ValueError("Target miscoverage must be between zero and one.")
        if adaptation_rate <= 0:
            raise ValueError("Adaptation rate must be positive.")
        if max_scores < 1:
            raise ValueError("Calibration score window must be positive.")
        self.target_miscoverage = float(target_miscoverage)
        self.adaptation_rate = float(adaptation_rate)
        self.adaptive_miscoverage = float(target_miscoverage)
        self.scores = deque(
            (float(score) for score in initial_scores if score >= 0),
            maxlen=max_scores,
        )
        self.residuals = deque(
            (float(residual) for residual in initial_residuals),
            maxlen=max_scores,
        )
        self.observations = 0
        self.misses = 0

    def _radius(self, fallback_radius):
        if not self.scores:
            return max(0.0, float(fallback_radius))
        ordered = sorted(self.scores)
        rank = min(
            len(ordered),
            max(
                1,
                ceil((len(ordered) + 1) * (1 - self.adaptive_miscoverage)),
            ),
        )
        return ordered[rank - 1]

    def predict_interval(self, center, fallback_radius=0.0):
        radius = self._radius(fallback_radius)
        center = max(0.0, float(center))
        return center, max(0.0, center - radius), center + radius

    def observe(self, center, actual, lower, upper):
        score = abs(float(actual) - float(center))
        covered = float(lower) <= float(actual) <= float(upper)
        miss = 0.0 if covered else 1.0
        self.observations += 1
        self.misses += int(miss)
        self.scores.append(score)
        self.residuals.append(float(actual) - float(center))
        self.adaptive_miscoverage = min(
            0.5,
            max(
                0.005,
                self.adaptive_miscoverage
                + self.adaptation_rate * (self.target_miscoverage - miss),
            ),
        )
        return covered

    @property
    def empirical_coverage(self):
        if not self.observations:
            return None
        return 1.0 - self.misses / self.observations


def _pems_files(path=None):
    source = Path(path) if path is not None else Path("data")
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_dir():
        files = sorted(
            candidate
            for candidate in source.glob("PEMS*.npz")
            if candidate.is_file()
        )
    else:
        if source.suffix.lower() != ".npz" or not source.stem.upper().startswith("PEMS"):
            raise ValueError("Research forecasting requires PEMS .npz time-series data.")
        files = [source]
    if not files:
        raise ValueError(f"No PEMS*.npz datasets found in {source}.")
    return files


def load_pems_splits(
    path=None,
    lookback=5,
    max_samples_per_dataset=DEFAULT_MAX_SAMPLES_PER_DATASET,
    random_state=42,
    return_calibration_blocks=False,
    include_test_split=False,
):
    if lookback < 1:
        raise ValueError("The PEMS forecasting lookback must be positive.")
    if max_samples_per_dataset < 1:
        raise ValueError("The per-dataset PEMS sample limit must be positive.")

    rng = np.random.default_rng(random_state)
    split_names = ["train", "validation", "calibration"]
    if include_test_split:
        split_names.append("test")
    split_features = {split: [] for split in split_names}
    split_targets = {split: [] for split in split_names}
    calibration_block_ids = []
    dataset_metadata = []

    for dataset_path in _pems_files(path):
        values = load_flow_csv(dataset_path).to_numpy(dtype=float)
        if values.ndim != 2 or values.shape[0] <= lookback + 2 or values.shape[1] < 1:
            raise ValueError(f"PEMS dataset {dataset_path} is too short for lookback {lookback}.")
        if not np.isfinite(values).all():
            raise ValueError(f"PEMS dataset {dataset_path} contains non-finite values.")

        time_count, sensor_count = values.shape
        if include_test_split:
            train_end = int(0.60 * time_count)
            validation_end = int(0.75 * time_count)
            calibration_end = int(0.85 * time_count)
            train_end = max(lookback + 1, min(train_end, time_count - 3))
            validation_end = max(train_end + 1, min(validation_end, time_count - 2))
            calibration_end = max(
                validation_end + 1,
                min(calibration_end, time_count - 1),
            )
        else:
            train_end = int(PEMS_TRAIN_FRACTION * time_count)
            validation_end = int(
                (PEMS_TRAIN_FRACTION + PEMS_VALIDATION_FRACTION) * time_count
            )
            train_end = max(lookback + 1, min(train_end, time_count - 2))
            validation_end = max(train_end + 1, min(validation_end, time_count - 1))
            calibration_end = time_count

        train_values = values[lookback:train_end]
        means = train_values.mean(axis=0)
        scales = train_values.std(axis=0)
        scales[scales <= 1e-8] = 1.0

        boundaries = {
            "train": (lookback, train_end),
            "validation": (train_end, validation_end),
            "calibration": (validation_end, calibration_end),
        }
        if include_test_split:
            boundaries["test"] = (calibration_end, time_count)
        counts = {}
        for split, (start, stop) in boundaries.items():
            total = (stop - start) * sensor_count
            if total <= 0:
                raise ValueError(
                    f"PEMS dataset {dataset_path} has no {split} samples."
                )
            if split == "calibration":
                blocks = [
                    (sensor, block_start, min(block_start + PEMS_CALIBRATION_BLOCK_STEPS, stop))
                    for sensor in range(sensor_count)
                    for block_start in range(start, stop, PEMS_CALIBRATION_BLOCK_STEPS)
                ]
                block_sample_counts = [
                    block_stop - block_start
                    for _, block_start, block_stop in blocks
                ]
                chosen_blocks = []
                sample_count = 0
                for block_index in rng.permutation(len(blocks)):
                    block_count = block_sample_counts[int(block_index)]
                    if sample_count + block_count > max_samples_per_dataset:
                        continue
                    chosen_blocks.append(int(block_index))
                    sample_count += block_count
                    if sample_count == max_samples_per_dataset:
                        break
                if not chosen_blocks:
                    chosen_blocks = [
                        int(np.argmax(block_sample_counts))
                    ]
                    sample_count = block_sample_counts[chosen_blocks[0]]
                time_parts = []
                sensor_parts = []
                group_parts = []
                for block_index in chosen_blocks:
                    sensor, block_start, block_stop = blocks[block_index]
                    block_times = np.arange(block_start, block_stop)
                    time_parts.append(block_times)
                    sensor_parts.append(np.full(len(block_times), sensor, dtype=int))
                    group_parts.append(
                        np.full(
                            len(block_times),
                            f"{dataset_path.name}:{sensor}:{block_start}",
                            dtype=object,
                        )
                    )
                target_times = np.concatenate(time_parts)
                sensors = np.concatenate(sensor_parts)
                calibration_block_ids.append(np.concatenate(group_parts))
            else:
                sample_count = min(total, max_samples_per_dataset)
                flat_indices = (
                    np.arange(total)
                    if sample_count == total
                    else rng.choice(total, size=sample_count, replace=False)
                )
                target_times = start + flat_indices // sensor_count
                sensors = flat_indices % sensor_count
            offsets = np.arange(lookback, 0, -1)
            raw_features = values[
                target_times[:, None] - offsets[None, :],
                sensors[:, None],
            ]
            features = (raw_features - means[sensors, None]) / scales[sensors, None]
            targets = (
                values[target_times, sensors] - means[sensors]
            ) / scales[sensors]
            split_features[split].append(features)
            split_targets[split].append(targets)
            counts[split] = int(sample_count)

        dataset_metadata.append(
            {
                "name": dataset_path.name,
                "time_steps": int(time_count),
                "sensors": int(sensor_count),
                "train_end_time_index": int(train_end),
                "validation_end_time_index": int(validation_end),
                "calibration_end_time_index": int(calibration_end),
                "samples": counts,
            }
        )

    splits = {
        split: (
            np.concatenate(split_features[split]),
            np.concatenate(split_targets[split]),
        )
        for split in split_features
    }
    if return_calibration_blocks:
        return splits, dataset_metadata, np.concatenate(calibration_block_ids)
    return splits, dataset_metadata


class ApproachArrivalForecaster:
    """PEMS-trained flow forecaster adapted to per-approach simulation arrivals."""

    def __init__(self, random_state=42, n_estimators=160, rf_params=None):
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.rf_params = {
            "n_estimators": n_estimators,
            "max_depth": 12,
            "min_samples_leaf": 2,
            "max_features": 1.0,
            "max_samples": None,
        }
        if rf_params is not None:
            unknown = set(rf_params) - set(self.rf_params)
            if unknown:
                raise ValueError(
                    f"Unsupported Random Forest parameters: {sorted(unknown)}"
                )
            self.rf_params.update(rf_params)
        self.n_estimators = int(self.rf_params["n_estimators"])
        self.model = RandomForestRegressor(
            **self.rf_params,
            n_jobs=1,
            random_state=random_state,
        )
        self.interval_radius = 0.0
        self.calibration_scores = ()
        self.calibration_residuals = ()
        self.is_fitted = False
        self.calibration_samples = 0
        self.pems_validation_mae = None
        self.pems_training_samples = 0
        self.pems_validation_samples = 0
        self.pems_calibration_samples = 0
        self.pems_datasets = ()
        self.simulation_mean = 0.0
        self.simulation_scale = 1.0
        self.pems_trained = False

    def fit(self, training_rows, calibration_rows):
        if len(training_rows) < 20:
            raise ValueError("At least 20 training approach-arrival samples are required.")
        if not calibration_rows:
            raise ValueError("At least one held-out calibration sample is required.")

        features = np.asarray([row["features"] for row in training_rows], dtype=float)
        targets = np.asarray([row["target"] for row in training_rows], dtype=float)
        calibration_features = np.asarray(
            [row["features"] for row in calibration_rows], dtype=float
        )
        calibration_targets = np.asarray(
            [row["target"] for row in calibration_rows], dtype=float
        )
        self.model.fit(features, targets)
        predictions = self.model.predict(calibration_features)
        self.calibration_residuals = tuple(
            float(actual - predicted)
            for actual, predicted in zip(calibration_targets, predictions)
        )
        residuals = np.abs(calibration_targets - predictions)
        self.calibration_scores = tuple(float(value) for value in residuals)
        rank = min(
            len(residuals),
            max(1, ceil((len(residuals) + 1) * 0.95)),
        )
        self.interval_radius = float(np.partition(residuals, rank - 1)[rank - 1])
        self.calibration_samples = len(residuals)
        self.is_fitted = True
        return self

    def fit_pems(
        self,
        path=None,
        max_samples_per_dataset=DEFAULT_MAX_SAMPLES_PER_DATASET,
        include_test_split=False,
    ):
        splits, datasets, calibration_block_ids = load_pems_splits(
            path,
            max_samples_per_dataset=max_samples_per_dataset,
            random_state=self.random_state,
            return_calibration_blocks=True,
            include_test_split=include_test_split,
        )
        train_features, train_targets = splits["train"]
        validation_features, validation_targets = splits["validation"]
        calibration_features, calibration_targets = splits["calibration"]
        if len(train_targets) < 20 or len(validation_targets) < 1 or len(calibration_targets) < 1:
            raise ValueError("PEMS train, validation, and calibration splits must be non-empty.")

        self.model.fit(train_features, train_targets)
        validation_predictions = self.model.predict(validation_features)
        self.pems_validation_mae = float(
            np.mean(np.abs(validation_targets - validation_predictions))
        )
        self.model.fit(
            np.concatenate((train_features, validation_features)),
            np.concatenate((train_targets, validation_targets)),
        )
        calibration_predictions = self.model.predict(calibration_features)
        self.calibration_residuals = tuple(
            float(actual - predicted)
            for actual, predicted in zip(
                calibration_targets,
                calibration_predictions,
            )
        )
        calibration_residuals = np.abs(calibration_targets - calibration_predictions)
        block_scores = {}
        for block_id, residual in zip(calibration_block_ids, calibration_residuals):
            block_scores[block_id] = max(
                block_scores.get(block_id, 0.0),
                float(residual),
            )
        residuals = np.asarray(list(block_scores.values()), dtype=float)
        self.calibration_scores = tuple(float(value) for value in residuals)
        rank = min(
            len(residuals),
            max(1, ceil((len(residuals) + 1) * 0.95)),
        )
        self.interval_radius = float(np.partition(residuals, rank - 1)[rank - 1])
        self.calibration_samples = len(calibration_targets)
        self.calibration_blocks = len(residuals)
        self.pems_training_samples = len(train_targets)
        self.pems_fit_samples = len(train_targets) + len(validation_targets)
        self.pems_validation_samples = len(validation_targets)
        self.pems_calibration_samples = len(calibration_targets)
        self.pems_test_samples = (
            len(splits["test"][1]) if include_test_split else 0
        )
        self.pems_datasets = tuple(datasets)
        self.is_fitted = True
        self.pems_trained = True
        return self

    def set_simulation_reference(self, expected_arrivals_per_approach):
        if expected_arrivals_per_approach < 0:
            raise ValueError("Expected simulated arrivals cannot be negative.")
        self.simulation_mean = float(expected_arrivals_per_approach)
        self.simulation_scale = max(self.simulation_mean**0.5, 0.25)

    def new_adaptive_calibrator(
        self,
        target_miscoverage=0.05,
        adaptation_rate=0.01,
        max_scores=256,
    ):
        scale = self.simulation_scale if getattr(self, "pems_trained", False) else 1.0
        return AdaptiveConformalCalibrator(
            initial_scores=(
                score * scale
                for score in getattr(self, "calibration_scores", ())
            ),
            initial_residuals=(
                residual * scale
                for residual in getattr(self, "calibration_residuals", ())
            ),
            target_miscoverage=target_miscoverage,
            adaptation_rate=adaptation_rate,
            max_scores=max_scores,
        )

    def predict_interval(self, features):
        return self.predict_intervals([features])[0]

    def predict_intervals(self, feature_rows):
        if not self.is_fitted:
            raise RuntimeError("The approach-arrival forecaster has not been fitted.")
        values = np.asarray(feature_rows, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if getattr(self, "pems_trained", False):
            lagged_arrivals = values[:, :5]
            normalized_features = (
                lagged_arrivals - self.simulation_mean
            ) / self.simulation_scale
            normalized_predictions = self.model.predict(normalized_features)
            predictions = (
                normalized_predictions * self.simulation_scale
                + self.simulation_mean
            )
            interval_radius = self.interval_radius * self.simulation_scale
        else:
            predictions = self.model.predict(values)
            interval_radius = self.interval_radius
        return [
            (
                max(0.0, float(prediction)),
                max(0.0, float(prediction) - interval_radius),
                max(0.0, float(prediction)) + interval_radius,
            )
            for prediction in predictions
        ]
