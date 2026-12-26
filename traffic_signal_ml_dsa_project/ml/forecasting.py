from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ml.dataset import (
    discover_flow_datasets,
    load_flow_series,
    make_supervised,
)
from ml.metrics import congestion_metrics
from ml.models import make_model


MODEL_DIR = Path("models_saved")
MODEL_DIR.mkdir(exist_ok=True)
TRAINING_DATA_VERSION = 2
MIN_SUPERVISED_SAMPLES = 10
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15


class DatasetScaledForecaster:
    """Apply source-specific scaling around a shared standardized estimator."""

    def __init__(self, estimator, normalizers, reference_source):
        self.estimator = estimator
        self.m = getattr(estimator, "m", estimator)
        self.normalizers = normalizers
        self.reference_source = reference_source
        self.training_dataset_names = tuple(sorted(normalizers))
        self.training_data_version = TRAINING_DATA_VERSION

    def _normalizer(self):
        try:
            return self.normalizers[self.reference_source]
        except KeyError as error:
            raise ValueError(
                f"No training normalization data for {self.reference_source!r}"
            ) from error

    def predict(self, features):
        values = np.asarray(features, dtype=float)
        normalizer = self._normalizer()
        predictions = self.estimator.predict(
            (values - normalizer["mean"]) / normalizer["scale"]
        )
        return np.asarray(predictions) * normalizer["scale"] + normalizer["mean"]

    def predict_online(self, features):
        return float(self.predict(np.asarray(features, dtype=float).reshape(1, -1))[0])


def model_cache_path(path=None, model_name="random_forest", lookback=12, horizon=1):
    source = Path(path) if path is not None else None
    if source is None or source.is_dir():
        dataset = "_all_datasets"
    else:
        dataset = f"_{source.stem}"
    return MODEL_DIR / f"{model_name}{dataset}_h{horizon}_lb{lookback}.joblib"


def _dataset_fingerprints(datasets):
    return tuple(
        (dataset.name, dataset.stat().st_size, dataset.stat().st_mtime_ns)
        for dataset in datasets
    )


def _metric_values(targets, predictions):
    return {
        "MAE": float(mean_absolute_error(targets, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(targets, predictions))),
        "R2": float(r2_score(targets, predictions)),
    }


def _source_metric_values(chunks, predictions, normalizers):
    results = {}
    start = 0
    for chunk in chunks:
        count = len(chunk["targets"])
        end = start + count
        predicted = predictions[start:end]
        targets = chunk["targets"]
        normalizer = normalizers[chunk["source"]]
        raw_targets = targets * normalizer["scale"] + normalizer["mean"]
        raw_predictions = predicted * normalizer["scale"] + normalizer["mean"]
        result = results.setdefault(
            chunk["source"],
            {"targets": [], "predictions": [], "persistence": [], "samples": 0},
        )
        result["targets"].append(raw_targets)
        result["predictions"].append(raw_predictions)
        result["persistence"].append(
            chunk["features"][:, -1] * normalizer["scale"] + normalizer["mean"]
        )
        result["samples"] += count
        start = end

    metrics = {}
    for source, values in results.items():
        targets = np.concatenate(values["targets"])
        predictions = np.concatenate(values["predictions"])
        persistence = np.concatenate(values["persistence"])
        metrics[source] = {
            "samples": values["samples"],
            "MAE": float(mean_absolute_error(targets, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(targets, predictions))),
            "R2": float(r2_score(targets, predictions)),
            "persistence_MAE": float(mean_absolute_error(targets, persistence)),
        }
        baseline_mae = metrics[source]["persistence_MAE"]
        model_mae = metrics[source]["MAE"]
        metrics[source]["fit_assessment"] = (
            "beats_persistence" if model_mae < baseline_mae else "underfit_or_no_gain"
        )
    return metrics


def train(path=None, model_name="random_forest", lookback=12, horizon=1):
    datasets = discover_flow_datasets(path)
    dataset_names = tuple(candidate.name for candidate in datasets)
    dataset_fingerprints = _dataset_fingerprints(datasets)
    requested_source = Path(path).name if path is not None and Path(path).is_file() else None

    raw_chunks = []
    skipped_sequences = []
    for dataset_path in datasets:
        for sequence_name, series in load_flow_series(dataset_path):
            features, targets = make_supervised(series, lookback, horizon)
            if len(features) < MIN_SUPERVISED_SAMPLES:
                skipped_sequences.append(sequence_name)
                continue

            train_end = int(TRAIN_FRACTION * len(features))
            validation_end = int(
                (TRAIN_FRACTION + VALIDATION_FRACTION) * len(features)
            )
            train_end = max(1, min(train_end, len(features) - 2))
            validation_end = max(train_end + 1, min(validation_end, len(features) - 1))
            raw_chunks.append(
                {
                    "source": dataset_path.name,
                    "sequence": sequence_name,
                    "features": features,
                    "targets": targets,
                    "train_end": train_end,
                    "validation_end": validation_end,
                }
            )

    if not raw_chunks:
        raise ValueError(
            f"No traffic sequence has at least {MIN_SUPERVISED_SAMPLES} "
            f"supervised samples (lookback={lookback}, horizon={horizon})."
        )

    normalizers = {}
    for chunk in raw_chunks:
        train_end = chunk["train_end"]
        train_values = chunk["targets"][:train_end]
        stats = normalizers.setdefault(chunk["source"], {"values": []})
        stats["values"].append(train_values)
    for stats in normalizers.values():
        train_values = np.concatenate(stats.pop("values"))
        mean = float(np.mean(train_values))
        scale = float(np.std(train_values))
        stats.update({"mean": mean, "scale": scale if scale > 1e-8 else 1.0})

    train_chunks = []
    validation_chunks = []
    test_chunks = []
    for chunk in raw_chunks:
        normalizer = normalizers[chunk["source"]]
        scaled_features = (
            chunk["features"] - normalizer["mean"]
        ) / normalizer["scale"]
        scaled_targets = (
            chunk["targets"] - normalizer["mean"]
        ) / normalizer["scale"]
        prepared = {
            **chunk,
            "features": scaled_features,
            "targets": scaled_targets,
        }
        train_chunks.append(
            {**prepared, "targets": scaled_targets[:chunk["train_end"]],
             "features": scaled_features[:chunk["train_end"]]}
        )
        validation_chunks.append(
            {
                **prepared,
                "features": scaled_features[chunk["train_end"]:chunk["validation_end"]],
                "targets": scaled_targets[chunk["train_end"]:chunk["validation_end"]],
            }
        )
        test_chunks.append(
            {
                **prepared,
                "features": scaled_features[chunk["validation_end"]:],
                "targets": scaled_targets[chunk["validation_end"]:],
            }
        )

    def combined(chunks):
        return (
            np.concatenate([chunk["features"] for chunk in chunks]),
            np.concatenate([chunk["targets"] for chunk in chunks]),
        )

    train_features, train_targets = combined(train_chunks)
    validation_features, validation_targets = combined(validation_chunks)
    test_features, test_targets = combined(test_chunks)

    estimator = make_model(model_name, lookback)
    estimator.fit(train_features, train_targets)
    train_predictions = estimator.predict(train_features)
    validation_predictions = estimator.predict(validation_features)

    final_features = np.concatenate((train_features, validation_features))
    final_targets = np.concatenate((train_targets, validation_targets))
    estimator.fit(final_features, final_targets)
    test_predictions = estimator.predict(test_features)

    train_metrics = _metric_values(train_targets, train_predictions)
    validation_metrics = _metric_values(validation_targets, validation_predictions)
    test_metrics = _metric_values(test_targets, test_predictions)

    train_mae = train_metrics["MAE"]
    validation_mae = validation_metrics["MAE"]
    validation_persistence_mae = float(
        mean_absolute_error(validation_targets, validation_features[:, -1])
    )
    possible_overfit = (
        validation_mae > train_mae * 1.5
        and validation_mae - train_mae > 0.1
    )
    no_baseline_gain = validation_mae >= validation_persistence_mae
    fit_assessment = (
        "possible_overfit"
        if possible_overfit
        else "underfit_or_no_gain"
        if no_baseline_gain
        else "generalizes_better_than_persistence"
    )

    congestion_thresholds = np.unique(
        np.quantile(train_targets, [1 / 3, 2 / 3])
    )
    class_names = {
        1: ["all"],
        2: ["lower", "upper"],
        3: ["low", "medium", "high"],
    }[len(congestion_thresholds) + 1]
    congestion = congestion_metrics(
        test_targets,
        test_predictions,
        congestion_thresholds,
        class_names,
    )
    per_dataset = {}
    for split_name, chunks, predictions in (
        ("train", train_chunks, train_predictions),
        ("validation", validation_chunks, validation_predictions),
        ("test", test_chunks, test_predictions),
    ):
        per_dataset[split_name] = _source_metric_values(
            chunks, predictions, normalizers
        )

    reference_source = requested_source or (
        datasets[0].name if datasets else next(iter(normalizers))
    )
    if reference_source not in normalizers:
        reference_source = next(iter(normalizers))
    model = DatasetScaledForecaster(estimator, normalizers, reference_source)
    model.training_dataset_names = dataset_names
    model.training_dataset_fingerprints = dataset_fingerprints

    metrics = {
        **test_metrics,
        "metric_scale": "per-dataset standardized flow",
        "train_samples": int(len(train_targets)),
        "validation_samples": int(len(validation_targets)),
        "test_samples": int(len(test_targets)),
        "datasets": sorted(normalizers),
        "datasets_discovered": list(dataset_names),
        "sequences_skipped_as_too_short": skipped_sequences,
        "per_dataset": per_dataset,
        "fit_diagnostics": {
            "assessment": fit_assessment,
            "train_MAE": train_metrics["MAE"],
            "validation_MAE": validation_metrics["MAE"],
            "validation_persistence_MAE": validation_persistence_mae,
            "validation_minus_train_MAE": validation_mae - train_mae,
            "test_MAE": test_metrics["MAE"],
            "notes": [
                "Each sequence is split chronologically: 70% train, 15% validation, 15% test.",
                "Per-dataset scaling is learned from training portions only.",
                "The final estimator is refit on train plus validation; test remains held out.",
                "Fit assessments are diagnostics, not guarantees against underfitting or overfitting.",
            ],
        },
        "congestion_classes": congestion["classes"],
        "congestion_confusion_matrix": congestion["confusion_matrix"],
        "high_congestion_gini": congestion["high_congestion_gini"],
    }
    model_path = model_cache_path(path, model_name, lookback, horizon)
    joblib.dump(model, model_path)
    return model, metrics, model_path


def load_or_train(path, model_name="random_forest", lookback=12, horizon=1):
    model_path = model_cache_path(path, model_name, lookback, horizon)
    datasets = discover_flow_datasets(path)
    expected_names = tuple(candidate.name for candidate in datasets)
    expected_fingerprints = _dataset_fingerprints(datasets)
    source = Path(path) if path is not None else None
    reference_source = (
        source.name
        if source is not None and source.is_file()
        else datasets[0].name
    )
    if model_path.exists():
        model = joblib.load(model_path)
        estimator = getattr(model, "m", None)
        if hasattr(estimator, "n_jobs"):
            estimator.n_jobs = 1
        if (
            getattr(model, "training_data_version", None) == TRAINING_DATA_VERSION
            and getattr(model, "training_dataset_names", None) == expected_names
            and getattr(model, "training_dataset_fingerprints", None)
            == expected_fingerprints
            and reference_source in getattr(model, "normalizers", {})
        ):
            return model
    return train(path, model_name, lookback, horizon)[0]
