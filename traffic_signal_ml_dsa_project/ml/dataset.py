from pathlib import Path
import warnings

import numpy as np
import pandas as pd


QUEUE_COLUMNS = (
    "queue_north",
    "queue_east",
    "queue_south",
    "queue_west",
)
SENSOR_PREFIX = "sensor_"


def _read_traffic_csv(path):
    try:
        frame = pd.read_csv(path, low_memory=False)
    except pd.errors.ParserError:
        malformed_records = 0

        def report_malformed_record(_):
            nonlocal malformed_records
            malformed_records += 1
            return None

        frame = pd.read_csv(
            path,
            engine="python",
            on_bad_lines=report_malformed_record,
        )
        if malformed_records:
            warnings.warn(
                f"Skipped {malformed_records} malformed CSV record(s) while "
                f"loading traffic data: {path}. Repair or exclude this file "
                "before using it for research training.",
                RuntimeWarning,
                stacklevel=2,
            )
    value_columns = _traffic_value_columns(frame, path)
    return frame, value_columns


def _clean_numeric(frame, columns):
    return (
        frame[columns]
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .fillna(0.0)
    )


def _traffic_value_columns(frame, path):
    if {"from", "to"}.issubset(frame.columns) and (
        "cost" in frame.columns or "distance" in frame.columns
    ):
        raise ValueError(
            f"{path} is a road-edge list, not traffic history. "
            "Use its matching PEMS .npz file for ML data."
        )

    queue_columns = [name for name in QUEUE_COLUMNS if name in frame.columns]
    if queue_columns:
        return queue_columns

    if {"queue_ns", "queue_ew"}.issubset(frame.columns):
        return ["queue_ns", "queue_ew"]

    excluded = {
        "run_id",
        "timestamp",
        "timestamp_utc",
        "controller",
        "signal_phase",
        "intersection",
        "vehicle_id",
        "origin",
        "destination",
        "blocked_road",
        "path",
    }
    numeric = frame.select_dtypes(include=[np.number]).columns
    value_columns = [
        column for column in numeric
        if column not in excluded and not column.endswith("_id")
    ]
    if not value_columns:
        raise ValueError(f"No numeric traffic columns found in {path}")

    sensor_columns = [
        column for column in value_columns
        if str(column).startswith(SENSOR_PREFIX)
    ]
    if sensor_columns:
        value_columns = sensor_columns
    elif not len(value_columns) >= 2:
        raise ValueError(f"No usable traffic time series found in {path}")
    return value_columns


def load_flow_csv(path):
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.suffix.lower() == ".npz":
        with np.load(source) as archive:
            if "data" not in archive:
                raise ValueError(f"No 'data' tensor found in traffic archive: {source}")
            values = archive["data"]
        if values.ndim != 3 or values.shape[2] < 1:
            raise ValueError(
                f"Expected time x sensor x feature traffic data in {source}"
            )
        return pd.DataFrame(
            values[:, :, 0],
            columns=[f"sensor_{index}" for index in range(values.shape[1])],
        )

    frame, value_columns = _read_traffic_csv(source)
    numeric = _clean_numeric(frame, value_columns)
    if numeric.empty or numeric.isna().all(axis=None):
        raise ValueError(f"No valid numeric traffic values found in {source}")
    return numeric


def load_flow_series(path):
    """Return independent time series, preserving simulation run boundaries."""
    source = Path(path)
    if source.suffix.lower() == ".npz":
        return [(source.name, aggregate_flow(load_flow_csv(source)))]

    frame, value_columns = _read_traffic_csv(source)
    values = _clean_numeric(frame, value_columns)
    if values.empty or values.isna().all(axis=None):
        raise ValueError(f"No valid numeric traffic values found in {source}")

    grouping_columns = [
        column for column in ("run_id", "intersection")
        if column in frame.columns
    ]
    if grouping_columns:
        grouping_key = (
            grouping_columns[0]
            if len(grouping_columns) == 1
            else grouping_columns
        )
        groups = frame.groupby(grouping_key, sort=False, dropna=False).groups
        sequences = []
        for group_key, row_indices in groups.items():
            group = frame.loc[row_indices]
            group_values = values.loc[row_indices]
            if "step" in group.columns:
                order = group["step"].sort_values(kind="stable").index
                group_values = group_values.loc[order]
            sequence = group_values.mean(axis=1).to_numpy(dtype=float)
            if np.isfinite(sequence).all():
                key = group_key if isinstance(group_key, tuple) else (group_key,)
                sequences.append((f"{source.name}:{':'.join(map(str, key))}", sequence))
        return sequences

    sequence = values.mean(axis=1).to_numpy(dtype=float)
    if not np.isfinite(sequence).all():
        raise ValueError(f"Non-finite traffic values remain in {source}")
    return [(source.name, sequence)]


def discover_flow_datasets(path=None):
    """Find traffic time-series files beside a requested file or in the data folder."""
    source = Path(path) if path is not None else Path("data")
    if path is not None and not source.exists():
        raise FileNotFoundError(source)
    root = source if source.is_dir() else source.parent if path is not None else source
    if not root.exists():
        raise FileNotFoundError(root)

    candidates = sorted(
        [*root.glob("*.npz"), *root.glob("*.csv")],
        key=lambda candidate: candidate.name.lower(),
    )
    if path is not None and source.is_file() and source not in candidates:
        candidates.append(source)

    supported = []
    for candidate in candidates:
        if candidate.suffix.lower() == ".npz":
            supported.append(candidate)
        elif candidate.suffix.lower() == ".csv":
            header = pd.read_csv(candidate, nrows=0)
            try:
                _traffic_value_columns(header, candidate)
            except ValueError:
                sample = pd.read_csv(candidate, nrows=20, low_memory=False)
                try:
                    _traffic_value_columns(sample, candidate)
                except ValueError:
                    continue
            supported.append(candidate)
    if not supported:
        raise ValueError(f"No supported traffic time-series datasets found in {root}")
    return supported


def aggregate_flow(frame):
    return frame.mean(axis=1).astype(float).values


def make_supervised(series, lookback=12, horizon=1):
    features = []
    targets = []
    for index in range(lookback, len(series) - horizon + 1):
        features.append(series[index - lookback:index])
        targets.append(series[index + horizon - 1])
    return np.asarray(features), np.asarray(targets)
