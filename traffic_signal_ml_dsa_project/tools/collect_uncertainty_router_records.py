from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import numpy as np


DIRECTIONS = (
    ("N", "north"),
    ("E", "east"),
    ("S", "south"),
    ("W", "west"),
)


def _number(row, name):
    value = row.get(name)
    if value in (None, ""):
        raise ValueError(f"Missing required CSV value: {name}")
    return float(value)


def _feature_row(prediction, history, network_queue, average_queue):
    history_values = list(history)
    history_mean = float(np.mean(history_values)) if history_values else prediction
    history_std = (
        float(np.std(history_values, ddof=1))
        if len(history_values) > 1
        else max(1.0, prediction**0.5)
    )
    uncertainty = history_std
    return {
        "prediction": prediction,
        "lower": max(0.0, prediction - uncertainty),
        "upper": prediction + uncertainty,
        "uncertainty": uncertainty,
        "history_mean": history_mean,
        "history_std": history_std,
        "network_queue": network_queue,
        "average_queue": average_queue,
    }


def collect(
    input_path,
    output_path,
    tolerance,
    history_window,
    include_diagnostics=False,
):
    if tolerance <= 0:
        raise ValueError("Tolerance must be positive.")
    if history_window < 1:
        raise ValueError("History window must be positive.")

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    previous = {}
    histories = {}
    records = 0
    with input_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {
            "run_id",
            "step",
            "intersection",
            "network_queue",
            "average_queue",
        }
        required.update(
            f"{kind}_{direction}"
            for _, direction in DIRECTIONS
            for kind in ("queue", "forecast")
        )
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"Missing network-log columns: {sorted(missing)}"
            )
        with output_path.open("w", encoding="utf-8") as destination:
            for row in reader:
                key = (row["run_id"], row["intersection"])
                prior = previous.get(key)
                if prior is not None:
                    network_queue = _number(prior, "network_queue")
                    average_queue = _number(prior, "average_queue")
                    history_by_direction = histories.setdefault(
                        key,
                        {
                            direction: deque(maxlen=history_window)
                            for _, direction in DIRECTIONS
                        },
                    )
                    for direction, column in DIRECTIONS:
                        prediction = _number(prior, f"forecast_{column}")
                        actual = _number(row, f"queue_{column}")
                        error = abs(prediction - actual)
                        record = {
                            "features": _feature_row(
                                prediction,
                                history_by_direction[column],
                                network_queue,
                                average_queue,
                            ),
                            "label": 1.0 if error <= tolerance else 0.0,
                        }
                        if include_diagnostics:
                            record.update(
                                {
                                    "id": (
                                        f"{key[0]}:{key[1]}:"
                                        f"{prior['step']}:{direction}"
                                    ),
                                    "prediction": prediction,
                                    "actual": actual,
                                    "error": error,
                                }
                            )
                        destination.write(json.dumps(record) + "\n")
                        records += 1
                        history_by_direction[column].append(prediction)
                previous[key] = row

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/network_simulation_log_v2.csv",
    )
    parser.add_argument(
        "--output",
        default="router_records.jsonl",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=2.0,
        help="Maximum absolute forecast error considered successful.",
    )
    parser.add_argument(
        "--history-window",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--include-diagnostics",
        action="store_true",
        help="Include id, prediction, actual, and error in each record.",
    )
    args = parser.parse_args()

    count = collect(
        args.input,
        args.output,
        args.tolerance,
        args.history_window,
        args.include_diagnostics,
    )
    print(f"Wrote {count} router records to {args.output}.")


if __name__ == "__main__":
    main()
