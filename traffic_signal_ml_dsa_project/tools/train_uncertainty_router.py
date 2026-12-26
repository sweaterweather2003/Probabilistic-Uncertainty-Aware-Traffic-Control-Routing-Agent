from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.uncertainty_router import TrafficForecastRouter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSONL calibration records")
    parser.add_argument(
        "--output",
        default="models_saved/traffic_forecast_router.joblib",
    )
    parser.add_argument("--tau", type=float, default=0.6)
    args = parser.parse_args()

    if not 0 <= args.tau <= 1:
        parser.error("--tau must be in [0, 1].")

    features = []
    labels = []
    with open(args.input, encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "features" not in row or "label" not in row:
                raise ValueError(
                    f"Line {line_number} must contain features and label."
                )
            features.append(row["features"])
            labels.append(row["label"])

    router = TrafficForecastRouter(threshold=args.tau).fit(features, labels)
    router.save(Path(args.output))
    print(
        f"Fitted {len(labels)} records with {len(router.feature_names)} features "
        f"and saved {args.output}."
    )


if __name__ == "__main__":
    main()
