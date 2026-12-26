import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.collect_uncertainty_router_records import collect


class CollectRouterRecordsTests(unittest.TestCase):
    def test_collects_next_step_labels(self):
        columns = [
            "run_id",
            "step",
            "intersection",
            "queue_north",
            "queue_east",
            "queue_south",
            "queue_west",
            "forecast_north",
            "forecast_east",
            "forecast_south",
            "forecast_west",
            "network_queue",
            "average_queue",
        ]
        rows = [
            {
                "run_id": "run",
                "step": "1",
                "intersection": "A",
                "queue_north": "0",
                "queue_east": "0",
                "queue_south": "0",
                "queue_west": "0",
                "forecast_north": "1",
                "forecast_east": "2",
                "forecast_south": "3",
                "forecast_west": "4",
                "network_queue": "0",
                "average_queue": "0",
            },
            {
                "run_id": "run",
                "step": "2",
                "intersection": "A",
                "queue_north": "2",
                "queue_east": "2",
                "queue_south": "5",
                "queue_west": "8",
                "forecast_north": "2",
                "forecast_east": "3",
                "forecast_south": "4",
                "forecast_west": "5",
                "network_queue": "17",
                "average_queue": "4",
            },
        ]

        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "network.csv"
            output_path = Path(directory) / "router.jsonl"
            with input_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)

            count = collect(
                input_path,
                output_path,
                tolerance=2.0,
                history_window=5,
                include_diagnostics=True,
            )

            self.assertEqual(count, 4)
            records = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]
            north = next(record for record in records if record["id"].endswith(":N"))
            self.assertEqual(north["prediction"], 1.0)
            self.assertEqual(north["actual"], 2.0)
            self.assertEqual(north["label"], 1.0)
            self.assertEqual(
                set(north["features"]),
                {
                    "prediction",
                    "lower",
                    "upper",
                    "uncertainty",
                    "history_mean",
                    "history_std",
                    "network_queue",
                    "average_queue",
                },
            )


if __name__ == "__main__":
    unittest.main()
