import csv
from dataclasses import replace
from pathlib import Path
from statistics import fmean, stdev

from simulation.network_simulator import NetworkSimulationConfig, NetworkTrafficSimulator


SCENARIOS = {
    "nominal": {},
    "low_demand": {"demand_multiplier": 0.5},
    "peak_demand": {"demand_multiplier": 1.75},
    "demand_shift": {
        "demand_shift_schedule": ((0.3, 1.75), (0.65, 0.55)),
    },
    "noisy_sensors": {"sensor_noise": 0.15},
    "missing_sensors": {"missing_sensor_probability": 0.3},
    "incident_A_B": {"incident_edge": "A-B", "incident_capacity_factor": 0.25},
    "incident_recovery": {
        "incident_edge": "A-B",
        "incident_capacity_factor": 0.25,
        "incident_start_fraction": 0.25,
        "incident_duration_fraction": 0.25,
        "dynamic_route_choice": True,
    },
    "combined_stress": {
        "demand_multiplier": 1.5,
        "sensor_noise": 0.15,
        "missing_sensor_probability": 0.2,
        "incident_edge": "A-B",
        "incident_capacity_factor": 0.25,
    },
    "routing_feedback": {"dynamic_route_choice": True},
}
BASELINE_CONTROLLERS = ("fixed", "longest_queue", "forecast", "spillback")


def run_robustness_suite(
    config=None,
    seeds=3,
    output_path=None,
    ppo_policy=None,
    forecaster=None,
    sensor_profile=None,
    lane_forecaster=None,
):
    base = config or NetworkSimulationConfig()
    controllers = BASELINE_CONTROLLERS + (("ppo",) if ppo_policy is not None else ())
    if lane_forecaster is not None:
        controllers += (
            "confidence_forecast",
            "storage_forecast",
            "uncertainty_spillback_no_rf",
            "uncertainty_spillback",
        )
    rows = []
    for scenario, overrides in SCENARIOS.items():
        for seed in range(seeds):
            for controller in controllers:
                scenario_overrides = dict(overrides)
                if scenario in {"incident_A_B", "incident_recovery"} and base.edges:
                    source, destination = base.edges[0]
                    scenario_overrides["incident_edge"] = f"{source}-{destination}"
                scenario_config = replace(
                    base,
                    seed=base.seed + seed,
                    track_gridlock_metrics=True,
                    **scenario_overrides,
                )
                run_lane_forecaster = (
                    None
                    if controller == "uncertainty_spillback_no_rf"
                    else lane_forecaster
                )
                result = NetworkTrafficSimulator(
                    scenario_config,
                    forecaster=forecaster,
                    sensor_profile=sensor_profile,
                    lane_forecaster=run_lane_forecaster,
                ).run(
                    controller,
                    policy=ppo_policy if controller == "ppo" else None,
                )
                rows.append(
                    {
                        "scenario": scenario,
                        "seed": scenario_config.seed,
                        "controller": controller,
                        "throughput": result.throughput,
                        "average_wait_steps": round(result.average_wait, 4),
                        "final_queue": result.total_queue,
                        "maximum_queue": result.maximum_queue,
                        "average_queue": round(result.average_queue, 4),
                        "average_travel_time_steps": round(result.average_travel_time, 4),
                        "p95_wait_steps": round(result.p95_wait_steps, 4),
                        "p95_travel_time_steps": round(
                            result.p95_travel_time_steps, 4
                        ),
                        "spillback_blocked": result.spillback_blocked,
                        "forecast_mae": round(result.forecast_mae, 4),
                        "forecast_rmse": round(result.forecast_rmse, 4),
                        "forecast_interval_coverage": round(
                            result.forecast_interval_coverage, 4
                        ),
                        "controller_decision_ms": round(
                            result.controller_decision_ms, 6
                        ),
                        "runtime_seconds": round(result.runtime_seconds, 6),
                        "incident_blocked": result.incident_blocked,
                        "stopped_vehicle_steps": result.stopped_vehicle_steps,
                        "vehicles_generated": result.demand_generated,
                        "dynamic_reroutes": result.dynamic_reroutes,
                        "gridlock_percolation_index": (
                            result.gridlock_percolation_index
                        ),
                        "resilience_index": result.resilience_index,
                        "time_to_recovery_steps": result.time_to_recovery_steps,
                    }
                )

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = tuple(rows[0])
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    return rows


def summarize_robustness(rows):
    grouped = {}
    for row in rows:
        key = (row["scenario"], row["controller"])
        grouped.setdefault(key, []).append(row)

    summaries = []
    for (scenario, controller), samples in sorted(grouped.items()):
        summary = {
            "scenario": scenario,
            "controller": controller,
            "seeds": len(samples),
        }
        for metric in (
            "average_wait_steps",
            "average_queue",
            "average_travel_time_steps",
            "p95_wait_steps",
            "p95_travel_time_steps",
            "throughput",
            "spillback_blocked",
            "dynamic_reroutes",
            "gridlock_percolation_index",
            "resilience_index",
            "time_to_recovery_steps",
            "forecast_mae",
            "forecast_rmse",
            "forecast_interval_coverage",
            "controller_decision_ms",
            "runtime_seconds",
        ):
            values = [
                float(sample[metric])
                for sample in samples
                if sample.get(metric) is not None
            ]
            mean = fmean(values) if values else None
            deviation = stdev(values) if len(values) > 1 else None
            margin = (
                1.96 * deviation / (len(values) ** 0.5)
                if deviation is not None
                else None
            )
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = deviation
            summary[f"{metric}_ci95"] = (
                (mean - margin, mean + margin)
                if margin is not None and mean is not None
                else None
            )
        summaries.append(summary)
    return summaries
