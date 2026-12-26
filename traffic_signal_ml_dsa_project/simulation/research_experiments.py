from __future__ import annotations

import csv
import json
import platform
from dataclasses import replace
from pathlib import Path
from statistics import fmean, stdev

import joblib
import sklearn
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

from ml.network_forecasting import (
    DEFAULT_MAX_SAMPLES_PER_DATASET,
    ApproachArrivalForecaster,
)
from simulation.network_simulator import (
    NetworkSimulationConfig,
    NetworkTrafficSimulator,
)
from simulation.robustness import SCENARIOS


RESEARCH_CONTROLLERS = (
    "fixed",
    "longest_queue",
    "max_pressure",
    "forecast",
    "spillback",
    "confidence_forecast",
    "storage_forecast",
    "uncertainty_spillback_no_rf",
    "uncertainty_spillback",
)
RESEARCH_TOPOLOGIES = ("grid_2x2", "grid_2x3", "grid_3x3")
PRIMARY_CONTROLLER = "uncertainty_spillback"
PRIMARY_BASELINE = "spillback"
PRIMARY_METRICS = ("average_wait_steps", "average_queue")
PRIMARY_SCENARIOS = ("nominal", "combined_stress")
METRICS = (
    "average_wait_steps",
    "p95_wait_steps",
    "average_travel_time_steps",
    "p95_travel_time_steps",
    "average_queue",
    "final_queue",
    "maximum_queue",
    "throughput",
    "completed_trips",
    "vehicles_generated",
    "spillback_blocked",
    "incident_blocked",
    "stopped_vehicle_steps",
    "forecast_mae",
    "forecast_rmse",
    "forecast_interval_coverage",
    "mean_forecast_interval_width",
    "adaptive_miscoverage_level",
    "adaptive_interval_observations",
    "mpc_worst_case_violation_probability",
    "mpc_cvar_spillback",
    "mpc_chance_constraint_satisfaction",
    "dynamic_reroutes",
    "gridlock_percolation_index",
    "resilience_index",
    "time_to_recovery_steps",
    "controller_decision_ms",
    "runtime_seconds",
)


def _scenario_overrides(config, scenario, overrides):
    adjusted = dict(overrides)
    if scenario in {"incident_A_B", "incident_recovery"}:
        if config.edges:
            source, destination = config.edges[0]
            adjusted["incident_edge"] = f"{source}-{destination}"
    return adjusted


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty experiment result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _make_grid_topology(base, name, rows, columns):
    nodes = tuple(
        f"N{row}{column}"
        for row in range(rows)
        for column in range(columns)
    )
    coordinates = {
        node: (float(column), float(rows - row - 1))
        for row in range(rows)
        for column in range(columns)
        for node in (f"N{row}{column}",)
    }
    edges = []
    for row in range(rows):
        for column in range(columns):
            node = f"N{row}{column}"
            if column + 1 < columns:
                edges.append((node, f"N{row}{column + 1}"))
            if row + 1 < rows:
                edges.append((node, f"N{row + 1}{column}"))
    config = replace(
        base,
        nodes=nodes,
        edges=tuple(edges),
        coordinates=coordinates,
        edge_distances_m=None,
        road_geometries=(),
        simulation_road_geometries=None,
        selected_route=(),
        selected_route_geometry=(),
        start_location=None,
        end_location=None,
        baseline_drive_minutes=None,
        street_data_source=None,
        incident_edge=None,
    )
    return {"name": name, "config": config}


def _research_topology_configs(base, names=RESEARCH_TOPOLOGIES):
    available = {
        "grid_2x2": (2, 2),
        "grid_2x3": (2, 3),
        "grid_3x3": (3, 3),
    }
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise ValueError(f"Unknown research topologies: {unknown}")
    if not names:
        raise ValueError("At least one research topology must be selected.")
    return [
        _make_grid_topology(base, name, *available[name])
        for name in names
    ]


def _paired_test(differences):
    if not differences:
        return None, None, None, None, None
    import numpy as np

    values = np.asarray(differences, dtype=float)
    mean = float(np.mean(values))
    deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    if deviation:
        critical_value = float(student_t.ppf(0.975, df=len(values) - 1))
        margin = critical_value * deviation / np.sqrt(len(values))
        effect_size = mean / deviation
    else:
        margin = 0.0
        effect_size = 0.0 if mean == 0 else None
    if np.allclose(values, 0.0):
        p_value = 1.0
    else:
        p_value = float(
            wilcoxon(
                values,
                zero_method="pratt",
                alternative="two-sided",
                method="auto",
            ).pvalue
        )
    return mean, mean - margin, mean + margin, effect_size, p_value


def _holm_adjust(p_values):
    ordered = sorted(p_values, key=lambda item: item[1])
    adjusted = {}
    running_max = 0.0
    count = len(ordered)
    for rank, (key, p_value) in enumerate(ordered):
        candidate = min(1.0, (count - rank) * p_value)
        running_max = max(running_max, candidate)
        adjusted[key] = running_max
    return adjusted


def _paired_summary(rows, baseline="spillback", metrics=METRICS):
    metrics = tuple(metrics)
    grouped = {}
    paired = {}
    for row in rows:
        topology = row.get("topology", "unspecified")
        grouped.setdefault(
            (topology, row["scenario"], row["controller"]), []
        ).append(row)
        paired.setdefault(
            (topology, row["scenario"], row["controller"]), {}
        )[int(row["seed"])] = row

    summaries = []
    p_values_by_metric = {metric: [] for metric in metrics}
    for (topology, scenario, controller), samples in sorted(grouped.items()):
        summary = {
            "topology": topology,
            "scenario": scenario,
            "controller": controller,
            "runs": len(samples),
        }
        for metric in metrics:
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
            summary[f"{metric}_n"] = len(values)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = deviation
            summary[f"{metric}_ci95_low"] = (
                mean - margin if mean is not None and margin is not None else None
            )
            summary[f"{metric}_ci95_high"] = (
                mean + margin if mean is not None and margin is not None else None
            )

        baseline_rows = paired.get((topology, scenario, baseline), {})
        for metric in metrics:
            differences = [
                float(sample[metric]) - float(baseline_rows[int(sample["seed"])][metric])
                for sample in samples
                if int(sample["seed"]) in baseline_rows
                and sample.get(metric) is not None
                and baseline_rows[int(sample["seed"])].get(metric) is not None
            ]
            (
                mean_difference,
                ci_low,
                ci_high,
                effect_size,
                p_value,
            ) = _paired_test(differences)
            summary[f"{metric}_delta_vs_{baseline}_paired_n"] = len(differences)
            summary[f"{metric}_delta_vs_{baseline}_paired_mean"] = mean_difference
            summary[f"{metric}_delta_vs_{baseline}_paired_ci95_low"] = ci_low
            summary[f"{metric}_delta_vs_{baseline}_paired_ci95_high"] = ci_high
            summary[f"{metric}_delta_vs_{baseline}_cohens_dz"] = effect_size
            summary[f"{metric}_delta_vs_{baseline}_wilcoxon_p"] = p_value
            summary[f"{metric}_delta_vs_{baseline}_holm_p"] = None
            if p_value is not None:
                p_values_by_metric[metric].append(
                    ((topology, scenario, controller), p_value)
                )
        summaries.append(summary)

    for metric, p_values in p_values_by_metric.items():
        adjusted = _holm_adjust(p_values)
        for summary in summaries:
            key = (
                summary["topology"],
                summary["scenario"],
                summary["controller"],
            )
            if key in adjusted:
                summary[f"{metric}_delta_vs_{baseline}_holm_p"] = adjusted[key]
    return summaries


def run_research_experiment(
    config=None,
    seeds=3,
    data_path=None,
    output_dir="results/research",
    max_samples_per_dataset=DEFAULT_MAX_SAMPLES_PER_DATASET,
    forecast_trees=160,
    topologies=RESEARCH_TOPOLOGIES,
):
    base = config or NetworkSimulationConfig()
    if seeds < 1:
        raise ValueError("The research evaluation seed count must be positive.")
    if seeds < 2:
        raise ValueError("At least two evaluation seeds are required for paired inference.")
    topology_configs = _research_topology_configs(base, topologies)
    evaluation_seeds = [base.seed + index for index in range(seeds)]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "claim": (
            "Test whether forecast-confidence weighting and downstream-storage "
            "weighting improve the existing spillback controller under demand, "
            "incident, and sensor stress."
        ),
        "primary_controller": PRIMARY_CONTROLLER,
        "primary_baseline": PRIMARY_BASELINE,
        "primary_metrics": list(PRIMARY_METRICS),
        "primary_scenarios": list(PRIMARY_SCENARIOS),
        "evaluation_seeds": evaluation_seeds,
        "topologies": [
            {
                "name": topology["name"],
                "nodes": list(topology["config"].nodes),
                "edges": [list(edge) for edge in topology["config"].edges],
            }
            for topology in topology_configs
        ],
        "all_scenarios": list(SCENARIOS),
        "all_controllers": list(RESEARCH_CONTROLLERS),
        "statistical_analysis": {
            "pairing": "same topology, scenario, and random seed across controllers",
            "primary_test": "two-sided wilcoxon signed-rank test on paired differences",
            "confidence_interval": "95% Student-t interval on paired mean difference",
            "effect_size": "Cohen's dz from paired differences",
            "multiple_testing": (
                "Holm adjustment per metric across all controller/topology/scenario "
                "comparisons against spillback."
            ),
        },
        "resilience_metrics": {
            "gridlock_percolation_index": (
                "Per-step longest chain of adjacent directed links at or above "
                "90% queue capacity, normalized by the total directed internal links, "
                "then averaged over the run."
            ),
            "resilience_index": (
                "One minus cumulative positive queue excess above the pre-incident "
                "baseline, divided by network queue capacity times post-onset steps; "
                "clipped to [0, 1]."
            ),
            "time_to_recovery_steps": (
                "Steps from capacity restoration until total queue is at or below "
                "baseline plus max(1 vehicle, 10% of baseline) for five consecutive "
                "steps; null if recovery is not observed."
            ),
            "incident_scenario": "incident_recovery with a temporary 25% capacity edge, starting at 25% and restoring after 25% of the run.",
            "interpretation_limits": (
                "These are simulator-defined operational metrics, not a universal "
                "percolation threshold or infrastructure resilience standard."
            ),
        },
        "adaptive_forecasting": {
            "target_coverage": 0.95,
            "update": (
                "After each forecast target is observed, update the adaptive "
                "miscoverage level as alpha_t + 0.01 * (0.05 - miss_t), "
                "clipped to [0.005, 0.5]."
            ),
            "score_window": 256,
            "initial_scores": "PEMS block-conformal calibration residuals, scaled to simulated units.",
            "feedback": "Simulator arrivals are used only after each corresponding forecast has been issued.",
            "guarantee_scope": (
                "Empirical online adaptation only. No distribution-free coverage "
                "guarantee is claimed under arbitrary temporal dependence or "
                "PEMS-to-simulator distribution shift."
            ),
        },
        "dynamic_route_choice": {
            "scenario": "routing_feedback",
            "candidate_routes": "Up to eight loop-free paths per origin/destination.",
            "choice_rule": (
                "Seeded softmax choice over current nonnegative edge costs, "
                "including travel time, capacity, downstream queue, and signal delay."
            ),
            "update_interval_steps": 3,
            "temperature": 1.0,
            "interpretation": (
                "A dynamic stochastic-logit route response; not a solved or "
                "converged Stochastic User Equilibrium."
            ),
        },
    }
    with (output / "research_protocol.json").open("w", encoding="utf-8") as protocol_file:
        json.dump(protocol, protocol_file, indent=2)
        protocol_file.write("\n")

    forecaster = ApproachArrivalForecaster(n_estimators=forecast_trees).fit_pems(
        data_path,
        max_samples_per_dataset=max_samples_per_dataset,
    )

    model_path = output / "approach_arrival_random_forest.joblib"
    joblib.dump(forecaster, model_path)

    rows = []
    for topology in topology_configs:
        for scenario, overrides in SCENARIOS.items():
            scenario_overrides = _scenario_overrides(
                topology["config"], scenario, overrides
            )
            for seed in evaluation_seeds:
                for controller in RESEARCH_CONTROLLERS:
                    run_config = replace(
                        topology["config"],
                        seed=seed,
                        track_gridlock_metrics=True,
                        capture_arrival_samples=False,
                        **scenario_overrides,
                    )
                    run_forecaster = (
                        None
                        if controller == "uncertainty_spillback_no_rf"
                        else forecaster
                    )
                    simulator = NetworkTrafficSimulator(
                        run_config,
                        lane_forecaster=run_forecaster,
                    )
                    result = simulator.run(controller)
                    rows.append(
                        {
                            "topology": topology["name"],
                            "scenario": scenario,
                            "seed": seed,
                            "controller": controller,
                            "forecast_model": (
                                "moving_average"
                                if run_forecaster is None
                                else "random_forest"
                            ),
                            "steps": run_config.steps,
                            "demand_multiplier": run_config.demand_multiplier,
                            "sensor_noise": run_config.sensor_noise,
                            "missing_sensor_probability": (
                                run_config.missing_sensor_probability
                            ),
                            "incident_edge": run_config.incident_edge or "",
                            "average_wait_steps": (
                                result.average_wait if result.completed_trips else None
                            ),
                            "p95_wait_steps": (
                                result.p95_wait_steps if result.completed_trips else None
                            ),
                            "average_travel_time_steps": (
                                result.average_travel_time
                                if result.completed_trips
                                else None
                            ),
                            "p95_travel_time_steps": (
                                result.p95_travel_time_steps
                                if result.completed_trips
                                else None
                            ),
                            "average_queue": result.average_queue,
                            "final_queue": result.total_queue,
                            "maximum_queue": result.maximum_queue,
                            "throughput": result.throughput,
                            "completed_trips": result.completed_trips,
                            "vehicles_generated": result.demand_generated,
                            "spillback_blocked": result.spillback_blocked,
                            "incident_blocked": result.incident_blocked,
                            "stopped_vehicle_steps": result.stopped_vehicle_steps,
                            "forecast_mae": result.forecast_mae,
                            "forecast_rmse": result.forecast_rmse,
                            "forecast_interval_coverage": (
                                result.forecast_interval_coverage
                            ),
                            "mean_forecast_interval_width": (
                                result.mean_forecast_interval_width
                            ),
                            "adaptive_miscoverage_level": (
                                result.adaptive_miscoverage_level
                            ),
                            "adaptive_interval_observations": (
                                result.adaptive_interval_observations
                            ),
                            "mpc_worst_case_violation_probability": None,
                            "mpc_cvar_spillback": None,
                            "mpc_chance_constraint_satisfaction": None,
                            "dynamic_reroutes": result.dynamic_reroutes,
                            "gridlock_percolation_index": (
                                result.gridlock_percolation_index
                            ),
                            "resilience_index": result.resilience_index,
                            "time_to_recovery_steps": (
                                result.time_to_recovery_steps
                            ),
                            "controller_decision_ms": result.controller_decision_ms,
                            "runtime_seconds": result.runtime_seconds,
                        }
                    )

    summaries = _paired_summary(rows)
    _write_csv(output / "research_runs.csv", rows)
    _write_csv(output / "research_summary.csv", summaries)
    metadata = {
        "purpose": "Matched-seed network traffic controller research experiment",
        "protocol": str(output / "research_protocol.json"),
        "evidence_scope": (
            "The point forecaster is trained and validated on PEMS, and its "
            "initial intervals are calibrated on a held-out PEMS split. "
            "Simulator-generated arrivals are scored only after each forecast "
            "is issued; those delayed outcomes update online interval calibration "
            "but never refit or select the point model. This is adaptive "
            "cross-domain simulation evaluation, not a frozen zero-shot interval "
            "test or field deployment validation."
        ),
        "adaptive_forecasting": protocol["adaptive_forecasting"],
        "dynamic_route_choice": protocol["dynamic_route_choice"],
        "resilience_metrics": protocol["resilience_metrics"],
        "random_seed_policy": {
            "evaluation_seeds": evaluation_seeds,
            "pems_sampling_seed": forecaster.random_state,
        },
        "training": {
            "datasets": list(forecaster.pems_datasets),
            "max_samples_per_dataset_per_split": max_samples_per_dataset,
            "train_samples": forecaster.pems_training_samples,
            "validation_samples": forecaster.pems_validation_samples,
            "calibration_samples": forecaster.pems_calibration_samples,
            "calibration_blocks": forecaster.calibration_blocks,
            "validation_mae_standardized": forecaster.pems_validation_mae,
            "target": "next-step PEMS sensor flow, standardized per sensor",
            "features": [
                "five preceding PEMS sensor-flow observations, standardized per sensor",
            ],
            "model": (
                f"RandomForestRegressor, {forecast_trees} trees, max_depth=12, "
                "min_samples_leaf=2, random_state=42"
            ),
            "split": (
                "Chronological per-dataset split: first 70% train, next 15% "
                "validation, final 15% conformal calibration. Fit train-only "
                "for validation diagnostics, then refit on train plus validation "
                "before computing calibration residuals."
            ),
            "interval": (
                f"95% initial block-conformal interval from the maximum residual within "
                f"non-overlapping {12}-step sensor blocks in the held-out PEMS "
                "calibration split. Dependence across blocks and PEMS-to-simulator "
                "domain shift mean nominal coverage is not guaranteed; simulation "
                "coverage is measured separately and interval width adapts online "
                "using only previously observed simulator outcomes."
            ),
            "calibration_radius_standardized": forecaster.interval_radius,
            "calibration_block_steps": 12,
            "simulation_unit_conversion": (
                "PEMS standardized forecasts are mapped to simulated arrivals "
                "using expected arrivals_per_step * demand_multiplier / "
                "(intersection_count * 2); scale is max(sqrt(expected_mean), 0.25). "
                "This uses configuration only, not simulated test targets."
            ),
            "data_splits": {
                "train": "first 70% of each PEMS sensor time series",
                "validation": "next 15% of each PEMS sensor time series",
                "calibration": "final 15% of each PEMS sensor time series",
                "final_point_model_fit": (
                    "train on first 70% for validation diagnostics, then refit "
                    "on train plus validation; calibration remains held out"
                ),
                "simulation_test": (
                    "independent simulator runs; each outcome is scored after "
                    "forecast issue and then may update online interval calibration"
                ),
            },
        },
        "experiment": {
            "preregistered_claim": (
                protocol["claim"]
            ),
            "primary_controller": PRIMARY_CONTROLLER,
            "primary_baseline": PRIMARY_BASELINE,
            "primary_metrics": list(PRIMARY_METRICS),
            "primary_scenarios": list(PRIMARY_SCENARIOS),
            "steps_per_evaluation": base.steps,
            "scenario_count": len(SCENARIOS),
            "evaluation_seed_count": len(evaluation_seeds),
            "topologies": [
                {
                    "name": topology["name"],
                    "nodes": list(topology["config"].nodes),
                    "edges": [list(edge) for edge in topology["config"].edges],
                }
                for topology in topology_configs
            ],
            "primary_inference": {
                "controller": PRIMARY_CONTROLLER,
                "baseline": PRIMARY_BASELINE,
                "metrics": list(PRIMARY_METRICS),
                "scenarios": list(PRIMARY_SCENARIOS),
            },
            "statistical_analysis": {
                "pairing": "same topology, scenario, and random seed across controllers",
                "primary_test": "two-sided wilcoxon signed-rank test on paired differences",
                "confidence_interval": (
                    "95% Student-t interval on paired mean difference"
                ),
                "effect_size": "Cohen's dz from paired differences",
                "multiple_testing": "Holm adjustment per metric across all controller/topology/scenario comparisons",
                "exploratory_comparisons": (
                    "All controller comparisons against spillback are reported; "
                    "primary hypotheses are uncertainty_spillback versus spillback "
                    "for average wait and average queue in nominal and combined_stress."
                ),
            },
            "controllers": list(RESEARCH_CONTROLLERS),
            "primary_paired_baseline": "spillback",
            "scenarios": {
                scenario: _scenario_overrides(base, scenario, overrides)
                for scenario, overrides in SCENARIOS.items()
            },
            "controller_score": {
                "base_phase_score": "normalized_queue + 0.75 * forecast * confidence + 0.5 * normalized_wait",
                "forecast_confidence": "forecast / (forecast + normalized_interval_half_width)",
                "downstream_storage": (
                    "mean remaining-capacity fraction of the next links for queued "
                    "vehicles eligible under the phase, corrupted by the "
                    "configured sensor noise/missingness"
                ),
                "green_duration": (
                    "min_green_steps + int(selected_phase_score * 4), clamped to "
                    "configured green limits"
                ),
            },
            "dynamic_route_edge_cost": (
                "edge travel steps + edge travel steps * max(0, configured road "
                "capacity / current edge capacity - 1) + 0.65 * downstream queue "
                "size + downstream occupancy * max green steps + estimated signal "
                "delay"
            ),
            "confidence_interval": (
                "Normal-approximation 95% CI over independent seed means; paired "
                "deltas use matched seeds. Interpret cautiously for small seed counts."
            ),
            "network": {
                "nodes": list(base.nodes),
                "edges": [list(edge) for edge in base.edges],
                "lane_capacity": base.lane_capacity,
                "road_capacity": base.road_capacity,
                "base_demand_per_step": base.arrivals_per_step,
                "min_green_steps": base.min_green_steps,
                "max_green_steps": base.max_green_steps,
                "clearance_steps": base.clearance_steps,
                "edge_travel_steps": base.edge_travel_steps,
                "approach_travel_steps": base.approach_travel_steps,
            },
        },
        "software": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
        "artifacts": {
            "model": str(model_path),
            "raw_runs": str(output / "research_runs.csv"),
            "summary": str(output / "research_summary.csv"),
            "protocol": str(output / "research_protocol.json"),
        },
    }
    with (output / "research_metadata.json").open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
        metadata_file.write("\n")
    return rows, summaries, metadata
