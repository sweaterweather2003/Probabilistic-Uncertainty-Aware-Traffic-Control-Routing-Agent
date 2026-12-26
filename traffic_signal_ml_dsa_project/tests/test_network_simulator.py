import tempfile
import unittest
import json
from io import BytesIO
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from data_structures.graph import Graph
from ml.network_forecasting import ApproachArrivalForecaster
from ml.online_learning import OnlineQueueLearner
from models.vehicle import Vehicle
from simulation.network_simulator import (
    NetworkSimulationConfig,
    NetworkTrafficSimulator,
    rectangular_grid_topology,
)
from simulation.network_pygame_viewer import (
    _create_route_crash,
    _uses_fixed_default_layout,
    _visible_queue_vehicle_count,
)
from simulation.city_network import (
    _geocode_location,
    cache_location_coordinates,
    load_city_route_network,
    search_location_suggestions,
)
from simulation.network_csv_logger import VehicleDetourCsvStore
from simulation.osm_map import load_osm_network
from simulation.robustness import SCENARIOS, run_robustness_suite, summarize_robustness
from simulation.research_experiments import (
    RESEARCH_CONTROLLERS,
    RESEARCH_TOPOLOGIES,
    _paired_summary,
    run_research_experiment,
)
from simulation.route_advisor import recommend_routes, steps_to_minutes
from simulation.resilience import spillback_chain_fraction


class NetworkSimulatorTests(unittest.TestCase):
    def test_demand_shift_schedule_changes_multiplier_at_declared_run_fractions(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                steps=10,
                arrivals_per_step=2,
                demand_shift_schedule=((0.3, 1.5), (0.6, 0.5)),
            )
        )

        simulator.tick = 2
        simulator._sample_arrivals()
        self.assertEqual(simulator.current_demand_multiplier, 1.0)
        simulator.tick = 3
        simulator._sample_arrivals()
        self.assertEqual(simulator.current_demand_multiplier, 1.5)
        simulator.tick = 6
        simulator._sample_arrivals()
        self.assertEqual(simulator.current_demand_multiplier, 0.5)

    def test_six_by_six_grid_has_36_intersections_and_60_roads(self):
        nodes, edges, coordinates = rectangular_grid_topology(6, 6)

        self.assertEqual(len(nodes), 36)
        self.assertEqual(len(edges), 60)
        self.assertEqual(set(nodes), set(coordinates))

        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                nodes=nodes,
                edges=edges,
                coordinates=coordinates,
                arrivals_per_step=0,
            )
        )
        self.assertEqual(len(simulator.routes), 36 * 35)
        self.assertEqual(
            len(simulator.routes[("A1", "F6")]),
            11,
        )
        simulator.step(controller="spillback")
        self.assertEqual(simulator.tick, 1)

    def test_route_advisor_limits_six_by_six_grid_to_three_ranked_routes(self):
        nodes, edges, coordinates = rectangular_grid_topology(6, 6)
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                nodes=nodes,
                edges=edges,
                coordinates=coordinates,
                arrivals_per_step=0,
            )
        )

        routes = recommend_routes(simulator, "A1", "F6")

        self.assertEqual(len(routes), 3)
        self.assertEqual(
            [cost for _, cost in routes],
            sorted(cost for _, cost in routes),
        )
        for path, _ in routes:
            self.assertEqual(path[0], "A1")
            self.assertEqual(path[-1], "F6")
            self.assertEqual(len(path), len(set(path)))

    def test_create_route_crash_blocks_the_first_edge_of_the_best_route(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(arrivals_per_step=0)
        )

        edge = _create_route_crash(simulator, "A", "D")

        self.assertIsNotNone(edge)
        self.assertEqual(simulator.incidents[edge], 120)
        self.assertEqual(simulator.incidents[(edge[1], edge[0])], 120)

    def test_visible_queue_vehicle_count_respects_segment_space(self):
        self.assertEqual(_visible_queue_vehicle_count(300, 0), 0)
        self.assertEqual(_visible_queue_vehicle_count(300, 3), 3)
        self.assertLess(_visible_queue_vehicle_count(300, 20), 20)
        self.assertEqual(
            _visible_queue_vehicle_count(
                122,
                10,
                external_approach=True,
            ),
            2,
        )

    def test_builtin_network_keeps_fixed_layout_while_map_network_uses_coordinates(self):
        self.assertTrue(
            _uses_fixed_default_layout(NetworkSimulationConfig())
        )
        self.assertFalse(
            _uses_fixed_default_layout(
                NetworkSimulationConfig(
                    coordinates={"A": (10.0, 20.0), "B": (30.0, 20.0)},
                    nodes=("A", "B"),
                    edges=(("A", "B"),),
                )
            )
        )

    def test_peak_local_queue_occupancy_catches_bottleneck_hidden_network_wide(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                arrivals_per_step=0,
                lane_capacity=2,
                road_capacity=2,
            )
        )
        local_node = simulator.cfg.nodes[1]
        vehicle_id = 0
        local_lane = next(
            lane
            for (source, destination), lane in simulator.queues.items()
            if destination == local_node and not source.startswith("EXT-")
        )
        for _ in range(local_lane.capacity):
            local_lane.enqueue(Vehicle(vehicle_id, "N"))
            vehicle_id += 1

        local_occupancy = simulator.peak_local_queue_occupancy()
        network_occupancy = sum(
            len(lane) for lane in simulator.queues.values()
        ) / sum(lane.capacity for lane in simulator.queues.values())

        self.assertEqual(local_occupancy, 1.0)
        self.assertLess(network_occupancy, 1 / 3)

    def test_graph_supports_both_existing_route_api_shapes(self):
        graph = Graph()
        graph.add_edge("A", "B", 1)
        graph.add_edge("B", "C", 2)

        self.assertEqual(graph.dijkstra("A", "C"), (3, ["A", "B", "C"]))
        self.assertEqual(graph.shortest_path("A", "C"), (["A", "B", "C"], 3))

    def test_route_advisor_avoids_a_congested_alternative(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(arrivals_per_step=0, road_capacity=8)
        )
        for vehicle_id in range(8):
            simulator.queues[("A", "B")].enqueue(
                Vehicle(
                    vehicle_id,
                    "E",
                    destination="D",
                    route=("A", "B", "D"),
                )
            )

        routes = recommend_routes(simulator, "A", "D")

        self.assertEqual(routes[0][0], ("A", "C", "D"))
        self.assertGreater(routes[1][1], routes[0][1])
        self.assertAlmostEqual(steps_to_minutes(60), 1.0)

    def test_dynamic_route_choice_reroutes_when_signal_dependent_cost_changes(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                arrivals_per_step=0,
                road_capacity=4,
                dynamic_route_choice=True,
                route_choice_temperature=0.01,
                route_update_interval=1,
            )
        )
        self.assertTrue(simulator.add_vehicle("A", "D"))
        for vehicle_id in range(4):
            simulator.queues[("A", "B")].enqueue(
                Vehicle(
                    vehicle_id + 100,
                    "E",
                    destination="D",
                    route=("A", "B", "D"),
                )
            )

        simulator._update_vehicle_routes()

        vehicle = simulator.queues[("EXT-W", "A")].queue[0]
        self.assertEqual(vehicle.route, ("A", "C", "D"))
        self.assertEqual(simulator.dynamic_reroutes, 1)

    def test_route_advisor_supports_osm_style_node_ids(self):
        config = NetworkSimulationConfig(
            nodes=("1", "2", "3", "4"),
            edges=(("1", "2"), ("1", "3"), ("2", "4"), ("3", "4")),
            coordinates={
                "1": (0.0, 0.0),
                "2": (1.0, 0.0),
                "3": (0.0, 1.0),
                "4": (1.0, 1.0),
            },
            arrivals_per_step=0,
        )
        simulator = NetworkTrafficSimulator(config)

        routes = recommend_routes(simulator, "1", "4")

        self.assertTrue(routes)
        self.assertIn("4", routes[0][0])

    def test_persistent_incident_stays_blocked_until_cleared(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                arrivals_per_step=0,
                min_green_steps=1,
                max_green_steps=1,
                clearance_steps=0,
                edge_travel_steps=1,
                approach_travel_steps=1,
            )
        )
        simulator.add_vehicle("A", "D")
        simulator.set_incident(("B", "D"), duration_steps=None)

        for _ in range(5):
            simulator.step("fixed", spawn_traffic=False)

        self.assertIn(("B", "D"), simulator.incidents)
        self.assertGreater(simulator.incident_blocked, 0)

        simulator.clear_incident(("B", "D"))
        self.assertNotIn(("B", "D"), simulator.incidents)

    def test_temporary_capacity_incident_restores_and_measures_recovery(self):
        config = NetworkSimulationConfig(
            seed=5,
            steps=15,
            arrivals_per_step=0,
            incident_edge="A-B",
            incident_capacity_factor=0.25,
            incident_start_fraction=0.2,
            incident_duration_fraction=0.2,
            track_gridlock_metrics=True,
        )
        simulator = NetworkTrafficSimulator(config)

        result = simulator.run("fixed")

        self.assertEqual(simulator.incident_start_tick, 3)
        self.assertEqual(simulator.incident_restoration_tick, 6)
        self.assertEqual(simulator.edge_capacity[("A", "B")], config.road_capacity)
        self.assertEqual(result.time_to_recovery_steps, 0)
        self.assertEqual(result.resilience_index, 1.0)
        self.assertEqual(result.gridlock_percolation_index, 0.0)

    def test_gridlock_percolation_detects_adjacent_saturated_links(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(arrivals_per_step=0, road_capacity=2)
        )
        for edge in (("A", "B"), ("B", "D")):
            for vehicle_id in range(2):
                simulator.queues[edge].enqueue(
                    Vehicle(vehicle_id + 200, "N")
                )

        fraction = spillback_chain_fraction(
            simulator.queues,
            simulator.cfg.nodes,
        )

        self.assertAlmostEqual(fraction, 2 / 8)

    def test_vehicle_approaching_midroad_crash_turns_back_and_takes_detour(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                arrivals_per_step=0,
                min_green_steps=20,
                max_green_steps=20,
                clearance_steps=0,
                edge_travel_steps=8,
            )
        )
        vehicle = Vehicle(
            31,
            "E",
            destination="D",
            route=("A", "B", "D"),
            route_index=1,
            edge_entry_step=-3,
        )
        simulator.queues[("A", "B")].enqueue(vehicle)
        simulator.signals["B"] = "EW"
        simulator.remaining_green["B"] = 20
        simulator.set_incident(("A", "B"), duration_steps=None)

        simulator.step("fixed", spawn_traffic=False)

        self.assertIn(vehicle, simulator.queues[("A", "B")].queue)
        self.assertTrue(vehicle.turning_back)
        self.assertEqual(vehicle.route, ("A", "C", "D"))
        self.assertIn(("A", "C", "D"), vehicle.detour_history)
        self.assertAlmostEqual(vehicle.turnaround_start_progress, 0.375)
        self.assertEqual(vehicle.turnaround_duration_steps, 3)

        for _ in range(7):
            simulator.step("fixed", spawn_traffic=False)

        self.assertFalse(vehicle.turning_back)
        self.assertIn(vehicle, simulator.queues[("A", "C")].queue)

    def test_crash_detour_search_scales_to_six_by_six_grid(self):
        nodes, edges, coordinates = rectangular_grid_topology(6, 6)
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                nodes=nodes,
                edges=edges,
                coordinates=coordinates,
                arrivals_per_step=0,
            )
        )
        simulator.set_incident(("A1", "A2"), duration_steps=None)

        detour = simulator._bypass_route("A1", "F6", ("A1", "A2"))

        self.assertIsNotNone(detour)
        self.assertEqual(detour[0], "A1")
        self.assertEqual(detour[-1], "F6")
        self.assertNotIn(("A1", "A2"), tuple(zip(detour, detour[1:])))

    def test_vehicle_already_past_midroad_crash_can_continue(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                arrivals_per_step=0,
                min_green_steps=20,
                max_green_steps=20,
                clearance_steps=0,
                edge_travel_steps=8,
            )
        )
        vehicle = Vehicle(
            32,
            "E",
            destination="D",
            route=("A", "B", "D"),
            route_index=1,
            edge_entry_step=-5,
        )
        simulator.queues[("A", "B")].enqueue(vehicle)
        simulator.signals["B"] = "EW"
        simulator.remaining_green["B"] = 20
        simulator.set_incident(("A", "B"), duration_steps=None)

        for _ in range(4):
            simulator.step("fixed", spawn_traffic=False)

        self.assertIn(vehicle, simulator.queues[("B", "D")].queue)
        self.assertNotIn(vehicle, simulator.queues[("A", "B")].queue)

    def test_vehicle_detour_paths_are_recorded_after_a_crash_block(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                arrivals_per_step=0,
                min_green_steps=1,
                max_green_steps=1,
                clearance_steps=0,
                edge_travel_steps=1,
                approach_travel_steps=1,
            )
        )
        vehicle = Vehicle(
            21,
            "E",
            destination="D",
            route=("A", "B", "D"),
            route_index=1,
            edge_entry_step=-1,
        )
        simulator.queues[("A", "B")].enqueue(vehicle)
        simulator.set_incident(("B", "D"), duration_steps=12)
        simulator.signals["B"] = "NS"
        simulator.remaining_green["B"] = 0

        simulator.step("fixed", spawn_traffic=False)

        self.assertEqual(vehicle.route, ("B", "A", "C", "D"))
        self.assertEqual(vehicle.initial_route, ("A", "B", "D"))
        self.assertIn(("B", "A", "C", "D"), vehicle.detour_history)
        report = next(
            report
            for report in simulator.vehicle_reports
            if report["vehicle_id"] == 21
        )
        self.assertEqual(report["initial_path"], ("A", "B", "D"))
        self.assertEqual(report["roads_taken"], ("A", "B"))
        self.assertEqual(report["path"], ("B", "A", "C", "D"))
        self.assertEqual(simulator.completed_trips, 0)
        self.assertIn(("B", "D"), simulator.incidents)

    def test_vehicle_detour_report_store_keeps_history_between_instances(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "vehicle_detours.csv"
            store = VehicleDetourCsvStore(report_path)
            stored = store.append(
                {
                    "vehicle_id": 21,
                    "display_id": "PB-0021",
                    "path": ("B", "A", "C", "D"),
                    "from": "B",
                    "blocked_edge": ("B", "D"),
                    "initial_path": ("A", "B", "D"),
                    "roads_taken": ("A", "B"),
                    "tick": 14,
                },
                "run-1",
            )

            reloaded = VehicleDetourCsvStore(report_path)

            self.assertEqual(stored["vehicle_id"], "PB-0021")
            self.assertEqual(reloaded.history[0]["path"], "B - A - C - D")
            self.assertEqual(reloaded.history[0]["blocked_road"], "B-D")
            self.assertEqual(
                reloaded.history[0]["initial_path"],
                "A - B - D",
            )
            self.assertEqual(reloaded.history[0]["roads_taken"], "A - B")
            self.assertEqual(
                reloaded.history[0]["rerouted_path"],
                "B - A - C - D",
            )
            self.assertTrue(reloaded.history[0]["timestamp_utc"])

    def test_vehicles_travel_on_road_before_reaching_signal(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                arrivals_per_step=0,
                min_green_steps=8,
                max_green_steps=8,
                clearance_steps=0,
                edge_travel_steps=3,
                approach_travel_steps=3,
            )
        )
        self.assertTrue(simulator.add_vehicle("A", "C"))
        source_lane = simulator.queues[("EXT-N", "A")]
        destination_lane = simulator.queues[("A", "C")]

        simulator.step("fixed", spawn_traffic=False)
        simulator.step("fixed", spawn_traffic=False)
        simulator.step("fixed", spawn_traffic=False)
        self.assertEqual(len(source_lane), 1)
        self.assertEqual(len(destination_lane), 0)

        simulator.step("fixed", spawn_traffic=False)
        self.assertEqual(len(source_lane), 0)
        self.assertEqual(len(destination_lane), 1)

    def test_road_incident_blocks_a_vehicle_and_expires(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                arrivals_per_step=0,
                min_green_steps=1,
                max_green_steps=1,
                clearance_steps=0,
                edge_travel_steps=1,
                approach_travel_steps=1,
            )
        )
        self.assertTrue(simulator.add_vehicle("A", "D"))
        simulator.set_incident(("B", "D"), duration_steps=8)

        for _ in range(6):
            simulator.step("fixed", spawn_traffic=False)

        self.assertGreater(simulator.incident_blocked, 0)
        self.assertIn(("B", "D"), simulator.incidents)
        for _ in range(3):
            simulator.step("fixed", spawn_traffic=False)
        self.assertNotIn(("B", "D"), simulator.incidents)

    def test_run_is_deterministic_for_a_fixed_seed(self):
        config = NetworkSimulationConfig(seed=21, steps=40, arrivals_per_step=2)
        first = NetworkTrafficSimulator(config).run("forecast")
        second = NetworkTrafficSimulator(config).run("forecast")

        self.assertEqual(first, second)

    def test_dynamic_dijkstra_uses_queue_and_signal_delay_costs(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(arrivals_per_step=0, road_capacity=2)
        )
        simulator.signals["A"] = "EW"
        self.assertEqual(simulator._shortest_open_route("A", "D"), ["A", "B", "D"])

        for vehicle_id in range(2):
            simulator.queues[("A", "B")].enqueue(
                Vehicle(vehicle_id, "E", destination="D", route=("A", "B", "D"))
            )

        self.assertEqual(simulator._shortest_open_route("A", "D"), ["A", "C", "D"])

    def test_arrival_samples_pair_features_with_the_following_step_target(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                seed=21,
                steps=2,
                arrivals_per_step=2,
                capture_arrival_samples=True,
            )
        )

        simulator.step("spillback")
        simulator.step("spillback")

        self.assertEqual(len(simulator.arrival_training_rows), 2 * 4 * 4)
        self.assertEqual(len(simulator.arrival_training_rows[0]["features"]), 12)
        self.assertIsInstance(simulator.arrival_training_rows[0]["target"], float)
        self.assertEqual(len(simulator.forecast_actual), 2 * 4 * 4)

    def test_online_forecaster_observes_targets_after_forecast_scoring(self):
        class OnlineObserver:
            def __init__(self):
                self.observed_batches = []

            def predict_intervals(self, feature_rows):
                return [(0.0, 0.0, 0.0) for _ in feature_rows]

            def observe_online_batch(self, observations):
                self.observed_batches.append(observations)

        forecaster = OnlineObserver()
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(steps=1, arrivals_per_step=0),
            lane_forecaster=forecaster,
        )

        simulator.step("spillback")

        self.assertEqual(len(forecaster.observed_batches), 1)
        self.assertEqual(len(forecaster.observed_batches[0]), 16)
        self.assertEqual(len(simulator.forecast_actual), 16)
        self.assertTrue(
            all(isinstance(target, int) for _, target in forecaster.observed_batches[0])
        )

    def test_wait_metrics_exclude_in_transit_time(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(
                arrivals_per_step=0,
                min_green_steps=10,
                max_green_steps=10,
                clearance_steps=0,
                approach_travel_steps=3,
            )
        )
        vehicle = Vehicle(
            99,
            "W",
            destination="B",
            route=("A", "B"),
            origin="A",
            edge_entry_step=0,
        )
        simulator.queues[("EXT-W", "A")].enqueue(vehicle)

        for _ in range(3):
            simulator.step("fixed", spawn_traffic=False)
        self.assertEqual(vehicle.wait_time, 0)

        simulator.step("fixed", spawn_traffic=False)
        self.assertEqual(vehicle.wait_time, 1)

    def test_uncertainty_spillback_produces_forecast_and_tail_metrics(self):
        simulator = NetworkTrafficSimulator(
            NetworkSimulationConfig(seed=22, steps=20, arrivals_per_step=2)
        )

        result = simulator.run("uncertainty_spillback")

        self.assertEqual(result.controller, "uncertainty_spillback")
        self.assertGreaterEqual(result.forecast_mae, 0)
        self.assertGreaterEqual(result.forecast_interval_coverage, 0)
        self.assertLessEqual(result.forecast_interval_coverage, 1)
        self.assertGreaterEqual(result.mean_forecast_interval_width, 0)
        self.assertGreaterEqual(result.adaptive_interval_observations, 0)
        self.assertGreaterEqual(result.p95_wait_steps, 0)
        self.assertGreaterEqual(result.controller_decision_ms, 0)

    def test_research_experiment_writes_matched_runs_and_metadata(self):
        config = NetworkSimulationConfig(
            seed=4,
            steps=5,
            arrivals_per_step=1,
            lane_capacity=8,
            road_capacity=4,
        )
        with tempfile.TemporaryDirectory() as output_dir:
            pems_path = Path(output_dir) / "PEMS04.npz"
            time = np.arange(120, dtype=float)
            values = np.stack(
                [
                    20 + sensor * 5 + time * 0.1 + np.sin(time / (4 + sensor))
                    for sensor in range(4)
                ],
                axis=1,
            )[:, :, None]
            np.savez_compressed(pems_path, data=values)
            rows, summaries, metadata = run_research_experiment(
                config,
                seeds=2,
                data_path=pems_path,
                output_dir=output_dir,
                max_samples_per_dataset=200,
                forecast_trees=8,
                topologies=("grid_2x2", "grid_2x3", "grid_3x3"),
            )

            self.assertEqual(
                len(rows),
                len(RESEARCH_TOPOLOGIES)
                * len(SCENARIOS)
                * len(RESEARCH_CONTROLLERS)
                * 2,
            )
            self.assertTrue(summaries)
            self.assertEqual(metadata["experiment"]["evaluation_seed_count"], 2)
            self.assertIn("point forecaster is trained and validated on PEMS", metadata["evidence_scope"])
            self.assertEqual(metadata["training"]["datasets"][0]["name"], "PEMS04.npz")
            self.assertEqual(metadata["training"]["train_samples"], 200)
            self.assertEqual(metadata["training"]["validation_samples"], 72)
            self.assertEqual(metadata["training"]["calibration_samples"], 72)
            self.assertEqual(metadata["training"]["calibration_blocks"], 8)
            self.assertEqual(
                metadata["experiment"]["primary_inference"]["controller"],
                "uncertainty_spillback",
            )
            self.assertIn("wilcoxon", metadata["experiment"]["statistical_analysis"]["primary_test"])
            self.assertEqual(
                metadata["adaptive_forecasting"]["target_coverage"],
                0.95,
            )
            self.assertIn(
                "No distribution-free coverage guarantee",
                metadata["adaptive_forecasting"]["guarantee_scope"],
            )
            self.assertTrue((Path(output_dir) / "research_runs.csv").exists())
            self.assertTrue((Path(output_dir) / "research_summary.csv").exists())
            self.assertTrue((Path(output_dir) / "research_metadata.json").exists())
            self.assertTrue((Path(output_dir) / "research_protocol.json").exists())
            self.assertTrue(
                (Path(output_dir) / "approach_arrival_random_forest.joblib").exists()
            )
            self.assertEqual({row["seed"] for row in rows}, {4, 5})
            primary_rows = [
                row for row in summaries
                if row["controller"] == "uncertainty_spillback"
            ]
            self.assertTrue(primary_rows)
            self.assertTrue(
                all(
                    "average_wait_steps_delta_vs_spillback_holm_p" in row
                    for row in primary_rows
                )
            )
            self.assertTrue(
                all(
                    row["average_wait_steps"] is None
                    for row in rows
                    if row["completed_trips"] == 0
                )
            )

    def test_paired_summary_reports_effect_and_holm_adjusted_p_values(self):
        rows = []
        for seed, baseline, proposed in (
            (1, 10.0, 8.0),
            (2, 11.0, 8.5),
            (3, 9.0, 7.5),
            (4, 12.0, 9.0),
        ):
            rows.extend(
                [
                    {
                        "topology": "grid_2x2",
                        "scenario": "nominal",
                        "controller": "spillback",
                        "seed": seed,
                        "average_wait_steps": baseline,
                        "average_queue": baseline,
                    },
                    {
                        "topology": "grid_2x2",
                        "scenario": "nominal",
                        "controller": "uncertainty_spillback",
                        "seed": seed,
                        "average_wait_steps": proposed,
                        "average_queue": proposed,
                    },
                ]
            )

        summary = _paired_summary(rows)
        proposed = next(
            row for row in summary
            if row["controller"] == "uncertainty_spillback"
        )

        self.assertLess(
            proposed["average_wait_steps_delta_vs_spillback_paired_mean"],
            0,
        )
        self.assertIsNotNone(
            proposed["average_wait_steps_delta_vs_spillback_cohens_dz"]
        )
        self.assertIsNotNone(
            proposed["average_wait_steps_delta_vs_spillback_wilcoxon_p"]
        )
        self.assertIsNotNone(
            proposed["average_wait_steps_delta_vs_spillback_holm_p"]
        )

    def test_random_forest_forecaster_requires_training_and_calibration_data(self):
        rows = [
            {"features": [float(index % 4)] * 12, "target": float(index % 3)}
            for index in range(30)
        ]
        forecaster = ApproachArrivalForecaster(n_estimators=8).fit(
            rows[:20], rows[20:]
        )

        prediction, lower, upper = forecaster.predict_interval(rows[0]["features"])

        self.assertGreaterEqual(lower, 0)
        self.assertLessEqual(lower, prediction)
        self.assertGreaterEqual(upper, prediction)
        self.assertEqual(forecaster.calibration_samples, 10)

    def test_incident_capacity_and_spillback_are_respected(self):
        config = NetworkSimulationConfig(
            seed=123,
            steps=80,
            arrivals_per_step=12,
            lane_capacity=20,
            road_capacity=1,
            incident_edge="A-B",
        )
        simulator = NetworkTrafficSimulator(config)
        result = simulator.run("spillback")

        self.assertGreater(result.spillback_blocked, 0)
        self.assertEqual(simulator.edge_capacity[("A", "B")], 1)
        self.assertEqual(simulator.edge_capacity[("B", "A")], 1)
        for lane in simulator.queues.values():
            self.assertLessEqual(len(lane), lane.capacity)

    def test_signal_changes_include_an_all_red_clearance_step(self):
        config = NetworkSimulationConfig(
            seed=9,
            steps=5,
            arrivals_per_step=0,
            min_green_steps=1,
            max_green_steps=2,
            clearance_steps=1,
        )
        simulator = NetworkTrafficSimulator(config)

        simulator.step("fixed")
        served_before_clearance = simulator.throughput
        simulator.step("fixed")

        self.assertTrue(all(phase == "CLEAR" for phase in simulator.signals.values()))
        self.assertEqual(simulator.throughput, served_before_clearance)
        simulator.step("fixed")
        self.assertTrue(all(phase == "EW" for phase in simulator.signals.values()))

    def test_robustness_suite_covers_each_scenario_and_baseline(self):
        config = NetworkSimulationConfig(steps=8, arrivals_per_step=1)
        rows = run_robustness_suite(config, seeds=1)

        self.assertEqual(len(rows), len(SCENARIOS) * 4)
        self.assertEqual({row["scenario"] for row in rows}, set(SCENARIOS))
        self.assertIn("average_queue", rows[0])
        self.assertIn("average_travel_time_steps", rows[0])
        self.assertEqual(
            {row["controller"] for row in rows},
            {"fixed", "longest_queue", "forecast", "spillback"},
        )

    def test_forecast_features_can_be_disabled_for_controlled_ablation(self):
        full_config = NetworkSimulationConfig(seed=3, arrivals_per_step=5)
        no_forecast_config = replace(full_config, forecast_observation=False)
        full_simulator = NetworkTrafficSimulator(full_config)
        no_forecast_simulator = NetworkTrafficSimulator(no_forecast_config)
        full_observation, _ = full_simulator.step("fixed")
        no_forecast_observation, _ = no_forecast_simulator.step("fixed")

        forecast_feature_positions = [
            node_index * 19 + direction_index * 4 + 3
            for node_index in range(4)
            for direction_index in range(4)
        ]
        self.assertTrue(all(no_forecast_observation[index] == 0 for index in forecast_feature_positions))
        self.assertTrue(any(full_observation[index] != 0 for index in forecast_feature_positions))

    def test_sensor_noise_does_not_change_seeded_arrival_randomness(self):
        base = NetworkSimulationConfig(seed=71, steps=40, arrivals_per_step=2)
        noisy = replace(base, sensor_noise=0.2, missing_sensor_probability=0.25)

        baseline = NetworkTrafficSimulator(base)
        noisy_simulator = NetworkTrafficSimulator(noisy)
        baseline._spawn_arrivals()
        noisy_simulator._spawn_arrivals()
        baseline_arrivals = {
            key: [vehicle.vehicle_id for vehicle in lane.queue]
            for key, lane in baseline.queues.items()
        }
        noisy_arrivals = {
            key: [vehicle.vehicle_id for vehicle in lane.queue]
            for key, lane in noisy_simulator.queues.items()
        }

        self.assertEqual(baseline_arrivals, noisy_arrivals)

    def test_custom_coordinates_and_osm_import_work_for_generic_networks(self):
        cfg = NetworkSimulationConfig(
            nodes=("N1", "N2", "N3"),
            edges=(("N1", "N2"), ("N2", "N3")),
            coordinates={"N1": (0, 0), "N2": (1, 0), "N3": (1, 1)},
            arrivals_per_step=0,
        )
        simulator = NetworkTrafficSimulator(cfg)

        self.assertIn("N1", simulator.coordinates)
        self.assertEqual(simulator.routes[("N1", "N3")], ["N1", "N2", "N3"])

        osm_cfg = load_osm_network(
            """
            <osm>
              <node id="1" lat="0.0" lon="0.0"/>
              <node id="2" lat="0.0" lon="1.0"/>
              <node id="3" lat="1.0" lon="1.0"/>
              <node id="4" lat="1.0" lon="0.0"/>
              <way id="10">
                <nd ref="1"/>
                <nd ref="2"/>
                <nd ref="3"/>
                <tag k="highway" v="primary"/>
              </way>
              <way id="11">
                <nd ref="1"/>
                <nd ref="4"/>
                <tag k="highway" v="primary"/>
              </way>
            </osm>
            """
        )
        self.assertTrue(len(osm_cfg.nodes) >= 2)
        self.assertTrue(any(edge[0] in osm_cfg.nodes for edge in osm_cfg.edges))
        self.assertTrue(osm_cfg.edge_distances_m)
        self.assertTrue(all(distance > 0 for distance in osm_cfg.edge_distances_m.values()))

    def test_city_route_uses_directed_drive_time_and_preserves_map_geometry(self):
        osm_xml = b"""<osm>
          <node id="1" lat="-37.0" lon="144.0"/>
          <node id="2" lat="-37.0" lon="144.001"/>
          <node id="3" lat="-37.0" lon="144.002"/>
          <node id="4" lat="-37.0" lon="144.0021"/>
          <node id="5" lat="-37.0" lon="144.0022"/>
          <way id="10">
            <nd ref="1"/><nd ref="2"/><nd ref="3"/>
            <tag k="highway" v="residential"/><tag k="maxspeed" v="50"/>
          </way>
          <way id="11">
            <nd ref="1"/><nd ref="3"/>
            <tag k="highway" v="primary"/><tag k="maxspeed" v="5"/>
          </way>
                    <way id="12">
                        <nd ref="4"/><nd ref="5"/>
                        <tag k="highway" v="service"/><tag k="maxspeed" v="20"/>
                    </way>
        </osm>"""

        with (
            patch(
                "simulation.city_network._geocode_location",
                side_effect=[(-37.0, 144.0), (-37.0, 144.0021)],
            ),
            patch("simulation.city_network._download_osm_xml", return_value=osm_xml),
        ):
            config = load_city_route_network("Start", "Finish")

        self.assertEqual(config.selected_route, ("1", "3"))
        self.assertAlmostEqual(config.baseline_drive_minutes, 0.2131, places=3)
        self.assertAlmostEqual(
            config.edge_distances_m[("1", "3")],
            config.edge_distances_m[("3", "1")],
        )
        self.assertGreater(config.edge_distances_m[("1", "3")], 0)
        self.assertEqual(len(config.road_geometries), 3)
        self.assertEqual(len(config.selected_route_geometry), 3)

    def test_city_location_accepts_latitude_longitude_without_network(self):
        self.assertEqual(_geocode_location("-37.8184, 144.9665"), (-37.8184, 144.9665))
        with self.assertRaisesRegex(ValueError, "valid latitude, longitude"):
            _geocode_location("-137, 144.9665")

    def test_location_suggestions_format_results_and_cache_coordinates(self):
        response = BytesIO(
            b'{"features":[{"properties":{"name":"Flinders Street Station",'
            b'"city":"Melbourne","state":"Victoria","country":"Australia"},'
            b'"geometry":{"coordinates":[144.9665,-37.8184]}}]}'
        )
        with patch("simulation.city_network.urlopen", return_value=response):
            suggestions = search_location_suggestions("Flinders Street")

        self.assertEqual(
            suggestions[0]["display_name"],
            "Flinders Street Station, Melbourne, Victoria, Australia",
        )
        cache_location_coordinates(
            suggestions[0]["display_name"], suggestions[0]["coordinates"]
        )
        self.assertEqual(
            _geocode_location(suggestions[0]["display_name"]),
            (-37.8184, 144.9665),
        )

    def test_city_route_uses_osrm_when_overpass_is_unavailable(self):
        response = {
            "code": "Ok",
            "routes": [{
                "distance": 1000,
                "duration": 120,
                "geometry": {
                    "coordinates": [[144.0, -37.0], [144.001, -37.0], [144.002, -37.0]]
                },
                "legs": [{
                    "steps": [
                        {
                            "distance": 500,
                            "duration": 60,
                            "geometry": {
                                "coordinates": [[144.0, -37.0], [144.001, -37.0]]
                            },
                        },
                        {
                            "distance": 500,
                            "duration": 60,
                            "geometry": {
                                "coordinates": [[144.001, -37.0], [144.002, -37.0]]
                            },
                        },
                    ]
                }],
            }],
        }
        with (
            patch(
                "simulation.city_network._geocode_location",
                side_effect=[(-37.0, 144.0), (-37.0, 144.002)],
            ),
            patch(
                "simulation.city_network._download_osm_xml",
                side_effect=RuntimeError("Overpass unavailable"),
            ),
            patch("simulation.city_network.urlopen", return_value=BytesIO(json.dumps(response).encode())),
        ):
            config = load_city_route_network("Start", "Finish")

        self.assertEqual(config.street_data_source, "OSRM route only")
        self.assertEqual(config.edge_distances_m[("osrm-0", "osrm-1")], 500)
        self.assertEqual(config.edge_distances_m[("osrm-1", "osrm-0")], 500)
        self.assertAlmostEqual(config.baseline_drive_minutes, 2.0)
        self.assertEqual(len(config.selected_route), 3)
        self.assertEqual(len(config.selected_route_geometry), 3)

    def test_online_queue_learner_handles_feature_dimension_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "queue_model.joblib"
            learner = OnlineQueueLearner(model_path)
            learner.model.partial_fit(np.zeros((8, 29)), np.zeros(8))
            learner.trained = True

            self.assertIsNone(learner.predict([1.0] * 45, 10))
            learner.observe([1.0] * 45, 8, 10)
            self.assertFalse(learner.trained)

    def test_robustness_summary_reports_variation_and_confidence_interval(self):
        rows = [
            {
                "scenario": "nominal",
                "controller": "forecast",
                "average_wait_steps": wait,
                "average_queue": 3.0,
                "average_travel_time_steps": 12.0,
                "p95_wait_steps": 8.0,
                "p95_travel_time_steps": 20.0,
                "throughput": 10,
                "spillback_blocked": 2,
                "dynamic_reroutes": 0,
                "forecast_mae": 1.0,
                "forecast_rmse": 1.2,
                "forecast_interval_coverage": 0.9,
                "controller_decision_ms": 0.1,
                "runtime_seconds": 1.0,
            }
            for wait in (2.0, 4.0, 6.0)
        ]

        summary = summarize_robustness(rows)[0]
        self.assertEqual(summary["average_wait_steps_mean"], 4.0)
        self.assertEqual(summary["average_wait_steps_std"], 2.0)
        self.assertEqual(summary["average_queue_mean"], 3.0)
        self.assertEqual(summary["average_travel_time_steps_mean"], 12.0)
        self.assertIsNotNone(summary["average_wait_steps_ci95"])


if __name__ == "__main__":
    unittest.main()
