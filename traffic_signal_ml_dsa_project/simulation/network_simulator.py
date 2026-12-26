import heapq
import random
from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import ceil
from time import perf_counter

import numpy as np

from data_structures.graph import Graph
from ml.decision_trace import DecisionTrace
from ml.network_forecasting import AdaptiveConformalCalibrator
from models.lane import Lane
from models.vehicle import Vehicle


NODE_COORDINATES = {
    "A": (0, 0),
    "B": (1, 0),
    "C": (0, 1),
    "D": (1, 1),
}
DIRECTIONS = ("N", "E", "S", "W")
PHASE_DIRECTIONS = {"NS": ("N", "S"), "EW": ("E", "W")}


def rectangular_grid_topology(rows, columns):
    if rows < 1 or columns < 1 or rows > 26:
        raise ValueError("Grid dimensions must be positive and rows cannot exceed 26.")

    nodes = tuple(
        f"{chr(ord('A') + row)}{column + 1}"
        for row in range(rows)
        for column in range(columns)
    )
    coordinates = {
        f"{chr(ord('A') + row)}{column + 1}": (
            float(column),
            float(rows - row - 1),
        )
        for row in range(rows)
        for column in range(columns)
    }
    edges = []
    for row in range(rows):
        for column in range(columns):
            node = f"{chr(ord('A') + row)}{column + 1}"
            if column + 1 < columns:
                edges.append((node, f"{chr(ord('A') + row)}{column + 2}"))
            if row + 1 < rows:
                edges.append((node, f"{chr(ord('A') + row + 1)}{column + 1}"))

    return nodes, tuple(edges), coordinates


class _RouteSearchBenchmark:
    METHODS = ("Dijkstra", "A*")

    def __init__(self):
        self._average_time_us = {
            method: 0.0 for method in self.METHODS
        }
        self._observations = {
            method: 0 for method in self.METHODS
        }

    def compare(self, graph, origin, destination, edge_weights):
        methods = {}
        for method in self.METHODS:
            stats = {}
            started = perf_counter()
            if method == "Dijkstra":
                graph.dijkstra(
                    origin,
                    destination,
                    edge_weights=edge_weights,
                    stats=stats,
                )
            else:
                graph.a_star(
                    origin,
                    destination,
                    edge_weights=edge_weights,
                    heuristic=None,
                    stats=stats,
                )
            elapsed_us = (perf_counter() - started) * 1_000_000
            self._observations[method] += 1
            count = self._observations[method]
            self._average_time_us[method] += (
                elapsed_us - self._average_time_us[method]
            ) / count
            methods[method] = {
                "time_us": elapsed_us,
                "expanded_nodes": stats.get("expanded_nodes", 0),
            }
        return {
            "methods": methods,
            "average_time_us": dict(self._average_time_us),
            "training_samples": 0,
            "training_time_ms": 0.0,
        }


@dataclass
class NetworkSimulationConfig:
    seed: int = 42
    steps: int = 300
    arrivals_per_step: float = 3.0
    lane_capacity: int = 12
    road_capacity: int = 8
    min_green_steps: int = 2
    max_green_steps: int = 8
    clearance_steps: int = 1
    emergency_probability: float = 0.02
    demand_multiplier: float = 1.0
    demand_shift_schedule: tuple[tuple[float, float], ...] = ()
    sensor_noise: float = 0.0
    missing_sensor_probability: float = 0.0
    forecast_observation: bool = True
    incident_edge: str | None = None
    incident_capacity_factor: float = 0.25
    incident_start_fraction: float | None = None
    incident_duration_fraction: float | None = None
    nodes: tuple = ("A", "B", "C", "D")
    edges: tuple = (("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"))
    coordinates: dict[str, tuple[float, float]] | None = None
    edge_distances_m: dict[tuple[str, str], float] | None = None
    road_geometries: tuple = ()
    simulation_road_geometries: dict | None = None
    selected_route: tuple = ()
    selected_route_geometry: tuple = ()
    start_location: str | None = None
    end_location: str | None = None
    baseline_drive_minutes: float | None = None
    street_data_source: str | None = None
    history_window: int = 5
    edge_travel_steps: int = 8
    approach_travel_steps: int = 3
    capture_arrival_samples: bool = False
    dynamic_route_choice: bool = False
    route_choice_temperature: float = 1.0
    route_update_interval: int = 3
    route_candidate_limit: int = 8
    track_gridlock_metrics: bool = False


@dataclass
class NetworkResult:
    controller: str
    average_wait: float
    throughput: int
    total_queue: int
    maximum_queue: int
    spillback_blocked: int
    stopped_vehicle_steps: int
    demand_generated: int
    average_travel_time: float
    completed_trips: int
    incident_blocked: int
    average_queue: float
    p95_wait_steps: float = 0.0
    p95_travel_time_steps: float = 0.0
    controller_decision_ms: float = field(default=0.0, compare=False)
    runtime_seconds: float = field(default=0.0, compare=False)
    forecast_mae: float = 0.0
    forecast_rmse: float = 0.0
    forecast_interval_coverage: float = 0.0
    mean_forecast_interval_width: float = 0.0
    adaptive_miscoverage_level: float = 0.05
    adaptive_interval_observations: int = 0
    mpc_worst_case_violation_probability: float = 0.0
    mpc_cvar_spillback: float = 0.0
    mpc_chance_constraint_satisfaction: float = 0.0
    dynamic_reroutes: int = 0
    gridlock_percolation_index: float = 0.0
    resilience_index: float | None = None
    time_to_recovery_steps: int | None = None

    def summary(self):
        return (
            f"Controller: {self.controller}\n"
            f"Vehicles served: {self.throughput}\n"
            f"Average wait: {self.average_wait:.2f} steps\n"
            f"Final network queue: {self.total_queue}\n"
            f"Average network queue: {self.average_queue:.2f}\n"
            f"Maximum network queue: {self.maximum_queue}\n"
            f"Spillback-blocked movements: {self.spillback_blocked}\n"
            f"Incident-blocked movements: {self.incident_blocked}\n"
            f"Average completed travel time: {self.average_travel_time:.2f} steps\n"
            f"95th percentile wait: {self.p95_wait_steps:.2f} steps\n"
            f"95th percentile travel time: {self.p95_travel_time_steps:.2f} steps\n"
            f"Arrival forecast MAE/RMSE: {self.forecast_mae:.3f}/{self.forecast_rmse:.3f}\n"
            f"Forecast interval coverage: {self.forecast_interval_coverage:.3f}\n"
            f"Mean adaptive interval width: {self.mean_forecast_interval_width:.3f}\n"
            f"Final adaptive miscoverage level: {self.adaptive_miscoverage_level:.3f}\n"
            f"MPC worst-case violation probability: "
            f"{self.mpc_worst_case_violation_probability:.3f}\n"
            f"MPC CVaR spillback: {self.mpc_cvar_spillback:.3f}\n"
            f"MPC chance-constraint satisfaction: "
            f"{self.mpc_chance_constraint_satisfaction:.3f}\n"
            f"Dynamic route changes: {self.dynamic_reroutes}\n"
            f"Gridlock percolation index: {self.gridlock_percolation_index:.3f}\n"
            f"Resilience index: "
            f"{self.resilience_index if self.resilience_index is not None else 'n/a'}\n"
            f"Time to recovery: "
            f"{self.time_to_recovery_steps if self.time_to_recovery_steps is not None else 'n/a'} steps\n"
            f"Stopped vehicle-steps: {self.stopped_vehicle_steps}\n"
            f"Vehicles generated: {self.demand_generated}"
        )


class NetworkTrafficSimulator:
    """Four-intersection grid with finite-capacity links and safe two-phase signals."""

    def __init__(
        self,
        cfg=None,
        forecaster=None,
        sensor_profile=None,
        lane_forecaster=None,
        route_queue_forecaster=None,
        forecast_router=None,
        reference_lane_forecaster=None,
        decision_trace=None,
    ):
        self.cfg = cfg or NetworkSimulationConfig()
        self.forecaster = forecaster
        self.lane_forecaster = lane_forecaster
        self.route_queue_forecaster = route_queue_forecaster
        self.forecast_router = forecast_router
        self.reference_lane_forecaster = reference_lane_forecaster
        self.decision_trace = (
            DecisionTrace(decision_trace)
            if isinstance(decision_trace, str)
            else decision_trace
        )
        forecasters = (
            self.lane_forecaster,
            self.reference_lane_forecaster,
        )
        for forecaster in forecasters:
            if forecaster is None or not callable(
                getattr(forecaster, "set_simulation_reference", None)
            ):
                continue
            expected_arrivals_per_approach = (
                self.cfg.arrivals_per_step
                * self.cfg.demand_multiplier
                / max(1, len(self.cfg.nodes) * 2)
            )
            forecaster.set_simulation_reference(
                expected_arrivals_per_approach
            )
        self.sensor_profile = [float(value) for value in sensor_profile] if sensor_profile is not None else []
        if self.cfg.coordinates is not None:
            self.coordinates = {str(node): (float(x), float(y)) for node, (x, y) in self.cfg.coordinates.items()}
            if not self.cfg.nodes:
                self.cfg.nodes = tuple(self.coordinates)
            missing_nodes = [node for node in self.cfg.nodes if node not in self.coordinates]
            if missing_nodes:
                raise ValueError(f"Missing coordinates for nodes: {missing_nodes}")
        else:
            if not self.cfg.nodes:
                self.cfg.nodes = tuple(NODE_COORDINATES)
            if any(node not in NODE_COORDINATES for node in self.cfg.nodes):
                raise ValueError("Network nodes must be selected from A, B, C, and D or provide a coordinates map.")
            self.coordinates = {node: NODE_COORDINATES[node] for node in self.cfg.nodes}
        self._validate_config()
        self.graph = Graph()
        for source, destination in self.cfg.edges:
            if source not in self.coordinates or destination not in self.coordinates:
                raise ValueError(f"Road edge {source}-{destination} uses an unknown node.")
            self.graph.add_edge(source, destination, 1)
        self._validate_connected_network()
        self.neighbors = {node: [v for v, _ in self.graph.get_neighbors(node)] for node in self.cfg.nodes}
        self.routes = {
            (source, destination): self.graph.shortest_path(source, destination)[0]
            for source in self.cfg.nodes
            for destination in self.cfg.nodes
            if source != destination
        }
        self.route_search_benchmark = _RouteSearchBenchmark()
        self._normal_edge_capacity = {}
        for source in self.cfg.nodes:
            for destination in self.neighbors[source]:
                self._normal_edge_capacity[(source, destination)] = self.cfg.road_capacity
        self.edge_capacity = dict(self._normal_edge_capacity)
        self.reset()

    def _validate_config(self):
        if self.cfg.arrivals_per_step < 0:
            raise ValueError("arrivals_per_step must not be negative.")
        if self.cfg.lane_capacity < 1 or self.cfg.road_capacity < 1:
            raise ValueError("Lane and road capacities must be positive.")
        if self.cfg.min_green_steps < 1 or self.cfg.max_green_steps < self.cfg.min_green_steps:
            raise ValueError("Green-time limits are invalid.")
        if self.cfg.clearance_steps < 0:
            raise ValueError("clearance_steps must not be negative.")
        if not 0 <= self.cfg.emergency_probability <= 1:
            raise ValueError("emergency_probability must be between 0 and 1.")
        previous_fraction = -1.0
        for fraction, scale in self.cfg.demand_shift_schedule:
            if not 0 <= fraction < 1 or fraction <= previous_fraction or scale <= 0:
                raise ValueError(
                    "Demand shifts require increasing fractions in [0, 1) "
                    "and positive relative multipliers."
                )
            previous_fraction = fraction
        if not 0 <= self.cfg.missing_sensor_probability <= 1 or self.cfg.sensor_noise < 0:
            raise ValueError("Sensor error settings are invalid.")
        if not 0 < self.cfg.incident_capacity_factor <= 1:
            raise ValueError("incident_capacity_factor must be in (0, 1].")
        if self.cfg.route_choice_temperature <= 0:
            raise ValueError("Route-choice temperature must be positive.")
        if self.cfg.route_update_interval < 1 or self.cfg.route_candidate_limit < 1:
            raise ValueError("Route update interval and candidate limit must be positive.")
        has_incident_start = self.cfg.incident_start_fraction is not None
        has_incident_duration = self.cfg.incident_duration_fraction is not None
        if has_incident_start != has_incident_duration:
            raise ValueError(
                "Temporary incidents require both start and duration fractions."
            )
        if has_incident_start and (
            self.cfg.incident_edge is None
            or not 0 <= self.cfg.incident_start_fraction < 1
            or not 0 < self.cfg.incident_duration_fraction <= 1
            or self.cfg.incident_start_fraction + self.cfg.incident_duration_fraction > 1
        ):
            raise ValueError(
                "Temporary incident fractions must be positive and fit within the run."
            )

    def _validate_connected_network(self):
        if len(self.cfg.nodes) < 2:
            raise ValueError("The network must contain at least two intersections.")
        for source in self.cfg.nodes:
            if any(self.graph.dijkstra(source, target)[0] == float("inf") for target in self.cfg.nodes):
                raise ValueError("All configured intersections must be connected by roads.")

    def _direction(self, source, destination):
        x0, y0 = self.coordinates[source]
        x1, y1 = self.coordinates[destination]
        if x0 < x1:
            return "W"
        if x0 > x1:
            return "E"
        if y0 < y1:
            return "N"
        return "S"

    def _estimated_edge_cost(self, source, destination):
        lane = self.queues.get((source, destination))
        queue_size = self.estimated_queue_size(source, destination)
        capacity = lane.capacity if lane is not None else self.cfg.road_capacity
        x0 = self.coordinates[source][0]
        x1 = self.coordinates[destination][0]
        movement_phase = "EW" if x0 != x1 else "NS"
        current_phase = self.signals[source]
        if current_phase == "CLEAR":
            signal_delay = (
                self.clearance_remaining[source] + self.cfg.min_green_steps / 2
            )
        elif movement_phase in PHASE_DIRECTIONS[current_phase]:
            signal_delay = self.remaining_green[source] / 2
        else:
            signal_delay = (
                self.remaining_green[source]
                + self.cfg.clearance_steps
                + self.cfg.min_green_steps / 2
            )
        occupancy = queue_size / max(1, capacity)
        return (
            self.cfg.edge_travel_steps
            + self.cfg.edge_travel_steps
            * max(0.0, self.cfg.road_capacity / max(1, capacity) - 1.0)
            + queue_size * 0.65
            + occupancy * self.cfg.max_green_steps
            + signal_delay
        )

    def estimated_queue_size(self, source, destination):
        lane = self.queues.get((source, destination))
        current_queue = len(lane) if lane is not None else 0
        forecast = self.route_queue_forecasts.get(
            (source, destination),
            float(current_queue),
        )
        capacity = lane.capacity if lane is not None else self.cfg.road_capacity
        forecast = min(max(0.0, float(forecast)), float(capacity))
        return (current_queue + forecast) / 2

    def _route_queue_features(self):
        feature_rows = []
        feature_edges = []
        network_queue = sum(len(lane) for lane in self.queues.values())
        average_queue = self.network_queue_steps / max(1, self.tick)
        for node in self.cfg.nodes:
            for direction in DIRECTIONS:
                edge_lanes = tuple(
                    (key, lane)
                    for key, lane in self.incoming_lanes_by_node[node]
                    if self.queue_directions[key] == direction
                )
                if not edge_lanes:
                    continue
                lanes = tuple(lane for _, lane in edge_lanes)
                history = self._route_queue_history[(node, direction)]
                queue = sum(len(lane) for lane in lanes)
                previous = history[-1]
                previous_previous = history[-2]
                phase = self.signals[node]
                movement_phase = "NS" if direction in {"N", "S"} else "EW"
                feature_rows.append(
                    [
                        float(queue),
                        float(previous),
                        float(previous_previous),
                        float(self.current_forecast.get((node, direction), 0.0)),
                        float(self.remaining_green[node]),
                        float(self.clearance_remaining[node]),
                        float(phase == movement_phase),
                        float(network_queue),
                        float(average_queue),
                        float(self.spillback_blocked),
                        float(self.incident_blocked),
                    ]
                )
                feature_edges.append((node, direction, edge_lanes, queue))
                history.append(queue)
        return np.asarray(feature_rows, dtype=float), feature_edges

    def _refresh_route_queue_forecast(self):
        self.route_queue_forecasts = {}
        self._pending_route_features = None
        self._pending_route_edges = None
        if self.route_queue_forecaster is None:
            return

        features, feature_edges = self._route_queue_features()
        if not len(features):
            return
        predictions = self.route_queue_forecaster.predict(features)
        if len(predictions) != len(feature_edges):
            raise RuntimeError(
                "Route queue forecaster returned a different number of predictions "
                "than approach groups."
            )
        self._pending_route_features = features
        self._pending_route_edges = feature_edges
        for prediction, (_, _, edge_lanes, queue) in zip(
            predictions,
            feature_edges,
        ):
            lanes = tuple(lane for _, lane in edge_lanes)
            if queue:
                allocations = [len(lane) / queue for lane in lanes]
            else:
                allocations = [1 / len(lanes)] * len(lanes)
            for ((source, destination), lane), allocation in zip(
                edge_lanes,
                allocations,
            ):
                capacity = max(1, lane.capacity)
                self.route_queue_forecasts[(source, destination)] = min(
                    float(capacity),
                    max(0.0, float(prediction) * allocation),
                )

    def _observe_route_queue_forecast(self):
        if (
            self.route_queue_forecaster is None
            or self._pending_route_features is None
            or self._pending_route_edges is None
        ):
            return
        targets = [
            sum(len(lane) for _, lane in edge_lanes)
            for _, _, edge_lanes, _ in self._pending_route_edges
        ]
        self.route_queue_forecaster.observe_batch(
            (id(self), self.tick),
            self._pending_route_features,
            targets,
        )

    def _current_edge_weights(self):
        return {
            (source, neighbor): (
                float("inf")
                if self.incidents.get((source, neighbor), 0) not in (0, False)
                else self._estimated_edge_cost(source, neighbor)
            )
            for source in self.cfg.nodes
            for neighbor, _ in self.graph.get_neighbors(source)
        }

    def _shortest_open_route(self, origin, destination):
        edge_weights = self._current_edge_weights()
        _, path = self.graph.dijkstra(
            origin,
            destination,
            edge_weights=edge_weights,
        )
        return path

    def compare_route_searches(self, origin, destination):
        return self.route_search_benchmark.compare(
            self.graph,
            origin,
            destination,
            self._current_edge_weights(),
        )

    def _candidate_open_routes(self, origin, destination):
        routes = []
        pending = [(0.0, (origin,), origin)]
        expansion_limit = max(
            100,
            self.cfg.route_candidate_limit * max(1, len(self.cfg.nodes) ** 2) * 2,
        )
        expansions = 0
        while (
            pending
            and len(routes) < self.cfg.route_candidate_limit
            and expansions < expansion_limit
        ):
            cost, path, node = heapq.heappop(pending)
            expansions += 1
            if node == destination:
                routes.append(path)
                continue
            for neighbor, _ in self.graph.get_neighbors(node):
                if (
                    neighbor in path
                    or self.incidents.get((node, neighbor), 0) not in (0, False)
                ):
                    continue
                next_cost = cost + self._estimated_edge_cost(node, neighbor)
                heapq.heappush(
                    pending,
                    (next_cost, path + (neighbor,), neighbor),
                )
        return routes

    def _route_cost(self, route):
        return sum(
            self._estimated_edge_cost(source, destination)
            for source, destination in zip(route, route[1:])
        )

    def _stochastic_route(self, origin, destination):
        routes = self._candidate_open_routes(origin, destination)
        if not routes:
            return None
        costs = [self._route_cost(route) for route in routes]
        minimum = min(costs)
        weights = [
            np.exp(
                -min(
                    700.0,
                    max(0.0, cost - minimum)
                    / self.cfg.route_choice_temperature,
                )
            )
            for cost in costs
        ]
        total_weight = float(sum(weights))
        threshold = self.route_random.random() * total_weight
        cumulative = 0.0
        for route, weight in zip(routes, weights):
            cumulative += float(weight)
            if threshold <= cumulative:
                return route
        return routes[-1]

    def _update_vehicle_routes(self):
        if not self.cfg.dynamic_route_choice:
            return
        if self.tick % self.cfg.route_update_interval:
            return
        for key, lane in self.queues.items():
            node = key[1]
            if node not in self.cfg.nodes:
                continue
            external_approach = key[0].startswith("EXT-")
            for vehicle in lane.queue:
                if vehicle.destination is None or vehicle.turning_back:
                    continue
                if (
                    vehicle.route_index >= len(vehicle.route)
                    or vehicle.route[vehicle.route_index] != node
                ):
                    continue
                if not external_approach and (
                    self.tick - vehicle.edge_entry_step
                    < self.cfg.edge_travel_steps
                ):
                    continue
                route = self._stochastic_route(node, vehicle.destination)
                if route is None or len(route) < 2:
                    continue
                current_route = tuple(vehicle.route[vehicle.route_index:])
                if route == current_route:
                    continue
                vehicle.route = route
                vehicle.route_index = 0
                self.dynamic_reroutes += 1

    def _set_configured_edge_capacity(self, factor):
        for edge, nominal_capacity in self._normal_edge_capacity.items():
            source, destination = edge
            if self.cfg.incident_edge not in (
                f"{source}-{destination}",
                f"{destination}-{source}",
            ):
                continue
            capacity = max(1, int(nominal_capacity * factor))
            self.edge_capacity[edge] = capacity
            if hasattr(self, "queues") and edge in self.queues:
                self.queues[edge].capacity = capacity

    def _update_scheduled_incident(self):
        if self.scheduled_incident_start is None:
            return
        if (
            self.incident_start_tick is None
            and self.tick >= self.scheduled_incident_start
        ):
            self.incident_baseline_queue = (
                sum(self.resilience_queue_history[-20:])
                / len(self.resilience_queue_history[-20:])
                if self.resilience_queue_history
                else sum(len(lane) for lane in self.queues.values())
            )
            self.incident_start_tick = self.tick
            self._set_configured_edge_capacity(self.cfg.incident_capacity_factor)
        if (
            self.incident_restoration_tick is None
            and self.tick >= self.scheduled_incident_end
        ):
            self._set_configured_edge_capacity(1.0)
            self.incident_restoration_tick = self.tick

    def _record_resilience_metrics(self, queue_size):
        self.resilience_queue_history.append(float(queue_size))
        if self.incident_start_tick is None:
            return

        baseline = float(self.incident_baseline_queue or 0.0)
        self.incident_queue_excess_area += max(0.0, queue_size - baseline)
        if (
            self.incident_restoration_tick is None
            or self.time_to_recovery_steps is not None
        ):
            return

        recovery_threshold = baseline + max(1.0, baseline * 0.1)
        if queue_size <= recovery_threshold:
            if self.recovery_candidate_tick is None:
                self.recovery_candidate_tick = self.tick
            if self.tick - self.recovery_candidate_tick >= 4:
                self.time_to_recovery_steps = max(
                    0,
                    self.recovery_candidate_tick
                    - self.incident_restoration_tick,
                )
        else:
            self.recovery_candidate_tick = None

    def reset(self):
        reset_online = getattr(self.lane_forecaster, "reset_online", None)
        if callable(reset_online):
            reset_online()
        reset_route_forecast = getattr(
            self.route_queue_forecaster,
            "reset_run",
            None,
        )
        if callable(reset_route_forecast):
            reset_route_forecast()
        self.random = random.Random(self.cfg.seed)
        self.sensor_random = random.Random(self.cfg.seed + 104729)
        self.storage_sensor_random = random.Random(self.cfg.seed + 130363)
        self.route_random = random.Random(self.cfg.seed + 15485863)
        self.edge_capacity = dict(self._normal_edge_capacity)
        if (
            self.cfg.incident_edge is not None
            and self.cfg.incident_start_fraction is None
        ):
            self._set_configured_edge_capacity(self.cfg.incident_capacity_factor)
        self.queues = {}
        self.queue_directions = {}
        self.signals = {node: "NS" for node in self.cfg.nodes}
        self.remaining_green = {node: self.cfg.min_green_steps for node in self.cfg.nodes}
        self.clearance_remaining = {node: 0 for node in self.cfg.nodes}
        self.pending_phase = {node: None for node in self.cfg.nodes}
        self.pending_green = {node: self.cfg.min_green_steps for node in self.cfg.nodes}
        self.arrival_history = defaultdict(lambda: deque(maxlen=self.cfg.history_window))
        self.observation_cache = {}
        self.arrival_feature_cache = {}
        self.storage_observation_cache = {}
        self.storage_observation = {}
        self.sensor_history = list(self.sensor_profile[-12:])
        self.tick = 0
        self.next_vehicle_id = 0
        self.vehicles_generated = 0
        self.throughput = 0
        self.total_completed_wait = 0
        self.maximum_queue = 0
        self.spillback_blocked = 0
        self.incident_blocked = 0
        self.network_queue_steps = 0
        self.incidents = {}
        self.vehicle_reports = []
        self.dynamic_reroutes = 0
        self.incident_start_tick = None
        self.incident_restoration_tick = None
        self.incident_baseline_queue = None
        self.incident_queue_excess_area = 0.0
        self.resilience_queue_history = []
        self.gridlock_percolation_samples = []
        self.recovery_candidate_tick = None
        self.time_to_recovery_steps = None
        self.scheduled_incident_start = (
            int(self.cfg.steps * self.cfg.incident_start_fraction)
            if self.cfg.incident_start_fraction is not None
            else None
        )
        self.scheduled_incident_end = (
            self.scheduled_incident_start
            + max(1, int(self.cfg.steps * self.cfg.incident_duration_fraction))
            if self.scheduled_incident_start is not None
            else None
        )
        self.total_completed_travel_time = 0
        self.completed_trips = 0
        self.stopped_vehicle_steps = 0
        self.last_blocked_this_step = 0
        self.last_incident_blocked = 0
        self.arrival_training_rows = []
        self.forecast_actual = []
        self.forecast_predicted = []
        self.completed_wait_times = []
        self.completed_travel_times = []
        self._pending_forecasts = {}
        self._pending_training_features = {}
        self._pending_trace_decisions = {}
        self._pending_trace_decisions = {}
        self.forecast_lower = []
        self.forecast_upper = []
        self.forecast_interval_widths = []
        self.adaptive_miscoverage_history = []
        self.mpc_worst_case_violation_probabilities = []
        self.mpc_cvar_spillback_values = []
        self.mpc_chance_constraint_results = []
        self.controller_decision_seconds = 0.0
        self.forecasting_seconds = 0.0
        self.controller_decisions = 0
        self.runtime_seconds = 0.0
        for node in self.cfg.nodes:
            for direction in DIRECTIONS:
                key = (f"EXT-{direction}", node)
                self.queues[key] = Lane(direction, self.cfg.lane_capacity)
                self.queue_directions[key] = direction
            for neighbor in self.neighbors[node]:
                key = (neighbor, node)
                self.queues[key] = Lane(
                    self._direction(neighbor, node),
                    self.edge_capacity[(neighbor, node)],
                )
                self.queue_directions[key] = self._direction(neighbor, node)
        self.lanes_by_node_direction = {
            (node, direction): tuple(
                lane for key, lane in self.queues.items()
                if key[1] == node and self.queue_directions[key] == direction
            )
            for node in self.cfg.nodes
            for direction in DIRECTIONS
        }
        self._route_queue_history = {
            (node, direction): deque((0.0, 0.0), maxlen=2)
            for node in self.cfg.nodes
            for direction in DIRECTIONS
        }
        make_calibrator = getattr(
            self.lane_forecaster, "new_adaptive_calibrator", None
        )
        self.adaptive_calibrators = {
            (node, direction): (
                make_calibrator()
                if callable(make_calibrator)
                else AdaptiveConformalCalibrator()
            )
            for node in self.cfg.nodes
            for direction in DIRECTIONS
        }
        self.incoming_lanes_by_node = {
            node: tuple(
                (key, lane) for key, lane in self.queues.items() if key[1] == node
            )
            for node in self.cfg.nodes
        }
        self.network_queue_capacity = sum(
            lane.capacity for lane in self.queues.values()
        )
        self.current_forecast = self._forecast_by_lane()
        self._refresh_route_queue_forecast()
        return self.get_observation()

    def _sample_arrivals(self):
        multiplier = self.cfg.demand_multiplier
        for fraction, scale in self.cfg.demand_shift_schedule:
            if self.tick >= int(self.cfg.steps * fraction):
                multiplier = self.cfg.demand_multiplier * scale
            else:
                break
        self.current_demand_multiplier = multiplier
        expected = self.cfg.arrivals_per_step * multiplier
        count = int(expected)
        if self.random.random() < expected - count:
            count += 1
        return count

    def _arrival_features(self, node, direction):
        history = list(self.arrival_history[(node, direction)])[-5:]
        lags = [0.0] * (5 - len(history)) + [float(value) for value in history]
        lanes = self.lanes_by_node_direction[(node, direction)]
        queue_count = sum(len(lane) for lane in lanes)
        wait_total = sum(
            vehicle.wait_time for lane in lanes for vehicle in lane.queue
        )
        vehicle_count = sum(len(lane) for lane in lanes)
        capacity = sum(lane.capacity for lane in lanes) or self.cfg.lane_capacity
        queue_ratio = queue_count / capacity
        wait_ratio = wait_total / max(
            1, vehicle_count * self.cfg.max_green_steps
        )
        downstream_available = 0
        for lane in lanes:
            for vehicle in lane.queue:
                if vehicle.turning_back:
                    continue
                next_hop = self._route_next_hop(vehicle, node)
                if next_hop is None:
                    downstream_available += 1
                    continue
                downstream = self.queues[(node, next_hop)]
                if len(downstream) < downstream.capacity:
                    downstream_available += 1
        free_ratio = (
            downstream_available / vehicle_count if vehicle_count else 1.0
        )
        direction_features = [float(direction == value) for value in DIRECTIONS]
        features = lags + [queue_ratio, wait_ratio, free_ratio] + direction_features
        for index, value in enumerate(features[:8]):
            cache_key = (node, direction, index)
            if self.sensor_random.random() < self.cfg.missing_sensor_probability:
                value = self.arrival_feature_cache.get(cache_key, value)
            elif self.cfg.sensor_noise:
                value += self.sensor_random.gauss(0.0, self.cfg.sensor_noise)
            value = max(0.0, min(1.0, value)) if index >= 5 else max(0.0, value)
            self.arrival_feature_cache[cache_key] = value
            features[index] = value
        return features

    def _spawn_arrivals(self):
        arrivals = defaultdict(int)
        for _ in range(self._sample_arrivals()):
            origin = self.random.choice(self.cfg.nodes)
            destination = self.random.choice([node for node in self.cfg.nodes if node != origin])
            route = self._shortest_open_route(origin, destination)
            if len(route) < 2:
                continue
            direction = self._direction(origin, route[1])
            key = (f"EXT-{direction}", origin)
            vehicle = Vehicle(
                self.next_vehicle_id,
                direction,
                self.random.random() < self.cfg.emergency_probability,
                self.tick,
                origin=origin,
                destination=destination,
                route=tuple(route),
                edge_entry_step=self.tick,
            )
            self.next_vehicle_id += 1
            if self.queues[key].enqueue(vehicle):
                self.vehicles_generated += 1
                arrivals[(origin, direction)] += 1

        if self._pending_forecasts:
            for key, (prediction, lower, upper) in self._pending_forecasts.items():
                self.adaptive_calibrators[key].observe(
                    prediction,
                    arrivals[key],
                    lower,
                    upper,
                )
                self.forecast_predicted.append(prediction)
                self.forecast_actual.append(float(arrivals[key]))
                self.forecast_lower.append(lower)
                self.forecast_upper.append(upper)
                decisions = self._pending_trace_decisions.get(key)
                if decisions is not None and self.decision_trace is not None:
                    for pipeline, decision in decisions.items():
                        selected_prediction = (
                            decision["cheap_prediction"]
                            if pipeline == "rf"
                            else prediction
                        )
                        cheap_error = abs(
                            decision["cheap_prediction"] - arrivals[key]
                        )
                        selected_error = abs(
                            selected_prediction - arrivals[key]
                        )
                        self.decision_trace.write(
                            {
                                "kind": "outcome",
                                "pipeline": pipeline,
                                "source": decision.get("source"),
                                "step": decision["step"],
                                "intersection": decision["intersection"],
                                "direction": decision["direction"],
                                "cheap_prediction": decision[
                                    "cheap_prediction"
                                ],
                                "selected_prediction": selected_prediction,
                                "actual": float(arrivals[key]),
                                "cheap_error": float(cheap_error),
                                "selected_error": float(selected_error),
                                "decision": decision["decision"],
                                "router_probability": decision[
                                    "router_probability"
                                ],
                                "threshold": decision["threshold"],
                            }
                        )
                if self.cfg.capture_arrival_samples:
                    self.arrival_training_rows.append(
                        {
                            "features": self._pending_training_features[key],
                            "target": float(arrivals[key]),
                        }
                    )
            observe_online_batch = getattr(
                self.lane_forecaster,
                "observe_online_batch",
                None,
            )
            if callable(observe_online_batch):
                observe_online_batch(
                    [
                        (self._pending_training_features[key], arrivals[key])
                        for key in self._pending_forecasts
                    ]
                )
        self._pending_forecasts = {}
        self._pending_training_features = {}

        for node in self.cfg.nodes:
            for direction in DIRECTIONS:
                target = arrivals[(node, direction)]
                self.arrival_history[(node, direction)].append(target)

    def add_vehicle(self, origin, destination, emergency=False):
        if origin not in self.coordinates or destination not in self.coordinates or origin == destination:
            return False

        path = self._shortest_open_route(origin, destination)
        if len(path) < 2:
            return False

        direction = self._direction(origin, path[1])
        lane = self.queues[(f"EXT-{direction}", origin)]
        if len(lane) >= lane.capacity:
            return False
        vehicle = Vehicle(
            self.next_vehicle_id,
            direction,
            emergency,
            self.tick,
            origin=origin,
            destination=destination,
            route=tuple(path),
            edge_entry_step=self.tick,
        )
        lane.enqueue(vehicle)
        self.next_vehicle_id += 1
        self.vehicles_generated += 1
        return True

    def set_incident(self, edge, duration_steps=60):
        if not any(neighbor == edge[1] for neighbor, _ in self.graph.get_neighbors(edge[0])):
            raise ValueError("Incident must target a connected road.")
        if duration_steps is not None and duration_steps < 1:
            raise ValueError("Incident duration must be at least one step or None for a persistent closure.")
        self.incidents[edge] = duration_steps
        if any(neighbor == edge[0] for neighbor, _ in self.graph.get_neighbors(edge[1])):
            self.incidents[(edge[1], edge[0])] = duration_steps

    def clear_incident(self, edge):
        self.incidents.pop(edge, None)
        self.incidents.pop((edge[1], edge[0]), None)

    def _bypass_route(self, start, destination, blocked_edge):
        if start == destination:
            return None

        blocked_edges = {
            edge
            for edge, remaining in self.incidents.items()
            if remaining not in (0, False)
        }
        blocked_edges.add(blocked_edge)
        blocked_edges.add((blocked_edge[1], blocked_edge[0]))
        edge_weights = {
            (node, neighbor): (
                float("inf")
                if (node, neighbor) in blocked_edges
                else weight
            )
            for node, neighbors in self.graph.adj.items()
            for neighbor, weight in neighbors
        }
        _, path = self.graph.dijkstra(
            start,
            destination,
            edge_weights=edge_weights,
        )
        if len(path) < 2:
            return None
        return tuple(path)

    def _record_vehicle_detour(self, vehicle, node, blocked_edge):
        if vehicle.destination is None:
            return False
        detour_path = self._bypass_route(node, vehicle.destination, blocked_edge)
        if detour_path is None or detour_path == tuple(vehicle.route):
            return False
        if detour_path not in vehicle.detour_history:
            vehicle.detour_history.append(detour_path)
        vehicle.route = detour_path
        vehicle.route_index = 0
        self.vehicle_reports.append(
            {
                "vehicle_id": vehicle.vehicle_id,
                "path": detour_path,
                "initial_path": vehicle.initial_route,
                "roads_taken": tuple(vehicle.traveled_nodes)
                + (() if vehicle.traveled_nodes[-1:] == [node] else (node,)),
                "from": node,
                "blocked_edge": blocked_edge,
                "tick": self.tick,
            }
        )
        return True

    def _sensor_trend_multiplier(self):
        if self.forecaster is None or not self.sensor_history:
            return 1.0
        model = getattr(self.forecaster, "m", self.forecaster)
        feature_count = int(getattr(model, "n_features_in_", 12))
        history = self.sensor_history[-feature_count:]
        features = [0.0] * (feature_count - len(history)) + history
        predicted = float(self.forecaster.predict_online(features))
        last_value = max(abs(self.sensor_history[-1]), 1e-6)
        multiplier = max(0.5, min(1.5, predicted / last_value))
        self.sensor_history.append(predicted)
        return multiplier

    def _forecast_by_lane(self):
        trend = self._sensor_trend_multiplier()
        forecasts = {}
        uncertainties = {}
        lane_keys = [
            (node, direction)
            for node in self.cfg.nodes
            for direction in DIRECTIONS
        ]
        features_by_lane = {
            key: self._arrival_features(*key) for key in lane_keys
        }
        intervals = {}
        if self.lane_forecaster is not None:
            predictions = self.lane_forecaster.predict_intervals(
                [features_by_lane[key] for key in lane_keys]
            )
            intervals = dict(zip(lane_keys, predictions))
        reference_intervals = {}
        if (
            self.lane_forecaster is not None
            and self.reference_lane_forecaster is not None
        ):
            reference_predictions = self.reference_lane_forecaster.predict_intervals(
                [features_by_lane[key] for key in lane_keys]
            )
            reference_intervals = dict(zip(lane_keys, reference_predictions))
        for node in self.cfg.nodes:
            for direction in DIRECTIONS:
                key = (node, direction)
                history = self.arrival_history[key]
                cheap_prediction = None
                cheap_lower = None
                cheap_upper = None
                cheap_uncertainty = None
                router_probability = None
                threshold = None
                decision = "use_cheap"
                reason = "No uncertainty router configured"
                reference_model = None
                reference_prediction = None
                selected_model = "RandomForest"
                if self.lane_forecaster is not None:
                    prediction, lower, upper = intervals[key]
                    uncertainty = max(prediction - lower, upper - prediction)
                    cheap_prediction = float(prediction)
                    cheap_lower = float(lower)
                    cheap_upper = float(upper)
                    cheap_uncertainty = float(uncertainty)
                else:
                    prediction = (
                        sum(history) / len(history) * trend if history else 0.0
                    )
                    uncertainty = (
                        float(np.std(history, ddof=1))
                        if len(history) > 1
                        else max(1.0, prediction**0.5)
                    )
                    cheap_prediction = float(prediction)
                    cheap_lower = max(0.0, prediction - uncertainty)
                    cheap_upper = prediction + uncertainty
                    cheap_uncertainty = float(uncertainty)
                if (
                    self.lane_forecaster is not None
                    and self.forecast_router is not None
                ):
                    router_features = {
                        "prediction": float(prediction),
                        "lower": float(lower),
                        "upper": float(upper),
                        "uncertainty": float(uncertainty),
                        "history_mean": float(
                            sum(history) / len(history) if history else 0.0
                        ),
                        "history_std": float(
                            np.std(history, ddof=1)
                            if len(history) > 1
                            else 0.0
                        ),
                        "network_queue": float(
                            sum(len(lane) for lane in self.queues.values())
                        ),
                        "average_queue": float(
                            self.network_queue_steps / max(1, self.tick)
                        ),
                    }
                    threshold = float(
                        getattr(self.forecast_router, "threshold", 0.0)
                    )
                    if callable(
                        getattr(
                            self.forecast_router,
                            "predict_probability",
                            None,
                        )
                    ):
                        router_probability = float(
                            self.forecast_router.predict_probability(
                                router_features
                            )[0]
                        )
                    escalate = self.forecast_router.should_escalate(
                        router_features
                    )
                    decision = "escalate" if escalate else "use_cheap"
                    if router_probability is not None:
                        comparison = (
                            "<" if escalate else ">="
                        )
                        reason = (
                            f"P(success) {router_probability:.3f} "
                            f"{comparison} tau {threshold:.3f}"
                        )
                    else:
                        reason = (
                            "Router chose escalation"
                            if escalate
                            else "Router chose the cheap forecast"
                        )
                    if escalate:
                        if reference_intervals:
                            prediction, lower, upper = reference_intervals[key]
                            uncertainty = max(
                                prediction - lower,
                                upper - prediction,
                            )
                            reference_model = "reference_forecaster"
                            reference_prediction = float(prediction)
                            selected_model = "reference_forecaster"
                        else:
                            fallback = (
                                sum(history) / len(history) * trend
                                if history
                                else 0.0
                            )
                            prediction = float(fallback)
                            uncertainty = float(
                                np.std(history, ddof=1)
                                if len(history) > 1
                                else max(1.0, prediction**0.5)
                            )
                            lower = max(0.0, prediction - uncertainty)
                            upper = prediction + uncertainty
                            reference_model = "arrival_history_fallback"
                            reference_prediction = float(prediction)
                            selected_model = "arrival_history_fallback"
                prediction, lower, upper = self.adaptive_calibrators[
                    key
                ].predict_interval(prediction, uncertainty)
                uncertainty = max(prediction - lower, upper - prediction)
                self.forecast_interval_widths.append(upper - lower)
                self.adaptive_miscoverage_history.append(
                    self.adaptive_calibrators[key].adaptive_miscoverage
                )
                forecasts[key] = prediction
                uncertainties[key] = uncertainty
                self._pending_forecasts[key] = (
                    prediction,
                    max(0.0, prediction - uncertainty),
                    prediction + uncertainty,
                )
                self._pending_training_features[key] = features_by_lane[key]
                if self.decision_trace is not None:
                    trace_event = {
                        "kind": "decision",
                        "step": self.tick,
                        "intersection": node,
                        "direction": direction,
                        "cheap_model": "RandomForest",
                        "cheap_prediction": cheap_prediction,
                        "cheap_lower": cheap_lower,
                        "cheap_upper": cheap_upper,
                        "cheap_uncertainty": cheap_uncertainty,
                        "router_probability": router_probability,
                        "threshold": threshold,
                        "decision": decision,
                        "reason": reason,
                        "reference_model": reference_model,
                        "reference_prediction": reference_prediction,
                        "selected_prediction": float(prediction),
                        "selected_model": selected_model,
                    }
                    if (
                        getattr(self.decision_trace, "pipeline", None)
                        == "active"
                    ):
                        rf_event = {
                            **trace_event,
                            "pipeline": "rf",
                            "source": "pygame",
                            "router_probability": None,
                            "threshold": None,
                            "decision": "use_cheap",
                            "reason": "RF-only pipeline",
                            "reference_model": None,
                            "reference_prediction": None,
                            "selected_prediction": cheap_prediction,
                            "selected_model": "RandomForest",
                        }
                        agentic_event = {
                            **trace_event,
                            "pipeline": "agentic",
                            "source": "pygame",
                        }
                        self.decision_trace.write(rf_event)
                        self.decision_trace.write(agentic_event)
                        self._pending_trace_decisions[key] = {
                            "rf": rf_event,
                            "agentic": agentic_event,
                        }
                    else:
                        self.decision_trace.write(trace_event)
                        self._pending_trace_decisions[key] = {
                            self.decision_trace.pipeline: trace_event
                        }
        self.current_forecast_uncertainty = uncertainties
        return forecasts

    def _route_next_hop(self, vehicle, node):
        position = vehicle.route_index
        if position >= len(vehicle.route) or vehicle.route[position] != node:
            raise RuntimeError(
                f"Vehicle {vehicle.vehicle_id} route does not include intersection {node}."
            )
        if position + 1 >= len(vehicle.route):
            return None
        return vehicle.route[position + 1]

    def _lane_free_ratio(self, node, lane):
        if not lane.queue:
            return 1.0
        available = 0
        for vehicle in lane.queue:
            if vehicle.turning_back:
                continue
            next_hop = self._route_next_hop(vehicle, node)
            if next_hop is None:
                available += 1
                continue
            target_lane = self.queues[(node, next_hop)]
            if len(target_lane) < target_lane.capacity:
                available += 1
        return available / len(lane.queue)

    def _observe(self):
        observations = {}
        values = []
        for node in self.cfg.nodes:
            node_features = {}
            for direction in DIRECTIONS:
                lanes = self.lanes_by_node_direction[(node, direction)]
                queue = sum(len(lane) for lane in lanes)
                waiting = sum(vehicle.wait_time for lane in lanes for vehicle in lane.queue)
                count = sum(len(lane) for lane in lanes)
                capacity = sum(lane.capacity for lane in lanes) or self.cfg.lane_capacity
                free = min((self._lane_free_ratio(node, lane) for lane in lanes if lane.queue), default=1.0)
                expected = (
                    self.current_forecast[(node, direction)]
                    if self.cfg.forecast_observation
                    else 0.0
                )
                raw = {
                    "queue": queue / capacity,
                    "wait": waiting / max(1, count * self.cfg.max_green_steps),
                    "free": free,
                    "forecast": expected / max(1.0, self.cfg.arrivals_per_step),
                }
                observed = {}
                for feature, value in raw.items():
                    cache_key = (node, direction, feature)
                    if self.sensor_random.random() < self.cfg.missing_sensor_probability:
                        value = self.observation_cache.get(cache_key, value)
                    elif self.cfg.sensor_noise:
                        value += self.sensor_random.gauss(0.0, self.cfg.sensor_noise)
                    value = max(0.0, min(1.0, value))
                    self.observation_cache[cache_key] = value
                    observed[feature] = value
                    values.append(value)
                node_features[direction] = observed
                self.storage_observation[(node, direction)] = (
                    self._observe_downstream_storage(node, direction)
                )
            observations[node] = node_features
            values.extend((
                1.0 if self.signals[node] == "NS" else 0.0,
                1.0 if self.signals[node] == "EW" else 0.0,
                self.remaining_green[node] / max(1, self.cfg.max_green_steps),
            ))
        return observations, values

    def get_observation(self):
        return self._observe()[1]

    def _observe_downstream_storage(self, node, direction):
        cache_key = (node, direction)
        value = self._downstream_storage_ratio(node, direction)
        if (
            self.storage_sensor_random.random()
            < self.cfg.missing_sensor_probability
        ):
            value = self.storage_observation_cache.get(cache_key, value)
        elif self.cfg.sensor_noise:
            value += self.storage_sensor_random.gauss(0.0, self.cfg.sensor_noise)
        value = max(0.0, min(1.0, value))
        self.storage_observation_cache[cache_key] = value
        return value

    def _choose_phase(self, node, controller, observed):
        current = self.signals[node]
        if controller == "fixed":
            return ("EW" if current == "NS" else "NS"), self.cfg.min_green_steps
        phase_scores = {}
        is_confidence_controller = controller in {
            "confidence_forecast",
            "uncertainty_spillback",
            "uncertainty_spillback_no_rf",
        }
        uses_storage = controller in {
            "uncertainty_spillback",
            "uncertainty_spillback_no_rf",
            "storage_forecast",
        }
        uses_confidence = controller in {
            "confidence_forecast",
            "uncertainty_spillback",
            "uncertainty_spillback_no_rf",
        }
        for phase, directions in PHASE_DIRECTIONS.items():
            score = 0.0
            for direction in directions:
                lane_observation = observed[node][direction]
                queue = lane_observation["queue"]
                wait = lane_observation["wait"]
                free = lane_observation["free"]
                forecast = lane_observation["forecast"]
                if controller == "longest_queue":
                    score += queue
                elif controller == "max_pressure":
                    score += queue * free
                elif controller == "forecast":
                    score += queue + 0.75 * forecast + 0.15 * wait
                elif controller == "spillback":
                    score += (
                        queue + 0.75 * forecast + 0.5 * wait
                    ) * free
                elif (
                    is_confidence_controller
                    or controller == "storage_forecast"
                ):
                    uncertainty = self.current_forecast_uncertainty[
                        (node, direction)
                    ] / max(1.0, self.cfg.arrivals_per_step)
                    confidence = forecast / max(1e-6, forecast + uncertainty)
                    forecast_weight = confidence if uses_confidence else 1.0
                    value = queue + 0.75 * forecast * forecast_weight + 0.5 * wait
                    if uses_storage:
                        value *= self.storage_observation[(node, direction)]
                    score += value
                else:
                    raise ValueError(f"Unknown network controller: {controller}")
            phase_scores[phase] = score

        selected = max(phase_scores, key=phase_scores.get)
        green = min(
            self.cfg.max_green_steps,
            max(self.cfg.min_green_steps, self.cfg.min_green_steps + int(phase_scores[selected] * 4)),
        )
        return selected, green

    def _downstream_storage_ratio(self, node, direction):
        ratios = []
        for lane in self.lanes_by_node_direction[(node, direction)]:
            for vehicle in lane.queue:
                if vehicle.turning_back:
                    continue
                next_hop = self._route_next_hop(vehicle, node)
                if next_hop is None:
                    continue
                downstream = self.queues[(node, next_hop)]
                ratios.append(
                    max(0, downstream.capacity - len(downstream)) / downstream.capacity
                )
        return sum(ratios) / len(ratios) if ratios else 1.0

    def step(self, controller="forecast", actions=None, spawn_traffic=True):
        if controller == "ppo" and actions is None:
            raise ValueError("The PPO controller requires one phase action per intersection.")
        if controller not in {
            "ppo",
            "fixed",
            "longest_queue",
            "max_pressure",
            "forecast",
            "spillback",
            "confidence_forecast",
            "storage_forecast",
            "uncertainty_spillback",
            "uncertainty_spillback_no_rf",
        }:
            raise ValueError(f"Unknown network controller: {controller}")

        self.last_blocked_this_step = 0
        self.last_incident_blocked = 0
        self._update_scheduled_incident()
        if spawn_traffic:
            self._spawn_arrivals()
        for key, lane in self.queues.items():
            if key[0] not in self.cfg.nodes:
                continue
            for vehicle in list(lane.queue):
                if vehicle.turning_back:
                    elapsed = self.tick - vehicle.turnaround_start_step
                    if elapsed < vehicle.turnaround_duration_steps:
                        self.incident_blocked += 1
                        self.last_incident_blocked += 1
                        continue
                    source = key[0]
                    next_hop = self._route_next_hop(vehicle, source)
                    if next_hop is None:
                        raise RuntimeError(
                            f"Vehicle {vehicle.vehicle_id} turnaround route has no next hop."
                        )
                    direction = self._direction(source, next_hop)
                    approach = self.queues[(f"EXT-{direction}", source)]
                    if len(approach) >= approach.capacity:
                        self.incident_blocked += 1
                        self.last_incident_blocked += 1
                        continue
                    lane.queue.remove(vehicle)
                    vehicle.turning_back = False
                    vehicle.turnaround_start_step = 0
                    vehicle.turnaround_start_progress = 0.0
                    vehicle.turnaround_duration_steps = 0
                    vehicle.edge_entry_step = self.tick
                    approach.enqueue(vehicle)
                    continue

                if self.incidents.get(key, 0) in (0, False):
                    continue
                elapsed = max(0, self.tick - vehicle.edge_entry_step)
                progress = min(1.0, elapsed / self.cfg.edge_travel_steps)
                if progress >= 0.5:
                    continue
                if vehicle.destination is not None:
                    detour = self._bypass_route(
                        key[0],
                        vehicle.destination,
                        key,
                    )
                else:
                    detour = None
                if detour and detour != tuple(vehicle.route):
                    self._record_vehicle_detour(vehicle, key[0], key)
                    vehicle.turning_back = True
                    vehicle.turnaround_start_step = self.tick
                    vehicle.turnaround_start_progress = progress
                    vehicle.turnaround_duration_steps = max(
                        1,
                        int(
                            (progress * self.cfg.edge_travel_steps) + 0.999999
                        ),
                    )
                else:
                    vehicle.edge_entry_step += 1
                self.incident_blocked += 1
                self.last_incident_blocked += 1
        self._update_vehicle_routes()
        forecast_start = perf_counter()
        self.current_forecast = self._forecast_by_lane()
        self.forecasting_seconds += perf_counter() - forecast_start
        observed = None if controller == "ppo" else self._observe()[0]
        if actions is not None and len(actions) != len(self.cfg.nodes):
            raise ValueError("PPO action count must match the number of intersections.")

        for index, node in enumerate(self.cfg.nodes):
            if self.clearance_remaining[node] > 0:
                self.clearance_remaining[node] -= 1
                if self.clearance_remaining[node] == 0:
                    self.signals[node] = self.pending_phase[node]
                    self.remaining_green[node] = self.pending_green[node]
                    self.pending_phase[node] = None
                continue
            if self.remaining_green[node] > 0:
                continue
            if controller == "ppo":
                action_phase = "EW" if int(actions[index]) == 1 else "NS"
                phase = action_phase
                green = self.cfg.min_green_steps
            else:
                decision_start = perf_counter()
                phase, green = self._choose_phase(node, controller, observed)
                self.controller_decision_seconds += perf_counter() - decision_start
                self.controller_decisions += 1
            if phase != self.signals[node] and self.cfg.clearance_steps:
                self.signals[node] = "CLEAR"
                self.clearance_remaining[node] = self.cfg.clearance_steps
                self.pending_phase[node] = phase
                self.pending_green[node] = green
            else:
                self.signals[node] = phase
                self.remaining_green[node] = green

        queue_lengths_before = {key: len(lane) for key, lane in self.queues.items()}
        for node in self.cfg.nodes:
            if self.signals[node] == "CLEAR":
                continue
            allowed = PHASE_DIRECTIONS[self.signals[node]]
            for key, lane in self.incoming_lanes_by_node[node]:
                if self.queue_directions[key] not in allowed:
                    continue
                if queue_lengths_before[key] <= 0:
                    continue
                vehicle = lane.queue[0]
                if vehicle.turning_back:
                    continue
                travel_steps = (
                    self.cfg.approach_travel_steps
                    if key[0].startswith("EXT-")
                    else self.cfg.edge_travel_steps
                )
                if self.tick - vehicle.edge_entry_step < travel_steps:
                    continue
                next_hop = self._route_next_hop(vehicle, node)
                if next_hop is None:
                    lane.dequeue(1)
                    vehicle.completed = True
                    self.throughput += 1
                    self.total_completed_wait += vehicle.wait_time
                    self.total_completed_travel_time += self.tick - vehicle.arrival_step + 1
                    self.completed_wait_times.append(float(vehicle.wait_time))
                    self.completed_travel_times.append(
                        float(self.tick - vehicle.arrival_step + 1)
                    )
                    self.completed_trips += 1
                    continue
                incident_remaining = self.incidents.get((node, next_hop), 0)
                if incident_remaining not in (0, False):
                    if self._record_vehicle_detour(vehicle, node, (node, next_hop)):
                        next_hop = self._route_next_hop(vehicle, node)
                    else:
                        self.incident_blocked += 1
                        self.last_incident_blocked += 1
                        continue
                    self.incident_blocked += 1
                    self.last_incident_blocked += 1
                downstream = self.queues[(node, next_hop)]
                if len(downstream) >= downstream.capacity:
                    self.spillback_blocked += 1
                    self.last_blocked_this_step += 1
                    continue
                moved_vehicle = lane.dequeue(1)[0]
                moved_vehicle.route_index += 1
                moved_vehicle.edge_entry_step = self.tick
                if (
                    not moved_vehicle.traveled_nodes
                    or moved_vehicle.traveled_nodes[-1] != next_hop
                ):
                    moved_vehicle.traveled_nodes.append(next_hop)
                downstream.enqueue(moved_vehicle)

        queue_size = sum(len(lane) for lane in self.queues.values())
        self.maximum_queue = max(self.maximum_queue, queue_size)
        self.network_queue_steps += queue_size
        self._record_resilience_metrics(queue_size)
        stopped_this_step = 0
        for key, lane in self.queues.items():
            for vehicle in lane.queue:
                if vehicle.turning_back:
                    continue
                travel_steps = (
                    self.cfg.approach_travel_steps
                    if key[0].startswith("EXT-")
                    else self.cfg.edge_travel_steps
                )
                elapsed = self.tick - vehicle.edge_entry_step
                active_incident = self.incidents.get(key, 0) not in (0, False)
                incident_holding = (
                    active_incident
                    and not key[0].startswith("EXT-")
                    and elapsed < self.cfg.edge_travel_steps / 2
                )
                if elapsed >= travel_steps or incident_holding:
                    vehicle.wait_time += 1
                    stopped_this_step += 1
        self.stopped_vehicle_steps += stopped_this_step
        for node in self.cfg.nodes:
            if self.signals[node] != "CLEAR":
                self.remaining_green[node] = max(0, self.remaining_green[node] - 1)
        self.incidents = {
            edge: remaining - 1 if remaining is not None else None
            for edge, remaining in self.incidents.items()
            if remaining is None or remaining > 1
        }
        self._observe_route_queue_forecast()
        self.tick += 1
        self._refresh_route_queue_forecast()
        return self.get_observation(), self.result()

    def peak_local_queue_occupancy(self):
        peak = 0.0
        for lane in self.queues.values():
            if lane.capacity:
                peak = max(peak, len(lane) / lane.capacity)
        return peak

    def result(self, controller="forecast"):
        queue_size = sum(len(lane) for lane in self.queues.values())
        forecast_errors = [
            predicted - actual
            for actual, predicted in zip(
                self.forecast_actual, self.forecast_predicted
            )
        ]
        forecast_mae = (
            sum(abs(error) for error in forecast_errors) / len(forecast_errors)
            if forecast_errors
            else 0.0
        )
        forecast_rmse = (
            (sum(error**2 for error in forecast_errors) / len(forecast_errors)) ** 0.5
            if forecast_errors
            else 0.0
        )
        forecast_coverage = (
            sum(
                lower <= actual <= upper
                for actual, lower, upper in zip(
                    self.forecast_actual, self.forecast_lower, self.forecast_upper
                )
            )
            / len(self.forecast_actual)
            if self.forecast_actual
            else 0.0
        )
        calibrators = tuple(self.adaptive_calibrators.values())
        adaptive_miscoverage = (
            sum(item.adaptive_miscoverage for item in calibrators)
            / len(calibrators)
            if calibrators
            else 0.05
        )
        mpc_decision_count = len(self.mpc_chance_constraint_results)
        return NetworkResult(
            controller,
            self.total_completed_wait / max(1, self.throughput),
            self.throughput,
            queue_size,
            self.maximum_queue,
            self.spillback_blocked,
            self.stopped_vehicle_steps,
            self.vehicles_generated,
            self.total_completed_travel_time / max(1, self.completed_trips),
            self.completed_trips,
            self.incident_blocked,
            self.network_queue_steps / max(1, self.tick),
            self._percentile(self.completed_wait_times, 0.95),
            self._percentile(self.completed_travel_times, 0.95),
            1000.0
            * (self.controller_decision_seconds + self.forecasting_seconds)
            / max(1, self.controller_decisions),
            self.runtime_seconds,
            forecast_mae,
            forecast_rmse,
            forecast_coverage,
            (
                sum(self.forecast_interval_widths)
                / len(self.forecast_interval_widths)
                if self.forecast_interval_widths
                else 0.0
            ),
            adaptive_miscoverage,
            sum(item.observations for item in calibrators),
            (
                sum(self.mpc_worst_case_violation_probabilities)
                / len(self.mpc_worst_case_violation_probabilities)
                if self.mpc_worst_case_violation_probabilities
                else 0.0
            ),
            (
                sum(self.mpc_cvar_spillback_values)
                / len(self.mpc_cvar_spillback_values)
                if self.mpc_cvar_spillback_values
                else 0.0
            ),
            (
                sum(self.mpc_chance_constraint_results) / mpc_decision_count
                if mpc_decision_count
                else 0.0
            ),
            self.dynamic_reroutes,
            (
                sum(self.gridlock_percolation_samples)
                / len(self.gridlock_percolation_samples)
                if self.gridlock_percolation_samples
                else 0.0
            ),
            (
                max(
                    0.0,
                    1.0
                    - self.incident_queue_excess_area
                    / max(
                        1.0,
                        self.network_queue_capacity
                        * max(1, self.tick - self.incident_start_tick),
                    ),
                )
                if self.incident_start_tick is not None
                else None
            ),
            self.time_to_recovery_steps,
        )

    @staticmethod
    def _percentile(values, percentile):
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, ceil(len(ordered) * percentile) - 1))
        return ordered[index]

    def run(self, controller="forecast", policy=None):
        run_start = perf_counter()
        self.reset()
        for _ in range(self.cfg.steps):
            if controller == "ppo":
                if policy is None:
                    raise ValueError("A trained PPO policy is required.")
                action, _ = policy.predict(self.get_observation(), deterministic=True)
                self.step(controller, actions=action)
            else:
                self.step(controller)
        self.runtime_seconds = perf_counter() - run_start
        return self.result(controller)
