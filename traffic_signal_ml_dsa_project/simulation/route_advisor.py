import heapq

from simulation.network_simulator import NODE_COORDINATES, PHASE_DIRECTIONS


SECONDS_PER_SIMULATION_STEP = 1


def _coordinates_for(simulator):
    if simulator.coordinates:
        return simulator.coordinates
    return {node: NODE_COORDINATES[node] for node in simulator.cfg.nodes}


def _signal_delay(simulator, node, next_node):
    coordinates = _coordinates_for(simulator)
    x0, y0 = coordinates[node]
    x1, y1 = coordinates[next_node]
    direction = "EW" if x0 != x1 else "NS"
    phase = simulator.signals[node]
    if phase == "CLEAR":
        return simulator.clearance_remaining[node] + simulator.cfg.min_green_steps / 2
    if direction in PHASE_DIRECTIONS[phase]:
        return simulator.remaining_green[node] / 2
    return (
        simulator.remaining_green[node]
        + simulator.cfg.clearance_steps
        + simulator.cfg.min_green_steps / 2
    )


def recommend_routes(simulator, origin, destination):
    if origin == destination:
        return []

    routes = []
    pending = [(0.0, (origin,), False)]
    expansions = 0
    expansion_limit = max(5000, len(simulator.cfg.nodes) * 200)

    while pending and len(routes) < 3 and expansions < expansion_limit:
        cost, path, complete = heapq.heappop(pending)
        node = path[-1]
        if complete:
            routes.append((path, cost))
            continue

        expansions += 1
        for neighbor, _ in simulator.graph.get_neighbors(node):
            incident_remaining = simulator.incidents.get((node, neighbor), 0)
            if neighbor in path or incident_remaining not in (0, False):
                continue
            lane = simulator.queues[(node, neighbor)]
            estimated_queue = simulator.estimated_queue_size(node, neighbor)
            occupancy = estimated_queue / max(1, lane.capacity)
            next_cost = (
                cost
                + simulator.cfg.edge_travel_steps
                + estimated_queue * 0.65
                + occupancy * simulator.cfg.max_green_steps
                + _signal_delay(simulator, node, neighbor)
            )
            next_path = path + (neighbor,)
            if neighbor == destination:
                next_cost += _signal_delay(simulator, destination, node)
                heapq.heappush(pending, (next_cost, next_path, True))
            else:
                heapq.heappush(pending, (next_cost, next_path, False))

    return routes


def steps_to_minutes(steps):
    return steps * SECONDS_PER_SIMULATION_STEP / 60