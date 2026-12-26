import heapq


class Graph:
    def __init__(self):
        self.adj = {}
        self.adjacency_list = self.adj

    def add_vertex(self, vertex):
        self.adj.setdefault(vertex, [])

    def add_edge(self, source, destination, weight, bidirectional=True):
        if weight < 0:
            raise ValueError("Dijkstra's algorithm requires non-negative edge weights.")
        self.add_vertex(source)
        self.add_vertex(destination)
        if not any(node == destination for node, _ in self.adj[source]):
            self.adj[source].append((destination, weight))
        if bidirectional and not any(node == source for node, _ in self.adj[destination]):
            self.adj[destination].append((source, weight))

    def get_neighbors(self, vertex):
        return self.adj.get(vertex, [])

    def dijkstra(self, start, destination=None, edge_weights=None, stats=None):
        if stats is not None:
            stats.update({"expanded_nodes": 0, "relaxed_edges": 0})
        if start not in self.adj:
            if destination is not None:
                return float("inf"), []
            return {}, {}

        distances = {vertex: float("inf") for vertex in self.adj}
        previous = {vertex: None for vertex in self.adj}
        distances[start] = 0
        pending = [(0, start)]

        while pending:
            distance, current = heapq.heappop(pending)
            if distance != distances[current]:
                continue
            if stats is not None:
                stats["expanded_nodes"] += 1
            if current == destination:
                break
            for neighbor, default_weight in self.adj[current]:
                weight = (
                    default_weight
                    if edge_weights is None
                    else edge_weights.get((current, neighbor), default_weight)
                )
                if weight < 0:
                    raise ValueError(
                        "Dijkstra's algorithm requires non-negative edge weights."
                    )
                if stats is not None:
                    stats["relaxed_edges"] += 1
                candidate = distance + weight
                if candidate < distances[neighbor]:
                    distances[neighbor] = candidate
                    previous[neighbor] = current
                    heapq.heappush(pending, (candidate, neighbor))

        if destination is None:
            return distances, previous
        if destination not in distances or distances[destination] == float("inf"):
            return float("inf"), []
        path = []
        current = destination
        while current is not None:
            path.append(current)
            current = previous[current]
        return distances[destination], path[::-1]

    def a_star(
        self,
        start,
        destination,
        edge_weights=None,
        heuristic=None,
        tie_breaker=None,
        stats=None,
    ):
        """Find a shortest route using an admissible heuristic.

        ``tie_breaker`` can prioritize equally promising nodes, but must not be
        used in place of an admissible ``heuristic`` when shortest-path
        optimality is required.
        """
        if stats is not None:
            stats.update({"expanded_nodes": 0, "relaxed_edges": 0})
        if start not in self.adj or destination not in self.adj:
            return float("inf"), []

        def estimate(node):
            if heuristic is None:
                value = 0.0
            elif callable(heuristic):
                value = float(heuristic(node))
            else:
                value = float(heuristic.get(node, 0.0))
            if value < 0 or value == float("inf") or value != value:
                raise ValueError("A* heuristics must be finite and non-negative.")
            return value

        def tie_score(node):
            if tie_breaker is None:
                return 0.0
            if callable(tie_breaker):
                value = float(tie_breaker(node))
            else:
                value = float(tie_breaker.get(node, 0.0))
            if value != value or value == float("inf") or value == float("-inf"):
                raise ValueError("A* tie-break scores must be finite.")
            return value

        distances = {vertex: float("inf") for vertex in self.adj}
        previous = {vertex: None for vertex in self.adj}
        distances[start] = 0.0
        order = 0
        pending = [(estimate(start), -tie_score(start), order, 0.0, start)]

        while pending:
            _, _, _, distance, current = heapq.heappop(pending)
            if distance != distances[current]:
                continue
            if stats is not None:
                stats["expanded_nodes"] += 1
            if current == destination:
                break

            for neighbor, default_weight in self.adj[current]:
                weight = (
                    default_weight
                    if edge_weights is None
                    else edge_weights.get((current, neighbor), default_weight)
                )
                if weight < 0:
                    raise ValueError(
                        "A* requires non-negative edge weights."
                    )
                if stats is not None:
                    stats["relaxed_edges"] += 1
                candidate = distance + weight
                if candidate < distances[neighbor]:
                    distances[neighbor] = candidate
                    previous[neighbor] = current
                    order += 1
                    heapq.heappush(
                        pending,
                        (
                            candidate + estimate(neighbor),
                            -tie_score(neighbor),
                            order,
                            candidate,
                            neighbor,
                        ),
                    )

        if distances[destination] == float("inf"):
            return float("inf"), []
        path = []
        current = destination
        while current is not None:
            path.append(current)
            current = previous[current]
        return distances[destination], path[::-1]

    def shortest_path(self, source, destination):
        distance, path = self.dijkstra(source, destination)
        return path, distance

    def display(self):
        print("\n========== ROAD NETWORK ==========")
        for vertex, neighbors in self.adj.items():
            connections = ", ".join(f"{neighbor}({weight})" for neighbor, weight in neighbors)
            print(f"{vertex} -> {connections}")
