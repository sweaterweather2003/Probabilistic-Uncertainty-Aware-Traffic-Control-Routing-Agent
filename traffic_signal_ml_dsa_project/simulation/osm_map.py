from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

from simulation.network_simulator import NetworkSimulationConfig


DEFAULT_OSM_SAMPLE = """<osm version="0.6">
  <node id="1" lat="-37.8115" lon="144.9680" />
  <node id="2" lat="-37.8120" lon="144.9700" />
  <node id="3" lat="-37.8140" lon="144.9720" />
  <node id="4" lat="-37.8150" lon="144.9690" />
  <node id="5" lat="-37.8135" lon="144.9745" />
  <node id="6" lat="-37.8160" lon="144.9715" />
  <way id="10">
    <nd ref="1" />
    <nd ref="2" />
    <nd ref="3" />
    <tag k="highway" v="primary" />
  </way>
  <way id="11">
    <nd ref="1" />
    <nd ref="4" />
    <nd ref="6" />
    <tag k="highway" v="primary" />
  </way>
  <way id="12">
    <nd ref="2" />
    <nd ref="5" />
    <nd ref="3" />
    <tag k="highway" v="secondary" />
  </way>
  <way id="13">
    <nd ref="4" />
    <nd ref="5" />
    <nd ref="6" />
    <tag k="highway" v="secondary" />
  </way>
</osm>
"""


def _parse_osm_root(source: str | Path | None):
    if source is None:
        return ET.fromstring(DEFAULT_OSM_SAMPLE)

    source_text = str(source).strip()
    if source_text.startswith("<"):
        return ET.fromstring(source_text)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"OSM map not found: {source}")
    return ET.parse(path).getroot()


def _largest_connected_component(nodes: Iterable[str], edges: Iterable[tuple[str, str]]):
    adjacency = {node: set() for node in nodes}
    for source, destination in edges:
        adjacency.setdefault(source, set()).add(destination)
        adjacency.setdefault(destination, set()).add(source)

    visited: set[str] = set()
    components: list[list[str]] = []
    for node in sorted(nodes):
        if node in visited:
            continue
        stack = [node]
        component: list[str] = []
        visited.add(node)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency.get(current, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        components.append(component)

    if not components:
        return []
    return max(components, key=len)


def _project_coordinates(raw_nodes: dict[str, tuple[float, float]], selected_nodes: list[str]):
    if not selected_nodes:
        return {}
    xs = [lon for node in selected_nodes for lon, _ in (raw_nodes[node],)]
    ys = [lat for node in selected_nodes for _, lat in (raw_nodes[node],)]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    x_span = max(max_x - min_x, 1.0)
    y_span = max(max_y - min_y, 1.0)
    scale = min(500.0 / x_span, 500.0 / y_span)
    coordinates: dict[str, tuple[float, float]] = {}
    for node in selected_nodes:
        lon, lat = raw_nodes[node]
        x = (lon - min_x) * scale + 40.0
        y = (max_y - lat) * scale + 40.0
        coordinates[node] = (x, y)
    return coordinates


def _distance_meters(left: tuple[float, float], right: tuple[float, float]) -> float:
    left_lon, left_lat = map(math.radians, left)
    right_lon, right_lat = map(math.radians, right)
    latitude_delta = right_lat - left_lat
    longitude_delta = right_lon - left_lon
    haversine = (
        math.sin(latitude_delta / 2) ** 2
        + math.cos(left_lat)
        * math.cos(right_lat)
        * math.sin(longitude_delta / 2) ** 2
    )
    return 6_371_000 * 2 * math.asin(math.sqrt(haversine))


def load_osm_network(source: str | Path | None = None, max_nodes: int = 12, **overrides):
    """Load an OSM XML extract into a NetworkSimulationConfig with generic coordinates."""
    root = _parse_osm_root(source)
    raw_nodes: dict[str, tuple[float, float]] = {}
    for node in root.findall("node"):
        node_id = node.get("id")
        lat = node.get("lat")
        lon = node.get("lon")
        if node_id is None or lat is None or lon is None:
            continue
        raw_nodes[str(node_id)] = (float(lon), float(lat))

    if not raw_nodes:
        raise ValueError("No nodes were found in the provided OSM content.")

    seen_edges: set[tuple[str, str]] = set()
    highway_edges: list[tuple[str, str]] = []
    for way in root.findall("way"):
        has_highway_tag = any(tag.get("k") == "highway" for tag in way.findall("tag"))
        if not has_highway_tag:
            continue
        refs = [nd.get("ref") for nd in way.findall("nd")]
        for left, right in zip(refs, refs[1:]):
            if left is None or right is None or left not in raw_nodes or right not in raw_nodes:
                continue
            pair = tuple(sorted((str(left), str(right))))
            if pair in seen_edges:
                continue
            seen_edges.add(pair)
            highway_edges.append(pair)

    if not highway_edges:
        raise ValueError("No drivable highway edges were found in the provided OSM content.")

    component_nodes = _largest_connected_component(raw_nodes.keys(), highway_edges)
    if len(component_nodes) > max_nodes:
        adjacency = {node: set() for node in component_nodes}
        for source, destination in highway_edges:
            if source in adjacency and destination in adjacency:
                adjacency[source].add(destination)
                adjacency[destination].add(source)
        ranked = sorted(component_nodes, key=lambda node: (-len(adjacency.get(node, set())), node))
        component_nodes = ranked[:max_nodes]

    selected_nodes = component_nodes or list(raw_nodes.keys())[:max_nodes]
    selected_edges = [
        (source, destination)
        for source, destination in highway_edges
        if source in selected_nodes and destination in selected_nodes
    ]

    if not selected_edges:
        raise ValueError("The OSM graph could not be reduced to a valid connected road network.")

    coordinates = _project_coordinates(raw_nodes, selected_nodes)
    edge_distances_m = {}
    for source, destination in selected_edges:
        distance = _distance_meters(raw_nodes[source], raw_nodes[destination])
        edge_distances_m[(source, destination)] = distance
        edge_distances_m[(destination, source)] = distance
    config_kwargs = dict(
        seed=42,
        steps=300,
        arrivals_per_step=3.0,
        lane_capacity=12,
        road_capacity=8,
        min_green_steps=2,
        max_green_steps=8,
        clearance_steps=1,
        emergency_probability=0.02,
        demand_multiplier=1.0,
        sensor_noise=0.0,
        missing_sensor_probability=0.0,
        forecast_observation=True,
        incident_edge=None,
        incident_capacity_factor=0.25,
        nodes=tuple(selected_nodes),
        edges=tuple(selected_edges),
        coordinates=coordinates,
        edge_distances_m=edge_distances_m,
        history_window=5,
        edge_travel_steps=8,
        approach_travel_steps=3,
    )
    config_kwargs.update(overrides)
    return NetworkSimulationConfig(**config_kwargs)
