from __future__ import annotations

import json
import heapq
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from data_structures.graph import Graph
from simulation.network_simulator import NetworkSimulationConfig


DRIVABLE_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link", "primary",
    "primary_link", "secondary", "secondary_link", "tertiary",
    "tertiary_link", "unclassified", "residential", "living_street",
    "service", "road",
}
DEFAULT_SPEEDS_KPH = {
    "motorway": 100, "motorway_link": 50, "trunk": 80, "trunk_link": 50,
    "primary": 60, "primary_link": 45, "secondary": 50, "secondary_link": 40,
    "tertiary": 40, "tertiary_link": 30, "residential": 30,
    "living_street": 10, "service": 20, "unclassified": 30, "road": 30,
}
OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
_LAST_GEOCODE_REQUEST = 0.0
_GEOCODE_CACHE = {}


def _user_agent():
    contact = os.environ.get("OSM_CONTACT_EMAIL")
    if contact:
        return f"TrafficSignalSimulation/1.0 ({contact})"
    return "TrafficSignalSimulation/1.0 (educational OSM routing client)"


def _geocode_location(location):
    global _LAST_GEOCODE_REQUEST

    cache_key = location.strip().casefold()
    if cache_key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[cache_key]
    coordinate_match = re.fullmatch(
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*",
        location,
    )
    if coordinate_match:
        latitude, longitude = map(float, coordinate_match.groups())
        if -90 <= latitude <= 90 and -180 <= longitude <= 180:
            return latitude, longitude
        raise ValueError("Coordinates must be entered as valid latitude, longitude values.")

    delay = 1.0 - (time.monotonic() - _LAST_GEOCODE_REQUEST)
    if delay > 0:
        time.sleep(delay)

    params = {"format": "jsonv2", "limit": 1, "q": location}
    contact = os.environ.get("OSM_CONTACT_EMAIL")
    if contact:
        params["email"] = contact
    request = Request(
        "https://nominatim.openstreetmap.org/search?" + urlencode(params),
        headers={"User-Agent": _user_agent()},
    )
    try:
        with urlopen(request, timeout=30) as response:
            results = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError("Could not look up this location with OpenStreetMap.") from error
    finally:
        _LAST_GEOCODE_REQUEST = time.monotonic()

    if not results:
        raise ValueError(f"OpenStreetMap could not find a location matching: {location}")
    coordinates = (float(results[0]["lat"]), float(results[0]["lon"]))
    _GEOCODE_CACHE[cache_key] = coordinates
    return coordinates


def search_location_suggestions(query):
    query = query.strip()
    if len(query) < 3:
        return []

    params = urlencode({"q": query, "limit": 5, "lang": "en"})
    request = Request(
        f"https://photon.komoot.io/api/?{params}",
        headers={"User-Agent": _user_agent()},
    )
    try:
        with urlopen(request, timeout=8) as response:
            features = json.loads(response.read().decode("utf-8")).get("features", [])
    except (URLError, TimeoutError, json.JSONDecodeError):
        return []

    suggestions = []
    seen = set()
    for feature in features:
        properties = feature.get("properties", {})
        longitude, latitude = feature.get("geometry", {}).get("coordinates", (None, None))
        if latitude is None or longitude is None:
            continue

        street = " ".join(
            value for value in (properties.get("housenumber"), properties.get("street"))
            if value
        )
        parts = [properties.get("name")]
        if street and street.casefold() not in {
            part.casefold() for part in parts if part
        }:
            parts.append(street)
        parts.extend(
            properties.get(key)
            for key in ("city", "district", "state", "country")
        )
        display_name = ", ".join(
            part for index, part in enumerate(parts)
            if part and part.casefold() not in {
                previous.casefold() for previous in parts[:index] if previous
            }
        )
        if not display_name or display_name.casefold() in seen:
            continue
        seen.add(display_name.casefold())
        suggestions.append(
            {
                "display_name": display_name,
                "coordinates": (float(latitude), float(longitude)),
            }
        )
    return suggestions


def cache_location_coordinates(location, coordinates):
    _GEOCODE_CACHE[location.strip().casefold()] = tuple(coordinates)


def _download_osm_xml(west, south, east, north):
    highway_filter = "|".join(sorted(DRIVABLE_HIGHWAYS))
    query = (
        "[out:xml][timeout:60];"
        f'way["highway"~"^({highway_filter})$"]["area"!="yes"]'
        f"({south:.6f},{west:.6f},{north:.6f},{east:.6f});"
        "(._;>;);out body;"
    )
    payload = urlencode({"data": query}).encode("ascii")
    last_error = None
    for endpoint in OVERPASS_ENDPOINTS:
        request = Request(
            endpoint,
            data=payload,
            headers={"User-Agent": _user_agent()},
        )
        try:
            with urlopen(request, timeout=12) as response:
                return response.read()
        except (URLError, TimeoutError) as error:
            last_error = error
    raise RuntimeError(
        "OpenStreetMap road data is temporarily unavailable from Overpass. Please retry shortly."
    ) from last_error


def _distance_meters(left, right):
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


def _speed_kph(tags):
    maxspeed = tags.get("maxspeed")
    if maxspeed:
        parsed = []
        for item in str(maxspeed).split(";"):
            match = re.search(r"\d+(?:\.\d+)?", item)
            if not match:
                continue
            speed = float(match.group())
            if "mph" in item.lower():
                speed *= 1.60934
            if speed > 0:
                parsed.append(speed)
        if parsed:
            return min(parsed)
    return DEFAULT_SPEEDS_KPH.get(tags.get("highway"), 30)


def _project_local(lon, lat, center_lon, center_lat):
    x = (lon - center_lon) * 111320 * math.cos(math.radians(center_lat))
    y = (lat - center_lat) * 110540
    return x, y


def _parse_drive_graph(osm_xml):
    root = ET.fromstring(osm_xml)
    coordinates = {}
    node_tags = {}
    for node in root.findall("node"):
        node_id = node.get("id")
        if node_id is None or node.get("lat") is None or node.get("lon") is None:
            continue
        coordinates[node_id] = (float(node.get("lon")), float(node.get("lat")))
        node_tags[node_id] = {
            tag.get("k"): tag.get("v") for tag in node.findall("tag")
        }

    roads = []
    adjacency = {}
    edge_weights = {}
    for way in root.findall("way"):
        tags = {tag.get("k"): tag.get("v") for tag in way.findall("tag")}
        highway = tags.get("highway")
        if highway not in DRIVABLE_HIGHWAYS or tags.get("area") == "yes":
            continue
        if tags.get("motor_vehicle") in {"no", "private"}:
            continue
        if tags.get("motorcar") in {"no", "private"}:
            continue
        if tags.get("access") in {"no", "private"} and not (
            tags.get("motor_vehicle") in {"yes", "designated"}
            or tags.get("motorcar") in {"yes", "designated"}
        ):
            continue

        refs = [nd.get("ref") for nd in way.findall("nd")]
        refs = [ref for ref in refs if ref in coordinates]
        if len(refs) < 2:
            continue
        roads.append(refs)
        speed = _speed_kph(tags)
        oneway = tags.get("oneway", "").lower()
        forward_only = oneway in {"yes", "1", "true"} or tags.get("junction") == "roundabout"
        reverse_only = oneway == "-1"

        for left, right in zip(refs, refs[1:]):
            length = _distance_meters(coordinates[left], coordinates[right])
            travel_time = length / (speed / 3.6)
            adjacency.setdefault(left, set()).add(right)
            adjacency.setdefault(right, set()).add(left)
            directions = (
                [(right, left)]
                if reverse_only
                else [(left, right)]
                if forward_only
                else [(left, right), (right, left)]
            )
            for source, destination in directions:
                edge = (source, destination)
                edge_weights[edge] = min(edge_weights.get(edge, float("inf")), travel_time)

    if not edge_weights:
        raise ValueError("No drivable roads were found in the downloaded OSM area.")

    graph = Graph()
    for node in adjacency:
        graph.add_vertex(node)
    for (source, destination), travel_time in edge_weights.items():
        graph.add_edge(source, destination, travel_time, bidirectional=False)
    return graph, coordinates, node_tags, adjacency, roads


def _nearest_nodes(coordinates, road_nodes, lon, lat, limit=16):
    return heapq.nsmallest(
        limit,
        (
            (_distance_meters((lon, lat), coordinates[node]), node)
            for node in road_nodes
        ),
    )


def _select_driving_route(graph, start_candidates, end_candidates):
    best = None
    for start_distance, start_node in start_candidates:
        distances, previous = graph.dijkstra(start_node)
        for end_distance, end_node in end_candidates:
            travel_seconds = distances.get(end_node, float("inf"))
            if math.isinf(travel_seconds):
                continue
            snap_seconds = (start_distance + end_distance) / 1.4
            score = travel_seconds + snap_seconds
            if best is None or score < best[0]:
                route = [end_node]
                while route[-1] != start_node:
                    parent = previous[route[-1]]
                    if parent is None:
                        route = []
                        break
                    route.append(parent)
                if route:
                    best = (score, travel_seconds, route[::-1], start_distance, end_distance)
    if best is None:
        return None
    _, travel_seconds, route, start_distance, end_distance = best
    return travel_seconds, route, start_distance, end_distance


def _projected_point(coordinates, node, center_lon, center_lat):
    lon, lat = coordinates[node]
    return _project_local(lon, lat, center_lon, center_lat)


def _load_osrm_route_network(
    start_location, end_location, start_coordinates, end_coordinates, **overrides
):
    start_lat, start_lon = start_coordinates
    end_lat, end_lon = end_coordinates
    route_coordinates = f"{start_lon},{start_lat};{end_lon},{end_lat}"
    params = urlencode({"overview": "full", "geometries": "geojson", "steps": "true"})
    request = Request(
        f"https://router.project-osrm.org/route/v1/driving/{route_coordinates}?{params}",
        headers={"User-Agent": _user_agent()},
    )
    try:
        with urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "OpenStreetMap streets are unavailable and the backup driving router could not be reached."
        ) from error

    routes = result.get("routes", [])
    if result.get("code") != "Ok" or not routes:
        raise ValueError("The backup driving router could not find a route between these places.")
    route = routes[0]
    route_steps = [
        step
        for leg in route.get("legs", [])
        for step in leg.get("steps", [])
        if step.get("distance", 0) > 0
        and len(step.get("geometry", {}).get("coordinates", [])) >= 2
    ]
    if not route_steps:
        raise ValueError("The backup driving router returned no road geometry.")

    center_lon = (start_lon + end_lon) / 2
    center_lat = (start_lat + end_lat) / 2
    nodes = tuple(f"osrm-{index}" for index in range(len(route_steps) + 1))
    coordinates = {}
    road_geometries = []
    simulation_road_geometries = {}
    edge_distances_m = {}
    full_route_geometry = []
    for index, step in enumerate(route_steps):
        raw_geometry = step["geometry"]["coordinates"]
        geometry = tuple(
            _project_local(lon, lat, center_lon, center_lat)
            for lon, lat in raw_geometry
        )
        source = nodes[index]
        destination = nodes[index + 1]
        coordinates[source] = geometry[0]
        coordinates[destination] = geometry[-1]
        road_geometries.append(geometry)
        simulation_road_geometries[(source, destination)] = geometry
        simulation_road_geometries[(destination, source)] = geometry[::-1]
        edge_distances_m[(source, destination)] = float(step["distance"])
        edge_distances_m[(destination, source)] = float(step["distance"])
        if full_route_geometry and full_route_geometry[-1] == geometry[0]:
            full_route_geometry.extend(geometry[1:])
        else:
            full_route_geometry.extend(geometry)

    edges = tuple(zip(nodes, nodes[1:]))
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
        nodes=nodes,
        edges=edges,
        coordinates=coordinates,
        edge_distances_m=edge_distances_m,
        road_geometries=tuple(road_geometries),
        simulation_road_geometries=simulation_road_geometries,
        selected_route=nodes,
        selected_route_geometry=tuple(full_route_geometry),
        start_location=start_location,
        end_location=end_location,
        baseline_drive_minutes=route["duration"] / 60,
        street_data_source="OSRM route only",
        history_window=5,
        edge_travel_steps=8,
        approach_travel_steps=3,
    )
    config_kwargs.update(overrides)
    return NetworkSimulationConfig(**config_kwargs)


def load_city_route_network(start_location, end_location, **overrides):
    """Geocode two places and load their OSM driving network and fastest route."""
    start_lat, start_lon = _geocode_location(start_location)
    end_lat, end_lon = _geocode_location(end_location)
    latitude_padding = 0.006
    midpoint_latitude = (start_lat + end_lat) / 2
    midpoint_longitude = (start_lon + end_lon) / 2
    longitude_padding = latitude_padding / max(
        0.2, math.cos(math.radians(midpoint_latitude))
    )
    west = min(start_lon, end_lon) - longitude_padding
    east = max(start_lon, end_lon) + longitude_padding
    south = min(start_lat, end_lat) - latitude_padding
    north = max(start_lat, end_lat) + latitude_padding

    try:
        osm_xml = _download_osm_xml(west, south, east, north)
        graph, raw_coordinates, node_tags, adjacency, roads = _parse_drive_graph(osm_xml)
    except (RuntimeError, ValueError, ET.ParseError):
        return _load_osrm_route_network(
            start_location,
            end_location,
            (start_lat, start_lon),
            (end_lat, end_lon),
            **overrides,
        )
    start_candidates = _nearest_nodes(
        raw_coordinates, adjacency, start_lon, start_lat
    )
    end_candidates = _nearest_nodes(
        raw_coordinates, adjacency, end_lon, end_lat
    )
    selected = _select_driving_route(graph, start_candidates, end_candidates)
    if selected is None:
        return _load_osrm_route_network(
            start_location,
            end_location,
            (start_lat, start_lon),
            (end_lat, end_lon),
            **overrides,
        )
    route_seconds, route, start_snap_distance, end_snap_distance = selected
    if route[0] == route[-1]:
        raise ValueError("Start and finish resolve to the same road intersection.")

    route_indices = [
        index
        for index, node in enumerate(route)
        if index in {0, len(route) - 1}
        or len(adjacency[node]) != 2
        or node_tags.get(node, {}).get("highway") in {"traffic_signals", "stop"}
        or node_tags.get(node, {}).get("junction") is not None
    ]
    route_nodes = tuple(str(route[index]) for index in route_indices)
    route_edges = tuple(zip(route_nodes, route_nodes[1:]))
    center_lon = (west + east) / 2
    coordinates = {
        str(node): _project_local(lon, lat, center_lon, midpoint_latitude)
        for node, (lon, lat) in raw_coordinates.items()
        if node in adjacency
    }
    route_geometry = tuple(
        _projected_point(raw_coordinates, node, center_lon, midpoint_latitude)
        for node in route
    )
    simulation_road_geometries = {}
    edge_distances_m = {}
    for route_position, (start_index, end_index) in enumerate(
        zip(route_indices, route_indices[1:])
    ):
        route_segment = route[start_index : end_index + 1]
        segment = tuple(
            _projected_point(raw_coordinates, node, center_lon, midpoint_latitude)
            for node in route_segment
        )
        source, destination = route_nodes[route_position : route_position + 2]
        simulation_road_geometries[(source, destination)] = segment
        simulation_road_geometries[(destination, source)] = segment[::-1]
        distance = sum(
            _distance_meters(raw_coordinates[left], raw_coordinates[right])
            for left, right in zip(route_segment, route_segment[1:])
        )
        edge_distances_m[(source, destination)] = distance
        edge_distances_m[(destination, source)] = distance

    road_geometries = tuple(
        tuple(
            _projected_point(raw_coordinates, node, center_lon, midpoint_latitude)
            for node in refs
        )
        for refs in roads
    )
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
        nodes=route_nodes,
        edges=route_edges,
        coordinates=coordinates,
        edge_distances_m=edge_distances_m,
        road_geometries=road_geometries,
        simulation_road_geometries=simulation_road_geometries,
        selected_route=route_nodes,
        selected_route_geometry=route_geometry,
        start_location=start_location,
        end_location=end_location,
        baseline_drive_minutes=route_seconds / 60,
        history_window=5,
        edge_travel_steps=8,
        approach_travel_steps=3,
    )
    config_kwargs.update(overrides)
    return NetworkSimulationConfig(**config_kwargs)