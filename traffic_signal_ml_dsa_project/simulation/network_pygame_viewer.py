from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import random
import textwrap
import time
from pathlib import Path

import pygame

from ml.online_learning import OnlineQueueLearner
from simulation.network_csv_logger import NetworkCsvLogger, VehicleDetourCsvStore
from simulation.route_advisor import recommend_routes, steps_to_minutes


WEB_LAYOUT = os.environ.get("TRAFFIC_SIM_WEB_LAYOUT") == "1"
WINDOW_WIDTH = 1360
MAP_HEIGHT = 840
PANEL_HEIGHT = 1000
PANEL_TOP = MAP_HEIGHT if WEB_LAYOUT else 0
WINDOW_HEIGHT = MAP_HEIGHT + PANEL_HEIGHT if WEB_LAYOUT else PANEL_HEIGHT
PANEL_X = WINDOW_WIDTH if WEB_LAYOUT else 960
STEP_INTERVAL_MS = 1000
DEFAULT_NODE_POSITIONS = {
    "A": (260, 510),
    "B": (600, 510),
    "C": (260, 210),
    "D": (600, 210),
}
LOG_PATH = Path(__file__).resolve().parents[1] / "data" / "network_simulation_log_v2.csv"
DETOUR_REPORT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "vehicle_detour_report_v2.csv"
)
CAR_DESIGN_DIR = Path(__file__).resolve().parents[1] / "cardesigns"
CONTROLLERS = {
    pygame.K_1: "fixed",
    pygame.K_2: "longest_queue",
    pygame.K_3: "max_pressure",
    pygame.K_4: "forecast",
    pygame.K_5: "spillback",
}


def _format_search_time(microseconds):
    if microseconds >= 1000:
        return f"{microseconds / 1000:.1f}ms"
    return f"{microseconds:.1f}us"


def _uses_fixed_default_layout(config):
    return (
        config.nodes == ("A", "B", "C", "D")
        and config.edges == (("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"))
        and config.coordinates is None
        and not config.road_geometries
        and not config.simulation_road_geometries
        and config.street_data_source is None
    )


def _visible_queue_vehicle_count(
    segment_length,
    queue_length,
    node_radius=52,
    external_approach=False,
):
    if queue_length <= 0 or segment_length <= 0:
        return 0
    min_ratio = 0.05 if external_approach else min(
        0.45,
        (node_radius + 10) / segment_length,
    )
    max_ratio = max(min_ratio, 1 - (node_radius + 10) / segment_length)
    available_length = (max_ratio - min_ratio) * segment_length
    return min(queue_length, max(1, int(available_length // 36) + 1))


def _create_route_crash(simulator, origin, destination):
    routes = recommend_routes(simulator, origin, destination)
    if not routes or len(routes[0][0]) < 2:
        return None
    edge = tuple(routes[0][0][:2])
    simulator.set_incident(edge, duration_steps=120)
    return edge


def _show_final_scoreboard(screen, clock, summary):
    title_font = pygame.font.SysFont("segoeui", 25, bold=True)
    body_font = pygame.font.SysFont("segoeui", 14)
    hint_font = pygame.font.SysFont("segoeui", 13)
    lines = [
        wrapped
        for line in summary.splitlines()
        for wrapped in (textwrap.wrap(line, width=120, subsequent_indent="    ") or [""])
    ]
    line_height = 18
    content_top = 112
    content_bottom = screen.get_height() - 52
    visible_lines = max(1, (content_bottom - content_top) // line_height)
    max_scroll = max(0, len(lines) - visible_lines)
    scroll = 0
    finished = False

    while not finished:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                finished = True
            elif event.type == pygame.MOUSEWHEEL:
                scroll = max(0, min(max_scroll, scroll - event.y * 3))
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER):
                    finished = True
                elif event.key == pygame.K_UP:
                    scroll = max(0, scroll - 1)
                elif event.key == pygame.K_DOWN:
                    scroll = min(max_scroll, scroll + 1)
                elif event.key == pygame.K_PAGEUP:
                    scroll = max(0, scroll - visible_lines)
                elif event.key == pygame.K_PAGEDOWN:
                    scroll = min(max_scroll, scroll + visible_lines)

        screen.fill((20, 27, 35))
        screen.blit(
            title_font.render("Final Metaheuristic Scores", True, (255, 255, 255)),
            (40, 30),
        )
        screen.blit(
            hint_font.render(
                "Scroll or use Up/Down and Page Up/Down. Press Enter/Esc or close this window to exit.",
                True,
                (180, 194, 205),
            ),
            (42, 75),
        )
        for index, line in enumerate(lines[scroll : scroll + visible_lines]):
            rendered = body_font.render(line, True, (225, 233, 239))
            screen.blit(rendered, (42, content_top + index * line_height))
        pygame.display.flip()
        clock.tick(30)


def run_network_viewer(
    simulator,
    controller="spillback",
    policy=None,
    live_metaheuristics=False,
    training_data_path=None,
    training_lookback=12,
    training_budget=8,
    training_seeds=1,
    background_demand=False,
    fresh_online_learner=False,
    continue_fresh_online_learner=False,
    preview_image=None,
):
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Multi-Intersection Traffic Network")
    clock = pygame.time.Clock()
    preview_path = Path(preview_image) if preview_image else None
    preview_frame_count = 0
    if preview_path is not None:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
    car_designs = []
    if CAR_DESIGN_DIR.is_dir():
        for image_path in sorted(CAR_DESIGN_DIR.iterdir()):
            if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            try:
                source_image = pygame.image.load(str(image_path)).convert_alpha()
                scale = min(16 / source_image.get_width(), 38 / source_image.get_height())
                image_size = (
                    max(1, round(source_image.get_width() * scale)),
                    max(1, round(source_image.get_height() * scale)),
                )
                name_parts = image_path.stem.replace("_", " ").replace("-", " ").split()
                if len(name_parts) > 1:
                    abbreviation = "".join(part[0] for part in name_parts[:3]).upper()
                else:
                    abbreviation = name_parts[0][:3].upper()
                car_designs.append(
                    {
                        "name": image_path.stem,
                        "abbreviation": abbreviation or "CAR",
                        "image": pygame.transform.smoothscale(source_image, image_size),
                    }
                )
            except (OSError, pygame.error):
                continue
    design_random = random.Random()
    vehicle_designs = {}
    title_font = pygame.font.SysFont("segoeui", 24, bold=True)
    font = pygame.font.SysFont("segoeui", 16)
    small_font = pygame.font.SysFont("segoeui", 13)
    vehicle_tag_font = pygame.font.SysFont("segoeui", 9, bold=True)
    logger = NetworkCsvLogger(LOG_PATH)
    detour_store = VehicleDetourCsvStore(DETOUR_REPORT_PATH)
    use_fresh_checkpoint = (
        fresh_online_learner or continue_fresh_online_learner
    )
    learner = OnlineQueueLearner(
        Path(__file__).resolve().parents[1]
        / "models_saved"
        / (
            "interactive_network_queue_sgd_fresh.joblib"
            if use_fresh_checkpoint
            else "interactive_network_queue_sgd.joblib"
        ),
        load_existing=continue_fresh_online_learner
        or not fresh_online_learner,
    )
    learner.start_new_run()
    learning_activity = deque(
        [
            "Saved learner reset for stable retraining; run history retained."
            if learner.checkpoint_reset_reason
            else "Waiting for the first simulation step."
        ],
        maxlen=4,
    )
    shown_model_notice = learner.checkpoint_reset_reason
    model_save_error = None
    simulator.reset()
    metaheuristic_monitor = None
    if live_metaheuristics:
        from simulation.live_metaheuristic_dashboard import LiveMetaheuristicMonitor

        metaheuristic_monitor = LiveMetaheuristicMonitor(
            training_data_path,
            training_lookback,
            training_budget,
            training_seeds,
        )

    running = True
    paused = True
    manual_mode = not background_demand
    accident_mode = False
    persistent_incident_mode = False
    elapsed_step = 0
    progress = 0.0
    selected_vehicle_id = None
    vehicle_hitboxes = []
    route_origin = simulator.cfg.nodes[0]
    route_destination = simulator.cfg.nodes[-1]
    if route_origin == route_destination:
        route_destination = simulator.cfg.nodes[1]
    if simulator.cfg.selected_route:
        route_origin = simulator.cfg.selected_route[0]
        route_destination = simulator.cfg.selected_route[-1]
    camera_offset = (0.0, 0.0)
    zoom = 1.0
    saved_detour_count = 0
    detour_report_open = False
    detour_report_scroll = 0
    detour_report_button = None
    run_history_open = False
    run_history_scroll = 0
    run_history_button = None
    detour_modal_rect = pygame.Rect(100, 65, WINDOW_WIDTH - 200, WINDOW_HEIGHT - 130)
    detour_up_button = pygame.Rect(WINDOW_WIDTH - 255, 78, 40, 28)
    detour_down_button = pygame.Rect(WINDOW_WIDTH - 208, 78, 48, 28)
    detour_close_button = pygame.Rect(WINDOW_WIDTH - 150, 78, 28, 28)
    location_dialog_open = False
    location_focus = "start"
    location_select_all = True
    location_start_text = simulator.cfg.start_location or ""
    location_end_text = simulator.cfg.end_location or ""
    location_error = ""
    location_suggestions = []
    location_suggestion_rects = []
    autocomplete_executor = ThreadPoolExecutor(max_workers=1)
    autocomplete_future = None
    autocomplete_future_query = None
    autocomplete_query = ""
    autocomplete_focus = "start"
    autocomplete_due = None
    location_edit_button = pygame.Rect(
        WINDOW_WIDTH - 98, PANEL_TOP + 20, 74, 28
    )
    location_dialog_rect = pygame.Rect(
        (WINDOW_WIDTH - 570) // 2,
        (WINDOW_HEIGHT - 390) // 2,
        570,
        390,
    )
    location_start_field = pygame.Rect(
        location_dialog_rect.x + 28, location_dialog_rect.y + 94, 514, 36
    )
    location_end_field = pygame.Rect(
        location_dialog_rect.x + 28, location_dialog_rect.y + 164, 514, 36
    )
    location_apply_button = pygame.Rect(
        location_dialog_rect.right - 178, location_dialog_rect.bottom - 50, 150, 32
    )
    location_cancel_button = pygame.Rect(
        location_dialog_rect.right - 264, location_dialog_rect.bottom - 50, 76, 32
    )
    map_zoom_in_button = pygame.Rect(PANEL_X - 148, 14, 36, 34)
    map_zoom_out_button = pygame.Rect(PANEL_X - 106, 14, 36, 34)
    map_fit_button = pygame.Rect(PANEL_X - 64, 14, 52, 34)
    camera_dragging = False

    map_coordinates = {}
    screen_space_map = _uses_fixed_default_layout(simulator.cfg)
    compact_grid_layout = (
        len(simulator.cfg.nodes) > 4
        and not simulator.cfg.road_geometries
        and simulator.cfg.street_data_source is None
    )
    map_min_x = map_max_x = map_min_y = map_max_y = 0.0
    map_span_x = map_span_y = 1.0

    def update_map_coordinates():
        nonlocal map_coordinates, map_min_x, map_max_x, map_min_y, map_max_y
        nonlocal map_span_x, map_span_y
        map_coordinates = (
            DEFAULT_NODE_POSITIONS
            if screen_space_map
            else simulator.coordinates or DEFAULT_NODE_POSITIONS
        )
        if simulator.cfg.road_geometries:
            map_points = [
                point
                for geometry in simulator.cfg.road_geometries
                for point in geometry
            ]
        else:
            map_points = list(map_coordinates.values())
        map_xs = [x for x, _ in map_points]
        map_ys = [y for _, y in map_points]
        map_min_x, map_max_x = min(map_xs), max(map_xs)
        map_min_y, map_max_y = min(map_ys), max(map_ys)
        map_span_x = max(map_max_x - map_min_x, 1.0)
        map_span_y = max(map_max_y - map_min_y, 1.0)

    update_map_coordinates()

    def project_map_point(point):
        x, y = point
        if simulator.cfg.road_geometries:
            fit_scale = min(
                (PANEL_X - 60) / map_span_x,
                (MAP_HEIGHT - 60) / map_span_y,
            )
            scale = fit_scale * zoom
            center_x = (map_min_x + map_max_x) / 2
            center_y = (map_min_y + map_max_y) / 2
            return (
                PANEL_X / 2 + (x - center_x) * scale + camera_offset[0],
                MAP_HEIGHT / 2 - (y - center_y) * scale + camera_offset[1],
            )

        if compact_grid_layout:
            scale = min(
                (PANEL_X - 200) / map_span_x,
                (MAP_HEIGHT - 260) / map_span_y,
            ) * zoom
            return (
                PANEL_X / 2
                - map_span_x * scale / 2
                + (x - map_min_x) * scale
                + camera_offset[0],
                MAP_HEIGHT / 2
                - map_span_y * scale / 2
                + (map_max_y - y) * scale
                + camera_offset[1],
            )

        scale = min(
            (PANEL_X - 140) / map_span_x,
            (MAP_HEIGHT - 180) / map_span_y,
        ) * zoom
        y_offset = (
            y - map_min_y if screen_space_map else map_max_y - y
        )
        x_origin = (
            (PANEL_X - map_span_x * scale) / 2
            if WEB_LAYOUT
            else 80
        )
        return (
            (x - map_min_x) * scale + x_origin + camera_offset[0],
            y_offset * scale + 80 + camera_offset[1],
        )

    def get_node_positions():
        return {
            node: project_map_point(point)
            for node, point in map_coordinates.items()
        }

    def label(value, position, color=(230, 237, 243), font_obj=font):
        screen.blit(font_obj.render(str(value), True, color), position)

    def adjust_zoom(factor, anchor):
        nonlocal camera_offset, zoom
        previous_zoom = zoom
        minimum_zoom = 0.75 if simulator.cfg.road_geometries else 0.5
        zoom = max(minimum_zoom, min(4.0, zoom * factor))
        zoom_ratio = zoom / previous_zoom
        anchor_origin = (
            (PANEL_X / 2, MAP_HEIGHT / 2)
            if simulator.cfg.road_geometries
            else (0, 0)
        )
        relative_anchor = (
            anchor[0] - anchor_origin[0],
            anchor[1] - anchor_origin[1],
        )
        camera_offset = tuple(
            relative_anchor[index]
            + (camera_offset[index] - relative_anchor[index]) * zoom_ratio
            for index in range(2)
        )

    def is_map_point(position):
        return (
            position[0] < PANEL_X
            and (not WEB_LAYOUT or position[1] < MAP_HEIGHT)
        )

    def reset_map_view():
        nonlocal camera_offset, zoom
        camera_offset = (0.0, 0.0)
        zoom = 1.0

    def save_new_detour_reports():
        nonlocal saved_detour_count
        reports = simulator.vehicle_reports
        if saved_detour_count > len(reports):
            saved_detour_count = 0
        for report in reports[saved_detour_count:]:
            saved_report = dict(report)
            saved_report["display_id"] = get_vehicle_identifier(report["vehicle_id"])
            stored_report = detour_store.append(saved_report, logger.run_id)
            print(
                f"[CAR DETOUR] Step {stored_report['step']}: "
                f"Car {stored_report['vehicle_id']} rerouted around "
                f"{stored_report['blocked_road']}: {stored_report['path']}",
                flush=True,
            )
        saved_detour_count = len(reports)

    def advance():
        nonlocal model_save_error, shown_model_notice
        before_features = network_features()
        previous_queue = simulator.result(controller).total_queue
        previous_congestion = simulator.peak_local_queue_occupancy()
        queue_capacity = sum(lane.capacity for lane in simulator.queues.values())
        predicted_next_queue = learner.predict(
            before_features,
            queue_capacity,
            previous_queue=previous_queue,
            previous_congestion=previous_congestion,
        )
        if controller == "ppo":
            if policy is None:
                raise ValueError("The PPO network viewer requires a trained policy.")
            action, _ = policy.predict(simulator.get_observation(), deterministic=True)
            simulator.step("ppo", actions=action, spawn_traffic=not manual_mode)
        else:
            simulator.step(controller, spawn_traffic=not manual_mode)
        if metaheuristic_monitor is not None:
            metaheuristic_monitor.publish(
                simulator.tick,
                simulator.result(controller).total_queue,
                sum(lane.capacity for lane in simulator.queues.values()),
                simulator.peak_local_queue_occupancy(),
            )
        save_new_detour_reports()
        observed_queue = simulator.result(controller).total_queue
        save_due = (learner.samples_seen + 1) % learner.SAVE_INTERVAL == 0
        try:
            learner.observe(
                before_features,
                observed_queue,
                queue_capacity,
                congestion_target=simulator.peak_local_queue_occupancy(),
                previous_queue=previous_queue,
                previous_congestion=previous_congestion,
            )
        except OSError as error:
            model_save_error = (
                f"Could not save learner checkpoint: {error}. "
                "Check file permissions or whether another program has locked it."
            )
        else:
            if save_due:
                model_save_error = None
        if learner.checkpoint_reset_reason != shown_model_notice:
            shown_model_notice = learner.checkpoint_reset_reason
            learning_activity.append(
                "Learner reset after unstable parameters; warm-up restarted."
            )
        if predicted_next_queue is None:
            learning_activity.append(
                f"Step {simulator.tick}: queue learner warming up "
                f"({learner.samples_seen}/{learner.WARMUP_SAMPLES})."
            )
        else:
            absolute_error = abs(predicted_next_queue - observed_queue)
            learning_activity.append(
                f"Step {simulator.tick}: forecast {predicted_next_queue:.1f}, "
                f"observed {observed_queue}; miss {absolute_error:.1f} vehicles."
            )
        logger.log_step(simulator, controller)

    def network_features():
        queue_capacity = sum(lane.capacity for lane in simulator.queues.values())
        queue_features = [
            len(lane) / max(1, lane.capacity)
            for lane in simulator.queues.values()
        ]
        forecast = sum(simulator.current_forecast.values())
        forecast_scale = max(1.0, simulator.cfg.arrivals_per_step * len(simulator.cfg.nodes))
        return queue_features + [
            min(1.0, simulator.cfg.arrivals_per_step / 20.0),
            min(2.0, forecast / forecast_scale),
            sum(phase == "NS" for phase in simulator.signals.values()) / len(simulator.cfg.nodes),
            sum(simulator.remaining_green.values()) / (
                len(simulator.cfg.nodes) * max(1, simulator.cfg.max_green_steps)
            ),
            len(simulator.incidents) / max(1, len(simulator.cfg.edges) * 2),
        ]

    def get_vehicle_design(vehicle_id):
        if vehicle_id not in vehicle_designs:
            vehicle_designs[vehicle_id] = design_random.choice(car_designs) if car_designs else None
        return vehicle_designs[vehicle_id]

    def get_vehicle_identifier(vehicle_id):
        design = get_vehicle_design(vehicle_id)
        abbreviation = design["abbreviation"] if design is not None else "CAR"
        return f"{abbreviation}-{vehicle_id:04d}"

    def draw_car(position, color, horizontal, vehicle_id=None, reversing=False):
        px, py = position
        design = get_vehicle_design(vehicle_id) if vehicle_id is not None else None
        if design is not None:
            car_image = design["image"]
            angle = (-90 if horizontal else 0) + (180 if reversing else 0)
            image = pygame.transform.rotate(car_image, angle) if angle else car_image
            screen.blit(image, image.get_rect(center=(px, py)))
            return
        width, height = (24, 15) if horizontal else (15, 24)
        body = pygame.Rect(px - width // 2, py - height // 2, width, height)
        pygame.draw.rect(screen, color, body, border_radius=5)
        pygame.draw.rect(screen, (229, 239, 242), body, width=1, border_radius=5)
        if horizontal:
            window = pygame.Rect(px - 5, py - 4, 10, 8)
        else:
            window = pygame.Rect(px - 4, py - 5, 8, 10)
        pygame.draw.rect(screen, (183, 221, 229), window, border_radius=2)

    def vehicle_trip_details(vehicle, lane_key):
        current_node = lane_key[1]
        travel_steps = (
            simulator.cfg.approach_travel_steps
            if lane_key[0].startswith("EXT-")
            else simulator.cfg.edge_travel_steps
        )
        elapsed = max(
            0.0,
            simulator.tick - vehicle.edge_entry_step + progress,
        )
        remaining_steps = max(0.0, travel_steps - elapsed)
        if vehicle.destination is None:
            return {
                "path": (),
                "distance_m": None,
                "sections": 0,
                "eta_steps": None,
                "detour": False,
                "blocked": True,
            }

        remaining_distance = 0.0
        current_edge_distance = None
        if not lane_key[0].startswith("EXT-"):
            current_edge_distance = (simulator.cfg.edge_distances_m or {}).get(lane_key)
            if current_edge_distance is not None:
                remaining_distance = current_edge_distance * min(
                    1.0, remaining_steps / max(1, travel_steps)
                )

        if vehicle.destination == current_node:
            planned_path, route_steps = (current_node,), 0.0
        else:
            options = recommend_routes(simulator, current_node, vehicle.destination)
            if options:
                planned_path, route_steps = options[0]
            else:
                planned_path, route_steps = (), None

        distance_map = simulator.cfg.edge_distances_m or {}
        future_edges = tuple(zip(planned_path, planned_path[1:]))
        distance_known = all(edge in distance_map for edge in future_edges)
        if distance_known:
            remaining_distance += sum(distance_map[edge] for edge in future_edges)
        distance_available = distance_known and (
            current_edge_distance is not None or lane_key[0].startswith("EXT-")
        )

        route_position = vehicle.route_index
        actual_path = tuple(vehicle.route[route_position:])
        detour = bool(planned_path and actual_path and planned_path != actual_path)
        eta_steps = None if route_steps is None else remaining_steps + route_steps
        return {
            "path": planned_path or actual_path,
            "distance_m": remaining_distance if distance_available else None,
            "sections": len(future_edges) + (
                1 if not lane_key[0].startswith("EXT-") and remaining_steps > 0 else 0
            ),
            "eta_steps": eta_steps,
            "detour": detour,
            "blocked": route_steps is None,
        }

    def draw_vehicle_details():
        selected = next(
            (
                (vehicle, lane_key, position)
                for vehicle, lane_key, position in vehicle_hitboxes
                if vehicle.vehicle_id == selected_vehicle_id
            ),
            None,
        )
        if selected is None:
            return

        vehicle, lane_key, _ = selected
        details = vehicle_trip_details(vehicle, lane_key)
        card = pygame.Rect(20, MAP_HEIGHT - 116, PANEL_X - 40, 96)
        pygame.draw.rect(screen, (17, 28, 35), card, border_radius=9)
        pygame.draw.rect(screen, (255, 208, 99), card, width=2, border_radius=9)
        label(
            f"{get_vehicle_identifier(vehicle.vehicle_id)}  "
            f"{vehicle.origin or vehicle.route[0]} to {vehicle.destination}",
            (card.x + 13, card.y + 9),
            (255, 222, 146),
            small_font,
        )
        path_text = " - ".join(details["path"]) if details["path"] else "No open route"
        if details["distance_m"] is not None:
            distance_text = f"{details['distance_m'] / 1000:.2f} km"
        else:
            distance_text = f"{details['sections']} road sections (schematic)"
        if details["blocked"]:
            eta_text = "ETA unavailable: no open route"
        else:
            eta_seconds = details["eta_steps"]
            eta_text = (
                f"{steps_to_minutes(eta_seconds):.1f} min"
                if eta_seconds >= 60
                else f"{eta_seconds:.0f} sec"
            )
        if details["detour"]:
            eta_text += " | crash detour"
        label(
            f"Route: {textwrap.shorten(path_text, width=66)}",
            (card.x + 13, card.y + 32),
            (229, 237, 240),
            small_font,
        )
        label(
            f"Remaining distance: {distance_text}    Live estimated time: {eta_text}",
            (card.x + 13, card.y + 56),
            (180, 221, 203),
            small_font,
        )
        label(
            "Estimate updates with traffic, signals, and crash closures.",
            (card.x + 13, card.y + 76),
            (164, 184, 190),
            vehicle_tag_font,
        )

    def draw_model_save_warning():
        if model_save_error is None:
            return
        warning = pygame.Rect(20, 140, PANEL_X - 40, 34)
        pygame.draw.rect(screen, (83, 37, 31), warning, border_radius=5)
        pygame.draw.rect(screen, (238, 112, 86), warning, width=1, border_radius=5)
        warning_text = textwrap.shorten(
            model_save_error,
            width=91,
            placeholder="...",
        )
        label(
            warning_text,
            (warning.x + 9, warning.y + 10),
            (255, 224, 216),
            vehicle_tag_font,
        )

    def get_trip_location_labels():
        start_label = simulator.cfg.start_location
        end_label = simulator.cfg.end_location
        if not simulator.cfg.selected_route or route_origin != simulator.cfg.selected_route[0]:
            start_label = route_origin
        if not simulator.cfg.selected_route or route_destination != simulator.cfg.selected_route[-1]:
            end_label = route_destination
        return start_label or route_origin, end_label or route_destination

    def open_location_dialog():
        nonlocal location_dialog_open, location_focus, location_select_all, location_error
        location_dialog_open = True
        location_focus = "start"
        location_select_all = True
        location_error = ""
        pygame.key.start_text_input()

    def active_location_text():
        return location_start_text if location_focus == "start" else location_end_text

    def schedule_location_suggestions():
        nonlocal location_suggestions, location_suggestion_rects, location_error
        nonlocal autocomplete_query, autocomplete_focus, autocomplete_due
        location_error = ""
        location_suggestions = []
        location_suggestion_rects = []
        autocomplete_query = active_location_text().strip()
        autocomplete_focus = location_focus
        if len(autocomplete_query) < 3:
            autocomplete_due = None
        else:
            autocomplete_due = time.monotonic() + 0.4

    def close_location_dialog():
        nonlocal location_dialog_open, location_suggestions, location_suggestion_rects
        nonlocal autocomplete_due
        location_dialog_open = False
        location_suggestions = []
        location_suggestion_rects = []
        autocomplete_due = None
        pygame.key.stop_text_input()

    def submit_location_route():
        nonlocal simulator, route_origin, route_destination
        nonlocal location_error, saved_detour_count, elapsed_step
        if not location_start_text.strip() or not location_end_text.strip():
            location_error = "Enter both a start and a finish location."
            return False
        try:
            from simulation.city_network import load_city_route_network
            from simulation.network_simulator import NetworkTrafficSimulator

            old_config = simulator.cfg
            new_config = load_city_route_network(
                location_start_text.strip(),
                location_end_text.strip(),
                seed=old_config.seed,
                steps=old_config.steps,
                arrivals_per_step=old_config.arrivals_per_step,
                lane_capacity=old_config.lane_capacity,
                road_capacity=old_config.road_capacity,
                min_green_steps=old_config.min_green_steps,
                max_green_steps=old_config.max_green_steps,
                clearance_steps=old_config.clearance_steps,
                emergency_probability=old_config.emergency_probability,
                demand_multiplier=old_config.demand_multiplier,
                sensor_noise=old_config.sensor_noise,
                missing_sensor_probability=old_config.missing_sensor_probability,
                forecast_observation=old_config.forecast_observation,
                incident_capacity_factor=old_config.incident_capacity_factor,
                history_window=old_config.history_window,
                edge_travel_steps=old_config.edge_travel_steps,
                approach_travel_steps=old_config.approach_travel_steps,
            )
            simulator = NetworkTrafficSimulator(
                new_config,
                simulator.forecaster,
                simulator.sensor_profile,
                simulator.lane_forecaster,
                simulator.route_queue_forecaster,
                simulator.forecast_router,
                simulator.reference_lane_forecaster,
                simulator.decision_trace,
            )
            if metaheuristic_monitor is not None:
                metaheuristic_monitor.reset_run()
        except Exception as error:
            location_error = str(error)
            return False

        route_origin = simulator.cfg.selected_route[0]
        route_destination = simulator.cfg.selected_route[-1]
        update_map_coordinates()
        reset_map_view()
        saved_detour_count = 0
        elapsed_step = 0
        logger.start_new_run()
        close_location_dialog()
        return True

    def draw_roads(best_route):
        nonlocal vehicle_hitboxes
        vehicle_hitboxes = []
        positions = get_node_positions()
        screen.fill((31, 45, 49))
        city_map = bool(simulator.cfg.road_geometries)
        road_width = 48 if compact_grid_layout else 78
        map_background = (220, 225, 216) if city_map else (49, 104, 75)
        pygame.draw.rect(screen, map_background, (0, 0, PANEL_X, MAP_HEIGHT))
        if simulator.cfg.road_geometries:
            for geometry in simulator.cfg.road_geometries:
                points = [project_map_point(point) for point in geometry]
                if len(points) > 1:
                    pygame.draw.lines(screen, (250, 250, 244), False, points, 7)
                    pygame.draw.lines(screen, (111, 119, 116), False, points, 3)
            for source, destination in simulator.cfg.edges:
                geometry = (simulator.cfg.simulation_road_geometries or {}).get(
                    (source, destination)
                )
                points = (
                    [project_map_point(point) for point in geometry]
                    if geometry
                    else [positions[source], positions[destination]]
                )
                pygame.draw.lines(screen, (250, 250, 244), False, points, 9)
                pygame.draw.lines(screen, (79, 91, 89), False, points, 5)
        else:
            for source, destination in simulator.cfg.edges:
                start, end = positions[source], positions[destination]
                pygame.draw.line(screen, (67, 72, 77), start, end, road_width)
                pygame.draw.line(screen, (194, 194, 177), start, end, 2)
                middle = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
                pygame.draw.circle(screen, (222, 190, 91), middle, 5)

        if best_route:
            selected_city_route = (
                simulator.cfg.selected_route_geometry
                if tuple(best_route) == tuple(simulator.cfg.selected_route)
                else ()
            )
            if selected_city_route:
                pygame.draw.lines(
                    screen,
                    (248, 250, 240),
                    False,
                    [project_map_point(point) for point in selected_city_route],
                    13,
                )
                pygame.draw.lines(
                    screen,
                    (20, 145, 105),
                    False,
                    [project_map_point(point) for point in selected_city_route],
                    8,
                )
            else:
                for source, destination in zip(best_route, best_route[1:]):
                    geometry = (simulator.cfg.simulation_road_geometries or {}).get(
                        (source, destination)
                    )
                    points = (
                        [project_map_point(point) for point in geometry]
                        if geometry
                        else [positions[source], positions[destination]]
                    )
                    pygame.draw.lines(screen, (81, 202, 146), False, points, 7)

        for source, destination in simulator.cfg.edges:
            incident_remaining = simulator.incidents.get((source, destination), 0)
            if incident_remaining in (0, False):
                continue
            geometry = (simulator.cfg.simulation_road_geometries or {}).get(
                (source, destination)
            )
            points = (
                [project_map_point(point) for point in geometry]
                if geometry
                else [positions[source], positions[destination]]
            )
            start, end = points[0], points[-1]
            middle = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
            pygame.draw.lines(screen, (189, 62, 50), False, points, 16)
            pygame.draw.lines(screen, (248, 188, 79), False, points, 3)
            draw_car((middle[0] - 12, middle[1]), (239, 91, 73), start[0] != end[0])
            draw_car((middle[0] + 12, middle[1]), (242, 132, 76), start[0] != end[0])
            label("!", (middle[0] - 4, middle[1] - 34), (255, 223, 106), title_font)
            label(f"CRASH {simulator.incidents[(source, destination)]}s", (middle[0] - 36, middle[1] + 20), (255, 223, 106), small_font)

        for node in simulator.cfg.nodes:
            x, y = positions[node]
            radius = (
                10
                if simulator.cfg.road_geometries
                else 26 if compact_grid_layout else 52
            )
            pygame.draw.circle(screen, (79, 83, 85), (x, y), radius)
            pygame.draw.circle(screen, (185, 190, 179), (x, y), radius, 2)
            phase = simulator.signals[node]
            if phase == "CLEAR":
                north_south, east_west = (243, 186, 66), (243, 186, 66)
            else:
                north_south = (69, 215, 119) if phase == "NS" else (227, 73, 68)
                east_west = (69, 215, 119) if phase == "EW" else (227, 73, 68)
            light_radius = (
                3
                if simulator.cfg.road_geometries
                else 4 if compact_grid_layout else 7
            )
            light_offset = (
                3
                if simulator.cfg.road_geometries
                else 8 if compact_grid_layout else 12
            )
            pygame.draw.circle(screen, north_south, (x - light_offset, y - light_offset), light_radius)
            pygame.draw.circle(screen, east_west, (x + light_offset, y - light_offset), light_radius)
            if not simulator.cfg.road_geometries:
                label(node, (x - 5, y + 8), (255, 255, 255), font)
                label(
                    f"{phase}  {simulator.clearance_remaining[node] or simulator.remaining_green[node]}",
                    (x - 35, y + (32 if compact_grid_layout else 58)),
                    (240, 240, 225),
                    small_font,
                )

            for key, lane in simulator.queues.items():
                if key[1] != node:
                    continue
                direction = simulator.queue_directions[key]
                if key[0].startswith("EXT-"):
                    source_x, source_y = x, y
                    if direction == "N":
                        source_y -= 122
                    elif direction == "S":
                        source_y += 122
                    elif direction == "W":
                        source_x -= 122
                    else:
                        source_x += 122
                    lane_offset = 0.0
                else:
                    source_x, source_y = positions[key[0]]
                    forward = pygame.Vector2(x - source_x, y - source_y)
                    if forward.length_squared():
                        perpendicular = pygame.Vector2(-forward.y, forward.x).normalize()
                        lane_offset = (
                            14 if key[0] < key[1] else -14
                        ) if compact_grid_layout else (
                            18 if key[0] < key[1] else -18
                        )
                        source_x += perpendicular.x * lane_offset
                        source_y += perpendicular.y * lane_offset
                        x_target = x + perpendicular.x * lane_offset
                        y_target = y + perpendicular.y * lane_offset
                    else:
                        x_target, y_target = x, y
                if key[0].startswith("EXT-"):
                    x_target, y_target = x, y
                segment_length = pygame.Vector2(
                    x_target - source_x,
                    y_target - source_y,
                ).length()
                travel_steps = simulator.cfg.approach_travel_steps if key[0].startswith("EXT-") else simulator.cfg.edge_travel_steps
                node_radius = radius
                min_ratio = (
                    0.05
                    if key[0].startswith("EXT-")
                    else min(0.45, (node_radius + 10) / max(1, segment_length))
                )
                max_ratio = max(
                    min_ratio,
                    1 - (node_radius + 10) / max(1, segment_length),
                )
                visible_count = _visible_queue_vehicle_count(
                    segment_length,
                    len(lane.queue),
                    node_radius,
                    key[0].startswith("EXT-"),
                )
                drawn_count = 0
                for index, vehicle in enumerate(list(lane.queue)[:visible_count]):
                    movement_progress = min(
                        1.0,
                        (simulator.tick - vehicle.edge_entry_step + progress)
                        / travel_steps,
                    )
                    if vehicle.turning_back:
                        turnaround_elapsed = max(
                            0.0,
                            simulator.tick
                            - vehicle.turnaround_start_step
                            + progress,
                        )
                        ratio = vehicle.turnaround_start_progress * max(
                            0.0,
                            1.0
                            - turnaround_elapsed
                            / max(1, vehicle.turnaround_duration_steps),
                        )
                    else:
                        ratio = movement_progress
                    ratio = min(
                        ratio,
                        max_ratio - index * 36 / max(1, segment_length),
                    )
                    if ratio < min_ratio:
                        continue
                    if (
                        not key[0].startswith("EXT-")
                        and not vehicle.turning_back
                        and simulator.incidents.get(key, 0) not in (0, False)
                        and movement_progress < 0.5
                    ):
                        ratio = min(ratio, 0.4)
                    px = int(source_x + (x_target - source_x) * ratio)
                    py = int(source_y + (y_target - source_y) * ratio)
                    color = (239, 91, 73) if vehicle.emergency else (72, 166, 235)
                    horizontal = abs(source_x - x_target) >= abs(source_y - y_target)
                    draw_car(
                        (px, py),
                        color,
                        horizontal,
                        vehicle.vehicle_id,
                        reversing=vehicle.turning_back,
                    )
                    if vehicle.vehicle_id == selected_vehicle_id:
                        pygame.draw.circle(
                            screen,
                            (255, 218, 112),
                            (px, py),
                            17,
                            2,
                        )
                    vehicle_hitboxes.append(
                        (vehicle, key, (px, py))
                    )
                    route_position = vehicle.route_index
                    remaining_route = tuple(vehicle.route[route_position:])
                    if (
                        not key[0].startswith("EXT-")
                        and not vehicle.turning_back
                    ):
                        remaining_route = (key[0],) + remaining_route
                    route_label = ">".join(remaining_route)
                    if route_label:
                        route_label = textwrap.shorten(
                            route_label,
                            width=15,
                            placeholder="...",
                        )
                        label_color = (
                            (111, 224, 148)
                            if vehicle.detour_history
                            else (181, 190, 193)
                        )
                        tag = vehicle_tag_font.render(
                            route_label,
                            True,
                            label_color,
                        )
                        tag_rect = tag.get_rect(
                            midbottom=(px, py - 10)
                        ).inflate(6, 3)
                        pygame.draw.rect(
                            screen,
                            (27, 40, 43),
                            tag_rect,
                            border_radius=4,
                        )
                        screen.blit(
                            tag,
                            tag.get_rect(center=tag_rect.center),
                        )
                    drawn_count += 1

                hidden_count = len(lane.queue) - drawn_count
                if hidden_count > 0:
                    badge_x = int(
                        source_x + (x_target - source_x) * min_ratio
                    )
                    badge_y = int(
                        source_y + (y_target - source_y) * min_ratio
                    )
                    badge = small_font.render(
                        f"+{hidden_count}",
                        True,
                        (250, 247, 221),
                    )
                    badge_rect = badge.get_rect(
                        center=(badge_x + 15, badge_y + 15)
                    ).inflate(8, 4)
                    pygame.draw.rect(
                        screen,
                        (25, 43, 48),
                        badge_rect,
                        border_radius=5,
                    )
                    screen.blit(badge, badge.get_rect(center=badge_rect.center))

    def draw_map_controls():
        for button, title in (
            (map_zoom_in_button, "+"),
            (map_zoom_out_button, "-"),
            (map_fit_button, "FIT"),
        ):
            pygame.draw.rect(screen, (248, 249, 244), button, border_radius=4)
            pygame.draw.rect(screen, (86, 101, 96), button, width=1, border_radius=4)
            text_surface = small_font.render(title, True, (38, 54, 50))
            screen.blit(text_surface, text_surface.get_rect(center=button.center))

    def draw_bubble(route_options):
        bubble = pygame.Rect(20, 20, 590, 96)
        pygame.draw.rect(screen, (24, 38, 39), bubble.move(0, 4), border_radius=14)
        pygame.draw.rect(screen, (250, 247, 221), bubble, border_radius=14)
        pygame.draw.rect(screen, (40, 70, 66), bubble, width=2, border_radius=14)
        pygame.draw.polygon(screen, (250, 247, 221), [(54, 116), (74, 116), (59, 132)])
        pygame.draw.circle(screen, (112, 194, 157), (48, 53), 17)
        pygame.draw.circle(screen, (36, 73, 66), (42, 50), 2)
        pygame.draw.circle(screen, (36, 73, 66), (54, 50), 2)
        pygame.draw.arc(screen, (36, 73, 66), (41, 51, 14, 12), 3.4, 5.9, 2)

        if accident_mode:
            if persistent_incident_mode:
                message = "Persistent crash mode is on. Click a road to block it until you clear it with C."
            else:
                message = "Crash mode is on. Click a road to block it for 120 seconds; cars will queue behind the closure."
        elif manual_mode:
            start_label, end_label = get_trip_location_labels()
            message = f"Manual traffic: press V to release one car from {start_label} to {end_label}. Cars obey signals and wait at red."
        elif simulator.last_incident_blocked:
            message = f"Crash blockage! {simulator.last_incident_blocked} car(s) could not pass this step. Expect a queue behind the wreck."
        elif not route_options:
            message = f"Choose two different intersections for a trip from {route_origin} to {route_destination}."
        elif len(route_options) == 1:
            path, steps = route_options[0]
            message = f"Only one open path: {' - '.join(path)}. I estimate {steps_to_minutes(steps):.1f} min right now."
        else:
            best_path, best_steps = route_options[0]
            slow_path, slow_steps = route_options[-1]
            savings = steps_to_minutes(slow_steps - best_steps)
            if savings >= 0.1:
                message = (
                    f"Try {' - '.join(best_path)} to dodge the queue. About "
                    f"{steps_to_minutes(best_steps):.1f} min, vs "
                    f"{steps_to_minutes(slow_steps):.1f} min on {' - '.join(slow_path)}."
                )
            else:
                message = (
                    f"No clear shortcut right now. {' - '.join(best_path)} is about "
                    f"{steps_to_minutes(best_steps):.1f} min; I’ll keep watching!"
                )

        latest_detour = (
            simulator.vehicle_reports[-1] if simulator.vehicle_reports else None
        )
        message_lines = textwrap.wrap(message, width=59)
        if latest_detour:
            message_lines = message_lines[:2]
        label("ROAD BUDDY", (77, 34), (43, 91, 78), small_font)
        for line_index, line in enumerate(message_lines[:3]):
            label(line, (77, 55 + line_index * 17), (36, 56, 53), small_font)
        if latest_detour:
            display_id = get_vehicle_identifier(latest_detour["vehicle_id"])
            path = " - ".join(latest_detour["path"])
            detour_line = textwrap.shorten(
                f"LATEST DETOUR: Car {display_id} via {path}",
                width=68,
                placeholder="...",
            )
            label(detour_line, (77, 89), (163, 105, 26), small_font)

    def draw_panel(route_options, search_metrics):
        nonlocal detour_report_button, run_history_button, screen
        target_screen = screen
        if WEB_LAYOUT:
            screen = target_screen.subsurface(
                pygame.Rect(0, PANEL_TOP, WINDOW_WIDTH, PANEL_HEIGHT)
            )
        panel_x = 0 if WEB_LAYOUT else PANEL_X
        panel_width = WINDOW_WIDTH if WEB_LAYOUT else WINDOW_WIDTH - PANEL_X
        panel_height = PANEL_HEIGHT
        edit_trip_button = (
            location_edit_button.move(0, -PANEL_TOP)
            if WEB_LAYOUT
            else location_edit_button
        )
        pygame.draw.rect(
            screen,
            (20, 28, 36),
            (panel_x, 0, panel_width, panel_height),
        )
        label("Network Traffic Lab", (panel_x + 24, 22), (255, 255, 255), title_font)
        pygame.draw.rect(screen, (39, 76, 69), edit_trip_button, border_radius=4)
        pygame.draw.rect(screen, (104, 226, 147), edit_trip_button, width=1, border_radius=4)
        label("EDIT TRIP", (edit_trip_button.x + 6, edit_trip_button.y + 7), (235, 246, 239), small_font)
        result = simulator.result(controller)
        rows = [
            ("Controller", controller.replace("_", " ").title()),
            ("Step", simulator.tick),
            ("Vehicles served", result.throughput),
            ("Vehicles waiting", result.total_queue),
            ("Completed trips", result.completed_trips),
            ("Average wait", f"{result.average_wait:.1f} s"),
            ("Average travel", f"{result.average_travel_time:.1f} s"),
            ("Accident blocked", result.incident_blocked),
            ("Background arrivals", "OFF" if manual_mode else "ON"),
            ("Mean arrivals / step", f"{simulator.cfg.arrivals_per_step:.1f}"),
        ]
        queue_capacity = sum(lane.capacity for lane in simulator.queues.values())
        predicted_queue = learner.predict(
            network_features(),
            queue_capacity,
            previous_queue=result.total_queue,
            previous_congestion=simulator.peak_local_queue_occupancy(),
        )
        congestion_metrics = learner.rolling_congestion_metrics
        if simulator.cfg.baseline_drive_minutes is not None:
            eta_label = (
                "OSRM drive estimate"
                if simulator.cfg.street_data_source == "OSRM route only"
                else "OSM drive estimate"
            )
            rows.append((eta_label, f"{simulator.cfg.baseline_drive_minutes:.1f} min"))
        if simulator.cfg.street_data_source == "OSRM route only":
            rows.append(("Map detail", "Selected route only"))
        y = 62
        for name, value in rows:
            label(name, (panel_x + 24, y), (166, 184, 198), small_font)
            label(value, (panel_x + 186, y), (230, 237, 243), small_font)
            y += 22
        pygame.draw.line(screen, (67, 80, 92), (panel_x + 24, y), (panel_x + panel_width - 24, y), 1)
        y += 10
        label("TRIP ESTIMATES (1 SEC / SIM STEP)", (panel_x + 24, y), (255, 208, 99), small_font)
        y += 21
        start_label, end_label = get_trip_location_labels()
        location_text = textwrap.shorten(
            f"{start_label} to {end_label}", width=38
        )
        label(location_text, (panel_x + 24, y), (195, 207, 216), small_font)
        y += 22
        if route_options:
            for index, (path, steps) in enumerate(route_options[:3]):
                route_color = (104, 226, 147) if index == 0 else (195, 207, 216)
                if simulator.cfg.baseline_drive_minutes is not None:
                    route_text = (
                        f"{len(path) - 1} OSM road sections  "
                        f"Simulation: {steps_to_minutes(steps):.1f} min"
                    )
                else:
                    route_text = f"{' - '.join(path)}   {steps_to_minutes(steps):.1f} min"
                label(
                    route_text,
                    (panel_x + 24, y),
                    route_color,
                    small_font,
                )
                y += 19
        else:
            label("Select two different nodes.", (panel_x + 24, y), (195, 207, 216), small_font)
            y += 19
        y += 5
        pygame.draw.line(screen, (67, 80, 92), (panel_x + 24, y), (panel_x + panel_width - 24, y), 1)
        y += 9
        label("ROUTE SEARCH (last / avg; e=expanded)", (panel_x + 24, y), (255, 208, 99), small_font)
        y += 19
        if search_metrics is None:
            label("Waiting for a route query.", (panel_x + 24, y), (195, 207, 216), small_font)
            y += 17
        else:
            for method in simulator.route_search_benchmark.METHODS:
                values = search_metrics["methods"][method]
                current_us = values["time_us"]
                average_us = search_metrics["average_time_us"][method]
                label(method, (panel_x + 24, y), (225, 233, 239), small_font)
                label(
                    f"{_format_search_time(current_us)} / "
                    f"{_format_search_time(average_us)}",
                    (panel_x + 126, y),
                    (195, 207, 216),
                    small_font,
                )
                label(
                    f"e{values['expanded_nodes']}",
                    (panel_x + panel_width - 54, y),
                    (195, 207, 216),
                    small_font,
                )
                y += 17
            label(
                f"ML training: {search_metrics['training_samples']} samples, "
                f"{search_metrics['training_time_ms']:.3f} ms total",
                (panel_x + 24, y),
                (166, 184, 198),
                small_font,
            )
            y += 18
        route_forecaster = simulator.route_queue_forecaster
        if route_forecaster is not None:
            route_summary = route_forecaster.summary()
            route_mae = route_summary["prequential_mae"]
            persistence_mae = route_summary["persistence_mae"]
            score_text = (
                f"{route_mae:.2f}/{persistence_mae:.2f}"
                if route_mae is not None and persistence_mae is not None
                else "warming up"
            )
            label(
                f"Route MAE candidate/base {score_text}; "
                f"active: {route_summary['routing_predictor']}",
                (panel_x + 24, y),
                (166, 184, 198),
                small_font,
            )
            y += 18
        label(
            "Same live costs; shared edge-cost setup excluded.",
            (panel_x + 24, y),
            (132, 151, 164),
            small_font,
        )
        y += 18
        pygame.draw.line(screen, (67, 80, 92), (panel_x + 24, y), (panel_x + panel_width - 24, y), 1)
        y += 9
        button_width = (panel_width - 56) // 2
        detour_report_button = pygame.Rect(
            panel_x + 24,
            y,
            button_width,
            30,
        )
        run_history_button = pygame.Rect(
            detour_report_button.right + 8,
            y,
            button_width,
            30,
        )
        pygame.draw.rect(screen, (34, 46, 55), detour_report_button, border_radius=4)
        pygame.draw.rect(screen, (67, 80, 92), detour_report_button, width=1, border_radius=4)
        label("CAR DETOURS", (detour_report_button.x + 10, y + 8), (255, 208, 99), small_font)
        pygame.draw.rect(screen, (34, 46, 55), run_history_button, border_radius=4)
        pygame.draw.rect(screen, (67, 80, 92), run_history_button, width=1, border_radius=4)
        label("RUN HISTORY", (run_history_button.x + 10, y + 8), (255, 208, 99), small_font)
        y += 37
        pygame.draw.line(screen, (67, 80, 92), (panel_x + 24, y), (panel_x + panel_width - 24, y), 1)
        y += 9

        learning_box = pygame.Rect(panel_x + 24, y, panel_width - 48, 230)
        pygame.draw.rect(screen, (29, 40, 49), learning_box, border_radius=5)
        pygame.draw.rect(screen, (67, 80, 92), learning_box, width=1, border_radius=5)
        label(
            "LIVE LEARNING + ROUTE ACTIVITY",
            (learning_box.x + 10, learning_box.y + 8),
            (255, 208, 99),
            small_font,
        )

        run_metrics = learner.run_metrics
        queue_prediction = (
            f"{predicted_queue:.1f} vehicles"
            if predicted_queue is not None
            else f"warming up ({learner.samples_seen}/{learner.WARMUP_SAMPLES})"
        )
        if run_metrics is None:
            queue_metric_text = (
                f"Online queue forecast: {queue_prediction}; collecting scores."
            )
        else:
            r2 = f"{run_metrics['r2']:.2f}" if run_metrics["r2"] is not None else "n/a"
            queue_metric_text = (
                f"Queue next {queue_prediction}; active/candidate MAE "
                f"{run_metrics['mae']:.2f}/{run_metrics['candidate_mae']:.2f}; "
                f"{run_metrics['selected_predictor']}; "
                f"n={run_metrics['evaluated_samples']}, R2 {r2}."
            )
        live_lines = textwrap.wrap(queue_metric_text, width=54)
        if run_metrics is not None and run_metrics["baselines"]:
            baselines = run_metrics["baselines"]
            persistence_skill = baselines["mae_skill_vs_persistence"]
            moving_skill = baselines["mae_skill_vs_moving_average"]
            candidate_persistence_skill = baselines[
                "candidate_mae_skill_vs_persistence"
            ]
            candidate_moving_skill = baselines[
                "candidate_mae_skill_vs_moving_average"
            ]
            persistence_text = (
                f"{persistence_skill:+.0%}"
                if persistence_skill is not None
                else "n/a"
            )
            moving_text = (
                f"{moving_skill:+.0%}"
                if moving_skill is not None
                else "n/a"
            )
            candidate_persistence_text = (
                f"{candidate_persistence_skill:+.0%}"
                if candidate_persistence_skill is not None
                else "n/a"
            )
            candidate_moving_text = (
                f"{candidate_moving_skill:+.0%}"
                if candidate_moving_skill is not None
                else "n/a"
            )
            live_lines.extend(
                textwrap.wrap(
                    f"Queue baseline MAE persistence/moving5 "
                    f"{baselines['persistence_mae']:.2f}/"
                    f"{baselines['moving_average_mae']:.2f}; skill "
                    f"active {persistence_text}/{moving_text}, candidate "
                    f"{candidate_persistence_text}/{candidate_moving_text}.",
                    width=54,
                )
            )
        if congestion_metrics is None:
            live_lines.append("Congestion classes: collecting predictions.")
        else:
            confusion_text = " / ".join(
                "/".join(str(value) for value in row)
                for row in congestion_metrics["confusion_matrix"]
            )
            gini = congestion_metrics["high_congestion_gini"]
            gini_text = f"{gini:.2f}" if gini is not None else "n/a"
            candidate_congestion = learner.rolling_candidate_congestion_metrics
            candidate_f1 = (
                f"{candidate_congestion['macro_f1']:.2f}"
                if candidate_congestion is not None
                else "n/a"
            )
            active_congestion_predictor = (
                learner.run_metrics["selected_congestion_predictor"]
                if learner.run_metrics is not None
                else "persistence"
            )
            live_lines.extend(
                textwrap.wrap(
                    f"Congestion {active_congestion_predictor}; F1 "
                    f"active/candidate {congestion_metrics['macro_f1']:.2f}/"
                    f"{candidate_f1}; Gini {gini_text}; CM L/M/H "
                    f"{confusion_text}.",
                    width=54,
                )
            )
        route_forecaster = simulator.route_queue_forecaster
        if route_forecaster is None:
            route_status = "Route queue model unavailable; routes use current queues."
        else:
            route_summary = route_forecaster.summary()
            route_mae = route_summary["prequential_mae"]
            persistence_mae = route_summary["persistence_mae"]
            route_used_mae = route_summary["routing_prequential_mae"]
            candidate_text = f"{route_mae:.2f}" if route_mae is not None else "n/a"
            persistence_text = (
                f"{persistence_mae:.2f}"
                if persistence_mae is not None
                else "n/a"
            )
            used_text = (
                f"{route_used_mae:.2f}" if route_used_mae is not None else "n/a"
            )
            route_status = (
                f"Route MAE candidate/base/used {candidate_text}/"
                f"{persistence_text}/{used_text}; "
                f"{route_summary['routing_predictor']}."
            )
            validation_mae = route_summary["validation_mae"]
            validation_baseline = route_summary["validation_persistence_mae"]
            if validation_mae is not None and validation_baseline is not None:
                live_lines.extend(
                    textwrap.wrap(
                        f"Route validation candidate/base "
                        f"{validation_mae:.2f}/{validation_baseline:.2f}.",
                        width=54,
                    )
                )
        live_lines.extend(textwrap.wrap(route_status, width=54))
        for activity in list(learning_activity)[-2:]:
            live_lines.extend(textwrap.wrap(activity, width=54))

        activity_y = learning_box.y + 28
        for line in live_lines:
            if activity_y + 15 > learning_box.bottom - 5:
                break
            label(
                line,
                (learning_box.x + 10, activity_y),
                (195, 207, 216),
                small_font,
            )
            activity_y += 16
        y += learning_box.height

        pygame.draw.line(screen, (67, 80, 92), (panel_x + 24, y), (panel_x + panel_width - 24, y), 1)
        y += 9
        detour_text = "No road closure active."
        if simulator.incidents:
            detour_routes = recommend_routes(simulator, route_origin, route_destination)
            if detour_routes:
                best_path, best_steps = detour_routes[0]
                detour_text = f"Best detour: {' - '.join(best_path)} | {steps_to_minutes(best_steps):.1f} min"
        label("CRASH DETOUR", (panel_x + 24, y), (255, 208, 99), small_font)
        y += 18
        label(detour_text, (panel_x + 24, y), (195, 207, 216), small_font)
        y += 28
        pygame.draw.line(screen, (67, 80, 92), (panel_x + 24, y), (panel_x + panel_width - 24, y), 1)
        y += 9
        label("CONTROLS", (panel_x + 24, y), (255, 208, 99), small_font)
        y += 19
        controls = [
            "Click node / Shift-click: route | V: spawn car",
            "T: start | Y: pause | N: step | M: arrivals",
            "X: crash route | I/P: crash mode | C: clear | R: reset",
        ]
        for control in controls:
            label(control, (panel_x + 24, y), (195, 207, 216), small_font)
            y += 18
        label("PAUSED" if paused else "RUNNING", (panel_x + 24, panel_height - 34),
              (255, 208, 99) if paused else (104, 226, 147))
        if WEB_LAYOUT:
            detour_report_button.move_ip(0, PANEL_TOP)
            run_history_button.move_ip(0, PANEL_TOP)
            screen = target_screen

    def draw_detour_report_overlay():
        nonlocal detour_report_scroll
        if not detour_report_open:
            return

        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 175))
        screen.blit(overlay, (0, 0))
        pygame.draw.rect(screen, (20, 28, 36), detour_modal_rect, border_radius=8)
        pygame.draw.rect(screen, (102, 126, 139), detour_modal_rect, width=1, border_radius=8)
        label("LIVE + SAVED CAR DETOURS", (detour_modal_rect.x + 24, detour_modal_rect.y + 18), (255, 255, 255), title_font)
        label(f"{len(detour_store.history)} reports", (detour_modal_rect.x + 24, detour_modal_rect.y + 52), (195, 207, 216), small_font)
        for button, text in ((detour_up_button, "UP"), (detour_down_button, "DOWN")):
            pygame.draw.rect(screen, (46, 60, 70), button, border_radius=4)
            label(text, (button.x + 7, button.y + 7), (255, 255, 255), small_font)
        pygame.draw.rect(screen, (46, 60, 70), detour_close_button, border_radius=4)
        label("X", (detour_close_button.x + 9, detour_close_button.y + 6), (255, 255, 255), small_font)

        report_area = pygame.Rect(
            detour_modal_rect.x + 20,
            detour_modal_rect.y + 88,
            detour_modal_rect.width - 40,
            detour_modal_rect.height - 108,
        )
        entries = list(reversed(detour_store.history))
        entry_lines = [
            (
                textwrap.wrap(
                    f"Initial: {entry.get('initial_path') or 'not recorded'}",
                    width=108,
                )
                or ["Initial: not recorded"],
                textwrap.wrap(
                    f"Taken: {entry.get('roads_taken') or 'not recorded'}",
                    width=108,
                )
                or ["Taken: not recorded"],
                textwrap.wrap(
                    f"Rerouted: {entry.get('rerouted_path') or entry['path']}",
                    width=108,
                )
                or ["Rerouted: not recorded"],
            )
            for entry in entries
        ]
        row_heights = [
            30 + sum(len(lines) for lines in paths) * 16
            for paths in entry_lines
        ]
        content_height = sum(row_heights)
        detour_report_scroll = min(detour_report_scroll, max(0, content_height - report_area.height))
        screen.set_clip(report_area)
        row_y = report_area.y - detour_report_scroll
        for entry, paths, row_height in zip(entries, entry_lines, row_heights):
            row = pygame.Rect(report_area.x, row_y, report_area.width, row_height - 4)
            pygame.draw.rect(screen, (29, 40, 49), row, border_radius=3)
            timestamp = textwrap.shorten(
                entry["timestamp_utc"],
                width=24,
                placeholder="...",
            )
            label(
                f"Car {entry['vehicle_id']}  |  {timestamp}  |  "
                f"Step {entry['step']}  |  Crash {entry['blocked_road']}",
                (row.x + 10, row.y + 6),
                (255, 208, 99),
                small_font,
            )
            line_y = row.y + 25
            for path_group in paths:
                for path_line in path_group:
                    label(
                        path_line,
                        (row.x + 10, line_y),
                        (195, 207, 216),
                        small_font,
                    )
                    line_y += 16
            row_y += row_height
        if not entries:
            label("Detours will be saved here after cars reroute around a crash.",
                  (report_area.x + 8, report_area.y + 10), (195, 207, 216), small_font)
        screen.set_clip(None)

    def draw_run_history_overlay():
        nonlocal run_history_scroll
        if not run_history_open:
            return

        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 175))
        screen.blit(overlay, (0, 0))
        pygame.draw.rect(screen, (20, 28, 36), detour_modal_rect, border_radius=8)
        pygame.draw.rect(screen, (102, 126, 139), detour_modal_rect, width=1, border_radius=8)
        label(
            "ONLINE QUEUE FORECAST RUN HISTORY",
            (detour_modal_rect.x + 24, detour_modal_rect.y + 18),
            (255, 255, 255),
            title_font,
        )
        label(
            f"{len(learner.run_history)} completed runs; lower MAE is better",
            (detour_modal_rect.x + 24, detour_modal_rect.y + 52),
            (195, 207, 216),
            small_font,
        )
        for button, button_text in (
            (detour_up_button, "UP"),
            (detour_down_button, "DOWN"),
        ):
            pygame.draw.rect(screen, (46, 60, 70), button, border_radius=4)
            label(
                button_text,
                (button.x + 7, button.y + 7),
                (255, 255, 255),
                small_font,
            )
        pygame.draw.rect(screen, (46, 60, 70), detour_close_button, border_radius=4)
        label(
            "X",
            (detour_close_button.x + 9, detour_close_button.y + 6),
            (255, 255, 255),
            small_font,
        )

        report_area = pygame.Rect(
            detour_modal_rect.x + 20,
            detour_modal_rect.y + 88,
            detour_modal_rect.width - 40,
            detour_modal_rect.height - 108,
        )
        completed_runs = learner.run_history
        entries = list(reversed(completed_runs))
        current_metrics = learner.run_metrics
        if current_metrics is not None:
            current_run_number = (
                completed_runs[-1]["run_number"] + 1
                if completed_runs
                else 1
            )
            current_baselines = current_metrics["baselines"]
            entries.insert(
                0,
                {
                    "run_number": current_run_number,
                    "evaluated_samples": current_metrics["evaluated_samples"],
                    "active_mae": current_metrics["mae"],
                    "candidate_mae": current_metrics["candidate_mae"],
                    "persistence_mae": current_baselines.get(
                        "persistence_mae"
                    ),
                    "moving_average_mae": current_baselines.get(
                        "moving_average_mae"
                    ),
                    "feature_version": learner.FEATURE_VERSION,
                    "in_progress": True,
                },
            )

        prior_runs = {
            run["run_number"]: run
            for run in completed_runs
        }
        entry_lines = []
        for entry in entries:
            status = "IN PROGRESS" if entry.get("in_progress") else "COMPLETED"
            lines = [
                f"n={entry['evaluated_samples']} | candidate MAE "
                f"{entry['candidate_mae']:.3f} | active MAE "
                f"{entry['active_mae']:.3f}",
                "Baselines MAE persistence / moving average: "
                f"{entry['persistence_mae']:.3f} / "
                f"{entry['moving_average_mae']:.3f}"
                if entry["persistence_mae"] is not None
                and entry["moving_average_mae"] is not None
                else "Baseline comparison unavailable.",
            ]
            previous_run = prior_runs.get(entry["run_number"] - 1)
            if previous_run is None:
                lines.append("No earlier recorded run to compare.")
            elif entry.get("feature_version") != previous_run.get(
                "feature_version"
            ):
                lines.append(
                    "Feature versions differ; MAE change is not directly "
                    "comparable."
                )
            else:
                candidate_change = (
                    entry["candidate_mae"] - previous_run["candidate_mae"]
                )
                active_change = (
                    entry["active_mae"] - previous_run["active_mae"]
                )
                lines.append(
                    "Change from previous run, candidate / active MAE: "
                    f"{candidate_change:+.3f} / {active_change:+.3f} "
                    "(negative is better)."
                )
            entry_lines.append(
                (entry, status, lines, 27 + len(lines) * 18)
            )

        content_height = sum(row[3] for row in entry_lines)
        run_history_scroll = min(
            run_history_scroll,
            max(0, content_height - report_area.height),
        )
        screen.set_clip(report_area)
        row_y = report_area.y - run_history_scroll
        for entry, status, lines, row_height in entry_lines:
            row = pygame.Rect(
                report_area.x,
                row_y,
                report_area.width,
                row_height - 4,
            )
            pygame.draw.rect(screen, (29, 40, 49), row, border_radius=3)
            label(
                f"Run {entry['run_number']}  |  {status}",
                (row.x + 10, row.y + 6),
                (255, 208, 99),
                small_font,
            )
            line_y = row.y + 25
            for line in lines:
                for wrapped_line in textwrap.wrap(line, width=104):
                    label(
                        wrapped_line,
                        (row.x + 10, line_y),
                        (195, 207, 216),
                        small_font,
                    )
                    line_y += 16
            row_y += row_height
        if not entries:
            label(
                "Completed-run forecasts will appear here after the first run.",
                (report_area.x + 8, report_area.y + 10),
                (195, 207, 216),
                small_font,
            )
        screen.set_clip(None)

    def draw_location_dialog():
        nonlocal location_suggestion_rects
        if not location_dialog_open:
            return

        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        screen.blit(overlay, (0, 0))
        pygame.draw.rect(screen, (24, 33, 40), location_dialog_rect, border_radius=7)
        pygame.draw.rect(screen, (95, 126, 117), location_dialog_rect, width=1, border_radius=7)
        label(
            "SET TRIP LOCATIONS",
            (location_dialog_rect.x + 28, location_dialog_rect.y + 20),
            (255, 255, 255),
            title_font,
        )
        label(
            "Enter an address, place, or latitude/longitude.",
            (location_dialog_rect.x + 28, location_dialog_rect.y + 55),
            (178, 194, 202),
            small_font,
        )

        for field, value, field_name in (
            (location_start_field, location_start_text, "Start"),
            (location_end_field, location_end_text, "Finish"),
        ):
            label(
                field_name,
                (field.x, field.y - 18),
                (255, 208, 99),
                small_font,
            )
            focused = location_focus == field_name.lower()
            pygame.draw.rect(screen, (14, 21, 26), field, border_radius=3)
            pygame.draw.rect(
                screen,
                (104, 226, 147) if focused else (76, 91, 99),
                field,
                width=1,
                border_radius=3,
            )
            screen.set_clip(field.inflate(-12, -2))
            displayed_value = value + ("|" if focused else "")
            label(
                displayed_value or "Type a location...",
                (field.x + 9, field.y + 8),
                (230, 237, 243) if value else (120, 137, 144),
                small_font,
            )
            screen.set_clip(None)

        location_suggestion_rects = []
        if location_suggestions:
            focused_field = (
                location_start_field if location_focus == "start" else location_end_field
            )
            row_height = 28
            suggestions_top = focused_field.bottom + 3
            for index, suggestion in enumerate(location_suggestions[:4]):
                row = pygame.Rect(
                    focused_field.x,
                    suggestions_top + index * row_height,
                    focused_field.width,
                    row_height,
                )
                location_suggestion_rects.append(row)
                hovered = row.collidepoint(pygame.mouse.get_pos())
                pygame.draw.rect(
                    screen,
                    (54, 77, 72) if hovered else (34, 47, 54),
                    row,
                )
                pygame.draw.line(
                    screen,
                    (71, 88, 94),
                    (row.left, row.bottom - 1),
                    (row.right, row.bottom - 1),
                    1,
                )
                label(
                    textwrap.shorten(suggestion["display_name"], width=68),
                    (row.x + 9, row.y + 7),
                    (230, 237, 243),
                    small_font,
                )

        if location_error and not location_suggestions:
            for line_index, line in enumerate(textwrap.wrap(location_error, width=72)[:2]):
                label(
                    line,
                    (location_dialog_rect.x + 28, location_dialog_rect.y + 211 + line_index * 16),
                    (245, 133, 111),
                    small_font,
                )

        pygame.draw.rect(screen, (43, 54, 61), location_cancel_button, border_radius=4)
        pygame.draw.rect(screen, (81, 96, 104), location_cancel_button, width=1, border_radius=4)
        label("CANCEL", (location_cancel_button.x + 11, location_cancel_button.y + 9), (225, 233, 237), small_font)
        pygame.draw.rect(screen, (39, 92, 70), location_apply_button, border_radius=4)
        pygame.draw.rect(screen, (104, 226, 147), location_apply_button, width=1, border_radius=4)
        label("LOAD ROUTE", (location_apply_button.x + 27, location_apply_button.y + 9), (240, 248, 243), small_font)

    route_options_cache_key = None
    route_options_cache = []
    route_search_metrics = None

    def draw():
        nonlocal preview_frame_count
        nonlocal route_options_cache_key, route_options_cache, route_search_metrics
        current_route_options_key = (
            simulator.tick,
            route_origin,
            route_destination,
            tuple(sorted(simulator.incidents.items())),
            tuple((key, len(lane)) for key, lane in simulator.queues.items()),
        )
        if current_route_options_key != route_options_cache_key:
            route_options_cache = recommend_routes(
                simulator,
                route_origin,
                route_destination,
            )
            route_options = route_options_cache
            if route_options:
                best_path, best_steps = route_options[0]
                learning_activity.append(
                    f"Trip estimate refreshed: {'->'.join(best_path)}, "
                    f"{steps_to_minutes(best_steps):.1f} min using queue and signal costs."
                )
            else:
                learning_activity.append(
                    "Trip estimate refreshed: no open route for the selected endpoints."
                )
            route_search_metrics = simulator.compare_route_searches(
                route_origin,
                route_destination,
            )
            route_options_cache_key = current_route_options_key
        route_options = route_options_cache
        best_route = route_options[0][0] if route_options else ()
        draw_roads(best_route)
        draw_map_controls()
        draw_bubble(route_options)
        draw_panel(route_options, route_search_metrics)
        draw_vehicle_details()
        draw_model_save_warning()
        draw_detour_report_overlay()
        draw_run_history_overlay()
        draw_location_dialog()
        pygame.display.flip()
        if preview_path is not None:
            preview_frame_count += 1
            if preview_frame_count % 12 == 0:
                temporary = preview_path.with_suffix(".tmp.png")
                pygame.image.save(screen, str(temporary))
                temporary.replace(preview_path)

    try:
        while running:
            elapsed_step += clock.tick(60)
            progress = min(1.0, elapsed_step / STEP_INTERVAL_MS)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (2, 3):
                    if not location_dialog_open and is_map_point(event.pos):
                        camera_dragging = True
                elif event.type == pygame.MOUSEBUTTONUP and event.button in (2, 3):
                    camera_dragging = False
                elif event.type == pygame.MOUSEMOTION and camera_dragging:
                    camera_offset = (
                        camera_offset[0] + event.rel[0],
                        camera_offset[1] + event.rel[1],
                    )
                elif event.type == pygame.TEXTINPUT and location_dialog_open:
                    if location_focus == "start":
                        location_start_text = (
                            event.text
                            if location_select_all
                            else location_start_text + event.text
                        )[:140]
                    else:
                        location_end_text = (
                            event.text
                            if location_select_all
                            else location_end_text + event.text
                        )[:140]
                    location_select_all = False
                    schedule_location_suggestions()
                elif event.type == pygame.MOUSEWHEEL:
                    if location_dialog_open:
                        continue
                    if detour_report_open:
                        detour_report_scroll = max(0, detour_report_scroll - event.y * 48)
                    elif run_history_open:
                        run_history_scroll = max(
                            0,
                            run_history_scroll - event.y * 48,
                        )
                    else:
                        mouse_position = pygame.mouse.get_pos()
                        if is_map_point(mouse_position):
                            adjust_zoom(1.12 ** event.y, mouse_position)
                elif (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and (detour_report_open or run_history_open)
                    and event.button in (4, 5)
                ):
                    direction = -1 if event.button == 4 else 1
                    if detour_report_open:
                        detour_report_scroll = max(
                            0,
                            detour_report_scroll + direction * 48,
                        )
                    else:
                        run_history_scroll = max(
                            0,
                            run_history_scroll + direction * 48,
                        )
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if location_dialog_open:
                        selected_suggestion = next(
                            (
                                suggestion
                                for suggestion, rect in zip(
                                    location_suggestions, location_suggestion_rects
                                )
                                if rect.collidepoint(event.pos)
                            ),
                            None,
                        )
                        if selected_suggestion is not None:
                            from simulation.city_network import cache_location_coordinates

                            selected_name = selected_suggestion["display_name"]
                            if location_focus == "start":
                                location_start_text = selected_name
                            else:
                                location_end_text = selected_name
                            cache_location_coordinates(
                                selected_name, selected_suggestion["coordinates"]
                            )
                            location_suggestions = []
                            location_suggestion_rects = []
                            autocomplete_due = None
                            location_select_all = False
                        elif location_start_field.collidepoint(event.pos):
                            location_focus = "start"
                            location_select_all = True
                            schedule_location_suggestions()
                        elif location_end_field.collidepoint(event.pos):
                            location_focus = "end"
                            location_select_all = True
                            schedule_location_suggestions()
                        elif location_apply_button.collidepoint(event.pos):
                            submit_location_route()
                        elif location_cancel_button.collidepoint(event.pos):
                            close_location_dialog()
                        continue
                    if map_zoom_in_button.collidepoint(event.pos):
                        adjust_zoom(1.25, map_zoom_in_button.center)
                        continue
                    if map_zoom_out_button.collidepoint(event.pos):
                        adjust_zoom(1 / 1.25, map_zoom_out_button.center)
                        continue
                    if map_fit_button.collidepoint(event.pos):
                        reset_map_view()
                        continue
                    if detour_report_open:
                        if detour_up_button.collidepoint(event.pos):
                            detour_report_scroll = max(0, detour_report_scroll - 180)
                        elif detour_down_button.collidepoint(event.pos):
                            detour_report_scroll += 180
                        elif detour_close_button.collidepoint(event.pos) or not detour_modal_rect.collidepoint(event.pos):
                            detour_report_open = False
                        continue
                    if run_history_open:
                        if detour_up_button.collidepoint(event.pos):
                            run_history_scroll = max(0, run_history_scroll - 180)
                        elif detour_down_button.collidepoint(event.pos):
                            run_history_scroll += 180
                        elif (
                            detour_close_button.collidepoint(event.pos)
                            or not detour_modal_rect.collidepoint(event.pos)
                        ):
                            run_history_open = False
                        continue
                    if detour_report_button and detour_report_button.collidepoint(event.pos):
                        detour_report_open = True
                        detour_report_scroll = 0
                        continue
                    if run_history_button and run_history_button.collidepoint(event.pos):
                        run_history_open = True
                        run_history_scroll = 0
                        continue
                    if location_edit_button.collidepoint(event.pos):
                        open_location_dialog()
                        continue
                    positions = get_node_positions()
                    if accident_mode and is_map_point(event.pos):
                        clicked_edge = min(
                            simulator.cfg.edges,
                            key=lambda edge: pygame.Vector2(event.pos).distance_to(
                                ((positions[edge[0]][0] + positions[edge[1]][0]) / 2,
                                 (positions[edge[0]][1] + positions[edge[1]][1]) / 2)
                            ),
                        )
                        midpoint = (
                            (positions[clicked_edge[0]][0] + positions[clicked_edge[1]][0]) / 2,
                            (positions[clicked_edge[0]][1] + positions[clicked_edge[1]][1]) / 2,
                        )
                        if pygame.Vector2(event.pos).distance_to(midpoint) <= 50:
                            if persistent_incident_mode:
                                simulator.set_incident(clicked_edge, duration_steps=None)
                            else:
                                simulator.set_incident(clicked_edge, duration_steps=120)
                        continue
                    if not accident_mode and is_map_point(event.pos):
                        clicked_vehicle = next(
                            (
                                vehicle
                                for vehicle, _, position in reversed(vehicle_hitboxes)
                                if pygame.Vector2(event.pos).distance_to(position) <= 20
                            ),
                            None,
                        )
                        if clicked_vehicle is not None:
                            selected_vehicle_id = clicked_vehicle.vehicle_id
                            continue
                        selected_vehicle_id = None
                        clicked_node = min(
                            simulator.cfg.nodes,
                            key=lambda node: pygame.Vector2(event.pos).distance_to(
                                positions[node]
                            ),
                        )
                        if (
                            pygame.Vector2(event.pos).distance_to(
                                positions[clicked_node]
                            )
                            <= 52
                        ):
                            if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                                if clicked_node != route_origin:
                                    route_destination = clicked_node
                            else:
                                route_origin = clicked_node
                                if route_origin == route_destination:
                                    route_destination = next(
                                        node
                                        for node in simulator.cfg.nodes
                                        if node != route_origin
                                    )
                elif event.type == pygame.KEYDOWN:
                    if location_dialog_open:
                        if event.key == pygame.K_ESCAPE:
                            close_location_dialog()
                        elif event.key in (pygame.K_TAB, pygame.K_UP, pygame.K_DOWN):
                            location_focus = "end" if location_focus == "start" else "start"
                            location_select_all = True
                            schedule_location_suggestions()
                        elif event.key == pygame.K_BACKSPACE:
                            if location_select_all:
                                if location_focus == "start":
                                    location_start_text = ""
                                else:
                                    location_end_text = ""
                            elif location_focus == "start":
                                location_start_text = location_start_text[:-1]
                            else:
                                location_end_text = location_end_text[:-1]
                            location_select_all = False
                            schedule_location_suggestions()
                        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            submit_location_route()
                        elif event.key == pygame.K_a and event.mod & pygame.KMOD_CTRL:
                            location_select_all = True
                        continue
                    if event.key == pygame.K_ESCAPE:
                        if detour_report_open:
                            detour_report_open = False
                        elif run_history_open:
                            run_history_open = False
                        else:
                            running = False
                    elif event.key == pygame.K_t:
                        paused = False
                    elif event.key == pygame.K_y:
                        paused = True
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_n and paused:
                        advance()
                        elapsed_step = 0
                    elif event.key == pygame.K_r:
                        simulator.reset()
                        learner.start_new_run()
                        learning_activity.clear()
                        learning_activity.append(
                            "New run started; saved learner retained, run scores reset."
                        )
                        if metaheuristic_monitor is not None:
                            metaheuristic_monitor.reset_run()
                        selected_vehicle_id = None
                        saved_detour_count = 0
                        logger.start_new_run()
                        elapsed_step = 0
                    elif event.key == pygame.K_v:
                        simulator.add_vehicle(route_origin, route_destination)
                    elif event.key == pygame.K_x:
                        _create_route_crash(simulator, route_origin, route_destination)
                    elif event.key == pygame.K_i:
                        accident_mode = not accident_mode
                    elif event.key == pygame.K_p:
                        persistent_incident_mode = not persistent_incident_mode
                        accident_mode = True
                        if not persistent_incident_mode:
                            accident_mode = False
                    elif event.key == pygame.K_l:
                        open_location_dialog()
                    elif event.key == pygame.K_c:
                        simulator.incidents.clear()
                    elif event.key == pygame.K_m:
                        manual_mode = not manual_mode
                    elif event.key in CONTROLLERS:
                        controller = CONTROLLERS[event.key]
                    elif event.key == pygame.K_6 and policy is not None:
                        controller = "ppo"
                    elif event.key == pygame.K_UP:
                        if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                            simulator.cfg.arrivals_per_step = min(20, simulator.cfg.arrivals_per_step + 1)
                        else:
                            camera_offset = (camera_offset[0] - 15, camera_offset[1])
                    elif event.key == pygame.K_DOWN:
                        if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                            simulator.cfg.arrivals_per_step = max(0, simulator.cfg.arrivals_per_step - 1)
                        else:
                            camera_offset = (camera_offset[0] + 15, camera_offset[1])
                    elif event.key == pygame.K_LEFT:
                        camera_offset = (camera_offset[0], camera_offset[1] - 15)
                    elif event.key == pygame.K_RIGHT:
                        camera_offset = (camera_offset[0], camera_offset[1] + 15)
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                        adjust_zoom(1.1, (PANEL_X / 2, MAP_HEIGHT / 2))
                    elif event.key == pygame.K_MINUS:
                        adjust_zoom(1 / 1.1, (PANEL_X / 2, MAP_HEIGHT / 2))

            if autocomplete_future is not None and autocomplete_future.done():
                try:
                    suggestions = autocomplete_future.result()
                except Exception:
                    suggestions = []
                current_query = (location_focus, active_location_text().strip())
                if location_dialog_open and autocomplete_future_query == current_query:
                    location_suggestions = suggestions
                    if not suggestions and len(current_query[1]) >= 3:
                        location_error = "No suggestions found. You can still submit the address."
                autocomplete_future = None
                autocomplete_future_query = None

            if (
                location_dialog_open
                and autocomplete_future is None
                and autocomplete_due is not None
                and time.monotonic() >= autocomplete_due
            ):
                from simulation.city_network import search_location_suggestions

                current_query = (location_focus, active_location_text().strip())
                if current_query == (autocomplete_focus, autocomplete_query):
                    autocomplete_future_query = current_query
                    autocomplete_future = autocomplete_executor.submit(
                        search_location_suggestions, autocomplete_query
                    )
                autocomplete_due = None

            if not paused and elapsed_step >= STEP_INTERVAL_MS:
                advance()
                elapsed_step %= STEP_INTERVAL_MS
            draw()
    finally:
        if location_dialog_open:
            pygame.key.stop_text_input()
        autocomplete_executor.shutdown(wait=False, cancel_futures=True)
        logger.close()
        try:
            learner.finish_run()
            learner.save()
        except OSError as error:
            print(f"Could not save learner checkpoint at {learner.model_path}: {error}")
        finally:
            print(learner.terminal_summary(), flush=True)
            try:
                if metaheuristic_monitor is not None:
                    final_summary = metaheuristic_monitor.close()
                    if final_summary:
                        _show_final_scoreboard(screen, clock, final_summary)
            finally:
                pygame.quit()
