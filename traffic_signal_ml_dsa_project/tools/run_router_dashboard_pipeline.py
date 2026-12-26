from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
import webbrowser
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

from tools.router_dashboard import DashboardHandler


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _print_process(name, process):
    for line in iter(process.stdout.readline, ""):
        print(f"[{name}] {line}", end="", flush=True)


def _pipeline_command(
    steps,
    lane_forecaster,
    router_model,
    tau,
    trace_path,
    pipeline,
):
    command = [
        sys.executable,
        "main.py",
        "--network",
        "--steps",
        str(steps),
        "--controller",
        "uncertainty_spillback",
        "--lane-forecast-model",
        str(lane_forecaster),
        "--decision-trace",
        str(trace_path),
        "--decision-trace-pipeline",
        pipeline,
    ]
    if router_model is not None:
        command.extend(
            [
                "--forecast-router-model",
                str(router_model),
                "--forecast-router-tau",
                str(tau),
            ]
        )
    return command


def _pygame_command(
    steps,
    lane_forecaster,
    router_model,
    tau,
    active_trace,
    preview_path,
):
    command = [
        sys.executable,
        "main.py",
        "--network",
        "--animate",
        "--steps",
        str(steps),
        "--controller",
        "uncertainty_spillback",
        "--lane-forecast-model",
        str(lane_forecaster),
        "--decision-trace",
        str(active_trace),
        "--decision-trace-pipeline",
        "active",
        "--pygame-preview-image",
        str(preview_path),
    ]
    command.extend(
        [
            "--forecast-router-model",
            str(router_model),
            "--forecast-router-tau",
            str(tau),
        ]
    )
    return command


def run(
    steps,
    lane_forecaster,
    router_model,
    tau,
    rf_trace,
    agentic_trace,
    host,
    port,
    open_browser,
):
    lane_forecaster = Path(lane_forecaster).resolve()
    router_model = (
        Path(router_model).resolve() if router_model is not None else None
    )
    rf_trace = Path(rf_trace).resolve()
    agentic_trace = Path(agentic_trace).resolve()
    active_trace = (
        PROJECT_ROOT / "results" / "router_dashboard" / "pygame.jsonl"
    )

    for path in (lane_forecaster, router_model):
        if path is not None and not path.exists():
            raise FileNotFoundError(path)

    rf_trace.parent.mkdir(parents=True, exist_ok=True)
    agentic_trace.parent.mkdir(parents=True, exist_ok=True)
    rf_trace.unlink(missing_ok=True)
    agentic_trace.unlink(missing_ok=True)
    active_trace.unlink(missing_ok=True)

    preview_path = (
        PROJECT_ROOT / "results" / "router_dashboard" / "pygame_preview.png"
    )
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.unlink(missing_ok=True)

    pygame_process = None
    pygame_thread = None
    pygame_lock = threading.Lock()

    def launch_pygame():
        nonlocal pygame_process, pygame_thread
        with pygame_lock:
            if pygame_process is not None and pygame_process.poll() is None:
                return {
                    "status": "already_running",
                    "pid": pygame_process.pid,
                }
            pygame_process = subprocess.Popen(
                _pygame_command(
                    steps,
                    lane_forecaster,
                    router_model,
                    tau,
                    active_trace,
                    preview_path,
                ),
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            pygame_thread = threading.Thread(
                target=_print_process,
                args=("Pygame", pygame_process),
                daemon=True,
            )
            pygame_thread.start()
            return {
                "status": "started",
                "pid": pygame_process.pid,
            }

    event_paths = {
        "rf": str(rf_trace),
        "agentic": str(agentic_trace),
        "pygame": str(active_trace),
    }
    handler = partial(
        DashboardHandler,
        event_paths=event_paths,
        preview_paths={"pygame": preview_path},
        game_launcher=launch_pygame,
    )
    server = ThreadingHTTPServer((host, port), handler)
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    url = f"http://{host}:{port}/"
    print(f"Dashboard: {url}")
    print("Running RF-only and agentic pipelines...")
    if open_browser:
        webbrowser.open(url)

    commands = [
        (
            "RF",
            _pipeline_command(
                steps,
                lane_forecaster,
                None,
                tau,
                rf_trace,
                "rf",
            ),
        ),
        (
            "Agentic",
            _pipeline_command(
                steps,
                lane_forecaster,
                router_model,
                tau,
                agentic_trace,
                "agentic",
            ),
        ),
    ]
    processes = []
    print_threads = []
    try:
        for name, command in commands:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            processes.append(process)
            thread = threading.Thread(
                target=_print_process,
                args=(name, process),
                daemon=True,
            )
            thread.start()
            print_threads.append(thread)

        while any(process.poll() is None for process in processes):
            time.sleep(0.25)
        return_codes = [process.wait() for process in processes]
        for thread in print_threads:
            thread.join(timeout=2)
        for (name, _), code in zip(commands, return_codes):
            print(f"[{name}] exit code {code}")
        if any(code != 0 for code in return_codes):
            raise RuntimeError(
                f"One or more pipelines failed: {return_codes}"
            )
        print(
            "Dashboard remains active. Click the preview to open Pygame; "
            "press Ctrl+C to stop."
        )
        while True:
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nStopping pipelines...")
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait(timeout=10)
        if pygame_process is not None and pygame_process.poll() is None:
            pygame_process.terminate()
            pygame_process.wait(timeout=10)
        if pygame_thread is not None:
            pygame_thread.join(timeout=2)
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument(
        "--lane-forecast-model",
        default="results/router_smoke/approach_arrival_random_forest.joblib",
    )
    parser.add_argument(
        "--router-model",
        default="models_saved/traffic_forecast_router.joblib",
    )
    parser.add_argument("--tau", type=float, default=0.6)
    parser.add_argument(
        "--rf-events",
        default="results/router_dashboard/rf.jsonl",
    )
    parser.add_argument(
        "--agentic-events",
        default="results/router_dashboard/agentic.jsonl",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be positive.")
    if not 0 <= args.tau <= 1:
        parser.error("--tau must be in [0, 1].")

    run(
        steps=args.steps,
        lane_forecaster=args.lane_forecast_model,
        router_model=args.router_model,
        tau=args.tau,
        rf_trace=args.rf_events,
        agentic_trace=args.agentic_events,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
