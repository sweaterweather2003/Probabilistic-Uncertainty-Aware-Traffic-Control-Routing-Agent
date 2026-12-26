from __future__ import annotations

import argparse
import json
import time
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from ml.agent_conversation import LLMConversationNarrator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = PROJECT_ROOT / "dashboard" / "router_dashboard.html"
CONVERSATION_HTML_PATH = (
    PROJECT_ROOT / "dashboard" / "agent_conversation.html"
)


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        *args,
        event_paths=None,
        preview_paths=None,
        game_launcher=None,
        conversation_narrator=None,
        **kwargs,
    ):
        self.event_paths = event_paths or {}
        self.preview_paths = {
            name: Path(path)
            for name, path in (preview_paths or {}).items()
        }
        self.game_launcher = game_launcher
        self.conversation_narrator = conversation_narrator
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self._serve_html()
            return
        if path == "/conversation":
            self._serve_conversation_html()
            return
        if path == "/health":
            self._serve_json(
                {
                    "status": "ok",
                    "paths": self.event_paths,
                    "previews": {
                        name: str(path)
                        for name, path in self.preview_paths.items()
                    },
                }
            )
            return
        if path == "/events":
            self._serve_events()
            return
        if path == "/conversation-events":
            self._serve_conversation_events()
            return
        if path.startswith("/preview/") and path.endswith(".png"):
            self._serve_preview(path.removeprefix("/preview/").removesuffix(".png"))
            return
        if path == "/open-game":
            self._open_game()
            return
        self.send_error(404)

    def _serve_html(self):
        content = HTML_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _serve_conversation_html(self):
        content = CONVERSATION_HTML_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _serve_json(self, payload):
        content = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _serve_preview(self, name):
        preview_path = self.preview_paths.get(name)
        if preview_path is None or not preview_path.exists():
            self.send_error(404)
            return
        content = preview_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _open_game(self):
        if self.game_launcher is None:
            self._serve_json(
                {
                    "status": "unavailable",
                    "message": "No Pygame launcher configured.",
                }
            )
            return
        try:
            result = self.game_launcher()
            self._serve_json(result)
        except RuntimeError as error:
            self.send_response(500)
            content = json.dumps({"status": "error", "message": str(error)}).encode(
                "utf-8"
            )
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    def _serve_events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        positions = {name: 0 for name in self.event_paths}
        while True:
            sent = False
            for name, path_text in self.event_paths.items():
                path = Path(path_text)
                if not path.exists():
                    continue
                with path.open("r", encoding="utf-8") as source:
                    source.seek(positions[name])
                    for line in source:
                        line = line.strip()
                        if line:
                            try:
                                event = json.loads(line)
                                event["source"] = name
                                self.wfile.write(
                                    f"data: {json.dumps(event)}\n\n".encode("utf-8")
                                )
                            except (
                                BrokenPipeError,
                                ConnectionResetError,
                                ConnectionAbortedError,
                            ):
                                return
                            sent = True
                    positions[name] = source.tell()
            if sent:
                try:
                    self.wfile.flush()
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    ConnectionAbortedError,
                ):
                    return
            time.sleep(0.25)

    def _serve_conversation_events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        pygame_path = Path(self.event_paths.get("pygame", ""))
        position = 0
        while True:
            if not pygame_path.exists():
                time.sleep(0.25)
                continue
            with pygame_path.open("r", encoding="utf-8") as source:
                source.seek(position)
                for line in source:
                    line = line.strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    if (
                        event.get("pipeline") != "agentic"
                        or event.get("kind") not in {"decision", "outcome"}
                    ):
                        continue
                    if self.conversation_narrator is None:
                        payload = {
                            "kind": "conversation_error",
                            "message": (
                                "No conversation LLM is configured."
                            ),
                        }
                    else:
                        try:
                            messages = self.conversation_narrator.narrate(event)
                            if messages is None:
                                continue
                            payload = {
                                "kind": "conversation",
                                "messages": messages,
                                "trace": event,
                            }
                        except Exception as error:
                            payload = {
                                "kind": "conversation_error",
                                "message": str(error),
                                "trace": event,
                            }
                    try:
                        self.wfile.write(
                            f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                        )
                        self.wfile.flush()
                    except (
                        BrokenPipeError,
                        ConnectionResetError,
                        ConnectionAbortedError,
                    ):
                        return
                position = source.tell()
            time.sleep(0.25)

    def log_message(self, format, *args):
        return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rf-events",
        default="results/router_dashboard/rf.jsonl",
    )
    parser.add_argument(
        "--agentic-events",
        default="results/router_dashboard/agentic.jsonl",
    )
    parser.add_argument(
        "--pygame-events",
        default="results/router_dashboard/pygame.jsonl",
    )
    parser.add_argument(
        "--conversation-model",
        default="gpt-4o-mini",
    )
    parser.add_argument(
        "--conversation-base-url",
        default="https://api.openai.com/v1",
    )
    parser.add_argument(
        "--conversation-api-key-env",
        default="OPENAI_API_KEY",
    )
    parser.add_argument(
        "--conversation-every",
        type=int,
        default=16,
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    event_paths = {
        "rf": str(Path(args.rf_events).resolve()),
        "agentic": str(Path(args.agentic_events).resolve()),
        "pygame": str(Path(args.pygame_events).resolve()),
    }
    conversation_narrator = LLMConversationNarrator(
        model=args.conversation_model,
        base_url=args.conversation_base_url,
        api_key_env=args.conversation_api_key_env,
        narrate_every=args.conversation_every,
    )
    handler = partial(
        DashboardHandler,
        event_paths=event_paths,
        conversation_narrator=conversation_narrator,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Router dashboard: {url}")
    print(f"RF events: {event_paths['rf']}")
    print(f"Agentic events: {event_paths['agentic']}")
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
