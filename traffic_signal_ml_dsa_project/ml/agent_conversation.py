from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


SYSTEM_PROMPT = (
    "You narrate a traffic routing decision as a colloquial conversation "
    "between Random Forest, Router, Reference/Fallback, and Simulation. "
    "Use only the exact values in the trace event. Never change the decision, "
    "prediction, threshold, probability, actual value, or error. "
    "Do not claim that a model performed an action that the trace says it did "
    "not perform. Return only a JSON object with a 'messages' array. Each "
    "message has 'speaker' and 'text'. Use short, natural sentences."
)


class LLMConversationNarrator:
    def __init__(
        self,
        model,
        base_url,
        api_key_env,
        narrate_every=16,
        temperature=0.7,
        timeout=30,
        request_callable=urlopen,
    ):
        if not model or not base_url:
            raise ValueError("Conversation model and base URL are required.")
        if narrate_every < 1:
            raise ValueError("narrate_every must be positive.")
        self.model = str(model)
        self.base_url = str(base_url).rstrip("/")
        self.api_key_env = str(api_key_env)
        self.narrate_every = int(narrate_every)
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.request_callable = request_callable
        self._event_count = 0

    def _api_key(self):
        value = os.environ.get(self.api_key_env)
        if not value:
            raise RuntimeError(
                f"Set the {self.api_key_env} environment variable before "
                "using the real LLM conversation."
            )
        return value

    def _request(self, event):
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Create a colloquial conversation from this exact trace "
                        "event. Use the actual values and decision. "
                        f"TRACE={json.dumps(event, sort_keys=True)}"
                    ),
                },
            ],
        }
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key()}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self.request_callable(request, timeout=self.timeout) as response:
                body = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Conversation LLM request failed with HTTP {error.code}: "
                f"{detail}"
            ) from error
        except URLError as error:
            raise RuntimeError(
                f"Conversation LLM request failed: {error.reason}"
            ) from error

        try:
            response_data = json.loads(body)
            content = response_data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                "Conversation LLM returned an invalid JSON response."
            ) from error

        messages = parsed.get("messages")
        if not isinstance(messages, list) or not messages:
            raise RuntimeError(
                "Conversation LLM response did not contain a messages array."
            )
        for message in messages:
            if not isinstance(message, dict):
                raise RuntimeError("Conversation LLM returned an invalid message.")
            if not isinstance(message.get("speaker"), str):
                raise RuntimeError("Conversation message is missing a speaker.")
            if not isinstance(message.get("text"), str):
                raise RuntimeError("Conversation message is missing text.")
        return messages

    def narrate(self, event):
        self._event_count += 1
        if self._event_count % self.narrate_every != 0:
            return None
        return self._request(event)
