import io
import json
import os
import unittest
from unittest.mock import patch

from ml.agent_conversation import LLMConversationNarrator


class AgentConversationTests(unittest.TestCase):
    def test_narrator_uses_llm_json_response(self):
        response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "messages": [
                                    {
                                        "speaker": "Random Forest",
                                        "text": "My prediction is 4.2.",
                                    },
                                    {
                                        "speaker": "Router",
                                        "text": "I will use the cheap forecast.",
                                    },
                                ]
                            }
                        )
                    }
                }
            ]
        }

        def fake_request(request, timeout):
            self.assertEqual(timeout, 30)
            self.assertIn("/chat/completions", request.full_url)
            request_payload = json.loads(request.data.decode("utf-8"))
            self.assertEqual(
                request_payload["response_format"],
                {"type": "json_object"},
            )
            return io.BytesIO(json.dumps(response).encode("utf-8"))

        with patch.dict(os.environ, {"TEST_LLM_KEY": "test-key"}):
            narrator = LLMConversationNarrator(
                model="test-model",
                base_url="http://example.test/v1",
                api_key_env="TEST_LLM_KEY",
                narrate_every=1,
                request_callable=fake_request,
            )
            messages = narrator.narrate(
                {
                    "kind": "decision",
                    "cheap_prediction": 4.2,
                    "decision": "use_cheap",
                }
            )

        self.assertEqual(messages[0]["speaker"], "Random Forest")
        self.assertEqual(messages[1]["text"], "I will use the cheap forecast.")

    def test_narrator_throttles_events(self):
        narrator = LLMConversationNarrator(
            model="test-model",
            base_url="http://example.test/v1",
            api_key_env="TEST_LLM_KEY",
            narrate_every=2,
            request_callable=lambda request, timeout: None,
        )
        self.assertIsNone(narrator.narrate({"kind": "decision"}))


if __name__ == "__main__":
    unittest.main()
