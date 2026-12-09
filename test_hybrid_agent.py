import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import hybrid_agent


def completion(content=None, tool_calls=None):
    return {
        "choices": [{
            "message": {
                "content": content,
                "tool_calls": tool_calls or [],
            }
        }]
    }


def tool_call(name, arguments, call_id="call-1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        },
    }


class OpenRouterAgentTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "router-test-key",
                "OPENROUTER_MODELS": "google/gemini-2.5-flash",
                "OPENROUTER_VISION_MODELS": "google/gemini-2.5-flash",
                "OPENAI_API_KEY": "must-not-be-used",
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.agent = hybrid_agent.HybridAgent()
        self.request = Mock()
        self.request_patch = patch.object(
            self.agent,
            "_request_completion",
            self.request,
        )
        self.request_patch.start()
        self.addCleanup(self.request_patch.stop)
        self.agent.set_tool_approval_callback(lambda name, args: True)

    def test_openrouter_is_used_even_if_openai_key_is_set(self):
        self.assertEqual(self.agent.api_key, "router-test-key")

    def test_completion_posts_only_to_openrouter_with_token_cap(self):
        agent = hybrid_agent.HybridAgent()
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'

        with patch("hybrid_agent.urlopen", return_value=response) as request:
            agent._request_completion(
                "google/gemini-2.5-flash",
                [{"role": "user", "content": "hello"}],
            )

        http_request = request.call_args.args[0]
        self.assertEqual(
            http_request.full_url,
            "https://openrouter.ai/api/v1/chat/completions",
        )
        self.assertEqual(
            json.loads(http_request.data)["max_tokens"],
            hybrid_agent.MAX_COMPLETION_TOKENS,
        )
        self.assertNotIn("api.openai.com", http_request.full_url)

    def test_task_and_tool_followup_requests_are_capped(self):
        self.request.side_effect = [
            completion(tool_calls=[tool_call("list_workspace_files", "{}")]),
            completion(content="done"),
        ]
        with patch(
            "hybrid_agent.execute_tool",
            return_value={"ok": True, "files": []},
        ):
            answer = self.agent.chat("list workspace files", "system")

        self.assertEqual(answer, "done")
        self.assertEqual(self.request.call_count, 2)
        self.assertTrue(self.request.call_args_list[0].kwargs["include_tools"])

    def test_companion_route_uses_openrouter_without_tools(self):
        self.request.return_value = completion(content="hello")

        self.assertEqual(self.agent.companion_chat("hello", "system"), "hello")
        self.assertFalse(self.request.call_args.kwargs["include_tools"])

    def test_image_requests_use_openrouter_vision_model(self):
        self.request.return_value = completion(content="I see an image.")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            path.write_bytes(b"test-image")
            answer = self.agent.chat(
                "Describe the frame.",
                "system",
                image_path=str(path),
                remember=False,
                allow_tools=False,
            )

        self.assertEqual(answer, "I see an image.")
        request = self.request.call_args
        self.assertEqual(request.args[0], "google/gemini-2.5-flash")
        self.assertFalse(request.kwargs["include_tools"])
        image = request.args[1][-1]["content"][1]["image_url"]["url"]
        self.assertTrue(image.startswith("data:image/jpeg;base64,"))
        self.assertEqual(self.agent.history, [])

    def test_sensitive_desktop_action_requires_approval(self):
        self.request.side_effect = [
            completion(tool_calls=[tool_call(
                "open_website",
                '{"url":"https://example.com"}',
            )]),
            completion(content="I did not open the site."),
        ]
        self.agent.set_tool_approval_callback(lambda name, args: False)

        with patch("hybrid_agent.execute_tool") as execute:
            answer = self.agent.chat("open the website", "system")

        self.assertEqual(answer, "I did not open the site.")
        execute.assert_not_called()
        tool_messages = [
            message for message in self.request.call_args_list[1].args[1]
            if message["role"] == "tool"
        ]
        self.assertIn("did not approve", tool_messages[-1]["content"])


if __name__ == "__main__":
    unittest.main()
