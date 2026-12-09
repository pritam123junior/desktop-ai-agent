import unittest
from unittest.mock import patch

import agent as agent_module


class FakeOllamaClient:
    def __init__(self):
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"message": {"content": "response " * 200}}


class LocalAgentContextTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeOllamaClient()
        client_patch = patch(
            "agent.ollama.Client",
            return_value=self.client
        )
        client_patch.start()
        self.addCleanup(client_patch.stop)
        self.agent = agent_module.LocalAgent()

    def test_text_history_is_bounded(self):
        for _ in range(5):
            self.agent.chat("user " * 400, "system")

        self.agent.chat("current request", "system")
        messages = self.client.calls[-1]["messages"]
        history = messages[1:-1]
        self.assertLessEqual(len(history), agent_module.MAX_HISTORY_MESSAGES)
        self.assertLessEqual(
            sum(len(message["content"]) for message in history),
            agent_module.MAX_HISTORY_CHARACTERS
        )

    def test_vision_request_does_not_send_text_history(self):
        self.agent.chat("previous text", "system")
        self.agent.chat(
            "camera observation",
            "system",
            image_path="frame.jpg",
            remember=False
        )

        messages = self.client.calls[-1]["messages"]
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[-1]["images"], ["frame.jpg"])
        self.assertEqual(len(self.agent.history), 2)

    def test_vision_coaching_does_not_enter_chat_history(self):
        self.agent.chat(
            "camera observation",
            "system",
            image_path="frame.jpg",
            remember=False
        )
        self.assertEqual(self.agent.history, [])

    def test_selected_context_is_sent_to_ollama(self):
        self.agent.context_length = 8192
        self.agent.chat("a question", "system")
        self.assertEqual(
            self.client.calls[-1]["options"]["num_ctx"],
            8192
        )
        self.agent.chat(
            "describe this",
            "system",
            image_path="frame.jpg",
            remember=False
        )
        self.assertEqual(
            self.client.calls[-1]["options"]["num_ctx"],
            8192
        )

    def test_image_analysis_is_blocked_for_remote_ollama(self):
        with patch.object(agent_module, "OLLAMA_HOST", "https://example.com"):
            with self.assertRaisesRegex(RuntimeError, "requires Ollama on this PC"):
                self.agent.chat(
                    "describe this",
                    "system",
                    image_path="frame.jpg"
                )
        self.assertEqual(self.client.calls, [])


if __name__ == "__main__":
    unittest.main()
