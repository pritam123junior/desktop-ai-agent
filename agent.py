from pathlib import Path
from urllib.parse import urlparse
import ollama
from settings import (
    APP_SAFETY_PROMPT,
    OLLAMA_HOST,
    OLLAMA_NUM_CTX,
    TEXT_MODEL,
    VISION_MODEL
)


MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARACTERS = 2500


class LocalAgent:
    def __init__(self, context_length=OLLAMA_NUM_CTX):
        self.client = ollama.Client(host=OLLAMA_HOST)
        self.history = []
        self.context_length = context_length

    def _recent_history(self):
        selected = []
        used_characters = 0
        for message in reversed(self.history[-MAX_HISTORY_MESSAGES:]):
            remaining = MAX_HISTORY_CHARACTERS - used_characters
            if remaining <= 0:
                break
            content = message["content"]
            if len(content) > remaining:
                content = content[:remaining]
            selected.append({"role": message["role"], "content": content})
            used_characters += len(content)
        return list(reversed(selected))

    def chat(self, prompt, system_prompt, image_path=None, remember=True):
        if image_path:
            hostname = (urlparse(OLLAMA_HOST).hostname or "").lower()
            if hostname not in ("localhost", "127.0.0.1", "::1"):
                raise RuntimeError(
                    "Image and video analysis requires Ollama on this PC; "
                    "media is not sent to a remote host."
                )
        model = VISION_MODEL if image_path else TEXT_MODEL
        messages = [{
            "role": "system",
            "content": f"{system_prompt}\n\n{APP_SAFETY_PROMPT}"
        }]
        if not image_path:
            messages.extend(self._recent_history())
        user_msg = {"role": "user", "content": prompt}
        if image_path:
            user_msg["images"] = [str(Path(image_path))]
        messages.append(user_msg)
        response = self.client.chat(
            model=model,
            messages=messages,
            options={"num_ctx": self.context_length}
        )
        answer = response["message"]["content"]
        if remember:
            self.history.extend([
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer}
            ])
            self.history = self._recent_history()
        return answer

    def test(self):
        return self.client.list()
