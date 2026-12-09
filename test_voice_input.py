import unittest
from unittest.mock import patch

import numpy as np

import voice


class FakeInputStream:
    def __init__(self, levels):
        self.levels = iter(levels)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self, block_size):
        level = next(self.levels, 0.0)
        return np.full((block_size, 1), level, dtype=np.float32), False


class VoiceInputTests(unittest.TestCase):
    def test_high_sensitivity_captures_quiet_speech(self):
        levels = [0.0, 0.0, 0.004] + [0.0] * 20
        with patch(
            "voice.sd.InputStream",
            return_value=FakeInputStream(levels),
        ):
            audio = voice.record_audio_until_silence(
                max_seconds=1,
                initial_silence_timeout=0.15,
                sensitivity="high",
            )

        self.assertGreater(audio.size, 0)

    def test_normal_sensitivity_ignores_noise_below_threshold(self):
        levels = [0.0, 0.0, 0.004] + [0.0] * 20
        with patch(
            "voice.sd.InputStream",
            return_value=FakeInputStream(levels),
        ):
            audio = voice.record_audio_until_silence(
                max_seconds=1,
                initial_silence_timeout=0.15,
                sensitivity="normal",
            )

        self.assertEqual(audio.size, 0)

    def test_invalid_sensitivity_is_reported(self):
        with self.assertRaisesRegex(ValueError, "Unsupported microphone sensitivity"):
            voice.record_audio_until_silence(sensitivity="unknown")


if __name__ == "__main__":
    unittest.main()
