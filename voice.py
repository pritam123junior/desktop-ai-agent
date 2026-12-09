
import asyncio
import math
import os
import threading
import tempfile

import numpy as np
import sounddevice as sd
import soundfile as sf
import edge_tts
import pygame

from faster_whisper import WhisperModel
from settings import WHISPER_COMPUTE, WHISPER_DEVICE, WHISPER_MODEL


SAMPLE_RATE = 16000
RECORD_SECONDS = 5
VOICE_ACTIVITY_THRESHOLD = 0.008
VOICE_ACTIVITY_THRESHOLDS = {
    "high": 0.0025,
    "normal": 0.005,
    "low": VOICE_ACTIVITY_THRESHOLD,
}
VOICE_END_SILENCE_SECONDS = 1.0

whisper = None
audio_device_lock = threading.Lock()
active_output_device = None


def audio_input_devices():
    return [
        (index, device["name"])
        for index, device in enumerate(sd.query_devices())
        if device["max_input_channels"] > 0
    ]


def audio_output_devices():
    global active_output_device

    with audio_device_lock:
        mixer_was_initialized = pygame.mixer.get_init() is not None
        try:
            if not mixer_was_initialized:
                pygame.mixer.init()
            from pygame._sdl2.audio import get_audio_device_names
            return get_audio_device_names(False)
        finally:
            if not mixer_was_initialized:
                pygame.mixer.quit()
                active_output_device = None


def get_whisper():
    global whisper

    if whisper is None:
        whisper = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE
        )

    return whisper


def record_audio(seconds=RECORD_SECONDS, device=None):
    print("Listening...")

    audio = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device
    )

    sd.wait()

    return audio


def record_audio_until_silence(
    max_seconds=15,
    initial_silence_timeout=4,
    silence_seconds=VOICE_END_SILENCE_SECONDS,
    device=None,
    sensitivity="high",
    stop_event=None
):
    try:
        activity_threshold = VOICE_ACTIVITY_THRESHOLDS[sensitivity]
    except KeyError as error:
        raise ValueError(
            f"Unsupported microphone sensitivity: {sensitivity}"
        ) from error
    block_size = 1024
    max_blocks = math.ceil(max_seconds * SAMPLE_RATE / block_size)
    initial_silence_blocks = math.ceil(
        initial_silence_timeout * SAMPLE_RATE / block_size
    )
    silence_blocks = math.ceil(silence_seconds * SAMPLE_RATE / block_size)
    pre_roll = []
    frames = []
    speech_started = False
    consecutive_silence_blocks = 0

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device,
        blocksize=block_size
    ) as stream:
        for block_index in range(max_blocks):
            if stop_event is not None and stop_event.is_set():
                break
            block, overflowed = stream.read(block_size)
            if overflowed:
                raise RuntimeError(
                    "Microphone audio overflowed. Try another microphone or close other audio apps."
                )

            samples = block[:, 0].copy()
            level = float(np.sqrt(np.mean(np.square(samples))))
            if not speech_started:
                if level >= activity_threshold:
                    frames.extend(pre_roll)
                    frames.append(samples)
                    speech_started = True
                else:
                    pre_roll.append(samples)
                    if len(pre_roll) > 3:
                        pre_roll.pop(0)
                    if block_index + 1 >= initial_silence_blocks:
                        break
                continue

            frames.append(samples)
            if level >= activity_threshold:
                consecutive_silence_blocks = 0
            else:
                consecutive_silence_blocks += 1
                if consecutive_silence_blocks >= silence_blocks:
                    break

    if not frames:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(frames)


def _transcribe_audio(audio):
    if audio.size == 0:
        return ""

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as file:
        audio_path = file.name

    try:
        sf.write(audio_path, audio, SAMPLE_RATE)

        model = get_whisper()
        segments, info = model.transcribe(
            audio_path,
            language="en",
            beam_size=3,
            vad_filter=True,
            condition_on_previous_text=False
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        print("You said:", text)

        return text

    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


def listen(seconds=RECORD_SECONDS, device=None):
    return _transcribe_audio(record_audio(seconds, device=device))


def listen_until_silence(
    max_seconds=30,
    device=None,
    sensitivity="high",
    stop_event=None,
):
    return _transcribe_audio(
        record_audio_until_silence(
            max_seconds=max_seconds,
            device=device,
            sensitivity=sensitivity,
            stop_event=stop_event,
        )
    )


async def generate_speech(text, output_path, voice):
    communicate = edge_tts.Communicate(
        text,
        voice=voice,
        rate="+0%",
        volume="+0%"
    )

    await communicate.save(output_path)


def speak(text, voice="en-US-GuyNeural", output_device=None):
    global active_output_device

    if not text:
        return

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as file:
        output_path = file.name

    try:
        requested_device = output_device or None
        with audio_device_lock:
            if (
                pygame.mixer.get_init() is None
                or requested_device != active_output_device
            ):
                pygame.mixer.quit()
                if requested_device:
                    pygame.mixer.init(devicename=requested_device)
                else:
                    pygame.mixer.init()
                active_output_device = requested_device

        asyncio.run(generate_speech(text, output_path, voice))

        pygame.mixer.music.load(output_path)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)

        pygame.mixer.music.unload()

    finally:
        if os.path.exists(output_path):
            os.remove(output_path)
