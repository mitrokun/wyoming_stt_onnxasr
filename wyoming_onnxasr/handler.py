"""Event handler for clients of the server."""
import argparse
import asyncio
import logging
from typing import Any

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

_LOGGER = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
TARGET_SAMPLE_WIDTH = 2
TARGET_CHANNELS = 1


def _new_audio_converter() -> AudioChunkConverter:
    return AudioChunkConverter(
        rate=TARGET_SAMPLE_RATE,
        width=TARGET_SAMPLE_WIDTH,
        channels=TARGET_CHANNELS,
    )


class OnnxAsrEventHandler(AsyncEventHandler):
    """Event handler for clients using ONNX ASR models."""

    def __init__(
        self,
        wyoming_info: Info,
        cli_args: argparse.Namespace,
        model: Any,
        model_lock: asyncio.Lock,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.cli_args = cli_args
        self.wyoming_info_event = wyoming_info.event()
        self.model = model
        self.model_lock = model_lock
        self.audio_converter = _new_audio_converter()
        self.audio_buffer: bytearray | None = None
        self.language: str | None = None

    async def handle_event(self, event: Event) -> bool:
        if AudioStart.is_type(event.type):
            audio_start = AudioStart.from_event(event)
            self.audio_buffer = bytearray()
            self.audio_converter = _new_audio_converter()
            _LOGGER.debug(
                "Audio started: %d Hz, %d-bit, %d channel(s)",
                audio_start.rate,
                audio_start.width * 8,
                audio_start.channels,
            )
            return True

        if AudioChunk.is_type(event.type):
            chunk = self.audio_converter.convert(AudioChunk.from_event(event))
            if self.audio_buffer is None:
                self.audio_buffer = bytearray()
            self.audio_buffer.extend(chunk.audio)
            return True

        if AudioStop.is_type(event.type):
            _LOGGER.debug("Audio stopped. Transcribing...")

            audio_bytes = bytes(self.audio_buffer) if self.audio_buffer else b""
            client_language = self.language
            self.audio_buffer = None
            self.language = None

            if not audio_bytes:
                await self.write_event(Transcript(text="").event())
                return True

            audio_s16 = np.frombuffer(audio_bytes, dtype=np.int16)
            audio_f32 = audio_s16.astype(np.float32) / 32768.0

            recognize_kwargs: dict[str, Any] = {"sample_rate": TARGET_SAMPLE_RATE}

            # An explicit --language from the CLI overrides the client's language;
            # otherwise, we use the language from the HA request.
            if self.cli_args.language is not None:
                recognize_kwargs["language"] = self.cli_args.language
            elif client_language:
                # 'ru-RU' -> 'ru'
                recognize_kwargs["language"] = (
                    client_language.replace("_", "-").split("-")[0].lower()
                )

            _LOGGER.debug(
                "Recognizing %.2f s of audio (language=%s)",
                len(audio_f32) / TARGET_SAMPLE_RATE,
                recognize_kwargs.get("language", "default"),
            )

            try:
                async with self.model_lock:
                    transcription = await asyncio.to_thread(
                        self.model.recognize, audio_f32, **recognize_kwargs
                    )
            except Exception as err:
                _LOGGER.exception("Recognition failed")
                await self.write_event(
                    Error(text=str(err), code="recognition-error").event()
                )
                return True

            text = (transcription or "").strip()
            _LOGGER.debug("Transcription: %s", text)

            await self.write_event(Transcript(text=text).event())
            _LOGGER.debug("Completed request")
            return True

        if Transcribe.is_type(event.type):
            transcribe = Transcribe.from_event(event)
            self.language = transcribe.language
            self.audio_buffer = None
            return True

        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info_event)
            _LOGGER.debug("Sent info")
            return True

        return True