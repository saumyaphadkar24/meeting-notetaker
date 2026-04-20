from __future__ import annotations

import logging
import time
import threading
from collections.abc import Callable

import numpy as np
import sounddevice as sd

from src.config.models import AudioConfig

logger = logging.getLogger(__name__)

AudioChunkCallback = Callable[[np.ndarray, float], None]

_DTYPE = "float32"


class AudioCapture:
    def __init__(self, config: AudioConfig) -> None:
        self._config = config
        self._on_chunk: AudioChunkCallback | None = None
        self._streams: list[sd.InputStream] = []
        self._lock = threading.Lock()
        self._mic_buffer: np.ndarray = np.array([], dtype=_DTYPE)
        self._sys_buffer: np.ndarray = np.array([], dtype=_DTYPE)
        self._dual = config.sys_device_index is not None

    def start(self, on_chunk: AudioChunkCallback) -> None:
        self._on_chunk = on_chunk
        sr = self._config.sample_rate
        blocksize = int(sr * 0.03)  # 30ms blocks match VAD frame size

        mic_stream = sd.InputStream(
            device=self._config.mic_device_index,
            channels=self._config.channels,
            samplerate=sr,
            dtype=_DTYPE,
            blocksize=blocksize,
            callback=self._mic_callback,
        )
        self._streams.append(mic_stream)
        mic_stream.start()
        logger.info("Mic stream started (device=%s)", self._config.mic_device_index)

        if self._dual:
            sys_stream = sd.InputStream(
                device=self._config.sys_device_index,
                channels=self._config.channels,
                samplerate=sr,
                dtype=_DTYPE,
                blocksize=blocksize,
                callback=self._sys_callback,
            )
            self._streams.append(sys_stream)
            sys_stream.start()
            logger.info("System audio stream started (device=%s)", self._config.sys_device_index)

    def stop(self) -> None:
        for stream in self._streams:
            stream.stop()
            stream.close()
        self._streams.clear()
        self._on_chunk = None
        logger.info("AudioCapture stopped")

    def _mic_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.warning("Mic stream status: %s", status)
        chunk = indata[:, 0].copy()
        if self._dual:
            self._merge(chunk, source="mic")
        else:
            self._emit(chunk)

    def _sys_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.warning("System audio stream status: %s", status)
        chunk = indata[:, 0].copy()
        self._merge(chunk, source="sys")

    def _merge(self, chunk: np.ndarray, source: str) -> None:
        with self._lock:
            if source == "mic":
                self._mic_buffer = np.concatenate([self._mic_buffer, chunk])
            else:
                self._sys_buffer = np.concatenate([self._sys_buffer, chunk])

            min_len = min(len(self._mic_buffer), len(self._sys_buffer))
            if min_len == 0:
                return

            mixed = (self._mic_buffer[:min_len] + self._sys_buffer[:min_len]) / 2.0
            self._mic_buffer = self._mic_buffer[min_len:]
            self._sys_buffer = self._sys_buffer[min_len:]

        self._emit(mixed)

    def _emit(self, chunk: np.ndarray) -> None:
        if self._on_chunk is not None:
            self._on_chunk(chunk, time.time())
