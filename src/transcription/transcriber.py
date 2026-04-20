from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

import numpy as np
from faster_whisper import WhisperModel

from src.config.models import TranscriberConfig
from src.transcription.buffer import AudioBuffer
from src.transcription.models import TranscriptSegment

logger = logging.getLogger(__name__)

SegmentCallback = Callable[[TranscriptSegment], None]


class Transcriber:
    def __init__(self, config: TranscriberConfig) -> None:
        self._config = config
        self._model = WhisperModel(
            config.model_size,
            device=config.device,
            compute_type=config.compute_type,
        )
        self._buffer = AudioBuffer(16000, config.silence_threshold_sec)
        self._on_segment: SegmentCallback | None = None
        self._active = False

        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="transcriber")
        self._thread.start()

    def start(self, on_segment: SegmentCallback) -> None:
        self._on_segment = on_segment
        self._buffer.clear()
        self._active = True
        logger.info("Transcriber started")

    def stop(self) -> None:
        self._active = False
        self._on_segment = None
        self._buffer.clear()
        logger.info("Transcriber stopped")

    def feed(self, chunk: np.ndarray, timestamp: float) -> None:
        if not self._active:
            return
        self._buffer.push(chunk, timestamp)
        audio = self._buffer.flush()
        if audio is not None:
            self._enqueue(audio, self._buffer.start_time)

    def flush(self) -> None:
        if not self._active:
            return
        audio = self._buffer.force_flush()
        if audio is not None:
            self._enqueue(audio, self._buffer.start_time)
        self._queue.join()

    def _enqueue(self, audio: np.ndarray, start_time: float) -> None:
        self._queue.put((audio, start_time))

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                audio, start_time = item
                self._transcribe(audio, start_time)
            finally:
                self._queue.task_done()

    def _transcribe(self, audio: np.ndarray, start_time: float) -> None:
        duration = len(audio) / 16000
        if duration < self._config.min_speech_duration_sec:
            logger.debug("Segment too short (%.2fs) — dropped", duration)
            return

        try:
            segments, _ = self._model.transcribe(
                audio,
                language=self._config.language,
                vad_filter=False,
            )
            text_parts: list[str] = []
            log_probs: list[float] = []
            for seg in segments:
                if seg.text.strip():
                    text_parts.append(seg.text.strip())
                    log_probs.append(seg.avg_logprob)

            if not text_parts:
                return

            text = " ".join(text_parts)
            confidence = float(np.clip(np.exp(np.mean(log_probs)), 0.0, 1.0))
            end_time = start_time + duration

            segment = TranscriptSegment(
                text=text,
                start_time=start_time,
                end_time=end_time,
                confidence=confidence,
            )
            if self._on_segment is not None:
                self._on_segment(segment)

        except Exception:
            logger.exception("Transcription failed for %.2fs segment", duration)
