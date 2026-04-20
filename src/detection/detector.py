from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable

import numpy as np

from src.config.models import DetectionConfig
from src.detection.classifier import AudioClassifier, ClassificationResult
from src.detection.speaker import SpeakerTracker
from src.detection.state import AudioState

logger = logging.getLogger(__name__)

StateChangeCallback = Callable[[AudioState], None]

_SR = 16000


class MeetingDetector:
    def __init__(self, config: DetectionConfig) -> None:
        self._config = config
        self._classifier = AudioClassifier(config)
        self._speaker = SpeakerTracker(config.speaker_diversity_threshold)

        self._state = AudioState.IDLE
        self._state_lock = threading.Lock()
        self._state_callback: StateChangeCallback | None = None

        self._window: list[np.ndarray] = []
        self._window_target = int(_SR * config.analysis_window_sec)
        self._window_samples = 0
        self._recent: list[str] = []
        self._audio_level: float = 0.0

        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=2)
        self._thread = threading.Thread(target=self._worker, daemon=True, name="detector-analysis")
        self._thread.start()

    def feed(self, chunk: np.ndarray, timestamp: float) -> None:
        self._audio_level = float(np.sqrt(np.mean(chunk ** 2)))
        self._window.append(chunk.copy())
        self._window_samples += len(chunk)

        if self._window_samples >= self._window_target:
            window = np.concatenate(self._window)
            self._window.clear()
            self._window_samples = 0
            try:
                self._queue.put_nowait(window)
            except queue.Full:
                logger.debug("Analysis queue full — skipping window")

    def on_state_change(self, callback: StateChangeCallback) -> None:
        self._state_callback = callback

    def flush(self) -> None:
        self._queue.join()

    def stop(self) -> None:
        self._queue.put(None)
        self._queue.join()
        self._thread.join(timeout=5.0)

    @property
    def state(self) -> AudioState:
        with self._state_lock:
            return self._state

    @property
    def speaker_count(self) -> int:
        with self._state_lock:
            return self._speaker.speaker_count()

    @property
    def audio_level(self) -> float:
        return self._audio_level

    def _worker(self) -> None:
        while True:
            window = self._queue.get()
            try:
                if window is None:
                    return
                self._analyze(window)
            finally:
                self._queue.task_done()

    def _analyze(self, window: np.ndarray) -> None:
        result = self._classifier.classify(window, _SR)
        label = self._label(result, window)

        with self._state_lock:
            self._recent.append(label)
            if len(self._recent) > self._config.smoothing_windows:
                self._recent.pop(0)
            new_state = self._majority_state()
            if new_state == self._state:
                return
            if new_state == AudioState.IDLE:
                self._speaker.reset()
            self._state = new_state

        logger.info("State → %s", new_state.value)
        if self._state_callback is not None:
            self._state_callback(new_state)

    def _label(self, result: ClassificationResult, window: np.ndarray) -> str:
        if result.is_silence:
            return "silence"
        if result.is_music:
            return "non_meeting"
        with self._state_lock:
            self._speaker.add_segment(window, _SR)
            count = self._speaker.speaker_count()
        if count >= self._config.min_speakers_for_meeting:
            return "meeting"
        return "non_meeting"

    def _majority_state(self) -> AudioState:
        if not self._recent:
            return AudioState.IDLE
        counts: dict[str, int] = {"silence": 0, "meeting": 0, "non_meeting": 0}
        for r in self._recent:
            counts[r] += 1
        dominant = max(counts, key=lambda k: counts[k])
        if dominant == "silence":
            return AudioState.IDLE
        if dominant == "meeting":
            return AudioState.MEETING
        return AudioState.NON_MEETING
