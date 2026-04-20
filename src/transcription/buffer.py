from __future__ import annotations

import numpy as np

_SILENCE_RMS = 0.01


class AudioBuffer:
    """Accumulates audio chunks and flushes when sustained silence is detected.

    Silence is measured by RMS energy, not VAD — VAD belongs in the detection layer.
    `flush()` returns the accumulated speech audio and resets once enough silence has
    elapsed. `force_flush()` returns whatever is buffered regardless of silence state,
    used at session end to avoid losing the final utterance.
    """

    def __init__(self, sample_rate: int, silence_threshold_sec: float) -> None:
        self._sr = sample_rate
        self._silence_min_samples = int(sample_rate * silence_threshold_sec)
        self._chunks: list[np.ndarray] = []
        self._silence_samples: int = 0
        self._has_speech: bool = False
        self._start_time: float = 0.0

    def push(self, chunk: np.ndarray, timestamp: float) -> None:
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        if rms < _SILENCE_RMS:
            self._silence_samples += len(chunk)
            if self._has_speech:
                self._chunks.append(chunk)
        else:
            if not self._has_speech:
                self._start_time = timestamp
            self._has_speech = True
            self._silence_samples = 0
            self._chunks.append(chunk)

    def flush(self) -> np.ndarray | None:
        if not self._has_speech:
            return None
        if self._silence_samples < self._silence_min_samples:
            return None
        return self._collect()

    def force_flush(self) -> np.ndarray | None:
        if not self._chunks:
            return None
        return self._collect()

    def clear(self) -> None:
        self._chunks.clear()
        self._silence_samples = 0
        self._has_speech = False
        self._start_time = 0.0

    @property
    def start_time(self) -> float:
        return self._start_time

    def _collect(self) -> np.ndarray:
        audio = np.concatenate(self._chunks)
        self.clear()
        return audio
