from __future__ import annotations

import webrtcvad
import numpy as np


class VoiceActivityDetector:
    def __init__(self, aggressiveness: int, sample_rate: int) -> None:
        self._vad = webrtcvad.Vad(aggressiveness)
        self._sample_rate = sample_rate
        self._frame_samples = int(sample_rate * 0.03)  # 30ms

    def speech_ratio(self, audio: np.ndarray) -> float:
        if audio.size == 0:
            return 0.0
        frames = self._split_frames(audio)
        if not frames:
            return 0.0
        voiced = sum(1 for f in frames if self._is_speech(f))
        return voiced / len(frames)

    def _split_frames(self, audio: np.ndarray) -> list[np.ndarray]:
        n = len(audio) // self._frame_samples
        return [audio[i * self._frame_samples:(i + 1) * self._frame_samples] for i in range(n)]

    def _is_speech(self, frame: np.ndarray) -> bool:
        pcm = (np.clip(frame, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        try:
            return self._vad.is_speech(pcm, self._sample_rate)
        except Exception:
            return False
