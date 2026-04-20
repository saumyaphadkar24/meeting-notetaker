from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from src.config.models import DetectionConfig
from src.detection.vad import VoiceActivityDetector


@dataclass
class ClassificationResult:
    is_silence: bool
    is_music: bool
    speech_ratio: float
    beat_strength: float
    harmonic_ratio: float


class AudioClassifier:
    def __init__(self, config: DetectionConfig) -> None:
        self._config = config
        self._vad = VoiceActivityDetector(config.vad_aggressiveness, 16000)

    def classify(self, window: np.ndarray, sr: int) -> ClassificationResult:
        rms = float(np.sqrt(np.mean(window ** 2)))
        if rms < self._config.silence_rms_threshold:
            return ClassificationResult(
                is_silence=True, is_music=False,
                speech_ratio=0.0, beat_strength=0.0, harmonic_ratio=0.0,
            )

        beat_strength = _beat_strength(window, sr)
        harmonic_ratio = _harmonic_ratio(window)
        speech_ratio = self._vad.speech_ratio(window)
        is_music = (
            beat_strength > self._config.music_beat_threshold
            and harmonic_ratio > self._config.music_harmonic_threshold
        )

        return ClassificationResult(
            is_silence=False,
            is_music=is_music,
            speech_ratio=speech_ratio,
            beat_strength=beat_strength,
            harmonic_ratio=harmonic_ratio,
        )


def _beat_strength(audio: np.ndarray, sr: int) -> float:
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
    if onset_env.size < 2:
        return 0.0
    peak = np.max(onset_env)
    if peak < 1e-8:
        return 0.0
    onset_env = onset_env / peak
    ac = np.correlate(onset_env, onset_env, mode="full")
    ac = ac[ac.size // 2:]
    ac = ac / (ac[0] + 1e-8)
    hop = 512
    # Lag range for 60–200 BPM
    min_lag = max(1, int(sr / hop * 60 / 200))
    max_lag = int(sr / hop * 60 / 60) + 1
    if max_lag >= len(ac):
        return 0.0
    return float(np.max(ac[min_lag:max_lag]))


def _harmonic_ratio(audio: np.ndarray) -> float:
    harmonic = librosa.effects.harmonic(audio)
    audio_energy = float(np.mean(audio ** 2))
    if audio_energy < 1e-10:
        return 0.0
    return float(min(np.mean(harmonic ** 2) / audio_energy, 1.0))
