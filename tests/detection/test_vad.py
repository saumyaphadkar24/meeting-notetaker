from __future__ import annotations

import numpy as np

from src.detection.vad import VoiceActivityDetector
from tests.helpers import silence_audio

SR = 16000


def _make_vad() -> VoiceActivityDetector:
    return VoiceActivityDetector(aggressiveness=2, sample_rate=SR)


def test_silence_returns_zero():
    vad = _make_vad()
    assert vad.speech_ratio(silence_audio(2.0)) == 0.0


def test_empty_input_returns_zero():
    vad = _make_vad()
    assert vad.speech_ratio(np.array([], dtype=np.float32)) == 0.0


def test_audio_shorter_than_one_frame_returns_zero():
    vad = _make_vad()
    short = np.zeros(100, dtype=np.float32)  # 100 samples < 480 (30ms frame)
    assert vad.speech_ratio(short) == 0.0


def test_returns_float_in_range():
    vad = _make_vad()
    audio = np.random.default_rng(42).uniform(-0.5, 0.5, SR * 2).astype(np.float32)
    ratio = vad.speech_ratio(audio)
    assert 0.0 <= ratio <= 1.0


def test_clips_values_before_int16_conversion():
    vad = _make_vad()
    loud = np.full(SR * 2, 5.0, dtype=np.float32)
    ratio = vad.speech_ratio(loud)
    assert 0.0 <= ratio <= 1.0
