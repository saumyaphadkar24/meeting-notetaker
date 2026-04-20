from __future__ import annotations

import numpy as np
import pytest

from src.config.models import DetectionConfig
from src.detection.classifier import AudioClassifier, _beat_strength, _harmonic_ratio
from tests.helpers import music_audio, silence_audio, voiced_audio_low

SR = 16000


def _make_classifier(**overrides) -> AudioClassifier:
    config = DetectionConfig(**overrides) if overrides else DetectionConfig()
    return AudioClassifier(config)


def test_silence_classified_as_silence():
    clf = _make_classifier()
    result = clf.classify(silence_audio(2.0), SR)
    assert result.is_silence is True
    assert result.is_music is False
    assert result.speech_ratio == 0.0


def test_below_threshold_energy_is_silence():
    clf = _make_classifier(silence_rms_threshold=0.9)
    audio = np.full(SR * 2, 0.01, dtype=np.float32)
    result = clf.classify(audio, SR)
    assert result.is_silence is True


def test_music_classified_as_music():
    clf = _make_classifier(music_beat_threshold=0.30, music_harmonic_threshold=0.30)
    result = clf.classify(music_audio(6.0), SR)
    assert result.is_silence is False
    assert result.is_music is True


def test_voiced_audio_not_classified_as_silence():
    clf = _make_classifier()
    result = clf.classify(voiced_audio_low(5.0), SR)
    assert result.is_silence is False


def test_beat_strength_music_higher_than_voiced():
    bs_music = _beat_strength(music_audio(6.0), SR)
    bs_voice = _beat_strength(voiced_audio_low(5.0), SR)
    assert bs_music > bs_voice


def test_harmonic_ratio_music_above_threshold():
    ratio = _harmonic_ratio(music_audio(6.0))
    assert ratio > 0.30


def test_harmonic_ratio_silence_is_zero():
    ratio = _harmonic_ratio(silence_audio(2.0))
    assert ratio == 0.0


def test_classify_result_fields_are_in_range():
    clf = _make_classifier()
    result = clf.classify(voiced_audio_low(5.0), SR)
    assert 0.0 <= result.speech_ratio <= 1.0
    assert 0.0 <= result.beat_strength <= 1.0
    assert 0.0 <= result.harmonic_ratio <= 1.0
