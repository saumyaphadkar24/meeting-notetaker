from __future__ import annotations

import numpy as np
import pytest

from src.config.models import DetectionConfig
from src.detection.classifier import ClassificationResult
from src.detection.detector import MeetingDetector
from src.detection.state import AudioState
from tests.helpers import silence_audio

SR = 16000
CHUNK = int(SR * 0.03)  # 30ms


def _silence_result() -> ClassificationResult:
    return ClassificationResult(is_silence=True, is_music=False, speech_ratio=0.0, beat_strength=0.0, harmonic_ratio=0.0)


def _music_result() -> ClassificationResult:
    return ClassificationResult(is_silence=False, is_music=True, speech_ratio=0.1, beat_strength=0.6, harmonic_ratio=0.5)


def _speech_result() -> ClassificationResult:
    return ClassificationResult(is_silence=False, is_music=False, speech_ratio=0.6, beat_strength=0.1, harmonic_ratio=0.2)


def _feed_full_window(detector: MeetingDetector, chunk: np.ndarray) -> None:
    config = detector._config
    n_chunks = int(config.analysis_window_sec * SR / CHUNK) + 1
    for _ in range(n_chunks):
        detector.feed(chunk, 0.0)
    detector.flush()


def test_initial_state_is_idle():
    config = DetectionConfig(analysis_window_sec=1)
    detector = MeetingDetector(config)
    assert detector.state == AudioState.IDLE
    detector.stop()


def test_silence_keeps_idle_state(mocker):
    config = DetectionConfig(analysis_window_sec=1, smoothing_windows=1)
    detector = MeetingDetector(config)
    mocker.patch.object(detector._classifier, "classify", return_value=_silence_result())
    _feed_full_window(detector, np.zeros(CHUNK, dtype=np.float32))
    assert detector.state == AudioState.IDLE
    detector.stop()


def test_music_transitions_to_non_meeting(mocker):
    config = DetectionConfig(analysis_window_sec=1, smoothing_windows=1)
    detector = MeetingDetector(config)
    mocker.patch.object(detector._classifier, "classify", return_value=_music_result())
    _feed_full_window(detector, np.ones(CHUNK, dtype=np.float32) * 0.1)
    assert detector.state == AudioState.NON_MEETING
    detector.stop()


def test_multi_speaker_speech_transitions_to_meeting(mocker):
    config = DetectionConfig(analysis_window_sec=1, smoothing_windows=1, min_speakers_for_meeting=2)
    detector = MeetingDetector(config)
    mocker.patch.object(detector._classifier, "classify", return_value=_speech_result())
    mocker.patch.object(detector._speaker, "speaker_count", return_value=2)
    _feed_full_window(detector, np.ones(CHUNK, dtype=np.float32) * 0.1)
    assert detector.state == AudioState.MEETING
    detector.stop()


def test_smoothing_prevents_single_window_flip(mocker):
    config = DetectionConfig(analysis_window_sec=1, smoothing_windows=3)
    detector = MeetingDetector(config)
    silence = _silence_result()
    music = _music_result()
    call_count = [0]

    def alternate(window, sr):
        call_count[0] += 1
        return music if call_count[0] == 1 else silence

    mocker.patch.object(detector._classifier, "classify", side_effect=alternate)
    _feed_full_window(detector, np.zeros(CHUNK, dtype=np.float32))
    _feed_full_window(detector, np.zeros(CHUNK, dtype=np.float32))
    _feed_full_window(detector, np.zeros(CHUNK, dtype=np.float32))
    # 1 music + 2 silence → majority silence → IDLE
    assert detector.state == AudioState.IDLE
    detector.stop()


def test_state_change_callback_is_called(mocker):
    config = DetectionConfig(analysis_window_sec=1, smoothing_windows=1)
    detector = MeetingDetector(config)
    mocker.patch.object(detector._classifier, "classify", return_value=_music_result())
    states: list[AudioState] = []
    detector.on_state_change(states.append)
    _feed_full_window(detector, np.ones(CHUNK, dtype=np.float32) * 0.1)
    assert AudioState.NON_MEETING in states
    detector.stop()


def test_audio_level_tracks_rms():
    config = DetectionConfig(analysis_window_sec=1)
    detector = MeetingDetector(config)
    chunk = np.full(CHUNK, 0.5, dtype=np.float32)
    detector.feed(chunk, 0.0)
    expected_rms = float(np.sqrt(np.mean(chunk ** 2)))
    assert abs(detector.audio_level - expected_rms) < 1e-5
    detector.stop()


def test_stop_is_clean():
    config = DetectionConfig(analysis_window_sec=1)
    detector = MeetingDetector(config)
    detector.stop()
    assert not detector._thread.is_alive()
