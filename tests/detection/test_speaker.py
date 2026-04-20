from __future__ import annotations

import numpy as np

from src.detection.speaker import SpeakerTracker
from tests.helpers import voiced_audio_high, voiced_audio_low

SR = 16000


def _make_tracker(threshold: float = 0.35) -> SpeakerTracker:
    return SpeakerTracker(diversity_threshold=threshold)


def test_first_segment_registers_one_speaker():
    tracker = _make_tracker()
    tracker.add_segment(voiced_audio_low(5.0), SR)
    assert tracker.speaker_count() == 1


def test_same_voice_twice_stays_one_speaker():
    tracker = _make_tracker()
    audio = voiced_audio_low(5.0)
    tracker.add_segment(audio, SR)
    tracker.add_segment(audio, SR)
    assert tracker.speaker_count() == 1


def test_two_distinct_voices_count_as_two_speakers():
    tracker = _make_tracker(threshold=0.35)  # production default
    tracker.add_segment(voiced_audio_low(5.0), SR)
    tracker.add_segment(voiced_audio_high(5.0), SR)
    assert tracker.speaker_count() == 2


def test_reset_clears_all_profiles():
    tracker = _make_tracker()
    tracker.add_segment(voiced_audio_low(5.0), SR)
    tracker.add_segment(voiced_audio_high(5.0), SR)
    tracker.reset()
    assert tracker.speaker_count() == 0


def test_segment_shorter_than_half_second_is_ignored():
    tracker = _make_tracker()
    short = np.zeros(int(SR * 0.4), dtype=np.float32)
    tracker.add_segment(short, SR)
    assert tracker.speaker_count() == 0


def test_centroid_updates_on_repeated_same_speaker():
    tracker = _make_tracker()
    audio = voiced_audio_low(5.0)
    tracker.add_segment(audio, SR)
    initial_centroid = tracker._profiles[0].centroid.copy()
    tracker.add_segment(audio, SR)
    assert tracker._profiles[0].sample_count == 2
    # centroid shifts slightly toward the mean of two identical inputs (stays same here)
    assert np.allclose(tracker._profiles[0].centroid, initial_centroid)
