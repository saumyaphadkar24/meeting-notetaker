from __future__ import annotations

import numpy as np
import pytest

from src.transcription.buffer import AudioBuffer

SR = 16000
CHUNK = int(SR * 0.03)  # 30ms


def _make_buffer(silence_sec: float = 1.5) -> AudioBuffer:
    return AudioBuffer(sample_rate=SR, silence_threshold_sec=silence_sec)


def _voiced(n: int = CHUNK) -> np.ndarray:
    return np.full(n, 0.5, dtype=np.float32)


def _silent(n: int = CHUNK) -> np.ndarray:
    return np.zeros(n, dtype=np.float32)


# --- flush before silence threshold ---

def test_flush_returns_none_with_no_audio():
    buf = _make_buffer()
    assert buf.flush() is None


def test_flush_returns_none_before_silence_threshold():
    buf = _make_buffer(silence_sec=1.5)
    buf.push(_voiced(), timestamp=0.0)
    assert buf.flush() is None


def test_flush_returns_none_with_only_silence():
    buf = _make_buffer()
    silence_samples = int(SR * 2.0)
    buf.push(_silent(silence_samples), timestamp=0.0)
    assert buf.flush() is None


# --- flush after silence threshold ---

def test_flush_returns_audio_after_sufficient_silence():
    buf = _make_buffer(silence_sec=0.5)
    buf.push(_voiced(SR), timestamp=1.0)  # 1s of speech
    silence_needed = int(SR * 0.5) + CHUNK
    buf.push(_silent(silence_needed), timestamp=2.0)
    result = buf.flush()
    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32


def test_flush_resets_buffer_after_returning():
    buf = _make_buffer(silence_sec=0.5)
    buf.push(_voiced(SR), timestamp=1.0)
    buf.push(_silent(SR), timestamp=2.0)
    buf.flush()
    # after flush the buffer is empty — next flush returns None
    assert buf.flush() is None


def test_flush_audio_contains_speech():
    buf = _make_buffer(silence_sec=0.5)
    speech = _voiced(SR)
    buf.push(speech, timestamp=1.0)
    buf.push(_silent(SR), timestamp=2.0)
    result = buf.flush()
    assert result is not None
    assert np.max(np.abs(result)) > 0.0


def test_start_time_captured_on_first_speech():
    buf = _make_buffer(silence_sec=0.5)
    buf.push(_voiced(), timestamp=5.0)
    assert buf.start_time == 5.0


# --- force_flush ---

def test_force_flush_returns_audio_without_silence():
    buf = _make_buffer(silence_sec=10.0)  # very long threshold
    buf.push(_voiced(SR), timestamp=1.0)
    result = buf.force_flush()
    assert result is not None
    assert len(result) == SR


def test_force_flush_returns_none_if_empty():
    buf = _make_buffer()
    assert buf.force_flush() is None


def test_force_flush_resets_buffer():
    buf = _make_buffer()
    buf.push(_voiced(SR), timestamp=1.0)
    buf.force_flush()
    assert buf.force_flush() is None


# --- clear ---

def test_clear_empties_buffer():
    buf = _make_buffer(silence_sec=0.5)
    buf.push(_voiced(SR), timestamp=1.0)
    buf.push(_silent(SR), timestamp=2.0)
    buf.clear()
    assert buf.flush() is None
    assert buf.force_flush() is None
