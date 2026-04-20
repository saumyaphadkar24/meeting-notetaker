from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.config.models import TranscriberConfig
from src.transcription.models import TranscriptSegment
from src.transcription.transcriber import Transcriber

SR = 16000
CHUNK = int(SR * 0.03)


def _mock_segment(text: str = "hello world", avg_logprob: float = -0.2):
    seg = SimpleNamespace(text=text, avg_logprob=avg_logprob)
    return seg


def _make_transcriber(mocker, segments=None, min_speech_sec: float = 0.5):
    if segments is None:
        segments = [_mock_segment()]

    mock_model = MagicMock()
    mock_model.transcribe.return_value = (iter(segments), SimpleNamespace())
    mocker.patch("src.transcription.transcriber.WhisperModel", return_value=mock_model)

    config = TranscriberConfig(
        model_size="base",
        min_speech_duration_sec=min_speech_sec,
        silence_threshold_sec=0.1,
    )
    return Transcriber(config), mock_model


# --- lifecycle ---

def test_feed_ignored_before_start(mocker):
    t, model = _make_transcriber(mocker)
    t.feed(np.ones(CHUNK, dtype=np.float32) * 0.5, 0.0)
    t.flush()
    model.transcribe.assert_not_called()


def test_stop_clears_active_state(mocker):
    t, _ = _make_transcriber(mocker)
    t.start(on_segment=lambda s: None)
    t.stop()
    assert t._active is False


# --- segment emission ---

def test_segment_emitted_after_silence(mocker):
    t, _ = _make_transcriber(mocker, min_speech_sec=0.0)
    received: list[TranscriptSegment] = []
    t.start(on_segment=received.append)

    speech = np.ones(SR, dtype=np.float32) * 0.5         # 1s voiced
    silence = np.zeros(int(SR * 0.2), dtype=np.float32)  # 0.2s silence > 0.1s threshold

    t.feed(speech, timestamp=1.0)
    t.feed(silence, timestamp=2.0)
    t.flush()

    assert len(received) == 1
    assert received[0].text == "hello world"


def test_segment_has_correct_types(mocker):
    t, _ = _make_transcriber(mocker, min_speech_sec=0.0)
    received: list[TranscriptSegment] = []
    t.start(on_segment=received.append)

    t.feed(np.ones(SR, dtype=np.float32) * 0.5, 1.0)
    t.feed(np.zeros(int(SR * 0.2), dtype=np.float32), 2.0)
    t.flush()

    assert received
    s = received[0]
    assert isinstance(s.text, str)
    assert isinstance(s.start_time, float)
    assert isinstance(s.end_time, float)
    assert 0.0 <= s.confidence <= 1.0


def test_short_segment_is_dropped(mocker):
    t, model = _make_transcriber(mocker, min_speech_sec=2.0)
    received: list[TranscriptSegment] = []
    t.start(on_segment=received.append)

    # Feed 0.5s of speech — shorter than min_speech_duration_sec=2.0
    t.feed(np.ones(int(SR * 0.5), dtype=np.float32) * 0.5, 1.0)
    t.flush()

    assert received == []
    model.transcribe.assert_not_called()


def test_empty_whisper_output_emits_nothing(mocker):
    t, _ = _make_transcriber(mocker, segments=[])
    received: list[TranscriptSegment] = []
    t.start(on_segment=received.append)

    t.feed(np.ones(SR, dtype=np.float32) * 0.5, 1.0)
    t.feed(np.zeros(int(SR * 0.2), dtype=np.float32), 2.0)
    t.flush()

    assert received == []


def test_flush_transcribes_remaining_buffer(mocker):
    t, _ = _make_transcriber(mocker, min_speech_sec=0.0)
    received: list[TranscriptSegment] = []
    t.start(on_segment=received.append)

    # Feed speech but no silence — buffer holds it
    t.feed(np.ones(SR, dtype=np.float32) * 0.5, 1.0)
    assert received == []

    # force_flush via flush()
    t.flush()
    assert len(received) == 1


def test_multiple_segments_emitted(mocker):
    two_segs = [_mock_segment("first"), _mock_segment("second")]
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (iter(two_segs), SimpleNamespace())
    mocker.patch("src.transcription.transcriber.WhisperModel", return_value=mock_model)

    config = TranscriberConfig(min_speech_duration_sec=0.0, silence_threshold_sec=0.1)
    t = Transcriber(config)
    received: list[TranscriptSegment] = []
    t.start(on_segment=received.append)

    t.feed(np.ones(SR, dtype=np.float32) * 0.5, 1.0)
    t.feed(np.zeros(int(SR * 0.2), dtype=np.float32), 2.0)
    t.flush()

    assert len(received) == 1
    assert "first" in received[0].text
    assert "second" in received[0].text
