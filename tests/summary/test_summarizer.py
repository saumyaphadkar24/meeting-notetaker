from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.config.models import SummarizerConfig
from src.storage.models import SessionFiles
from src.summary.summarizer import Summarizer


def _config(enabled: bool = True) -> SummarizerConfig:
    return SummarizerConfig(enabled=enabled, ollama_host="http://localhost:11434", ollama_model="llama3.2:3b")


def _files(tmp_path: Path, with_notes: bool = False) -> SessionFiles:
    transcript = tmp_path / "2024-01-15_14-32-07.txt"
    transcript.write_text("Meeting Session: 2024-01-15 14:32:07\n---\n[14:32:11] Hello world\n---\n")
    notes = None
    if with_notes:
        notes = tmp_path / "2024-01-15_14-32-07_notes.txt"
        notes.write_text("[14:33:02] decided on JWT\n")
    return SessionFiles(
        transcript_path=transcript,
        notes_path=notes,
        session_start=datetime(2024, 1, 15, 14, 32, 7),
        duration_sec=2832.0,
        speaker_count=3,
    )


def _mock_response(text: str = "Summary text") -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"response": text}
    return resp


# --- disabled ---

def test_summarize_returns_none_when_disabled(tmp_path):
    summarizer = Summarizer(_config(enabled=False))
    result = summarizer.summarize(_files(tmp_path))
    assert result is None


# --- Ollama unavailable ---

def test_summarize_returns_none_on_connect_error(tmp_path):
    summarizer = Summarizer(_config())
    with patch("httpx.post", side_effect=httpx.ConnectError("refused")):
        result = summarizer.summarize(_files(tmp_path))
    assert result is None


def test_summarize_returns_none_on_http_error(tmp_path):
    summarizer = Summarizer(_config())
    mock_resp = MagicMock()
    mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
        "500", request=MagicMock(), response=MagicMock()
    )
    with patch("httpx.post", return_value=mock_resp):
        result = summarizer.summarize(_files(tmp_path))
    assert result is None


def test_summarize_returns_none_on_timeout(tmp_path):
    summarizer = Summarizer(_config())
    with patch("httpx.post", side_effect=httpx.TimeoutException("timeout")):
        result = summarizer.summarize(_files(tmp_path))
    assert result is None


# --- successful summarization ---

def test_summarize_writes_summary_file(tmp_path):
    summarizer = Summarizer(_config())
    with patch("httpx.post", return_value=_mock_response("The summary.")):
        path = summarizer.summarize(_files(tmp_path))
    assert path is not None
    assert path.exists()
    assert path.read_text() == "The summary."


def test_summarize_path_ends_with_summary(tmp_path):
    summarizer = Summarizer(_config())
    with patch("httpx.post", return_value=_mock_response("ok")):
        path = summarizer.summarize(_files(tmp_path))
    assert path.name.endswith("_summary.txt")


def test_summarize_uses_hybrid_prompt_when_notes_exist(tmp_path):
    summarizer = Summarizer(_config())
    captured: list[dict] = []

    def fake_post(url, json, timeout):
        captured.append(json)
        return _mock_response("ok")

    with patch("httpx.post", side_effect=fake_post):
        summarizer.summarize(_files(tmp_path, with_notes=True))

    prompt = captured[0]["prompt"]
    assert "decided on JWT" in prompt
    assert "Your Notes:" in prompt


def test_summarize_uses_transcript_only_prompt_when_no_notes(tmp_path):
    summarizer = Summarizer(_config())
    captured: list[dict] = []

    def fake_post(url, json, timeout):
        captured.append(json)
        return _mock_response("ok")

    with patch("httpx.post", side_effect=fake_post):
        summarizer.summarize(_files(tmp_path, with_notes=False))

    prompt = captured[0]["prompt"]
    assert "Your Notes:" not in prompt


def test_summarize_sends_correct_model(tmp_path):
    summarizer = Summarizer(_config())
    captured: list[dict] = []

    def fake_post(url, json, timeout):
        captured.append(json)
        return _mock_response("ok")

    with patch("httpx.post", side_effect=fake_post):
        summarizer.summarize(_files(tmp_path))

    assert captured[0]["model"] == "llama3.2:3b"


def test_summarize_includes_header_in_prompt(tmp_path):
    summarizer = Summarizer(_config())
    captured: list[dict] = []

    def fake_post(url, json, timeout):
        captured.append(json)
        return _mock_response("ok")

    with patch("httpx.post", side_effect=fake_post):
        summarizer.summarize(_files(tmp_path))

    prompt = captured[0]["prompt"]
    assert "2024-01-15" in prompt


def test_summarize_stream_is_false(tmp_path):
    summarizer = Summarizer(_config())
    captured: list[dict] = []

    def fake_post(url, json, timeout):
        captured.append(json)
        return _mock_response("ok")

    with patch("httpx.post", side_effect=fake_post):
        summarizer.summarize(_files(tmp_path))

    assert captured[0]["stream"] is False
