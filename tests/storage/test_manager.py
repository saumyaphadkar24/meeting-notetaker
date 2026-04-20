from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.config.models import StorageConfig
from src.notes.models import Note
from src.storage.manager import TranscriptManager
from src.storage.models import SessionFiles
from src.transcription.models import TranscriptSegment


def _make_manager(tmp_path: Path, notes_enabled: bool = False) -> TranscriptManager:
    config = StorageConfig(output_dir=tmp_path)
    return TranscriptManager(config)


def _open(mgr: TranscriptManager, speakers: int = 2, notes_enabled: bool = False) -> None:
    mgr.open_session(speaker_count_ref=lambda: speakers, notes_enabled=notes_enabled)


def _segment(text: str = "hello") -> TranscriptSegment:
    return TranscriptSegment(text=text, start_time=time.time(), end_time=time.time() + 1.0, confidence=0.9)


def _note(text: str = "action item") -> Note:
    return Note(text=text, timestamp=time.time())


# --- open_session ---

def test_open_creates_transcript_file(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr)
    files = list(tmp_path.glob("*.txt"))
    assert len(files) == 1
    assert files[0].name.endswith(".txt")
    assert not files[0].name.endswith("_notes.txt")


def test_open_transcript_has_header(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr)
    content = list(tmp_path.glob("*.txt"))[0].read_text()
    assert "Meeting Session:" in content
    assert "---" in content


def test_open_creates_notes_file_when_enabled(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr, notes_enabled=True)
    notes_files = list(tmp_path.glob("*_notes.txt"))
    assert len(notes_files) == 1


def test_open_no_notes_file_when_disabled(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr, notes_enabled=False)
    notes_files = list(tmp_path.glob("*_notes.txt"))
    assert notes_files == []


def test_open_session_idempotent(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr)
    _open(mgr)  # second call should be ignored
    assert len(list(tmp_path.glob("*.txt"))) == 1


# --- append_segment ---

def test_append_segment_writes_to_file(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr)
    mgr.append_segment(_segment("Hello world"))
    content = list(tmp_path.glob("[!*_notes]*.txt"))[0].read_text()
    assert "Hello world" in content


def test_append_segment_format_has_timestamp(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr)
    mgr.append_segment(_segment("test"))
    transcript = [f for f in tmp_path.glob("*.txt") if "_notes" not in f.name][0]
    lines = transcript.read_text().splitlines()

    segment_lines = [l for l in lines if l.startswith("[")]
    assert len(segment_lines) == 1
    assert segment_lines[0].startswith("[") and "]" in segment_lines[0]


def test_append_segment_no_session_does_not_raise(tmp_path):
    mgr = _make_manager(tmp_path)
    mgr.append_segment(_segment("orphan"))  # no session open


def test_append_multiple_segments(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr)
    mgr.append_segment(_segment("first"))
    mgr.append_segment(_segment("second"))
    transcript = [f for f in tmp_path.glob("*.txt") if "_notes" not in f.name][0]
    content = transcript.read_text()
    assert "first" in content
    assert "second" in content


# --- append_note ---

def test_append_note_writes_to_notes_file(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr, notes_enabled=True)
    mgr.append_note(_note("JWT decision"))
    notes_file = list(tmp_path.glob("*_notes.txt"))[0]
    assert "JWT decision" in notes_file.read_text()


def test_append_note_no_notes_path_does_not_raise(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr, notes_enabled=False)
    mgr.append_note(_note("silent note"))  # no notes_path, should silently skip


def test_append_note_no_session_does_not_raise(tmp_path):
    mgr = _make_manager(tmp_path)
    mgr.append_note(_note("orphan"))


# --- close_session ---

def test_close_appends_footer(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr, speakers=3)
    mgr.close_session()
    transcript = [f for f in tmp_path.glob("*.txt") if "_notes" not in f.name][0]
    content = transcript.read_text()
    assert "Session ended:" in content
    assert "Duration:" in content
    assert "Speakers detected: 3" in content


def test_close_emits_session_files(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr, speakers=2)
    received: list[SessionFiles] = []
    mgr.close_session(on_closed=received.append)
    assert len(received) == 1
    assert received[0].transcript_path.exists()
    assert received[0].speaker_count == 2


def test_close_session_files_notes_path_none_when_no_notes(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr, notes_enabled=False)
    received: list[SessionFiles] = []
    mgr.close_session(on_closed=received.append)
    assert received[0].notes_path is None


def test_close_session_files_notes_path_set_when_notes_written(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr, notes_enabled=True)
    mgr.append_note(_note("a note"))
    received: list[SessionFiles] = []
    mgr.close_session(on_closed=received.append)
    assert received[0].notes_path is not None
    assert received[0].notes_path.exists()


def test_close_without_open_does_not_raise(tmp_path):
    mgr = _make_manager(tmp_path)
    mgr.close_session()


def test_close_resets_session_so_new_can_open(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr)
    assert mgr._session is not None
    mgr.close_session()
    assert mgr._session is None
    _open(mgr)  # second open should succeed without raising
    assert mgr._session is not None
    mgr.close_session()


def test_duration_is_positive(tmp_path):
    mgr = _make_manager(tmp_path)
    _open(mgr)
    received: list[SessionFiles] = []
    mgr.close_session(on_closed=received.append)
    assert received[0].duration_sec >= 0
