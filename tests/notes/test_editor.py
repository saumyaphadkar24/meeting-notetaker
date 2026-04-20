from __future__ import annotations

import io
import time
from unittest.mock import patch

import pytest

from src.config.models import NotesConfig
from src.notes.editor import NoteEditor
from src.notes.models import Note


def _make_editor(hotkey: str = "n") -> NoteEditor:
    return NoteEditor(NotesConfig(enabled=True, hotkey=hotkey))


# --- Note model ---

def test_note_stores_text_and_timestamp():
    ts = time.time()
    note = Note(text="my note", timestamp=ts)
    assert note.text == "my note"
    assert note.timestamp == ts


# --- _capture_note ---

def test_capture_note_calls_callback(monkeypatch):
    editor = _make_editor()
    received: list[Note] = []
    editor._on_note = received.append

    monkeypatch.setattr("builtins.input", lambda: "JWT decision made")
    editor._capture_note()

    assert len(received) == 1
    assert received[0].text == "JWT decision made"


def test_capture_note_strips_whitespace(monkeypatch):
    editor = _make_editor()
    received: list[Note] = []
    editor._on_note = received.append

    monkeypatch.setattr("builtins.input", lambda: "  trailing spaces  ")
    editor._capture_note()

    assert received[0].text == "trailing spaces"


def test_capture_note_discards_empty_input(monkeypatch):
    editor = _make_editor()
    received: list[Note] = []
    editor._on_note = received.append

    monkeypatch.setattr("builtins.input", lambda: "   ")
    editor._capture_note()

    assert received == []


def test_capture_note_discards_on_eof(monkeypatch):
    editor = _make_editor()
    received: list[Note] = []
    editor._on_note = received.append

    monkeypatch.setattr("builtins.input", lambda: (_ for _ in ()).throw(EOFError))
    editor._capture_note()

    assert received == []


def test_capture_note_timestamp_is_recent(monkeypatch):
    editor = _make_editor()
    received: list[Note] = []
    editor._on_note = received.append

    before = time.time()
    monkeypatch.setattr("builtins.input", lambda: "action item")
    editor._capture_note()
    after = time.time()

    assert before <= received[0].timestamp <= after


def test_capture_note_no_callback_does_not_raise(monkeypatch):
    editor = _make_editor()
    editor._on_note = None
    monkeypatch.setattr("builtins.input", lambda: "some note")
    editor._capture_note()  # should not raise


# --- lifecycle ---

def test_start_sets_active():
    editor = _make_editor()
    editor.start(on_note=lambda n: None)
    assert editor._active is True
    editor.stop()


def test_stop_clears_active_and_callback():
    editor = _make_editor()
    editor.start(on_note=lambda n: None)
    editor.stop()
    assert editor._active is False
    assert editor._on_note is None


def test_listen_exits_immediately_when_stdin_not_tty():
    editor = _make_editor()
    editor.start(on_note=lambda n: None)
    # In the test environment stdin is not a TTY, so the thread exits quickly
    assert editor._thread is not None
    editor._thread.join(timeout=1.0)
    assert not editor._thread.is_alive()
    editor.stop()


def test_stop_before_start_does_not_raise():
    editor = _make_editor()
    editor.stop()
