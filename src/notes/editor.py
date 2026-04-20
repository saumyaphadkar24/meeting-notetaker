from __future__ import annotations

import logging
import select
import sys
import threading
import time
from collections.abc import Callable

from src.config.models import NotesConfig
from src.notes.models import Note

logger = logging.getLogger(__name__)

NoteCallback = Callable[[Note], None]


class NoteEditor:
    """Listens for a hotkey on stdin and prompts the user for a timestamped note.

    The listener runs on a daemon thread using raw terminal mode (tty + termios)
    so single keypresses are detected without requiring Enter. When triggered, the
    terminal is temporarily restored to cooked mode for line input, then returned
    to raw mode. If stdin is not a TTY (e.g. in tests or piped input), the listener
    exits immediately — note capture can still be triggered programmatically via
    _capture_note() for testing purposes.
    """

    def __init__(self, config: NotesConfig) -> None:
        self._config = config
        self._on_note: NoteCallback | None = None
        self._active = False
        self._thread: threading.Thread | None = None

    def start(self, on_note: NoteCallback) -> None:
        self._on_note = on_note
        self._active = True
        self._thread = threading.Thread(
            target=self._listen, daemon=True, name="note-editor"
        )
        self._thread.start()
        logger.info("NoteEditor started (hotkey=%r)", self._config.hotkey)

    def stop(self) -> None:
        self._active = False
        self._on_note = None
        logger.info("NoteEditor stopped")

    def _listen(self) -> None:
        if not sys.stdin.isatty():
            return

        import termios
        import tty

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            while self._active:
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready:
                    continue
                key = sys.stdin.read(1)
                if key == self._config.hotkey:
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    self._capture_note()
                    if self._active:
                        tty.setraw(fd)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    def _capture_note(self) -> None:
        print("\n  Note: ", end="", flush=True)
        try:
            text = input().strip()
        except EOFError:
            return
        if not text:
            return
        if self._on_note is not None:
            self._on_note(Note(text=text, timestamp=time.time()))
