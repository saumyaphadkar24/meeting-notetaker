from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from src.config.models import StorageConfig
from src.notes.models import Note
from src.storage.models import Session, SessionFiles
from src.transcription.models import TranscriptSegment

logger = logging.getLogger(__name__)

SessionClosedCallback = Callable[[SessionFiles], None]


class TranscriptManager:
    def __init__(self, config: StorageConfig) -> None:
        self._config = config
        self._session: Session | None = None
        self._speaker_count_ref: Callable[[], int] | None = None
        self._lock = threading.Lock()

    def open_session(self, speaker_count_ref: Callable[[], int], notes_enabled: bool = False) -> None:
        with self._lock:
            if self._session is not None:
                logger.warning("open_session called while session already open — ignoring")
                return

            now = datetime.now()
            session_id = now.strftime("%Y-%m-%d_%H-%M-%S")
            output_dir = Path(self._config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            transcript_path = output_dir / f"{session_id}.txt"
            notes_path = output_dir / f"{session_id}_notes.txt" if notes_enabled else None

            self._session = Session(
                session_id=session_id,
                start_time=now,
                transcript_path=transcript_path,
                notes_path=notes_path,
            )
            self._speaker_count_ref = speaker_count_ref

            with transcript_path.open("w", encoding="utf-8") as f:
                f.write(f"Meeting Session: {now.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("---\n")

            if notes_path is not None:
                notes_path.touch()

            logger.info("Session opened: %s", session_id)

    def append_segment(self, segment: TranscriptSegment) -> None:
        with self._lock:
            if self._session is None:
                return
            ts = datetime.fromtimestamp(segment.start_time).strftime("%H:%M:%S")
            line = f"[{ts}] {segment.text}\n"
            with self._session.transcript_path.open("a", encoding="utf-8") as f:
                f.write(line)

    def append_note(self, note: Note) -> None:
        with self._lock:
            if self._session is None or self._session.notes_path is None:
                return
            ts = datetime.fromtimestamp(note.timestamp).strftime("%H:%M:%S")
            line = f"[{ts}] {note.text}\n"
            with self._session.notes_path.open("a", encoding="utf-8") as f:
                f.write(line)

    def close_session(self, on_closed: SessionClosedCallback | None = None) -> None:
        with self._lock:
            if self._session is None:
                return

            session = self._session
            self._session = None

            now = datetime.now()
            duration_sec = (now - session.start_time).total_seconds()
            speaker_count = self._speaker_count_ref() if self._speaker_count_ref else 0
            self._speaker_count_ref = None

            mins, secs = divmod(int(duration_sec), 60)
            with session.transcript_path.open("a", encoding="utf-8") as f:
                f.write("---\n")
                f.write(f"Session ended: {now.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Duration: {mins}m {secs:02d}s\n")
                f.write(f"Speakers detected: {speaker_count}\n")

            notes_path = session.notes_path if (session.notes_path and session.notes_path.exists()) else None

            files = SessionFiles(
                transcript_path=session.transcript_path,
                notes_path=notes_path,
                session_start=session.start_time,
                duration_sec=duration_sec,
                speaker_count=speaker_count,
            )

            logger.info("Session closed: %s (%.0fs)", session.session_id, duration_sec)

        if on_closed is not None:
            on_closed(files)
