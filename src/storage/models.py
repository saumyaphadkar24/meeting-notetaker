from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class Session:
    session_id: str
    start_time: datetime
    transcript_path: Path
    notes_path: Path | None


@dataclass
class SessionFiles:
    transcript_path: Path
    notes_path: Path | None
    session_start: datetime
    duration_sec: float
    speaker_count: int
