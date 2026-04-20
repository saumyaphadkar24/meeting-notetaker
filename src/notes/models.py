from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Note:
    text: str
    timestamp: float  # wall-clock seconds since epoch
