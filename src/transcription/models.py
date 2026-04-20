from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TranscriptSegment:
    text: str
    start_time: float   # wall-clock seconds since epoch
    end_time: float
    confidence: float   # average log-prob mapped to [0, 1]
