from __future__ import annotations

import enum


class AudioState(enum.Enum):
    IDLE = "idle"
    MONITORING = "monitoring"
    MEETING = "meeting"
    NON_MEETING = "non_meeting"
