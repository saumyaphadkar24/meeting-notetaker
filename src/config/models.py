from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioConfig:
    mic_device_index: int | None = None
    sys_device_index: int | None = None
    sample_rate: int = 16000
    channels: int = 1


@dataclass(frozen=True)
class DetectionConfig:
    analysis_window_sec: int = 30
    silence_rms_threshold: float = 0.005
    music_beat_threshold: float = 0.45
    music_harmonic_threshold: float = 0.40
    speaker_diversity_threshold: float = 0.35
    min_speakers_for_meeting: int = 2
    vad_aggressiveness: int = 2
    meeting_min_duration_sec: int = 20
    smoothing_windows: int = 3


@dataclass(frozen=True)
class TranscriberConfig:
    model_size: str = "base"
    language: str | None = None
    device: str = "cpu"
    compute_type: str = "int8"
    min_speech_duration_sec: float = 1.0
    silence_threshold_sec: float = 1.5


@dataclass(frozen=True)
class NotesConfig:
    enabled: bool = True
    hotkey: str = "n"


@dataclass(frozen=True)
class SummarizerConfig:
    enabled: bool = True
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"


@dataclass(frozen=True)
class StorageConfig:
    output_dir: Path = Path("transcripts")
    include_timestamps: bool = True


@dataclass(frozen=True)
class AppConfig:
    audio: AudioConfig
    detection: DetectionConfig
    transcriber: TranscriberConfig
    notes: NotesConfig
    summarizer: SummarizerConfig
    storage: StorageConfig
