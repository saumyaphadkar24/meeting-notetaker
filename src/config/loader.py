from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from src.config.models import (
    AppConfig,
    AudioConfig,
    DetectionConfig,
    NotesConfig,
    StorageConfig,
    SummarizerConfig,
    TranscriberConfig,
)

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path("config.yaml")


def load_config(args: argparse.Namespace) -> AppConfig:
    data = _read_yaml()
    return AppConfig(
        audio=_audio_config(data.get("audio", {}), args),
        detection=_detection_config(data.get("detection", {})),
        transcriber=_transcriber_config(data.get("transcriber", {}), args),
        notes=_notes_config(data.get("notes", {}), args),
        summarizer=_summarizer_config(data.get("summarizer", {}), args),
        storage=_storage_config(data.get("storage", {}), args),
    )


def _read_yaml() -> dict:
    if not _CONFIG_PATH.exists():
        return {}
    with _CONFIG_PATH.open() as f:
        data = yaml.safe_load(f)
        return data or {}


def _pick(cli_val, yaml_val, default):
    if cli_val is not None:
        return cli_val
    if yaml_val is not None:
        return yaml_val
    return default


def _audio_config(data: dict, args: argparse.Namespace) -> AudioConfig:
    d = AudioConfig()
    return AudioConfig(
        mic_device_index=_pick(args.mic, data.get("mic_device_index"), d.mic_device_index),
        sys_device_index=_pick(getattr(args, "sys", None), data.get("sys_device_index"), d.sys_device_index),
        sample_rate=d.sample_rate,
        channels=d.channels,
    )


def _detection_config(data: dict) -> DetectionConfig:
    d = DetectionConfig()
    return DetectionConfig(
        analysis_window_sec=data.get("analysis_window_sec", d.analysis_window_sec),
        silence_rms_threshold=data.get("silence_rms_threshold", d.silence_rms_threshold),
        music_beat_threshold=data.get("music_beat_threshold", d.music_beat_threshold),
        music_harmonic_threshold=data.get("music_harmonic_threshold", d.music_harmonic_threshold),
        speaker_diversity_threshold=data.get("speaker_diversity_threshold", d.speaker_diversity_threshold),
        min_speakers_for_meeting=data.get("min_speakers_for_meeting", d.min_speakers_for_meeting),
        vad_aggressiveness=data.get("vad_aggressiveness", d.vad_aggressiveness),
        meeting_min_duration_sec=data.get("meeting_min_duration_sec", d.meeting_min_duration_sec),
        smoothing_windows=data.get("smoothing_windows", d.smoothing_windows),
    )


def _transcriber_config(data: dict, args: argparse.Namespace) -> TranscriberConfig:
    d = TranscriberConfig()
    return TranscriberConfig(
        model_size=_pick(args.model, data.get("model_size"), d.model_size),
        language=_pick(args.language, data.get("language"), d.language),
        device=data.get("device", d.device),
        compute_type=data.get("compute_type", d.compute_type),
        min_speech_duration_sec=data.get("min_speech_duration_sec", d.min_speech_duration_sec),
        silence_threshold_sec=data.get("silence_threshold_sec", d.silence_threshold_sec),
    )


def _notes_config(data: dict, args: argparse.Namespace) -> NotesConfig:
    d = NotesConfig()
    if args.no_notes:
        enabled = False
    elif "enabled" in data:
        enabled = data["enabled"]
    else:
        enabled = d.enabled
    return NotesConfig(
        enabled=enabled,
        hotkey=_pick(args.notes_hotkey, data.get("hotkey"), d.hotkey),
    )


def _summarizer_config(data: dict, args: argparse.Namespace) -> SummarizerConfig:
    d = SummarizerConfig()
    if args.no_summary:
        enabled = False
    elif "enabled" in data:
        enabled = data["enabled"]
    else:
        enabled = d.enabled
    return SummarizerConfig(
        enabled=enabled,
        ollama_host=data.get("ollama_host", d.ollama_host),
        ollama_model=_pick(args.ollama_model, data.get("ollama_model"), d.ollama_model),
    )


def _storage_config(data: dict, args: argparse.Namespace) -> StorageConfig:
    d = StorageConfig()
    yaml_output_dir = Path(data["output_dir"]) if "output_dir" in data else None
    return StorageConfig(
        output_dir=_pick(args.output_dir, yaml_output_dir, d.output_dir),
        include_timestamps=data.get("include_timestamps", d.include_timestamps),
    )
