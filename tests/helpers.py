from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from src.config.models import (
    AppConfig,
    AudioConfig,
    DetectionConfig,
    NotesConfig,
    StorageConfig,
    SummarizerConfig,
    TranscriberConfig,
)


def default_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        mic=None,
        model=None,
        language=None,
        output_dir=None,
        no_auto=False,
        status=False,
        no_summary=False,
        no_notes=False,
        ollama_model=None,
        notes_hotkey=None,
        list_devices=False,
    )
    defaults["sys"] = None
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def default_config(output_dir: Path | None = None) -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        detection=DetectionConfig(),
        transcriber=TranscriberConfig(),
        notes=NotesConfig(),
        summarizer=SummarizerConfig(),
        storage=StorageConfig(output_dir=output_dir or Path("/tmp/test_transcripts")),
    )


def silence_audio(duration_sec: float = 2.0, sr: int = 16000) -> np.ndarray:
    return np.zeros(int(duration_sec * sr), dtype=np.float32)


def music_audio(duration_sec: float = 6.0, sr: int = 16000) -> np.ndarray:
    """Synthesized music: pure harmonic tones with a hard percussive 2 Hz beat (120 BPM).

    Hard on/off amplitude switching produces strong onset events at a regular interval,
    giving a high autocorrelation peak in the beat-detection range (60–200 BPM).
    Pure sinusoid content gives a high harmonic ratio.
    """
    n = int(duration_sec * sr)
    t = np.linspace(0, duration_sec, n, endpoint=False)
    signal = (
        np.sin(2 * np.pi * 440 * t)
        + 0.5 * np.sin(2 * np.pi * 880 * t)
        + 0.3 * np.sin(2 * np.pi * 1320 * t)
        + 0.2 * np.sin(2 * np.pi * 1760 * t)
    )
    # Hard percussive beat at 2 Hz — exponential decay after each hit
    beat = np.zeros(n, dtype=np.float64)
    hit_interval = sr // 2  # 2 Hz
    decay_len = hit_interval // 4
    for start in range(0, n, hit_interval):
        end = min(start + decay_len, n)
        length = end - start
        beat[start:end] = np.exp(-np.arange(length) / (decay_len * 0.3))
    signal = signal * (0.1 + 0.9 * beat)
    return (signal / np.max(np.abs(signal)) * 0.8).astype(np.float32)


def voiced_audio_low(duration_sec: float = 5.0, sr: int = 16000) -> np.ndarray:
    """Low-register speech simulation: bandpass noise (100–500 Hz) with irregular envelope.

    Bandpass noise has low harmonic content (no sustained pitch) and the frequency-modulated
    envelope avoids a regular periodic pattern, keeping beat_strength low.
    Energy is concentrated in the 100–500 Hz band — distinct MFCC profile from voiced_audio_high.
    """
    n = int(duration_sec * sr)
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(n).astype(np.float32)
    sos = butter(4, [100, 500], btype="bandpass", fs=sr, output="sos")
    voiced = sosfilt(sos, noise).astype(np.float32)
    t = np.arange(n) / sr
    # Frequency-modulated envelope — aperiodic rhythm, prevents beat detection
    envelope = 0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 3.7 * t + np.sin(2 * np.pi * 0.31 * t)))
    voiced = voiced * envelope.astype(np.float32)
    peak = np.max(np.abs(voiced))
    return (voiced / peak * 0.7).astype(np.float32) if peak > 0 else voiced


def voiced_audio_high(duration_sec: float = 5.0, sr: int = 16000) -> np.ndarray:
    """High-register speech simulation: bandpass noise (1000–3500 Hz) with irregular envelope.

    Energy is concentrated in the 1000–3500 Hz band — very different MFCC profile from
    voiced_audio_low, ensuring the speaker tracker registers them as distinct voices.
    """
    n = int(duration_sec * sr)
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(n).astype(np.float32)
    sos = butter(4, [1000, 3500], btype="bandpass", fs=sr, output="sos")
    voiced = sosfilt(sos, noise).astype(np.float32)
    t = np.arange(n) / sr
    envelope = 0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 4.2 * t + np.sin(2 * np.pi * 0.47 * t)))
    voiced = voiced * envelope.astype(np.float32)
    peak = np.max(np.abs(voiced))
    return (voiced / peak * 0.7).astype(np.float32) if peak > 0 else voiced
