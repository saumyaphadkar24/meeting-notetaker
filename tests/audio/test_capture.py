from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import sounddevice

from src.audio.capture import AudioCapture
from src.audio.devices import DeviceInfo, list_audio_devices
from src.config.models import AudioConfig


def _first_usable_input_device() -> int | None:
    for d in list_audio_devices():
        if d.max_input_channels > 0 and "macbook" in d.name.lower():
            return d.index
    for d in list_audio_devices():
        if d.max_input_channels > 0:
            return d.index
    return None


# --- device listing ---

def test_list_audio_devices_returns_list():
    devices = list_audio_devices()
    assert isinstance(devices, list)


def test_device_info_fields():
    devices = list_audio_devices()
    if not devices:
        pytest.skip("no audio devices available in this environment")
    d = devices[0]
    assert isinstance(d, DeviceInfo)
    assert isinstance(d.index, int)
    assert isinstance(d.name, str)
    assert isinstance(d.max_input_channels, int)
    assert isinstance(d.max_output_channels, int)
    assert isinstance(d.default_sample_rate, float)


def test_device_indices_are_sequential():
    devices = list_audio_devices()
    if not devices:
        pytest.skip("no audio devices available in this environment")
    for expected, device in enumerate(devices):
        assert device.index == expected


# --- AudioCapture single-source ---

def test_capture_emits_chunks():
    device = _first_usable_input_device()
    if device is None:
        pytest.skip("no input devices available")

    config = AudioConfig(mic_device_index=device)
    capture = AudioCapture(config)
    received: list[np.ndarray] = []
    event = threading.Event()

    def on_chunk(chunk: np.ndarray, ts: float) -> None:
        received.append(chunk)
        if len(received) >= 3:
            event.set()

    try:
        capture.start(on_chunk=on_chunk)
    except sounddevice.PortAudioError:
        pytest.skip("audio device not accessible in this environment")

    triggered = event.wait(timeout=3.0)
    capture.stop()

    assert triggered, "did not receive 3 chunks within 3 seconds"
    assert all(c.dtype == np.float32 for c in received)
    assert all(c.ndim == 1 for c in received)


def test_capture_chunks_are_float32():
    device = _first_usable_input_device()
    if device is None:
        pytest.skip("no input devices available")

    config = AudioConfig(mic_device_index=device)
    capture = AudioCapture(config)
    received: list[np.ndarray] = []
    done = threading.Event()

    def on_chunk(chunk: np.ndarray, ts: float) -> None:
        received.append(chunk)
        done.set()

    try:
        capture.start(on_chunk=on_chunk)
    except sounddevice.PortAudioError:
        pytest.skip("audio device not accessible in this environment")

    done.wait(timeout=3.0)
    capture.stop()

    assert received
    assert received[0].dtype == np.float32


def test_capture_stop_clears_callback():
    device = _first_usable_input_device()
    if device is None:
        pytest.skip("no input devices available")

    config = AudioConfig(mic_device_index=device)
    capture = AudioCapture(config)

    try:
        capture.start(on_chunk=lambda c, t: None)
    except sounddevice.PortAudioError:
        pytest.skip("audio device not accessible in this environment")

    capture.stop()
    assert capture._on_chunk is None
    assert capture._streams == []


def test_capture_stop_is_idempotent():
    config = AudioConfig()
    capture = AudioCapture(config)
    # stop without start should not raise
    capture.stop()
    capture.stop()


# --- dual-source mixing ---

def test_merge_produces_averaged_output():
    config = AudioConfig(mic_device_index=0, sys_device_index=1)
    capture = AudioCapture(config)

    mic = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    sys_audio = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    received: list[np.ndarray] = []
    capture._on_chunk = lambda c, t: received.append(c)

    capture._merge(mic, source="mic")
    capture._merge(sys_audio, source="sys")

    assert received
    np.testing.assert_allclose(received[0], np.array([0.5, 0.5, 0.5, 0.5]))


def test_merge_buffers_until_both_sources_have_data():
    config = AudioConfig(mic_device_index=0, sys_device_index=1)
    capture = AudioCapture(config)

    received: list[np.ndarray] = []
    capture._on_chunk = lambda c, t: received.append(c)

    mic = np.ones(4, dtype=np.float32)
    capture._merge(mic, source="mic")

    # no sys data yet — nothing emitted
    assert received == []
