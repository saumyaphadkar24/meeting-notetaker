from __future__ import annotations

from pathlib import Path

from src.config.loader import load_config
from tests.helpers import default_args


def test_defaults_loaded_without_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args())
    assert config.transcriber.model_size == "base"
    assert config.audio.mic_device_index is None
    assert config.audio.sys_device_index is None
    assert config.summarizer.enabled is True
    assert config.notes.enabled is True


def test_cli_mic_overrides_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args(mic=2))
    assert config.audio.mic_device_index == 2


def test_cli_sys_overrides_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args(**{"sys": 3}))
    assert config.audio.sys_device_index == 3


def test_cli_model_overrides_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args(model="small"))
    assert config.transcriber.model_size == "small"


def test_cli_language_overrides_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args(language="es"))
    assert config.transcriber.language == "es"


def test_cli_output_dir_overrides_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    custom = Path("/custom/output")
    config = load_config(default_args(output_dir=custom))
    assert config.storage.output_dir == custom


def test_yaml_model_overrides_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("transcriber:\n  model_size: medium\n")
    config = load_config(default_args())
    assert config.transcriber.model_size == "medium"


def test_yaml_detection_threshold_overrides_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("detection:\n  silence_rms_threshold: 0.01\n")
    config = load_config(default_args())
    assert config.detection.silence_rms_threshold == 0.01


def test_cli_model_overrides_yaml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("transcriber:\n  model_size: medium\n")
    config = load_config(default_args(model="tiny"))
    assert config.transcriber.model_size == "tiny"


def test_no_summary_flag_disables_summarizer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args(no_summary=True))
    assert config.summarizer.enabled is False


def test_no_notes_flag_disables_notes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args(no_notes=True))
    assert config.notes.enabled is False


def test_ollama_model_cli_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args(ollama_model="mistral:7b"))
    assert config.summarizer.ollama_model == "mistral:7b"


def test_notes_hotkey_cli_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args(notes_hotkey="m"))
    assert config.notes.hotkey == "m"


def test_missing_config_yaml_uses_all_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(default_args())
    assert config.detection.analysis_window_sec == 30
    assert config.detection.vad_aggressiveness == 2
    assert config.summarizer.ollama_model == "llama3.2:3b"
    assert config.notes.hotkey == "n"
    assert config.storage.include_timestamps is True
