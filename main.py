from __future__ import annotations

import argparse
import logging
import sys
import time
import threading
from pathlib import Path

import numpy as np

import threading
from datetime import datetime

from src.audio.capture import AudioCapture
from src.audio.devices import list_audio_devices
from src.config.loader import load_config
from src.config.models import AppConfig
from src.detection.detector import MeetingDetector
from src.detection.state import AudioState
from src.notes.editor import NoteEditor
from src.notes.models import Note
from src.storage.manager import TranscriptManager
from src.storage.models import SessionFiles
from src.summary.summarizer import Summarizer
from src.transcription.models import TranscriptSegment
from src.transcription.transcriber import Transcriber

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_LEVEL_WIDTH = 20


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local meeting transcriber — captures, detects, and transcribes meetings entirely on-device."
    )
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    parser.add_argument("--mic", type=int, default=None, metavar="INDEX", help="microphone device index")
    parser.add_argument("--sys", type=int, default=None, metavar="INDEX", help="system audio device index (BlackHole)")
    parser.add_argument("--model", type=str, default=None, choices=["tiny", "base", "small", "medium"], help="Whisper model size (default: base)")
    parser.add_argument("--language", type=str, default=None, metavar="CODE", help="transcription language code e.g. en (default: auto-detect)")
    parser.add_argument("--output-dir", type=Path, default=None, metavar="PATH", help="transcript output directory (default: ./transcripts)")
    parser.add_argument("--no-auto", action="store_true", help="disable automatic meeting detection")
    parser.add_argument("--status", action="store_true", help="show detection status only, no transcription")
    parser.add_argument("--no-summary", action="store_true", help="disable post-meeting summarization")
    parser.add_argument("--no-notes", action="store_true", help="disable in-meeting note capture")
    parser.add_argument("--ollama-model", type=str, default=None, metavar="NAME", help="Ollama model name (default: llama3.2:3b)")
    parser.add_argument("--notes-hotkey", type=str, default=None, metavar="KEY", help="hotkey to capture a note (default: n)")
    return parser


def _print_devices() -> None:
    devices = list_audio_devices()
    if not devices:
        print("No audio devices found.")
        return
    print(f"\n{'Idx':<6} {'In':<5} {'Out':<5} Name")
    print("-" * 50)
    for d in devices:
        print(f"{d.index:<6} {d.max_input_channels:<5} {d.max_output_channels:<5} {d.name}")
    print()


def _level_bar(rms: float, width: int = _LEVEL_WIDTH) -> str:
    clamped = min(rms / 0.1, 1.0)  # normalize: 0.1 RMS = full bar
    filled = int(clamped * width)
    return f"[{'|' * filled}{' ' * (width - filled)}]"


def _run_status(config: AppConfig) -> None:
    detector = MeetingDetector(config.detection)

    def on_chunk(chunk: np.ndarray, timestamp: float) -> None:
        detector.feed(chunk, timestamp)

    capture = AudioCapture(config.audio)
    capture.start(on_chunk=on_chunk)

    print("Listening — press Ctrl+C to stop.\n")
    try:
        while True:
            bar = _level_bar(detector.audio_level)
            state = detector.state.value.upper()
            speakers = detector.speaker_count
            print(f"\r  Audio {bar}  State: {state:<12}  Speakers: {speakers}", end="", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n\nStopped.")
    finally:
        capture.stop()
        detector.stop()


def _make_session_closed_handler(summarizer: Summarizer) -> object:
    def on_closed(files: SessionFiles) -> None:
        print(f"\n  Transcript: {files.transcript_path}")
        if files.notes_path:
            print(f"  Notes:      {files.notes_path}")
        summary_path = summarizer.summarize(files)
        if summary_path:
            print(f"  Summary:    {summary_path}")
        elif summarizer._config.enabled:
            print("  Summary:    skipped (Ollama unavailable)")
    return on_closed


def _run(config: AppConfig) -> None:
    print("Loading Whisper model...")
    transcriber = Transcriber(config.transcriber)
    detector = MeetingDetector(config.detection)
    manager = TranscriptManager(config.storage)
    summarizer = Summarizer(config.summarizer)
    on_session_closed = _make_session_closed_handler(summarizer)
    note_editor = NoteEditor(config.notes) if config.notes.enabled else None

    def on_note(note: Note) -> None:
        manager.append_note(note)
        ts = datetime.fromtimestamp(note.timestamp).strftime("%H:%M:%S")
        print(f"\n  [note {ts}] {note.text}")

    def on_segment(segment: TranscriptSegment) -> None:
        manager.append_segment(segment)
        ts = datetime.fromtimestamp(segment.start_time).strftime("%H:%M:%S")
        print(f"[{ts}] {segment.text}")

    def on_state_change(state: AudioState) -> None:
        if state == AudioState.MEETING:
            print("\n-- Meeting detected — transcribing --")
            manager.open_session(
                speaker_count_ref=lambda: detector.speaker_count,
                notes_enabled=config.notes.enabled,
            )
            transcriber.start(on_segment=on_segment)
            if note_editor is not None:
                note_editor.start(on_note=on_note)
        elif state in (AudioState.IDLE, AudioState.NON_MEETING):
            if note_editor is not None:
                note_editor.stop()
            transcriber.flush()
            transcriber.stop()
            manager.close_session(on_closed=on_session_closed)
            if state == AudioState.IDLE:
                print("\n-- Meeting ended --")

    detector.on_state_change(on_state_change)

    def on_chunk(chunk: np.ndarray, timestamp: float) -> None:
        detector.feed(chunk, timestamp)
        transcriber.feed(chunk, timestamp)

    capture = AudioCapture(config.audio)
    capture.start(on_chunk=on_chunk)

    print(f"Listening — press Ctrl+C to stop. Press '{config.notes.hotkey}' during a meeting to add a note.\n")
    try:
        while True:
            bar = _level_bar(detector.audio_level)
            state = detector.state.value.upper()
            speakers = detector.speaker_count
            print(f"\r  Audio {bar}  State: {state:<12}  Speakers: {speakers}", end="", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n\nShutting down...")
    finally:
        if note_editor is not None:
            note_editor.stop()
        transcriber.flush()
        transcriber.stop()
        manager.close_session(on_closed=on_session_closed)
        capture.stop()
        detector.stop()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_devices:
        _print_devices()
        sys.exit(0)

    config = load_config(args)

    if args.status:
        _run_status(config)
        sys.exit(0)

    _run(config)


if __name__ == "__main__":
    main()
