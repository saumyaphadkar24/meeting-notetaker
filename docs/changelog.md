# Changelog

---

## 2026-04-20 — Session 1: Full Pipeline Built (Phases 1–7)

### What was built

Built the entire local meeting transcriber pipeline from scratch in a single session. All 110 tests passing at end of day.

---

### Phase 1 — Foundation
- Project scaffold: `src/`, `tests/`, `docs/`, venv (`.mtenv`), `pytest.ini`, `.gitignore`
- Config system: frozen `AppConfig` dataclasses, `config.yaml`, CLI arg loader with priority: CLI > YAML > default
- Audio device listing: `src/audio/devices.py`, `python main.py --list-devices`
- **Tests**: 19 passing

### Phase 2 — Audio Capture
- `src/audio/capture.py`: dual-source capture (mic + system audio) via `sounddevice`
- Merges mic and system audio buffers by averaging, emits 30ms chunks
- `--status` live RMS bar mode added to `main.py`
- **Tests**: 23 passing (cumulative: 23)

### Phase 3 — Meeting Detection
- `src/detection/vad.py`: voice activity detection using `webrtcvad-wheels`
- `src/detection/speaker.py`: MFCC-based speaker tracking with cosine distance clustering
- `src/detection/classifier.py`: music detection via beat strength (onset autocorrelation) + harmonic ratio
- `src/detection/detector.py`: IDLE → MONITORING → MEETING/NON_MEETING state machine with majority-vote smoothing, background analysis thread
- **Key fix**: replaced `webrtcvad` with `webrtcvad-wheels` — original package broke on setuptools 82+ (removed `pkg_resources`)
- **Key fix**: voiced audio test fixtures switched from pure sinusoids to bandpass-filtered noise — sinusoids were being misclassified as music due to high harmonic ratio
- **Tests**: 50 passing (cumulative: 50)

### Phase 4 — Transcription
- `src/transcription/buffer.py`: RMS silence detection, flush/force_flush
- `src/transcription/transcriber.py`: faster-whisper integration, background queue thread, start/stop/flush lifecycle
- `main.py` fully wired: MEETING state → transcriber starts, IDLE → flush + stop
- **Tests**: 69 passing (cumulative: 69)

### Phase 5 — Storage
- `src/storage/models.py`: `Session` and `SessionFiles` dataclasses
- `src/storage/manager.py`: `TranscriptManager` — opens session with header, appends segments and notes immediately to disk, closes with footer (duration, speaker count, end time)
- `main.py` wired: open session on MEETING, close on IDLE, emit `SessionFiles` to callback
- **Tests**: 19 passing (cumulative: 99 — note: Phase 6 was built before 5 in session; numbering preserved from plan)

### Phase 6 — In-Meeting Notes
- `src/notes/models.py`: `Note` dataclass (text + timestamp)
- `src/notes/editor.py`: `NoteEditor` — tty/termios raw mode hotkey listener, temporarily restores cooked mode for `input()`, exits immediately if stdin is not a TTY (safe in tests)
- `main.py` wired: NoteEditor starts on MEETING, stops on IDLE, notes appended to storage
- **Tests**: 11 passing (cumulative: 110)

### Phase 7 — Summarization
- `src/summary/prompts.py`: `HYBRID_PROMPT` (transcript + notes) and `TRANSCRIPT_ONLY_PROMPT` — pure string templates
- `src/summary/summarizer.py`: `Summarizer` — reads transcript/notes from disk, selects prompt, POSTs to Ollama `/api/generate`, writes `*_summary.txt`. Fails gracefully on `ConnectError`, `HTTPStatusError`, `TimeoutException` — returns `None`, never raises
- `main.py` wired: `on_session_closed` callback triggers summarizer after every session
- **Tests**: 11 passing (cumulative: 110)

---

### Architecture decisions made today

| Decision | Choice | Reason |
|---|---|---|
| Whisper backend | `faster-whisper` | CTranslate2 int8, ~4x faster than openai-whisper on CPU |
| Summarization | Ollama `llama3.2:3b` local | Privacy-first, no cloud, no API key |
| VAD library | `webrtcvad-wheels` | `webrtcvad` broken on setuptools 82+ |
| Music detection | onset autocorrelation + harmonic ratio | No ML model, deterministic, fast |
| Speaker tracking | MFCC cosine distance | Lightweight, no diarization model needed |
| Notes capture | tty/termios raw mode | Zero external deps, invisible to meeting |
| Audio routing | sounddevice + BlackHole | Only option in pure Python on macOS |

---

### End-of-day blocker identified

**Audio capture architecture is not shippable as an app.**

Running `python main.py` in a real meeting showed `NON_MEETING` state because:
- `sys_device_index` is `null` — no system audio is being captured
- Remote participants' voices come through speakers, not the mic
- With only 1 speaker detected, `min_speakers_for_meeting: 2` is never satisfied

Root cause: BlackHole requires manual user setup (install + Audio MIDI Setup + Multi-Output Device), which is incompatible with a shippable app. This is a fundamental architecture gap, not a config issue.

**Decision made**: Pivot to `ScreenCaptureKit` (macOS 13+) for system audio capture. See tomorrow's plan.
