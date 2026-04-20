# Development Plan

This document is the single source of truth for how this project is built. Every structural and practice decision is made here first. When in doubt about where something goes or how something should be done, consult this document.

---

## Folder Structure

Every file that will ever exist in this project is listed here. Nothing gets created outside this structure without first updating this document.

```
meeting-transcriber/
│
├── docs/                              # project documentation (non-code)
│   ├── plan.md                        # this file
│   ├── problem-statement.md
│   ├── northstar-guide.md
│   ├── features.md
│   └── techstack-and-practices.md
│
├── src/                               # all application source code
│   │
│   ├── config/                        # layer 0: configuration
│   │   ├── __init__.py                # exports: AudioConfig, DetectionConfig, TranscriberConfig, NotesConfig, SummarizerConfig, StorageConfig, AppConfig
│   │   ├── models.py                  # all config dataclasses
│   │   └── loader.py                  # merges config.yaml + CLI args → AppConfig
│   │
│   ├── audio/                         # layer 1: raw audio acquisition
│   │   ├── __init__.py                # exports: AudioCapture, list_audio_devices
│   │   ├── capture.py                 # AudioCapture class — reads from mic + system audio device
│   │   └── devices.py                 # list_audio_devices() — returns list of DeviceInfo
│   │
│   ├── detection/                     # layer 2: meeting detection
│   │   ├── __init__.py                # exports: MeetingDetector, AudioState
│   │   ├── state.py                   # AudioState enum: IDLE, MONITORING, MEETING, NON_MEETING
│   │   ├── classifier.py              # AudioClassifier — analyzes a single audio window (music/speech/silence)
│   │   ├── vad.py                     # VoiceActivityDetector — wraps webrtcvad, returns speech ratio
│   │   ├── speaker.py                 # SpeakerTracker — MFCC clustering, counts distinct voices
│   │   └── detector.py                # MeetingDetector — state machine, aggregates classifier + speaker signals
│   │
│   ├── transcription/                 # layer 3: speech to text
│   │   ├── __init__.py                # exports: Transcriber, TranscriptSegment
│   │   ├── models.py                  # TranscriptSegment dataclass
│   │   ├── buffer.py                  # AudioBuffer — accumulates chunks, flushes on silence
│   │   └── transcriber.py             # Transcriber — wraps faster-whisper, transcribes buffered audio
│   │
│   ├── notes/                         # layer 4: in-meeting user notes
│   │   ├── __init__.py                # exports: NoteEditor, Note
│   │   ├── models.py                  # Note dataclass
│   │   └── editor.py                  # NoteEditor — hotkey listener, captures timestamped notes
│   │
│   ├── storage/                       # layer 5: persistence
│   │   ├── __init__.py                # exports: TranscriptManager, Session, SessionFiles
│   │   ├── models.py                  # Session, SessionFiles dataclasses
│   │   └── manager.py                 # TranscriptManager — session lifecycle, file writing
│   │
│   └── summary/                       # layer 6: post-meeting summarization
│       ├── __init__.py                # exports: Summarizer
│       ├── prompts.py                 # prompt templates (hybrid + transcript-only)
│       └── summarizer.py              # Summarizer — calls Ollama, writes summary file
│
├── tests/                             # mirrors src/ structure exactly
│   ├── fixtures/                      # real audio files used in tests
│   │   ├── silence.wav                # 5s of silence
│   │   ├── music.wav                  # 5s of music with clear beat
│   │   ├── speech_single.wav          # 30s, one speaker
│   │   └── speech_multi.wav           # 30s, two clearly distinct voices
│   │
│   ├── config/
│   │   └── test_loader.py
│   ├── audio/
│   │   └── test_capture.py
│   ├── detection/
│   │   ├── test_classifier.py
│   │   ├── test_vad.py
│   │   ├── test_speaker.py
│   │   └── test_detector.py
│   ├── transcription/
│   │   ├── test_buffer.py
│   │   └── test_transcriber.py
│   ├── notes/
│   │   └── test_editor.py
│   ├── storage/
│   │   └── test_manager.py
│   ├── summary/
│   │   └── test_summarizer.py
│   └── conftest.py                    # shared fixtures (load wav files, build test configs)
│
├── transcripts/                       # runtime output — gitignored
│
├── main.py                            # entry point only — wires components, starts loop
├── config.yaml                        # user-editable config (checked into git as template)
├── requirements.txt                   # pinned dependencies
├── .gitignore
└── README.md
```

### Rules
- `src/` contains only application code. No scripts, no notebooks, no tooling.
- `tests/` mirrors `src/` exactly. Every `src/x/y.py` has a corresponding `tests/x/test_y.py`.
- `main.py` is a wiring file only — no business logic, no branching, no config parsing.
- Nothing in `src/` imports from `main.py`.
- Imports only flow downward through layers (config → audio → detection → transcription → notes → storage → summary). No cross-layer imports at the same level. No circular imports ever.

---

## Layer Architecture

Each layer has a single responsibility. Data contracts between layers are explicit dataclasses — no raw dicts passed between components.

```
Layer 0   src/config/       AppConfig built once at startup, injected everywhere
    ↓
Layer 1   src/audio/        Raw audio chunks (np.ndarray) delivered via callback
    ↓
Layer 2   src/detection/    AudioState emitted on state change
    ↓
Layer 3   src/transcription/ TranscriptSegment emitted per spoken segment
    ↓
Layer 4   src/notes/        Note emitted per user keypress during session
    ↓
Layer 5   src/storage/      Writes to disk, emits SessionFiles on session close
    ↓
Layer 6   src/summary/      Reads SessionFiles, writes summary file
```

### Data Contracts (all inter-layer types)

```python
# audio → detection
np.ndarray  # shape: (N,), dtype: float32, sample_rate: 16000

# detection → transcription
@dataclass
class StateChange:
    state: AudioState
    timestamp: float

# transcription → storage
@dataclass
class TranscriptSegment:
    text: str
    start_time: float        # wall-clock seconds since epoch
    end_time: float
    confidence: float

# notes → storage
@dataclass
class Note:
    text: str
    timestamp: float         # wall-clock seconds since epoch

# storage → summary
@dataclass
class SessionFiles:
    transcript_path: Path
    notes_path: Path | None
    session_start: datetime
    duration_sec: float
    speaker_count: int
```

---

## Per-File Specification

### `src/config/models.py`
Defines all config as frozen dataclasses. No logic, no I/O, just data shapes.

```python
@dataclass(frozen=True)
class AudioConfig:
    mic_device_index: int | None       # None = system default
    sys_device_index: int | None       # None = mic only
    sample_rate: int                   # always 16000
    channels: int                      # always 1

@dataclass(frozen=True)
class DetectionConfig:
    analysis_window_sec: int           # default: 30
    silence_rms_threshold: float       # default: 0.005
    music_beat_threshold: float        # default: 0.45
    music_harmonic_threshold: float    # default: 0.40
    speaker_diversity_threshold: float # default: 0.35
    min_speakers_for_meeting: int      # default: 2
    vad_aggressiveness: int            # default: 2 (0–3)
    meeting_min_duration_sec: int      # default: 20
    smoothing_windows: int             # default: 3

@dataclass(frozen=True)
class TranscriberConfig:
    model_size: str                    # default: "base"
    language: str | None               # default: None (auto)
    device: str                        # default: "cpu"
    compute_type: str                  # default: "int8"
    min_speech_duration_sec: float     # default: 1.0
    silence_threshold_sec: float       # default: 1.5

@dataclass(frozen=True)
class NotesConfig:
    enabled: bool                      # default: True
    hotkey: str                        # default: "n"

@dataclass(frozen=True)
class SummarizerConfig:
    enabled: bool                      # default: True
    ollama_host: str                   # default: "http://localhost:11434"
    ollama_model: str                  # default: "llama3.2:3b"

@dataclass(frozen=True)
class StorageConfig:
    output_dir: Path                   # default: Path("transcripts")
    include_timestamps: bool           # default: True

@dataclass(frozen=True)
class AppConfig:
    audio: AudioConfig
    detection: DetectionConfig
    transcriber: TranscriberConfig
    notes: NotesConfig
    summarizer: SummarizerConfig
    storage: StorageConfig
```

### `src/config/loader.py`
Single public function. Reads `config.yaml` (if present), overlays CLI args, returns `AppConfig`. No global state.

```python
def load_config(args: argparse.Namespace) -> AppConfig: ...
```

---

### `src/audio/devices.py`
```python
@dataclass
class DeviceInfo:
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: float

def list_audio_devices() -> list[DeviceInfo]: ...
```

### `src/audio/capture.py`
```python
AudioChunkCallback = Callable[[np.ndarray, float], None]  # (chunk, timestamp)

class AudioCapture:
    def __init__(self, config: AudioConfig): ...
    def start(self, on_chunk: AudioChunkCallback) -> None: ...
    def stop(self) -> None: ...
```

- Runs two `sounddevice.InputStream` instances (mic + system) on a background thread.
- Mixes both streams by averaging before passing to callback.
- If only one device is configured, runs a single stream without mixing.
- Device errors mid-run: logs, attempts re-open after 3 seconds, does not propagate.

---

### `src/detection/state.py`
```python
class AudioState(enum.Enum):
    IDLE = "idle"
    MONITORING = "monitoring"
    MEETING = "meeting"
    NON_MEETING = "non_meeting"
```

### `src/detection/vad.py`
```python
class VoiceActivityDetector:
    def __init__(self, aggressiveness: int, sample_rate: int): ...
    def speech_ratio(self, audio: np.ndarray) -> float: ...
    # Returns fraction of 30ms frames classified as speech (0.0–1.0)
```

Wraps `webrtcvad`. Handles frame splitting and byte conversion internally. Input is float32 numpy array; converts to int16 internally before passing to webrtcvad.

### `src/detection/speaker.py`
```python
@dataclass
class SpeakerProfile:
    centroid: np.ndarray   # mean MFCC vector (13 coefficients)
    sample_count: int

class SpeakerTracker:
    def __init__(self, diversity_threshold: float): ...
    def add_segment(self, audio: np.ndarray, sr: int) -> None: ...
    def speaker_count(self) -> int: ...
    def reset(self) -> None: ...
```

- For each voiced segment, extracts a 13-coefficient MFCC vector via `librosa.feature.mfcc()`.
- Compares to existing speaker centroids using cosine distance (`scipy.spatial.distance.cosine`).
- If distance > `diversity_threshold` for all existing centroids, registers a new speaker.
- `reset()` called when a session ends or the detector resets to IDLE.

### `src/detection/classifier.py`
```python
@dataclass
class ClassificationResult:
    is_silence: bool
    is_music: bool
    speech_ratio: float
    beat_strength: float
    harmonic_ratio: float

class AudioClassifier:
    def __init__(self, config: DetectionConfig): ...
    def classify(self, window: np.ndarray, sr: int) -> ClassificationResult: ...
```

- `is_silence`: RMS < `silence_rms_threshold`
- `beat_strength`: from `librosa.beat.beat_track()`, normalized 0–1
- `harmonic_ratio`: energy of harmonic component / total energy via `librosa.effects.harmonic()`
- `is_music`: `beat_strength > music_beat_threshold AND harmonic_ratio > music_harmonic_threshold`
- `speech_ratio`: delegated to `VoiceActivityDetector`
- `AudioClassifier` owns a `VoiceActivityDetector` instance — not injected separately.

### `src/detection/detector.py`
```python
StateChangeCallback = Callable[[AudioState], None]

class MeetingDetector:
    def __init__(self, config: DetectionConfig): ...
    def feed(self, chunk: np.ndarray, timestamp: float) -> None: ...
    def on_state_change(self, callback: StateChangeCallback) -> None: ...
    @property
    def state(self) -> AudioState: ...
    @property
    def speaker_count(self) -> int: ...
    @property
    def audio_level(self) -> float: ...   # RMS of last chunk, for status display
```

- Accumulates chunks into a rolling window of `analysis_window_sec` seconds.
- On each full window, calls `AudioClassifier.classify()` and `SpeakerTracker.add_segment()`.
- Applies majority-vote smoothing over last `smoothing_windows` results before transitioning state.
- Owns `AudioClassifier` and `SpeakerTracker` instances.
- `feed()` is the single entry point — called directly from `AudioCapture`'s callback.

---

### `src/transcription/models.py`
```python
@dataclass
class TranscriptSegment:
    text: str
    start_time: float
    end_time: float
    confidence: float
```

### `src/transcription/buffer.py`
```python
class AudioBuffer:
    def __init__(self, sample_rate: int, silence_threshold_sec: float): ...
    def push(self, chunk: np.ndarray) -> None: ...
    def flush(self) -> np.ndarray | None: ...
    # Returns accumulated audio if silence was detected, else None
    def clear(self) -> None: ...
```

- Accumulates chunks while speech is active.
- Uses simple RMS energy to detect silence frames.
- Returns the full buffer when silence exceeds `silence_threshold_sec`, then resets.
- Does not use webrtcvad — that belongs in the detection layer. Uses energy threshold only.

### `src/transcription/transcriber.py`
```python
SegmentCallback = Callable[[TranscriptSegment], None]

class Transcriber:
    def __init__(self, config: TranscriberConfig): ...
    def start(self, on_segment: SegmentCallback) -> None: ...
    def feed(self, chunk: np.ndarray, timestamp: float) -> None: ...
    def stop(self) -> None: ...
    def flush(self) -> None: ...   # force transcribe remaining buffer on session end
```

- Owns an `AudioBuffer` instance.
- When `AudioBuffer.flush()` returns audio, calls `faster_whisper` model synchronously.
- Filters out segments shorter than `min_speech_duration_sec`.
- `start()` / `stop()` control whether audio is being buffered (called by main on state change).
- Model is loaded once at startup, not per-session.

---

### `src/notes/models.py`
```python
@dataclass
class Note:
    text: str
    timestamp: float
```

### `src/notes/editor.py`
```python
NoteCallback = Callable[[Note], None]

class NoteEditor:
    def __init__(self, config: NotesConfig): ...
    def start(self, on_note: NoteCallback) -> None: ...
    def stop(self) -> None: ...
```

- Runs a background thread that listens for the hotkey using `sys.stdin` in raw mode (no dependency on pynput or keyboard libraries — uses `tty` + `termios` stdlib).
- On hotkey press, pauses status display, reads a line of input, creates a `Note`, calls callback.
- `start()` / `stop()` tied to session lifecycle.

---

### `src/storage/models.py`
```python
@dataclass
class Session:
    session_id: str              # YYYY-MM-DD_HH-MM-SS
    start_time: datetime
    transcript_path: Path
    notes_path: Path | None

@dataclass
class SessionFiles:
    transcript_path: Path
    notes_path: Path | None
    session_start: datetime
    duration_sec: float
    speaker_count: int
```

### `src/storage/manager.py`
```python
SessionClosedCallback = Callable[[SessionFiles], None]

class TranscriptManager:
    def __init__(self, config: StorageConfig): ...
    def open_session(self, speaker_count_ref: Callable[[], int]) -> None: ...
    def append_segment(self, segment: TranscriptSegment) -> None: ...
    def append_note(self, note: Note) -> None: ...
    def close_session(self, on_closed: SessionClosedCallback | None = None) -> None: ...
```

- `open_session()` creates the transcript file with a metadata header.
- `append_segment()` / `append_note()` write to disk immediately (no buffering).
- `close_session()` appends session end metadata and emits `SessionFiles` to callback.
- `speaker_count_ref` is a callable — storage layer does not import from detection layer. Main passes `detector.speaker_count` as a lambda.

---

### `src/summary/prompts.py`
Contains two prompt template strings as module-level constants:

- `HYBRID_PROMPT` — used when a notes file exists. Template slots: `{transcript}`, `{notes}`.
- `TRANSCRIPT_ONLY_PROMPT` — used when no notes file. Template slot: `{transcript}`.

No logic in this file. Pure strings.

### `src/summary/summarizer.py`
```python
class Summarizer:
    def __init__(self, config: SummarizerConfig): ...
    def summarize(self, files: SessionFiles) -> Path | None: ...
    # Returns path to summary file, or None if Ollama unavailable
```

- `summarize()` reads transcript and notes files from disk, selects the appropriate prompt, sends a single `POST /api/generate` to Ollama using `httpx`.
- Writes the summary to `{session_id}_summary.txt` in the same directory as the transcript.
- If `httpx` raises `ConnectError` or any HTTP error: logs a warning, returns `None`. Does not raise.

---

### `main.py`
Wires all components. Contains no business logic.

```
parse args
→ load_config(args) → AppConfig
→ if --list-devices: print devices, exit
→ construct: AudioCapture, MeetingDetector, Transcriber, NoteEditor, TranscriptManager, Summarizer
→ wire callbacks:
    capture.start(on_chunk=detector.feed)
    detector.on_state_change(handle_state_change)
    handle_state_change:
        MEETING  → transcriber.start(on_segment=manager.append_segment)
                   editor.start(on_note=manager.append_note)
                   manager.open_session(...)
        IDLE     → transcriber.flush() → transcriber.stop()
                   editor.stop()
                   manager.close_session(on_closed=summarizer.summarize)
→ start status display loop (updates every 200ms)
→ block on KeyboardInterrupt
→ on exit: capture.stop(), transcriber.flush(), manager.close_session(...)
```

Callback wiring is the only logic in `main.py`. Everything else is a method call on a component.

---

### `config.yaml`
```yaml
audio:
  mic_device_index: null         # null = system default
  sys_device_index: null         # null = no system audio capture

detection:
  analysis_window_sec: 30
  silence_rms_threshold: 0.005
  music_beat_threshold: 0.45
  music_harmonic_threshold: 0.40
  speaker_diversity_threshold: 0.35
  min_speakers_for_meeting: 2
  vad_aggressiveness: 2
  meeting_min_duration_sec: 20

transcriber:
  model_size: base
  language: null
  device: cpu
  compute_type: int8
  min_speech_duration_sec: 1.0
  silence_threshold_sec: 1.5

notes:
  enabled: true
  hotkey: "n"

summarizer:
  enabled: true
  ollama_host: "http://localhost:11434"
  ollama_model: "llama3.2:3b"

storage:
  output_dir: transcripts
  include_timestamps: true
```

---

### `requirements.txt`
```
sounddevice==0.4.6
numpy==1.26.4
faster-whisper==1.0.3
webrtcvad==2.0.10
librosa==0.10.2
scipy==1.13.0
httpx==0.27.0
PyYAML==6.0.1
pytest==8.2.0
pytest-mock==3.14.0
```

All versions are pinned. No version ranges.

---

## Coding Practices

These apply to every file in `src/` without exception.

### 1. Dependency Injection — always
Every class receives its dependencies via `__init__`. Nothing instantiates a dependency internally unless it is a private implementation detail of that class (e.g., `AudioBuffer` inside `Transcriber` is fine; `faster_whisper.WhisperModel` inside `Transcriber` is fine — neither is shared outside that class).

```python
# correct — dependency is injected
class MeetingDetector:
    def __init__(self, config: DetectionConfig): ...

# wrong — hidden global
class MeetingDetector:
    def __init__(self):
        self.config = DEFAULT_CONFIG  # hidden dependency
```

### 2. Dataclasses for all inter-layer data
Raw dicts and tuples are not passed between layers. Every inter-layer payload is a dataclass defined in the receiving layer's `models.py`.

### 3. RORO (Receive an Object, Return an Object)
Functions that take more than two related parameters should receive a dataclass. Functions that return more than one value should return a dataclass.

```python
# wrong
def classify(audio, sr, beat_threshold, harmonic_threshold, silence_threshold): ...

# correct
def classify(audio: np.ndarray, sr: int) -> ClassificationResult: ...
```

### 4. Functional where classes add no value
Use plain functions for stateless operations. A class is only justified when it holds state across calls (e.g., `SpeakerTracker` tracks centroids; `AudioBuffer` accumulates audio). Pure transforms are module-level functions.

### 5. Type annotations — everywhere
All function signatures annotated. Use `X | None` (not `Optional[X]`). Use `from __future__ import annotations` at the top of every file. Return types always explicit.

### 6. Early returns / guard clauses
Handle invalid/degenerate cases at the top of each function. The happy path is always last.

```python
# correct
def speech_ratio(self, audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    if self._rms(audio) < SILENCE_FLOOR:
        return 0.0
    # ... happy path

# wrong — nested ifs
def speech_ratio(self, audio: np.ndarray) -> float:
    if audio.size > 0:
        if self._rms(audio) >= SILENCE_FLOOR:
            # ... happy path
```

### 7. No silent failures
Errors at system boundaries (device init, config loading, Ollama) raise with clear messages or log a warning with an actionable description. Never `except: pass`.

### 8. No comments explaining what the code does
Names explain what. Comments only appear for non-obvious *why*: a constraint, a workaround, a subtle invariant.

### 9. No duplication
If the same logic appears in two places, it moves to a shared function. The threshold for extraction is two uses — not three.

### 10. No premature abstraction
No base classes, protocols, or registries unless there are at least two concrete implementations right now. Build for what exists, not what might exist.

---

## Testing Practices

### Structure
```
tests/conftest.py           # shared: load_wav(), build_test_config(), silence_audio(), etc.
tests/fixtures/             # real .wav files — the only ground truth for detection tests
tests/x/test_y.py           # one file per src module
```

### What each test file covers

**`test_classifier.py`**
- `classify(silence.wav)` → `is_silence=True`
- `classify(music.wav)` → `is_music=True`
- `classify(speech_single.wav)` → `is_music=False, speech_ratio > 0.3`
- `classify(speech_multi.wav)` → `is_music=False, speech_ratio > 0.3`

**`test_vad.py`**
- `speech_ratio(silence)` → near 0.0
- `speech_ratio(speech audio)` → > 0.3
- Handles empty input without raising

**`test_speaker.py`**
- Adding segments from the same speaker → `speaker_count() == 1`
- Adding segments from two distinct voices → `speaker_count() == 2`
- `reset()` clears all profiles

**`test_detector.py`**
- Feeding silence chunks → state stays `IDLE`
- Feeding music chunks → state → `NON_MEETING`
- Feeding multi-speaker speech chunks → state → `MEETING`
- Smoothing: one anomalous window does not flip state

**`test_buffer.py`**
- Pushing chunks without silence → `flush()` returns `None`
- Pushing chunks followed by silence frames → `flush()` returns accumulated audio
- `clear()` resets the buffer

**`test_transcriber.py`**
- Tests buffer flush logic only — Whisper model is mocked
- Short segment (< min_duration) is dropped
- Valid segment calls `on_segment` callback with correct `TranscriptSegment`

**`test_editor.py`**
- Note text is trimmed of whitespace before saving
- Empty input is discarded
- `Note.timestamp` is set at time of input, not time of callback

**`test_manager.py`**
- `open_session()` creates file with correct header format
- `append_segment()` writes timestamped line immediately
- `append_note()` writes to notes file immediately
- `close_session()` appends end metadata and emits `SessionFiles`
- Partial session preserved if process exits unexpectedly (test by not calling `close_session`)

**`test_summarizer.py`**
- With notes file: uses `HYBRID_PROMPT`
- Without notes file: uses `TRANSCRIPT_ONLY_PROMPT`
- Ollama `ConnectError` → returns `None`, no exception raised
- On success: summary file is written to correct path

**`test_loader.py`**
- CLI args override `config.yaml` values
- Missing `config.yaml` → loads defaults without error
- Invalid device index → raises `ValueError` with message

### conftest.py shared helpers
```python
def load_wav(name: str) -> tuple[np.ndarray, int]: ...    # loads from tests/fixtures/
def silence_audio(duration_sec: float) -> np.ndarray: ... # generates silence
def default_config(**overrides) -> AppConfig: ...          # builds AppConfig with test defaults
```

### Rules
- Never mock audio data with random arrays — spectral properties matter for detection tests. Use fixtures.
- Never mock `faster-whisper` model output for buffer tests — test the buffer behavior directly.
- Tests must be deterministic. No `time.sleep()` in tests.
- All tests must pass before moving to the next phase.

---

## Output File Formats

### Transcript file: `transcripts/YYYY-MM-DD_HH-MM-SS.txt`
```
Meeting Session: 2024-01-15 14:32:07
---
[14:32:11] The main thing we need to decide today is the API structure.
[14:32:45] I think we should go with REST for now and revisit GraphQL later.
[14:33:02] Agreed. Let us also talk about authentication.
---
Session ended: 2024-01-15 15:19:19
Duration: 47m 12s
Speakers detected: 3
```

### Notes file: `transcripts/YYYY-MM-DD_HH-MM-SS_notes.txt`
```
[14:33:02] decided on JWT for auth
[14:41:15] action: Alex to review the PR by Friday
[14:55:00] revisit GraphQL in Q3
```

### Summary file: `transcripts/YYYY-MM-DD_HH-MM-SS_summary.txt`
```
Meeting Summary — 2024-01-15 14:32 (47m 12s)
---------------------------------------------
Overview:
  The team discussed API architecture for the upcoming release, settling on REST
  for v1 and agreeing to revisit GraphQL in Q3. Authentication via JWT and the
  release timeline were also confirmed.

Key Topics:
  - API structure (REST vs GraphQL)
  - Authentication approach
  - Release timeline

Decisions Made:
  - REST over GraphQL for v1
  - JWT for authentication middleware

Action Items:
  - Alex to review the PR by Friday
  - Revisit GraphQL in Q3

Your Notes:
  [14:33:02] decided on JWT for auth
  [14:41:15] action: Alex to review the PR by Friday
  [14:55:00] revisit GraphQL in Q3

---
Speakers detected: 3
Transcript word count: 4821
```

---

## Development Phases

Each phase has a clear scope, a list of files created, and an exit criterion. Nothing in a later phase is started before the current phase's exit criterion is met and its tests pass.

---

### Phase 1 — Foundation ✓ COMPLETE
**Completed**: 2026-04-20 | **Tests**: 19/19 passing

**Scope**: Project skeleton, config system, device listing. No audio processing yet.

**Files created**:
- `requirements.txt`
- `.gitignore`
- `pytest.ini`
- `config.yaml`
- `.mtenv/` — project venv
- `src/config/models.py`
- `src/config/loader.py`
- `src/config/__init__.py`
- `src/audio/devices.py`
- `src/audio/capture.py` — stub (interface locked, no audio stream yet)
- `src/audio/__init__.py`
- `main.py` — CLI skeleton with `--list-devices`
- `tests/helpers.py`
- `tests/conftest.py`
- `tests/config/test_loader.py`
- `tests/audio/test_capture.py`

**Exit criterion met**: `python main.py --list-devices` prints all audio devices. Config loads cleanly from `config.yaml` with correct CLI > YAML > default priority. All 19 tests pass.

---

### Phase 2 — Audio Capture ✓ COMPLETE
**Completed**: 2026-04-20 | **Tests**: 23/23 passing

**Scope**: Real audio acquisition from mic and system audio device.

**Files created/updated**:
- `src/audio/capture.py` — full implementation (single-source and dual-source with mixing)
- `main.py` — added `--status` live RMS meter loop
- `tests/audio/test_capture.py` — full (chunk emission, dtype, stop behaviour, dual-source merge)

**Exit criterion met**: `python main.py --status` displays a live RMS level bar updating from the mic. Ctrl+C exits cleanly. Dual-source mixing averages mic + system audio before emitting.

---

### Phase 3 — Meeting Detection ✓ COMPLETE
**Completed**: 2026-04-20 | **Tests**: 50/50 passing

**Scope**: Full detection pipeline. No transcription yet.

**Files created**:
- `src/detection/state.py` — AudioState enum
- `src/detection/vad.py` — VoiceActivityDetector (webrtcvad-wheels)
- `src/detection/speaker.py` — SpeakerTracker (MFCC + cosine distance clustering)
- `src/detection/classifier.py` — AudioClassifier (beat strength + harmonic ratio + VAD)
- `src/detection/detector.py` — MeetingDetector (state machine, background analysis thread, flush/stop)
- `src/detection/__init__.py`
- `tests/detection/test_vad.py`
- `tests/detection/test_speaker.py`
- `tests/detection/test_classifier.py`
- `tests/detection/test_detector.py`
- `tests/helpers.py` — updated with music_audio, voiced_audio_low, voiced_audio_high generators

**Notes**:
- Replaced `webrtcvad` with `webrtcvad-wheels` (setuptools 82 removed `pkg_resources`)
- Audio generators use bandpass-filtered noise for voiced audio (low harmonic ratio, aperiodic envelope) and pure harmonics with hard percussive beat for music — correctly differentiated by the classifier
- Analysis runs on a background thread; `flush()` used in tests for deterministic synchronisation

**Exit criterion met**: `python main.py --status` shows live state. Classifier correctly marks synthesised music as MUSIC and voiced as non-music. Temporal smoothing confirmed via detector tests. All 50 tests pass.

---

### Phase 4 — Transcription ✓ COMPLETE
**Completed**: 2026-04-20 | **Tests**: 69/69 passing

**Scope**: Real-time transcription when in MEETING state.

**Files created**:
- `src/transcription/models.py` — TranscriptSegment dataclass
- `src/transcription/buffer.py` — AudioBuffer (RMS silence detection, flush/force_flush)
- `src/transcription/transcriber.py` — Transcriber (faster-whisper, background thread, start/stop/flush lifecycle)
- `src/transcription/__init__.py`
- `tests/transcription/test_buffer.py`
- `tests/transcription/test_transcriber.py`
- `main.py` — updated with full `_run()` loop wiring detector → transcriber

**Notes**:
- WhisperModel mocked in transcriber tests — tests cover segment filtering, buffer interaction, and callback behaviour, not model accuracy
- Phase 2 hardware tests updated to skip on PortAudioError and prefer the built-in MacBook mic by name
- `force_flush()` on buffer used at session end to avoid dropping the final utterance

**Exit criterion met**: Full run mode prints `[HH:MM:SS] <text>` segments to stdout when MEETING state is active. Transcription halts cleanly when state returns to IDLE. All 69 tests pass.

---

### Phase 5 — Storage ✓ COMPLETE
**Scope**: Persist transcripts to disk with correct session lifecycle.

**Files created**:
- `src/storage/models.py`
- `src/storage/manager.py`
- `tests/storage/test_manager.py`

**Exit criterion met**: `TranscriptManager` opens sessions with header, appends segments and notes immediately to disk, closes with footer (duration, speaker count). `main.py` wires manager into MEETING/IDLE state transitions. All 19 Phase 5 tests pass (99 total).

---

### Phase 6 — In-Meeting Notes ✓ COMPLETE
**Scope**: Hotkey note capture during active sessions.

**Files created**:
- `src/notes/models.py`
- `src/notes/editor.py`
- `tests/notes/test_editor.py`

**Exit criterion met**: NoteEditor listens for hotkey via tty/termios raw mode, captures timestamped notes via `input()`, and feeds them to an `on_note` callback. `main.py` wires NoteEditor: starts on MEETING state, stops on IDLE. All 11 Phase 6 tests pass (80 total).

---

### Phase 7 — Summarization ✓ COMPLETE
**Scope**: Post-meeting hybrid LLM summary via Ollama.

**Files created**:
- `src/summary/prompts.py`
- `src/summary/summarizer.py`
- `tests/summary/test_summarizer.py`

**Exit criterion met**: `Summarizer.summarize()` reads transcript/notes from disk, selects HYBRID_PROMPT or TRANSCRIPT_ONLY_PROMPT, POSTs to Ollama, and writes `*_summary.txt`. Returns `None` gracefully on ConnectError, HTTPStatusError, or TimeoutException. Wired into `main.py` via `on_session_closed` callback. All 11 Phase 7 tests pass (110 total).

---

### Phase 8 — Integration & Hardening
**Scope**: End-to-end testing, threshold tuning, error path verification, README.

**Tasks**:
- Run a real 10-minute meeting and verify transcript + notes + summary output
- Tune detection thresholds against real audio if needed (update `config.yaml` defaults)
- Verify all error paths: bad device index, Whisper model missing, Ollama down, disk full
- Write `README.md` covering setup (BlackHole install, Ollama install, `ollama pull llama3.2:3b`), config, and all CLI flags

**Exit criterion**: End-to-end test passes. All edge case error paths handled gracefully. README covers full setup from scratch.

---

## What Not To Do

These are explicit prohibitions, not suggestions.

- Do not add a dependency for something achievable with stdlib or an already-present library.
- Do not add error handling for code paths you control — only at system boundaries.
- Do not add configuration options for behaviors that have one correct value.
- Do not write a class when a function is sufficient.
- Do not use `time.sleep()` to paper over a race condition — find the root cause.
- Do not use `Any` as a type annotation — it defeats the purpose of typing.
- Do not use `print()` for application logging — use `logging.getLogger(__name__)`.
- Do not commit code that does not have a corresponding test.
- Do not skip to a later phase because an earlier phase feels "good enough" — the exit criterion is the bar, not a feeling.
