# Tech Stack and Engineering Practices

---

## Tech Stack

### Runtime
- **Python 3.11+** — stable, well-supported, good audio ecosystem

### Audio Capture
- **sounddevice** — cross-platform audio I/O via PortAudio. Clean callback-based API, supports selecting specific devices by index.
- **numpy** — audio buffers are numpy arrays throughout the pipeline. No unnecessary conversion layers.
- **BlackHole 2ch** (macOS system dependency) — virtual audio driver for capturing system output.

### Meeting Detection
- **webrtcvad** — Google's WebRTC Voice Activity Detector. Lightweight, fast, accurate. Operates on 16kHz mono audio at 10/20/30ms frames.
- **librosa** — audio analysis for music detection. Used specifically for beat tracking and harmonic/percussive source separation. Not used as a general-purpose feature extractor — only what is needed.
- **scipy** — used for signal-level operations (cosine distance for speaker comparison). No heavy ML dependency for this step.

### Transcription
- **faster-whisper** — CTranslate2-optimized Whisper. Significantly faster than the original `openai-whisper` on CPU. Runs fully locally.

### Summarization
- **Ollama** (local install) — serves `llama3.2:3b` via HTTP on `localhost:11434`. No API key, no external network. Called only after a meeting session closes.
- **httpx** — lightweight HTTP client for the Ollama API call. Sync call is fine here since summarization is a one-shot post-processing step, not in the audio pipeline.

### Configuration
- **PyYAML** — config file parsing
- **argparse** (stdlib) — CLI argument parsing

### Testing
- **pytest** — test runner
- **pytest-mock** — mocking
- No test doubles for audio hardware — tests use recorded `.wav` fixtures instead

---

## Dependency Philosophy

Add a dependency only when:
1. The alternative is writing non-trivial signal processing code yourself
2. The library is widely maintained and has no known security issues
3. It does not pull in a large transitive dependency tree for a small feature

Do not add:
- ML frameworks (PyTorch, TensorFlow) just for feature extraction — use librosa directly
- HTTP clients — this application has no network functionality
- ORMs or databases — transcripts are plain text files
- Async frameworks — threading is sufficient and simpler for this use case

---

## Architecture Principles

### Dependency Injection over Global State

Every component receives its dependencies through its constructor. Nothing imports a global config object or calls a singleton.

```python
# correct
class Transcriber:
    def __init__(self, model_size: str, device: str, compute_type: str):
        ...

# wrong
class Transcriber:
    def __init__(self):
        self.model_size = config.WHISPER_MODEL  # hidden dependency
```

This makes every component independently testable without mocking globals.

### Explicit Configuration Objects

Rather than passing many keyword arguments, group related config into dataclasses:

```python
@dataclass
class TranscriberConfig:
    model_size: str = "base"
    language: str | None = None
    device: str = "cpu"
    compute_type: str = "int8"
    min_speech_duration_sec: float = 1.0
```

The top-level `main.py` constructs these objects from CLI args + config file and passes them down. Nothing else touches the config file or argparse.

### Callbacks over Shared Queues

`AudioCapture` delivers chunks via a callback, not by writing to a shared queue that other threads poll. The caller decides what to do with the data. This keeps `AudioCapture` unaware of detection or transcription logic.

```python
capture = AudioCapture(config)
capture.start(on_chunk=detector.feed)
```

If buffering is needed (e.g., for transcription), the component that needs it owns the buffer.

### Single Responsibility per Module

Each module has one job:

| Module | Job |
|---|---|
| `audio_capture.py` | Acquire raw audio from devices |
| `meeting_detector.py` | Classify audio state |
| `transcriber.py` | Convert audio to text |
| `transcript_manager.py` | Persist text to disk |
| `main.py` | Wire everything together, handle CLI |
| `config.py` | Define config dataclasses |

No module reaches into another module's internals. No circular imports.

### No Shared Mutable State Between Threads

`AudioCapture` runs on a background thread. All data flows in one direction: audio chunks are delivered to callbacks via the audio thread, and downstream components process them. No shared mutable data structures between threads. If a queue is needed, use `queue.Queue` with a clear owner.

---

## Code Style

### No Unnecessary Abstraction

Do not create base classes, protocols, or factory functions unless there are at least two concrete implementations that need to share an interface. Premature abstraction makes simple things hard to follow.

### No Defensive Coding for Internal Paths

Validate at system boundaries only (CLI args, config file values, audio device indices). Do not add `if x is None` guards inside functions that you control and will always call with valid arguments.

### Type Annotations

All function signatures are annotated. Use `from __future__ import annotations` for forward references. Use `X | None` over `Optional[X]` (Python 3.10+ style).

### Naming

- Variables and functions: `snake_case`
- Classes: `PascalCase`
- Constants: `UPPER_SNAKE_CASE` (only in `config.py`)
- No abbreviations unless the full name would be absurd (`rms`, `vad`, `mfcc` are fine because they are industry-standard terms)

### No Comments Explaining What the Code Does

Comments are only for explaining *why* something non-obvious is happening — a workaround, a constraint, a subtle invariant. Well-named functions and variables make "what" self-evident.

---

## Testing Practices

### What to Test

- `MeetingDetector`: core classification logic is the most critical and most testable component. Test each signal path (music detection, silence gate, speaker diversity) with known audio fixtures.
- `Transcriber`: test the segmentation logic (when buffers are flushed) independently from Whisper itself — Whisper is a third-party model, not our code.
- `TranscriptManager`: test session lifecycle (start, append, end) and file output format.
- `AudioCapture`: test device listing and error handling. Do not test actual hardware interaction.

### What Not to Test

- Whisper model accuracy — it's an upstream concern
- librosa internals — trust the library
- The CLI argument parser — it's stdlib

### Test Fixtures

Keep a small set of `.wav` files in `tests/fixtures/`:
- `silence.wav` — 5 seconds of silence
- `music.wav` — 5 seconds of a track with clear beat
- `speech_single.wav` — 30 seconds, one speaker
- `speech_multi.wav` — 30 seconds, two clearly distinct voices

These fixtures are the ground truth for detection unit tests. Do not mock audio data with random arrays — the detector's behavior depends on actual spectral properties.

### Test Structure

```
tests/
  fixtures/
    silence.wav
    music.wav
    speech_single.wav
    speech_multi.wav
  test_meeting_detector.py
  test_transcriber.py
  test_transcript_manager.py
```

One test file per module. No `test_main.py` — the orchestration layer is thin enough that integration tests cover it.

### Running Tests

```
pytest tests/
```

Tests must pass before any code is merged. No skipped tests without a written explanation of why they are skipped.

---

## Things to Avoid

### No Hacky Fixes

If a fix requires a comment saying "this shouldn't be needed but..." — it is not a fix. Understand the root cause. The detection pipeline running on a background thread is not a reason to add `time.sleep()` calls to paper over race conditions.

### No Silent Failures

If a device index is invalid, raise a clear error before starting. If the Whisper model file is missing, tell the user how to download it. Do not silently fall back to a different mode.

### No God Objects

`main.py` wires components together but does not become the runtime itself. It should contain no business logic — only construction, configuration, and startup/shutdown.

### No Configuration Mutation at Runtime

Config objects are set once at startup and are read-only after that. Detection thresholds are not adjusted dynamically based on observed audio. If the user wants different thresholds, they restart with different flags.

### No Over-Engineering the Audio Pipeline

The pipeline is: capture → detect → transcribe → save. Resist adding plugin systems, event buses, middleware chains, or processor registries. These introduce indirection that does not pay for itself in a focused single-purpose tool.

---

## Error Handling Policy

- **Device errors at startup**: fail fast with a helpful message
- **Device errors mid-run**: log the error, attempt to re-open the device after a short delay, do not crash
- **Whisper errors**: log the segment that failed, continue with the next segment
- **Disk write errors**: log and warn — do not crash the capture pipeline because the disk is full
- **Detection errors** (unexpected exception in analysis): log and skip the current window, do not propagate

User-facing errors always include what happened, why it likely happened, and what the user can do about it.
