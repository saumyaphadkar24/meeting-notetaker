# Daily Plan — 2026-04-21

## Objective
Replace the BlackHole-dependent system audio capture with a native macOS `ScreenCaptureKit` helper, making the app self-contained and shippable without any manual user setup beyond a one-time Screen Recording permission prompt.

---

## Context

Yesterday's session completed the full Python pipeline (Phases 1–7, 110 tests). The blocker: system audio capture requires BlackHole, a third-party virtual audio driver that users must install and configure manually. This is not acceptable for a real app.

The solution is a small Swift helper binary that uses `ScreenCaptureKit` (macOS 13+) to capture system audio, piping raw PCM to Python via stdout. Only `src/audio/capture.py` changes — everything downstream stays the same.

---

## Decisions to make before writing code

### 1. Audio format over the pipe
**Question**: What PCM format does the Swift helper write to stdout?
**Options**:
- `float32` LE, 16kHz, mono — matches what the rest of the pipeline expects; no conversion needed in Python
- `float32` LE, 48kHz, stereo — SCStream's native format; Python resamples with `librosa.resample`

**Recommendation**: Write float32 LE at 16kHz mono from Swift (use `AVAudioConverter` to downsample before writing). Eliminates a resampling step in Python and keeps the pipe volume low.

**Must decide**: which format before implementing either side.

---

### 2. Mic capture: keep sounddevice or move to Swift?
**Question**: Does the Swift helper capture mic too, or does Python keep using `sounddevice` for mic?

**Options**:
- **Hybrid** (recommended): Swift captures system audio only; Python keeps `sounddevice` for mic. Minimal Swift surface.
- **All-Swift capture**: Swift captures both mic (`AVCaptureSession`) and system audio (`ScreenCaptureKit`), sends both streams over the pipe. More Swift code, cleaner long-term.

**Recommendation**: Hybrid for now. `sounddevice` mic capture works fine and is already tested. Adding mic to Swift doubles the Swift scope with no immediate benefit.

**Must decide**: before implementing `capture.py`.

---

### 3. Helper binary distribution
**Question**: How does the Python app find and launch the Swift binary?

**Options**:
- Compile to `capture_helper/bin/capture-helper` and look it up relative to `__file__`
- Ship as a `.app` bundle resource (relevant only when packaging later)

**Recommendation**: Relative path (`capture_helper/bin/capture-helper`) for now. Packaging is Phase 9.

---

### 4. Permission handling
**Question**: What happens if the user hasn't granted Screen Recording permission?

**Behavior to decide**:
- SCStream will fail silently or raise an error on first call if permission is denied
- The Swift helper should detect this and exit with a non-zero code + stderr message
- Python should catch the subprocess failure, log a clear error, and fall back to mic-only mode (or exit with a user-friendly message)

**Must decide**: fail-fast (exit + message) or graceful fallback to mic-only.

---

## Issues to fix

### Issue 1: `NON_MEETING` state in real meeting
**Root cause**: No system audio captured → only 1 speaker detected → `min_speakers_for_meeting: 2` never satisfied.
**Fix**: Resolved by ScreenCaptureKit implementation (captures remote audio). However, also consider lowering `min_speakers_for_meeting` to `1` as a fallback for mic-only mode.

### Issue 2: `sys_device_index` config field is now obsolete
**Fix**: Remove `sys_device_index` from `AudioConfig` and `config.yaml` once the Swift helper lands. The helper auto-captures system audio with no device index needed.

### Issue 3: iPhone microphone being picked up as default device
**Current workaround**: `mic_device_index: 1` hardcoded in `config.yaml`.
**Proper fix**: Auto-select the built-in mic by name ("MacBook Pro Microphone") if no index is specified, ignoring iPhone/external devices. Implement in `src/audio/devices.py` as `find_builtin_mic() -> int | None`.

---

## Build plan for tomorrow

### Step 1 — Swift helper (`capture_helper/`)
```
capture_helper/
├── Package.swift
├── Sources/
│   └── CaptureHelper/
│       └── main.swift        # SCStream → stdout PCM
└── bin/
    └── capture-helper        # compiled binary (gitignored)
```

`main.swift` responsibilities:
- Request ScreenCaptureKit permission (async, wait for grant)
- Configure `SCStreamConfiguration`: `capturesAudio = true`, `excludesCurrentProcessAudio = false`
- Receive `CMSampleBuffer` audio callbacks
- Convert to float32 16kHz mono via `AVAudioConverter`
- Write raw bytes to `stdout` in a tight loop
- Handle `SIGINT`/`SIGTERM` cleanly

### Step 2 — Update `src/audio/capture.py`
- Remove `sys_device_index` dual-source merge logic
- Spawn `capture-helper` subprocess, read stdout in a background thread
- Parse raw float32 bytes into `np.ndarray` chunks of the same blocksize as before
- Keep mic capture via `sounddevice` (existing logic)
- Merge mic + system chunks by averaging (same as today)
- Existing `AudioCapture` interface (`start(on_chunk)` / `stop()`) unchanged

### Step 3 — Update config
- Remove `sys_device_index` from `AudioConfig` and `config.yaml`
- Add `capture_helper_path: str` to `AudioConfig` with default pointing to `capture_helper/bin/capture-helper`
- Implement `find_builtin_mic()` in `src/audio/devices.py`

### Step 4 — Update tests
- `tests/audio/test_capture.py`: mock the subprocess instead of PortAudio
- Hardware test: verify Swift binary launches and emits audio

### Step 5 — Test in a real meeting
- Join a call, confirm `MEETING` state triggers within 30s
- Verify both sides of the call appear in transcript
- Verify notes + summary generated after call ends

---

## Exit criterion for tomorrow
`python main.py` joins a real meeting with zero setup beyond Screen Recording permission. Both the user's voice (mic) and remote participants (system audio via ScreenCaptureKit) appear in the transcript. `NON_MEETING` false-negative in a real meeting is resolved. All existing 110 tests still pass.
