# Features

This document enumerates every capability of the meeting transcriber. Items are grouped by the user-visible behavior they produce.

---

## Audio Capture

### F-CAP-01: Dual-source audio capture
Simultaneously captures audio from:
- A user-specified microphone (system default if not specified)
- A user-specified system audio output device (intended for BlackHole)

Both streams are mixed into a single mono 16kHz stream before processing.

### F-CAP-02: Device listing
Running `--list-devices` prints all available audio input and output devices with their indices, making it easy to identify the correct mic and BlackHole device IDs.

### F-CAP-03: Single-source fallback
If only one device index is provided (e.g., only `--mic`), the application runs on that source alone. Useful for mic-only transcription when system audio capture is not needed.

---

## Meeting Detection

> **Detection strategy**: Audio-based analysis (F-DET-01 through F-DET-07) is the primary detection method for v1. Calendar-based detection is planned for v2 — it will sit on top of audio analysis, not replace it, and will handle scheduled calls while audio analysis remains the fallback for ad-hoc calls.

### F-DET-01: Silence detection
Continuously computes RMS energy on incoming audio. If energy falls below a configurable threshold, the audio is classified as silence and no further analysis is performed.

### F-DET-02: Music detection
Analyzes audio for:
- Regular beat patterns (librosa beat tracker)
- High harmonic content (harmonic-to-noise ratio)

If both signals exceed their thresholds, the audio is classified as `MUSIC` and transcription does not start.

### F-DET-03: Single-speaker speech detection
Detects speech activity via Voice Activity Detection (webrtcvad). If speech is present but all voiced segments cluster around a single MFCC profile, the audio is classified as `SPEECH_SINGLE` (podcast, lecture, audiobook). Transcription does not start.

### F-DET-04: Meeting detection
Classifies audio as `MEETING` when:
- Speech is present (VAD confirms)
- Audio is not classified as music
- At least 2 distinct speaker voice profiles are detected within the analysis window
- Speaker transitions occur with sufficient frequency

### F-DET-05: State persistence with temporal smoothing
The detection state does not flip on every analysis window. A majority vote across the last 3 windows stabilizes the classification. This prevents rapid state oscillation when audio characteristics fluctuate momentarily (e.g., a brief musical jingle in a meeting).

### F-DET-06: Automatic meeting start
When the detector transitions to `MEETING`, transcription begins automatically without user action.

### F-DET-07: Automatic meeting end
When the detector observes 30+ consecutive seconds of silence or non-meeting audio after a confirmed meeting, the session is closed and the transcript file is finalized.

### F-DET-08 (v2): Calendar-based meeting detection
Reads the macOS Calendar app's local SQLite database — no API key or internet required. When a calendar event is active and audio is present, immediately transitions to `MEETING` state, skipping the audio analysis warm-up period. Provides meeting title and attendee count as metadata for the summary.

---

## Transcription

### F-TRX-01: Local transcription with Whisper
All transcription runs locally using `faster-whisper`. No audio or text is sent to any external service.

### F-TRX-02: Segment-based transcription
Audio is buffered until a natural silence break (>= 1.5 seconds of no speech). At each break, the accumulated buffer is sent to Whisper. This produces sentence-level segments rather than character-by-character streaming.

### F-TRX-03: Configurable model size
Users can choose the Whisper model size at startup: `tiny`, `base`, `small`, or `medium`. Default is `base`. Larger models improve accuracy at the cost of speed.

### F-TRX-04: Language auto-detection
By default, Whisper detects the spoken language automatically. A specific language code can be specified with `--language` to improve accuracy and speed when the language is known.

### F-TRX-05: Short segment filtering
Segments shorter than a configurable minimum duration (default: 1 second) are discarded. This suppresses transcription of coughs, background noises, and brief acknowledgments that do not add value.

---

## Transcript Output

### F-OUT-01: Timestamped transcript files
Each meeting session produces one `.txt` file in the `transcripts/` directory, named with the session start time (`YYYY-MM-DD_HH-MM-SS.txt`).

### F-OUT-02: Per-segment timestamps
Every transcribed segment is prefixed with the wall-clock time at which it was spoken (e.g., `[14:32:11]`).

### F-OUT-03: Session metadata header
Each transcript file begins with:
- Meeting start date and time
- Session end time (appended when session closes)
- Total session duration

### F-OUT-04: Append-as-you-go writing
Segments are written to the transcript file as they are produced, not buffered until meeting end. If the application crashes mid-meeting, the partial transcript is preserved.

---

## CLI Interface

### F-CLI-01: Device selection flags
- `--mic <index>` — specify microphone device
- `--sys <index>` — specify system audio device (BlackHole)

### F-CLI-02: List devices mode
`--list-devices` prints all audio devices and exits. No audio is captured.

### F-CLI-03: Model selection
`--model <size>` selects the Whisper model. Options: `tiny`, `base`, `small`, `medium`.

### F-CLI-04: Language selection
`--language <code>` sets the transcription language (e.g., `en`, `es`, `fr`). Defaults to auto-detect.

### F-CLI-05: Manual mode
`--no-auto` disables automatic meeting detection. The user manually signals meeting start/stop via keyboard input. Useful when detection is unreliable for a specific audio environment.

### F-CLI-06: Status-only mode
`--status` runs the detector without transcribing. Prints the current audio classification in real time. Useful for tuning detection thresholds or verifying device setup.

### F-CLI-07: Live status display
While running, a single-line status indicator updates in place showing:
- Current detection state
- Audio input level (bar indicator)
- Number of distinct speakers detected in the current window
- Path to the active transcript file (when in MEETING state)

### F-CLI-08: Transcript output directory
`--output-dir <path>` sets the directory for transcript files. Defaults to `./transcripts`.

### F-CLI-09: In-meeting note hotkey
While a session is active, pressing `n` opens a note input inline. Configurable via `--notes-hotkey`. Pass `--no-notes` to disable entirely.

---

## In-Meeting Notes (Hybrid Model)

### F-NOT-01: Hotkey note capture
While a meeting session is active, pressing `n` pauses the status line and opens a one-line input. The user types a brief note and presses Enter. The note is saved with a timestamp. This is intentionally lightweight — the goal is to capture the signal, not write a paragraph.

### F-NOT-02: Timestamped notes file
Notes are saved to a companion file (`YYYY-MM-DD_HH-MM-SS_notes.txt`) alongside the transcript. Each line is prefixed with the wall-clock time the note was entered:
```
[14:33:02] decided on JWT for auth
[14:41:15] action: Alex to review the PR by Friday
```

### F-NOT-03: Notes are optional
If the user takes no notes, the summarizer falls back to a pure transcript-based summary. Nothing breaks. Notes improve the summary but are never required.

### F-NOT-04: Notes visible in summary output
The raw notes are included verbatim in the summary file under a `Your Notes:` section so the user can see exactly what they captured alongside the AI-generated content.

---

## Summarization

### F-SUM-01: Post-meeting LLM summary
After a meeting session ends, the completed transcript is automatically passed to a locally-running Ollama model (`llama3.2:3b`) to generate a structured summary. Summarization runs only after the meeting ends — never concurrently with transcription — to avoid resource contention.

### F-SUM-02: Hybrid summarization using user notes
If a notes file exists for the session, the summarizer uses each note as a structural anchor. The model expands on each note using supporting context from the transcript. This produces a summary that reflects what the user actually flagged as important, rather than what the model guesses was important.

If no notes exist, the summarizer generates a standard transcript-based summary.

### F-SUM-03: Structured summary output
The summary is saved as a companion file alongside the transcript (`YYYY-MM-DD_HH-MM-SS_summary.txt`) and contains:
- **Overview** — 2-3 sentence recap of what the meeting was about
- **Key Topics** — bullet list of main subjects discussed
- **Decisions Made** — explicit decisions or conclusions reached
- **Action Items** — tasks mentioned or captured in notes
- **Your Notes** — the user's raw in-meeting notes, verbatim
- **Speakers** — count of distinct voices detected
- **Word count** — total words in the transcript

### F-SUM-04: Fully local, no network required
Summarization uses Ollama running on `localhost:11434`. No transcript text is sent to any external service. The only requirement is that Ollama is installed and the `llama3.2:3b` model is pulled.

### F-SUM-05: Graceful degradation
If Ollama is not running or the model is unavailable, a warning is logged and the summarizer is skipped. The transcript and notes files are always written regardless of summarizer availability.

### F-SUM-06: Disable summarization
`--no-summary` flag disables post-meeting summarization entirely. Useful when running on low-resource machines or when only transcripts are needed.

### F-SUM-07: Configurable model
`--ollama-model <name>` allows swapping the Ollama model (e.g., `mistral:7b` for higher quality). Default is `llama3.2:3b`.

---

## Configuration

### F-CFG-01: Config file support
All CLI flags can be persisted in a `config.yaml` file at the project root. CLI flags override config file values. This avoids having to re-specify device indices every run.

### F-CFG-02: Detection threshold tuning
The following thresholds are exposed in the config file for users who need to tune detection for their specific audio environment:
- `silence_rms_threshold`
- `music_beat_threshold`
- `music_harmonic_threshold`
- `speaker_diversity_threshold`
- `meeting_min_duration_sec`
- `vad_aggressiveness`
