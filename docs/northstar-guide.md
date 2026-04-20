# North Star Guide — Features & Specification

## Vision

A developer-friendly, fully local background process that monitors system audio, intelligently detects active meetings, and produces clean timestamped transcripts — with no cloud dependency, no platform lock-in, and no manual intervention required.

---

## System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        AudioCapture                         │
│  Microphone Input ──────────────────────────────────────┐   │
│  System Output (BlackHole) ──────────────────────────┐  │   │
│                                                       ↓  ↓   │
│                                               Mixed Audio   │
└───────────────────────────────────────────────────┬─────────┘
                                                    │
                                                    ↓
┌─────────────────────────────────────────────────────────────┐
│                      MeetingDetector                        │
│                                                             │
│   PRIMARY:  Audio analysis                                  │
│     VAD (webrtcvad)  ──── speech ratio                      │
│     Beat Tracker (librosa) ─ music score                    │
│     MFCC Clustering ────── speaker diversity                │
│     State Machine ──────── IDLE / MONITORING / MEETING / NON│
│                                                             │
│   FUTURE:   Calendar integration (v2)                       │
│     macOS Calendar DB ─── scheduled meeting lookup          │
└───────────────────────────────────────────────────┬─────────┘
                                                    │
                              ┌─────────────────────┤
                              │ state == MEETING     │
                              ↓                     │ state != MEETING
┌──────────────────────────────────┐               │ (discard audio)
│           Transcriber            │               │
│  faster-whisper (local)          │◄──────────────┘
│  Segments audio by silence       │
│  Returns text + timestamps       │
└──────────────────────┬───────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────┐
│                    TranscriptManager                        │
│  Session file per meeting                                   │
│  Appends timestamped segments as they arrive                │
│  Closes session on meeting end                              │
└──────────────────────────┬──────────────────────────────────┘
                           │
          ┌────────────────┴─────────────────┐
          │ session closed (meeting ended)    │
          ↓                                  ↓
┌──────────────────────┐       ┌─────────────────────────────┐
│     NoteEditor       │       │      (transcript file)      │
│  User reviews and    │       │  auto-passed to Summarizer  │
│  adds brief notes    │       └──────────────┬──────────────┘
│  in $EDITOR or CLI   │                      │
└──────────┬───────────┘                      │
           │ notes saved                      │
           └──────────────────┬───────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      Summarizer                             │
│  Inputs: transcript + user notes (if provided)              │
│  Calls Ollama (llama3.2:3b) via local HTTP                  │
│  User notes anchor the summary — AI fills in context        │
│  Writes summary file alongside transcript                   │
└─────────────────────────────────────────────────────────────┘
```

---

## Component Specifications

### 1. AudioCapture

**Responsibility**: Acquire raw audio from two sources simultaneously and deliver unified chunks to downstream consumers.

**Sources**:
- Microphone (system default or user-selected device index)
- System audio output via BlackHole virtual device (user-configured)

**Behavior**:
- Runs on a background thread
- Emits fixed-size audio chunks (30ms) via a callback
- Handles device errors gracefully (logs and retries, does not crash)
- Provides a `list_devices()` utility for setup

**Configuration surface**:
- `mic_device_index` — default: system default mic
- `system_audio_device_index` — the BlackHole device index
- `sample_rate` — fixed at 16000 Hz (Whisper requirement)
- `channels` — mono

---

### 2. MeetingDetector

**Responsibility**: Analyze a rolling window of audio chunks and emit a classification of the current audio state.

**Output states**:
| State | Meaning |
|---|---|
| `SILENCE` | Below energy threshold, nothing happening |
| `MUSIC` | Regular beat + harmonic content detected |
| `SPEECH_SINGLE` | Speech detected, insufficient speaker diversity (podcast, lecture, solo speaker) |
| `MEETING` | Speech detected, multiple distinct voices, turn-taking patterns present |

**Detection strategy**: Audio-based analysis is the primary and current detection method. Calendar-based detection is planned for v2 as a more reliable primary signal — it will be layered on top without replacing audio analysis (audio remains the fallback for unscheduled calls).

**Detection pipeline** (per analysis window, default 30 seconds):

1. **Energy gate**: if RMS < threshold → `SILENCE`, skip further analysis
2. **Voice Activity Detection**: use `webrtcvad` at aggressiveness level 2 to compute speech ratio (fraction of frames with voice)
3. **Music classification**:
   - Beat strength via `librosa.beat.beat_track()`
   - Harmonic-to-noise ratio via `librosa.effects.harmonic()`
   - If both exceed thresholds → `MUSIC`
4. **Speaker diversity**:
   - For each voiced segment, extract 13-coefficient MFCC feature vector
   - Compare against known speaker centroids using cosine distance
   - If new centroid is far enough from all existing ones, register a new speaker
   - If unique speaker count >= 2 within window → meeting candidate
5. **Turn-taking**:
   - Count speaker transitions within the window
   - High transition rate (> 3 per 30s) confirms `MEETING`
6. **Temporal smoothing**: use a majority-vote over last 3 analysis windows before changing state

**v2 — Calendar integration** (deferred):
- Read macOS Calendar app local SQLite DB — no API key required, fully local
- When a calendar event is active and system audio is detected, immediately enter `MEETING` state
- Skips the 20-30 second audio analysis warm-up period
- Provides meeting title and attendee count as metadata for the summary

**State machine transitions**:
```
IDLE ──────────────── audio detected ──────────────► MONITORING
MONITORING ────────── music confirmed ─────────────► NON_MEETING
MONITORING ────────── multi-speaker + turns ────────► MEETING
MONITORING ────────── silence > 60s ────────────────► IDLE
MEETING ────────────── silence > 30s ────────────────► IDLE (session end)
NON_MEETING ────────── pattern changed ──────────────► MONITORING
```

**Configuration surface**:
- `analysis_window_sec` — default: 30
- `music_beat_threshold` — default: 0.45
- `music_harmonic_threshold` — default: 0.40
- `speaker_diversity_threshold` — cosine distance, default: 0.35
- `min_speakers_for_meeting` — default: 2
- `vad_aggressiveness` — 0-3, default: 2

---

### 3. Transcriber

**Responsibility**: Convert buffered speech audio into text using a locally-run Whisper model.

**Model**: `faster-whisper` — a CTranslate2-optimized port of Whisper that runs efficiently on CPU.

**Segmentation strategy**:
- Buffer incoming audio continuously while in `MEETING` state
- Detect natural silence breaks (> 1.5s of no speech via VAD)
- On break, flush the buffer to Whisper for transcription
- Return `TranscriptSegment(text, start_time, end_time, confidence)`

**Model tiers** (user-selectable):
| Size | Speed | Accuracy | Disk |
|---|---|---|---|
| tiny | fastest | lowest | 39MB |
| base | fast | good | 74MB |
| small | moderate | better | 244MB |
| medium | slow | high | 769MB |

Default: `base`

**Configuration surface**:
- `model_size` — default: "base"
- `language` — default: None (auto-detect)
- `device` — "cpu" or "cuda"
- `compute_type` — "int8" (CPU) or "float16" (GPU)
- `min_speech_duration_sec` — segments shorter than this are dropped

---

### 4. TranscriptManager

**Responsibility**: Persist transcript segments to disk in a structured, human-readable format.

**Session lifecycle**:
- Session begins when `MeetingDetector` transitions to `MEETING`
- Session ends when state returns to `IDLE` (30s+ of silence)
- Each session is a separate file

**Output format** (plain text, one segment per entry):
```
Meeting Session: 2024-01-15 14:32:07
Duration: 47m 12s
---
[14:32:11] The main thing we need to decide today is the API structure.
[14:32:45] I think we should go with REST for now and revisit GraphQL later.
[14:33:02] Agreed. Let's also talk about authentication.
---
Session ended: 2024-01-15 15:19:19
```

**Storage**: `./transcripts/YYYY-MM-DD_HH-MM-SS.txt`

**Configuration surface**:
- `output_dir` — default: "transcripts"
- `include_timestamps` — default: True

---

### 5. NoteEditor

**Responsibility**: Provide a lightweight in-meeting note-taking interface so the user can capture key moments, decisions, and questions as they happen. These notes anchor the post-meeting AI summary.

**Interaction model** (inspired by Granola's hybrid approach):
- When a meeting session starts, the CLI prints a prompt: `[n] to add a note`
- Pressing `n` pauses the status display and opens a one-line input
- The user types a brief note (e.g., "decided on JWT", "action: Alex to review PR") and presses Enter
- The note is saved with a timestamp and appended to the session's notes file

**Notes file**: saved alongside the transcript as `YYYY-MM-DD_HH-MM-SS_notes.txt`:
```
[14:33:02] decided on JWT for auth
[14:41:15] action: Alex to review the PR by Friday
[14:55:00] revisit GraphQL in Q3
```

**Design principle**: Notes are intentionally freeform and brief. The AI summarizer will use them as anchors — expanding on each with context from the transcript rather than generating a summary from scratch. This produces summaries that reflect what the user actually found important.

**Optional**: if the user takes no notes, the summarizer falls back to a pure transcript-based summary. Notes are never required.

**Configuration surface**:
- `notes_enabled` — default: True
- `notes_hotkey` — default: "n"

---

### 6. Summarizer

**Responsibility**: Generate a structured summary of a completed meeting transcript using a locally-run LLM via Ollama.

**Trigger**: Runs automatically after `TranscriptManager` closes a session. Never runs during an active meeting — no resource contention with the transcription pipeline.

**Model**: `llama3.2:3b` via Ollama local HTTP API (`localhost:11434`). No data leaves the machine.

**Inputs**:
- The completed transcript file (`YYYY-MM-DD_HH-MM-SS.txt`)
- The user's notes file, if it exists (`YYYY-MM-DD_HH-MM-SS_notes.txt`)

**Hybrid summarization logic**:
- If user notes exist: each note is treated as a high-signal anchor. The prompt instructs the model to expand on each note using evidence from the transcript. The summary reflects what the user flagged as important, filled in with transcript context.
- If no notes exist: falls back to a pure transcript-based summary. Still structured, still useful — but less targeted.

This mirrors Granola's approach: the user's brief notes during the meeting produce a dramatically more relevant summary than pure auto-extraction.

**Output format**: A companion summary file saved alongside the transcript (`YYYY-MM-DD_HH-MM-SS_summary.txt`):

```
Meeting Summary — 2024-01-15 14:32 (47m)
-----------------------------------------
Overview:       The team discussed the API architecture for the upcoming release,
                settling on REST for v1 and agreeing to revisit GraphQL later.
                Authentication and release timeline were also covered.

Key Topics:     - API structure (REST vs GraphQL)
                - Authentication approach (JWT)
                - Release timeline

Decisions Made: - REST over GraphQL for v1
                - Auth handled via JWT middleware

Action Items:   - Alex to review the PR by Friday
                - Revisit GraphQL in Q3

Your Notes:     [14:33:02] decided on JWT for auth
                [14:41:15] action: Alex to review the PR by Friday
                [14:55:00] revisit GraphQL in Q3

Speakers:       3 detected
Word count:     4,821
```

**Prompt strategy**: Transcript + notes are passed together. The prompt instructs the model to: (1) use the user's notes as the structural backbone, (2) fill each note with supporting context from the transcript, (3) extract any decisions or action items not already captured in notes. Output format is enforced — no freeform generation.

**Failure behavior**: If Ollama is not running or the model is not pulled, the summarizer logs a warning and skips — the transcript file is always written regardless. Summary is best-effort.

**Configuration surface**:
- `ollama_model` — default: "llama3.2:3b"
- `ollama_host` — default: "http://localhost:11434"
- `summarize_enabled` — default: True
- `summary_output_dir` — default: same directory as transcript

---

### 6. Main CLI

**Responsibility**: Entry point, device selection, status display, and configuration wiring.

**Commands**:
```
python main.py                   # run with defaults
python main.py --list-devices    # show audio devices and exit
python main.py --mic 1 --sys 3   # specify device indices
python main.py --model small     # choose whisper model
python main.py --no-auto         # require manual meeting start (--start/--stop)
python main.py --status          # show current detection state only (no transcription)
```

**Live status display** (stdout, updates in place):
```
Status: MONITORING  |  Audio level: ████░░  |  Speakers detected: 1
No meeting detected. Listening...
```

```
Status: MEETING  |  Audio level: ██████  |  Speakers detected: 3
Session: transcripts/2024-01-15_14-32-07.txt
[14:33:02] Agreed. Let's also talk about authentication.
```

---

## Non-Goals (Explicit Exclusions)

- No speaker identification (who said what by name)
- No cloud sync or remote access
- No GUI (CLI only in v1)
- No Windows support in v1 (macOS only due to BlackHole dependency)
- No real-time word-by-word streaming (segment-based output only)

These are intentionally deferred, not forgotten. The goal of v1 is correctness and reliability of the core loop.
