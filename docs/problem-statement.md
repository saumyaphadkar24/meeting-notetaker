# Problem Statement

## The Problem

Modern professionals spend a significant portion of their workday in meetings — video calls, phone calls, and collaborative sessions. Despite this, capturing what was said, who said it, and what was decided remains a largely manual process.

Existing transcription solutions fall into two categories, both with fundamental limitations:

**Meeting app integrations (Otter.ai, Fireflies, etc.)**
- Require API access to specific platforms (Zoom, Teams, Meet)
- Join meetings as a "bot," which is visible and sometimes unwelcome
- Tied to a single platform — if you switch apps or take a phone call, coverage breaks
- Depend on cloud services, meaning audio leaves your machine

**Generic speech-to-text tools**
- Require manual start/stop — they don't know when a meeting is happening
- Capture everything indiscriminately: music, YouTube, podcasts, silence
- Produce noisy, unhelpful transcripts outside of actual meeting contexts

The core gap: **there is no tool that silently monitors your system audio, understands when you are in a meeting, and only then transcribes — entirely locally, without touching any third-party platform or API.**

---

## The Solution

A fully local background application that:

1. **Listens continuously** to both your microphone and your system audio output using a virtual audio device (BlackHole on macOS).

2. **Detects meetings automatically** by analyzing audio characteristics in real time — distinguishing conversational speech with multiple speakers from music, podcasts, single-speaker content, or silence.

3. **Transcribes only when in a meeting**, using a locally-run Whisper model. No audio ever leaves your machine.

4. **Saves structured transcripts** per session with timestamps, automatically ending sessions when the meeting concludes.

---

## What This Is Not

- A replacement for dedicated note-taking or action item extraction
- A real-time collaboration tool
- A cloud service or API integration
- A tool that modifies or interacts with your meeting applications in any way

---

## Design Philosophy

The application should be invisible during normal use. It runs in the background, makes smart decisions about when audio is worth transcribing, and stays out of the way. It should never require the user to tell it "a meeting is starting" — the system should figure that out on its own.

Everything runs locally. The only external dependency is installing a virtual audio driver (BlackHole) — after that, no network access is required.
