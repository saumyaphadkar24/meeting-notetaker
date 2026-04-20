from __future__ import annotations

import logging
from pathlib import Path

import httpx

from src.config.models import SummarizerConfig
from src.storage.models import SessionFiles
from src.summary.prompts import HYBRID_PROMPT, TRANSCRIPT_ONLY_PROMPT

logger = logging.getLogger(__name__)


class Summarizer:
    def __init__(self, config: SummarizerConfig) -> None:
        self._config = config

    def summarize(self, files: SessionFiles) -> Path | None:
        if not self._config.enabled:
            return None

        transcript = files.transcript_path.read_text(encoding="utf-8")
        word_count = len(transcript.split())
        mins, secs = divmod(int(files.duration_sec), 60)
        header = f"{files.session_start.strftime('%Y-%m-%d %H:%M')} ({mins}m {secs:02d}s)"

        if files.notes_path is not None and files.notes_path.exists():
            notes_text = files.notes_path.read_text(encoding="utf-8").strip()
            prompt = HYBRID_PROMPT.format(
                header=header,
                transcript=transcript,
                notes=notes_text,
                speaker_count=files.speaker_count,
                word_count=word_count,
            )
        else:
            prompt = TRANSCRIPT_ONLY_PROMPT.format(
                header=header,
                transcript=transcript,
                speaker_count=files.speaker_count,
                word_count=word_count,
            )

        try:
            response = httpx.post(
                f"{self._config.ollama_host}/api/generate",
                json={"model": self._config.ollama_model, "prompt": prompt, "stream": False},
                timeout=120.0,
            )
            response.raise_for_status()
            summary_text = response.json()["response"]
        except (httpx.ConnectError, httpx.HTTPStatusError, httpx.TimeoutException) as exc:
            logger.warning("Ollama unavailable — skipping summary: %s", exc)
            return None

        summary_path = files.transcript_path.with_name(
            files.transcript_path.stem + "_summary.txt"
        )
        summary_path.write_text(summary_text, encoding="utf-8")
        logger.info("Summary written: %s", summary_path)
        return summary_path
