"""Audio transcription helpers backed by the OpenAI Whisper models."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

import whisper


@dataclass
class WhisperTranscriber:
    """Transcribe short audio clips using OpenAI's Whisper models."""

    model_name: str = "base"
    _model: Optional["whisper.model.Whisper"] = None

    @property
    def model(self):
        if self._model is None:
            self._model = whisper.load_model(self.model_name)
        return self._model

    def transcribe(self, audio_source: BinaryIO) -> str:
        """Return the transcription text for the provided audio stream."""

        if hasattr(audio_source, "seek"):
            audio_source.seek(0)
        data = audio_source.read()
        if hasattr(audio_source, "seek"):
            audio_source.seek(0)

        if not data:
            return ""

        with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as temp_file:
            temp_file.write(data)
            temp_path = Path(temp_file.name)

        try:
            result = self.model.transcribe(str(temp_path))
        finally:
            temp_path.unlink(missing_ok=True)

        return result.get("text", "").strip()


def extract_first_amount(transcription: str) -> Optional[int]:
    """Extract the first integer amount from the transcription text."""

    match = re.search(r"\b(\d{1,3}(?:,\d{3})*|\d+)\b", transcription)
    if not match:
        return None

    raw_value = match.group(1).replace(",", "")
    try:
        return int(raw_value)
    except ValueError:
        return None
