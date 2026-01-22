"""Audio transcription using mlx-whisper."""

from pathlib import Path
from typing import Any

import mlx_whisper


def transcribe_audio(
    audio_path: Path,
    model: str = "mlx-community/whisper-large-v3-turbo",
) -> dict[str, Any] | None:
    """
    Transcribe audio file using mlx-whisper.

    Returns dict with:
        - text: full transcript
        - segments: list of {start, end, text} for each segment
        - language: detected language
    """
    try:
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=model,
            word_timestamps=True,
            verbose=False,
        )

        # Normalize segment format
        segments = []
        for seg in result.get("segments", []):
            segments.append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"].strip(),
                }
            )

        return {
            "text": result["text"].strip(),
            "segments": segments,
            "language": result.get("language", "en"),
        }

    except Exception as e:
        print(f"Transcription error: {e}")
        return None


def format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS format."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"
