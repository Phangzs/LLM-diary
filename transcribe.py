"""Audio transcription using mlx-whisper or parakeet-mlx."""

from pathlib import Path
from typing import Any

# Lazy imports to avoid loading both libraries
_whisper_model = None
_parakeet_model = None


def _is_parakeet_model(model: str) -> bool:
    """Check if model string refers to a parakeet model."""
    return "parakeet" in model.lower()


def _transcribe_with_whisper(
    audio_path: Path,
    model: str,
) -> dict[str, Any] | None:
    """Transcribe using mlx-whisper."""
    import mlx_whisper

    try:
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=model,
            word_timestamps=True,
            verbose=False,
        )

        segments = []
        for seg in result.get("segments", []):
            segments.append({
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
            })

        return {
            "text": result["text"].strip(),
            "segments": segments,
            "language": result.get("language", "en"),
        }

    except Exception as e:
        print(f"Whisper transcription error: {e}")
        return None


def _transcribe_with_parakeet(
    audio_path: Path,
    model: str,
) -> dict[str, Any] | None:
    """Transcribe using parakeet-mlx."""
    global _parakeet_model

    try:
        from parakeet_mlx import from_pretrained

        # Cache model for reuse
        if _parakeet_model is None or getattr(_parakeet_model, "_model_id", None) != model:
            print(f"Loading parakeet model: {model}")
            _parakeet_model = from_pretrained(model)
            _parakeet_model._model_id = model  # type: ignore

        result = _parakeet_model.transcribe(str(audio_path))

        # Convert AlignedSentence objects to our format
        segments = []
        for sentence in result.sentences:
            segments.append({
                "start": sentence.start,
                "end": sentence.end,
                "text": sentence.text.strip(),
            })

        return {
            "text": result.text.strip(),
            "segments": segments,
            "language": "en",  # Parakeet is English-only (v2) or auto-detects (v3)
        }

    except Exception as e:
        print(f"Parakeet transcription error: {e}")
        return None


def transcribe_audio(
    audio_path: Path,
    model: str = "mlx-community/parakeet-tdt-0.6b-v2",
) -> dict[str, Any] | None:
    """
    Transcribe audio file using mlx-whisper or parakeet-mlx.

    Automatically selects backend based on model name:
    - Models containing "parakeet" use parakeet-mlx
    - Other models use mlx-whisper

    Returns dict with:
        - text: full transcript
        - segments: list of {start, end, text} for each segment
        - language: detected language
    """
    if _is_parakeet_model(model):
        return _transcribe_with_parakeet(audio_path, model)
    else:
        return _transcribe_with_whisper(audio_path, model)


def format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS format."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"
