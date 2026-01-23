"""Configuration for the diary tool."""

import json
from dataclasses import dataclass, field
from pathlib import Path

# LLM model aliases (Ollama)
LLM_MODELS = {
    "gemma3": "gemma3:27b",
    "qwen3": "qwen3:30b-a3b",
    "qwen3-80b": "qwen3-next-80b-a3b:q4_k_m",
    "llama": "llama3.3:70b-instruct-q4_k_m",
}

# Whisper/ASR model aliases
WHISPER_MODELS = {
    "parakeet": "mlx-community/parakeet-tdt-0.6b-v2",
    "parakeet-v3": "mlx-community/parakeet-tdt-0.6b-v3",
    "whisper": "mlx-community/whisper-large-v3-turbo",
    "whisper-turbo": "mlx-community/whisper-large-v3-turbo",
}

DEFAULT_LLM = "qwen3"
DEFAULT_WHISPER = "parakeet"


@dataclass
class Config:
    """Configuration for diary processing."""

    base_dir: Path
    whisper_model: str = field(default_factory=lambda: WHISPER_MODELS.get(DEFAULT_WHISPER, DEFAULT_WHISPER))
    llm_model: str = field(default_factory=lambda: LLM_MODELS.get(DEFAULT_LLM, DEFAULT_LLM))
    day_boundary_hour: int = 4  # Entries before this hour count as previous day

    # Derived paths
    raw_dir: Path = field(init=False)
    audio_dir: Path = field(init=False)
    transcripts_dir: Path = field(init=False)
    state_file: Path = field(init=False)
    config_file: Path = field(init=False)

    def __post_init__(self) -> None:
        self.base_dir = Path(self.base_dir).expanduser()
        self.raw_dir = self.base_dir / "raw"
        self.audio_dir = self.base_dir / "audio"
        self.transcripts_dir = self.base_dir / "transcripts"
        self.state_file = self.base_dir / "state.json"
        self.config_file = self.base_dir / "config.json"

        # Load saved config if exists
        self._load_config()

    def _load_config(self) -> None:
        """Load config from file if it exists."""
        if self.config_file.exists():
            try:
                data = json.loads(self.config_file.read_text())
                if "llm_model" in data:
                    self.llm_model = data["llm_model"]
                if "whisper_model" in data:
                    self.whisper_model = data["whisper_model"]
                if "day_boundary_hour" in data:
                    self.day_boundary_hour = data["day_boundary_hour"]
            except (json.JSONDecodeError, KeyError):
                pass

    def save_config(self) -> None:
        """Save current config to file."""
        data = {
            "llm_model": self.llm_model,
            "whisper_model": self.whisper_model,
            "day_boundary_hour": self.day_boundary_hour,
        }
        self.config_file.write_text(json.dumps(data, indent=2))

    def ensure_dirs(self) -> None:
        """Create all necessary directories."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(exist_ok=True)
        self.audio_dir.mkdir(exist_ok=True)
        self.transcripts_dir.mkdir(exist_ok=True)


def resolve_llm_model(model: str) -> str:
    """Resolve a LLM model alias to full model name."""
    return LLM_MODELS.get(model.lower(), model)


def resolve_whisper_model(model: str) -> str:
    """Resolve a whisper model alias to full model name."""
    return WHISPER_MODELS.get(model.lower(), model)
