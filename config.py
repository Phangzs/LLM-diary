"""Configuration for the diary tool."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Configuration for diary processing."""

    base_dir: Path
    whisper_model: str = "mlx-community/whisper-large-v3-turbo"
    llm_model: str = "gemma3:27b"

    # Derived paths
    raw_dir: Path = field(init=False)
    audio_dir: Path = field(init=False)
    transcripts_dir: Path = field(init=False)
    state_file: Path = field(init=False)

    def __post_init__(self) -> None:
        self.base_dir = Path(self.base_dir).expanduser()
        self.raw_dir = self.base_dir / "raw"
        self.audio_dir = self.base_dir / "audio"
        self.transcripts_dir = self.base_dir / "transcripts"
        self.state_file = self.base_dir / "state.json"

    def ensure_dirs(self) -> None:
        """Create all necessary directories."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(exist_ok=True)
        self.audio_dir.mkdir(exist_ok=True)
        self.transcripts_dir.mkdir(exist_ok=True)
