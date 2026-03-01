# diary-tool

Personal video diary processing pipeline. Records via iPhone (Continuity Camera), transcribes locally with Parakeet, and uses a local LLM to tag, extract quotes, and maintain a living state document.

**100% local. 100% private.**

## Requirements

- macOS Ventura or later (Apple Silicon recommended)
- iPhone with iOS 16+ (for Continuity Camera)
- Python 3.11+
- ffmpeg: `brew install ffmpeg`
- Ollama: `brew install ollama`

## Installation

```bash
# Clone the repo
git clone https://github.com/Phangzs/LLM-diary.git
cd LLM-diary

# Install with uv (recommended)
uv pip install -e .

# Pull the default LLM
ollama pull qwen3:30b-a3b
```

## Quick Start

```bash
# 1. Initialize the diary directory
diary init

# 2. (Optional) Set your name for personalized summaries
diary config --name "YourName"

# 3. Record a diary entry (uses iPhone camera via Continuity Camera)
diary record

# 4. That's it! The entry is automatically transcribed and tagged.
```

## Commands

### `diary record`

Records a video diary entry using your iPhone camera via Continuity Camera.

```bash
diary record                # Record with preview, auto-process
diary record --duration 120 # Max 2 minutes
diary record --no-process   # Just save video, don't process
diary record --no-preview   # Skip framing preview
diary record --no-iphone    # Force built-in camera
```

### `diary process`

Process any unprocessed videos in the `raw/` directory.

```bash
diary process           # Process all new videos
diary process --dry-run # See what would be processed
diary process -v        # Verbose output
```

### `diary delete`

Delete diary entries and their associated files.

```bash
diary delete              # Interactive selection
diary delete --last       # Delete most recent
diary delete -d 2026-01-23  # Delete by date
diary delete --keep-files # Remove from state but keep video files
```

### `diary review`

Full narrative view of all arcs — useful for year-end reflection.

```bash
diary review              # Print to stdout
diary review -o review.txt  # Save to file
```

### `diary model`

View or change transcription and LLM models.

```bash
diary model                     # Show current models
diary model -l                  # List LLM aliases
diary model --list-whisper      # List transcription aliases
diary model qwen3               # Set LLM
diary model --whisper parakeet  # Set transcription model
```

### `diary status`

Show current diary status and active arcs.

### `diary arc <TAG>`

Show details for a specific arc/tag.

```bash
diary arc CLASSES
diary arc RESEARCH
diary arc plush-clubbing
```

### `diary devices`

List available camera and audio devices. Useful for debugging Continuity Camera.

### `diary export-md`

Export the state as a human-readable Markdown file.

## Models

### Transcription (Speech-to-Text)

| Alias | Model | Notes |
|-------|-------|-------|
| `parakeet` | `mlx-community/parakeet-tdt-0.6b-v2` | **Default.** 2x faster than Whisper, English-only |
| `parakeet-v3` | `mlx-community/parakeet-tdt-0.6b-v3` | Multilingual (25 languages) |
| `whisper` | `mlx-community/whisper-large-v3-turbo` | Multilingual, slightly more accurate |

### LLM (Tagging & Summarization)

| Alias | Model | Notes |
|-------|-------|-------|
| `qwen3` | `qwen3:30b-a3b` | **Default.** Good balance of speed/quality |
| `qwen3-80b` | `qwen3-next-80b-a3b:q4_k_m` | Higher quality, slower |
| `gemma3` | `gemma3:27b` | Good all-rounder |
| `llama` | `llama3.3:70b-instruct-q4_k_m` | Alternative |

Switch models:
```bash
# Per-command override
diary record -m qwen3-80b -w whisper

# Set as default
diary model qwen3
diary model --whisper parakeet
```

## Directory Structure

```
~/diary/
├── raw/              # Your video files
├── audio/            # Extracted audio (auto-generated)
├── transcripts/      # Transcripts (JSON)
├── state.json        # Your diary state (entries + arcs)
├── config.json       # Your preferences (created via `diary config`)
└── .processed        # Tracks processed files
```

## State Document

The `state.json` tracks:

- **Entries**: Each diary entry with date, tags, summary, quotes
- **Arcs**: Ongoing storylines organized by tag (CLASSES, RESEARCH, FRIENDS, plush-clubbing, etc.)

Tags are generated automatically by the LLM based on what you talk about. Each unique tag becomes an "arc" that tracks progression over time.

## Continuity Camera Setup

1. iPhone and Mac signed into same iCloud account
2. iPhone: Settings > General > AirPlay & Continuity > Continuity Camera ON
3. Bluetooth and WiFi enabled on both devices
4. iPhone unlocked and nearby

If finicky:
- Connect iPhone via USB cable
- Run `diary devices` to debug
- Restart Bluetooth on both devices

## Storage

Rough estimates for 1080p 30fps video:
- 1 min entry: ~60-80 MB
- 3 entries/week for a year: ~25-35 GB
- 1TB external SSD holds ~30 years

Tip: Delete `.wav` files in `audio/` after processing to save ~1GB/year (original video contains audio).

## Privacy

- All processing happens locally on your Mac
- No data is sent to any cloud service
- Videos, transcripts, and state stay on your machine

## Troubleshooting

**iPhone camera not detected:**
- Run `diary devices` to see what's available
- Unlock iPhone and bring it close to Mac
- Try USB cable connection
- Restart Bluetooth on both devices

**Transcription fails:**
- Check audio is audible in video
- Verify parakeet-mlx installed: `pip show parakeet-mlx`

**LLM processing fails:**
- Start Ollama: `ollama serve`
- Pull model: `ollama pull qwen3-next-30b-a3b:q8_0`
- Check status: `ollama list`

**Preview window not closing:**
- Press 'Q' in the window, or Ctrl+C in terminal
