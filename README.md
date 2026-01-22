# diary-tool

Personal video diary processing pipeline. Records via iPhone (Continuity Camera), transcribes locally with Whisper, and uses a local LLM to tag, extract quotes, and maintain a living state document.

**100% local. 100% private.**

## Requirements

- macOS Ventura or later
- iPhone with iOS 16+ (for Continuity Camera)
- Python 3.11+
- ffmpeg: `brew install ffmpeg`
- Ollama with Gemma 3 27B: `ollama pull gemma3:27b-instruct-q8_0`

## Installation

```bash
# Clone or copy the diary-tool directory
cd diary-tool

# Install with uv (recommended)
uv pip install -e .

# Or with pip
pip install -e .
```

## Quick Start

```bash
# 1. Initialize the diary directory
diary init

# 2. Record a diary entry (uses iPhone camera via Continuity Camera)
diary record

# 3. That's it! The entry is automatically transcribed and tagged.
```

## Commands

### `diary record`

Records a video diary entry using your iPhone camera via Continuity Camera.

```bash
# Basic recording (press Ctrl+C to stop)
diary record

# Record for max 2 minutes
diary record --duration 120

# Record without auto-processing (just save the video)
diary record --no-process

# Use built-in camera if iPhone unavailable
diary record  # (automatic fallback)

# Force built-in camera only
diary record --no-iphone
```

**Continuity Camera Setup:**
1. iPhone and Mac signed into same iCloud account
2. iPhone: Settings > General > AirPlay & Continuity > Continuity Camera ON
3. Bluetooth and WiFi enabled on both devices
4. iPhone unlocked and nearby (within 30 feet)

If Continuity Camera is finicky:
- Connect iPhone via USB cable for more reliable connection
- Make sure iPhone is in landscape orientation
- Restart Bluetooth on both devices
- Run `diary devices` to debug

### `diary process`

Process any unprocessed videos in the `raw/` directory.

```bash
diary process           # Process all new videos
diary process --dry-run # See what would be processed
diary process -v        # Verbose output
```

### `diary status`

Show current diary status and active arcs.

```bash
diary status
```

### `diary arc <TAG>`

Show details for a specific arc/tag.

```bash
diary arc DATING
diary arc RESEARCH
```

### `diary devices`

List available camera and audio devices. Useful for debugging Continuity Camera issues.

```bash
diary devices
```

### `diary export-md`

Export the state as a human-readable Markdown file.

```bash
diary export-md
# Creates ~/diary/state.md
```

## Directory Structure

```
~/diary/
├── raw/              # Your video files
├── audio/            # Extracted audio (auto-generated)
├── transcripts/      # Whisper transcripts (JSON)
├── state.json        # Machine-readable state
├── state.md          # Human-readable state (via export-md)
└── .processed        # Tracks processed files
```

## State Document

The `state.json` tracks:

- **Entries**: Each diary entry with date, tags, summary, quotes
- **Arcs**: Ongoing storylines organized by tag (DATING, RESEARCH, FRIENDS, etc.)

Example state after a few entries:

```json
{
  "entries": [...],
  "arcs": {
    "DATING": {
      "updates": [
        {
          "date": "2026-01-15",
          "summary": "First date went well, feeling hopeful",
          "quotes": [
            {
              "text": "I actually like her and that's terrifying",
              "timestamp": "01:23",
              "source_file": "2026-01-15_20-30-00.mp4"
            }
          ]
        }
      ]
    },
    "RESEARCH": {...}
  }
}
```

## Configuration

Default settings in `config.py`:

```python
whisper_model = "mlx-community/whisper-large-v3-turbo"  # Fast on M-series Macs
llm_model = "gemma3:27b-instruct-q8_0"                  # Good quality, runs locally
```

To use a different base directory:

```bash
diary --base-dir ~/Documents/my-diary record
```

## How It Works

1. **Record**: ffmpeg captures video from iPhone via AVFoundation
2. **Extract audio**: ffmpeg converts video to 16kHz mono WAV
3. **Transcribe**: mlx-whisper transcribes locally on your Mac
4. **Analyze**: Gemma 3 27B (via Ollama) tags, extracts quotes, generates summary
5. **Update state**: Results appended to state.json, arcs updated

Total processing time: ~30-60 seconds per minute of video (depending on your Mac).

## Privacy

- All processing happens locally on your Mac
- No data is sent to any cloud service
- Videos, transcripts, and state stay on your machine
- Move to external SSD yearly if needed

## Troubleshooting

**iPhone camera not detected:**
- Run `diary devices` to see what's available
- Unlock iPhone and bring it close to Mac
- Try connecting via USB cable
- Restart Bluetooth on both devices

**Transcription fails:**
- Make sure audio is audible in the video
- Check that mlx-whisper is installed: `pip show mlx-whisper`

**LLM processing fails:**
- Make sure Ollama is running: `ollama serve`
- Pull the model: `ollama pull gemma3:27b-instruct-q8_0`
- Check Ollama status: `curl http://localhost:11434/api/tags`

**ffmpeg not found:**
- Install: `brew install ffmpeg`
