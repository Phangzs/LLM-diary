#!/usr/bin/env python3
"""
Diary processing pipeline.

Records video diaries, transcribes them locally with Whisper,
and uses a local LLM to tag, extract quotes, and maintain a living state document.
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import click

from config import Config
from llm import process_transcript_with_llm
from record import record_diary_entry
from state import StateManager
from transcribe import transcribe_audio


def extract_audio(video_path: Path, audio_path: Path) -> bool:
    """Extract audio from video using ffmpeg."""
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-i",
                str(video_path),
                "-vn",  # No video
                "-acodec",
                "pcm_s16le",  # WAV format for Whisper
                "-ar",
                "16000",  # 16kHz sample rate
                "-ac",
                "1",  # Mono
                "-y",  # Overwrite
                str(audio_path),
            ],
            check=True,
            capture_output=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        click.echo(f"Error extracting audio: {e.stderr.decode()}", err=True)
        return False


def get_video_duration(video_path: Path) -> float | None:
    """Get video duration in seconds using ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            check=True,
            capture_output=True,
        )
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])
    except (subprocess.CalledProcessError, KeyError, json.JSONDecodeError):
        return None


def find_unprocessed_videos(config: Config) -> list[Path]:
    """Find videos that haven't been processed yet."""
    processed_file = config.base_dir / ".processed"
    processed: set[str] = set()

    if processed_file.exists():
        processed = set(processed_file.read_text().strip().split("\n"))

    videos: list[Path] = []
    for ext in ("*.mov", "*.mp4", "*.MOV", "*.MP4", "*.m4v", "*.M4V"):
        videos.extend(config.raw_dir.glob(ext))

    return [v for v in sorted(videos) if v.name not in processed]


def mark_as_processed(config: Config, video_path: Path) -> None:
    """Mark a video as processed."""
    processed_file = config.base_dir / ".processed"
    with processed_file.open("a") as f:
        f.write(f"{video_path.name}\n")


def process_single_video(
    video_path: Path,
    config: Config,
    state_manager: StateManager,
    verbose: bool = False,
) -> bool:
    """Process a single video file through the pipeline."""
    click.echo(f"\n{'='*60}")
    click.echo(f"Processing: {video_path.name}")
    click.echo(f"{'='*60}")

    # Generate output paths
    stem = video_path.stem
    audio_path = config.audio_dir / f"{stem}.wav"
    transcript_path = config.transcripts_dir / f"{stem}.json"

    # Step 1: Extract audio
    click.echo("→ Extracting audio...")
    if not extract_audio(video_path, audio_path):
        return False

    # Step 2: Transcribe
    click.echo("→ Transcribing with Whisper...")
    transcript_result = transcribe_audio(audio_path, config.whisper_model)
    if transcript_result is None:
        click.echo("Error: Transcription failed", err=True)
        return False

    # Save transcript
    transcript_path.write_text(json.dumps(transcript_result, indent=2, ensure_ascii=False))

    full_text = transcript_result["text"]
    segments = transcript_result.get("segments", [])

    if verbose:
        click.echo(f"   Transcribed {len(full_text)} characters")

    # Step 3: Process with LLM
    click.echo(f"→ Processing with {config.llm_model}...")

    # Parse date from filename if possible (format: YYYY-MM-DD_HH-MM-SS or similar)
    try:
        date_str = stem.split("_")[0]
        entry_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, IndexError):
        entry_date = datetime.now().date()

    duration = get_video_duration(video_path)

    llm_result = process_transcript_with_llm(
        transcript_text=full_text,
        segments=segments,
        entry_date=entry_date,
        video_filename=video_path.name,
        duration_seconds=duration,
        model=config.llm_model,
        existing_tags=state_manager.get_all_tags(),
    )

    if llm_result is None:
        click.echo("Error: LLM processing failed", err=True)
        return False

    if verbose:
        click.echo(f"   Tags: {', '.join(llm_result.tags)}")
        click.echo(f"   Quotes: {len(llm_result.quotes)}")

    # Step 4: Update state
    click.echo("→ Updating state...")
    state_manager.add_entry(
        date=entry_date,
        tags=llm_result.tags,
        summary=llm_result.summary,
        quotes=llm_result.quotes,
        video_filename=video_path.name,
        transcript_filename=transcript_path.name,
    )
    state_manager.save()

    click.echo("✓ Done")
    return True


@click.group()
@click.option(
    "--base-dir",
    type=click.Path(path_type=Path),
    default=Path.home() / "diary",
    help="Base directory for diary files",
)
@click.pass_context
def cli(ctx: click.Context, base_dir: Path) -> None:
    """Diary processing tool."""
    ctx.ensure_object(dict)
    ctx.obj["base_dir"] = base_dir


@cli.command()
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--dry-run", is_flag=True, help="Show what would be processed without doing it")
@click.pass_context
def process(ctx: click.Context, verbose: bool, dry_run: bool) -> None:
    """Process all unprocessed video files."""
    config = Config(ctx.obj["base_dir"])
    config.ensure_dirs()

    unprocessed = find_unprocessed_videos(config)

    if not unprocessed:
        click.echo("No new videos to process.")
        return

    click.echo(f"Found {len(unprocessed)} unprocessed video(s)")

    if dry_run:
        for v in unprocessed:
            click.echo(f"  Would process: {v.name}")
        return

    state_manager = StateManager(config.state_file)

    success_count = 0
    for video_path in unprocessed:
        if process_single_video(video_path, config, state_manager, verbose):
            mark_as_processed(config, video_path)
            success_count += 1

    click.echo(f"\n{'='*60}")
    click.echo(f"Processed {success_count}/{len(unprocessed)} videos successfully")


@cli.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show current diary status."""
    config = Config(ctx.obj["base_dir"])

    if not config.state_file.exists():
        click.echo("No diary entries yet.")
        return

    state_manager = StateManager(config.state_file)
    state = state_manager.state

    click.echo(f"Diary Status")
    click.echo(f"{'='*40}")
    click.echo(f"Total entries: {len(state.entries)}")

    if state.entries:
        dates = [e.date for e in state.entries]
        click.echo(f"Date range: {min(dates)} to {max(dates)}")

    click.echo(f"\nActive arcs ({len(state.arcs)}):")
    for arc_name, arc in state.arcs.items():
        click.echo(f"  • {arc_name}: {len(arc.updates)} updates")
        if arc.updates:
            latest = arc.updates[-1]
            click.echo(f"    Latest ({latest.date}): {latest.summary[:60]}...")


@cli.command()
@click.pass_context
def init(ctx: click.Context) -> None:
    """Initialize diary directory structure."""
    config = Config(ctx.obj["base_dir"])
    config.ensure_dirs()
    click.echo(f"Initialized diary at {config.base_dir}")
    click.echo(f"  raw/         - Put your video files here")
    click.echo(f"  audio/       - Extracted audio (auto-generated)")
    click.echo(f"  transcripts/ - Transcripts (auto-generated)")
    click.echo(f"  state.json   - Your living state document")


@cli.command()
@click.option("--duration", "-d", type=float, help="Max duration in seconds (default: unlimited)")
@click.option("--no-iphone", is_flag=True, help="Don't try to use iPhone camera")
@click.option("--no-fallback", is_flag=True, help="Don't fall back to built-in camera if iPhone unavailable")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--process/--no-process", default=True, help="Automatically process after recording")
@click.pass_context
def record(
    ctx: click.Context,
    duration: float | None,
    no_iphone: bool,
    no_fallback: bool,
    verbose: bool,
    process: bool,
) -> None:
    """Record a video diary entry using iPhone (Continuity Camera) or built-in camera."""
    config = Config(ctx.obj["base_dir"])
    config.ensure_dirs()

    click.echo("🎬 Starting diary recording\n")

    output_path = record_diary_entry(
        output_dir=config.raw_dir,
        use_iphone=not no_iphone,
        fallback_to_builtin=not no_fallback,
        duration=duration,
        verbose=verbose,
    )

    if output_path is None:
        ctx.exit(1)

    # Optionally process immediately
    if process:
        click.echo("\n" + "=" * 60)
        click.echo("Processing recording...")
        click.echo("=" * 60)

        state_manager = StateManager(config.state_file)
        if process_single_video(output_path, config, state_manager, verbose):
            mark_as_processed(config, output_path)
            click.echo("\n✓ Recording complete and processed!")
        else:
            click.echo("\n⚠ Recording saved but processing failed. Run 'diary process' later.")
    else:
        click.echo("\nRun 'diary process' to transcribe and analyze this recording.")


@cli.command()
@click.argument("tag")
@click.pass_context
def arc(ctx: click.Context, tag: str) -> None:
    """Show details for a specific arc/tag."""
    config = Config(ctx.obj["base_dir"])

    if not config.state_file.exists():
        click.echo("No diary entries yet.")
        return

    state_manager = StateManager(config.state_file)
    state = state_manager.state

    tag_upper = tag.upper()
    if tag_upper not in state.arcs:
        click.echo(f"No arc found for '{tag}'")
        click.echo(f"Available arcs: {', '.join(state.arcs.keys())}")
        return

    arc_data = state.arcs[tag_upper]
    click.echo(f"\n{tag_upper}")
    click.echo(f"{'='*40}")

    for update in arc_data.updates:
        click.echo(f"\n[{update.date}]")
        click.echo(f"  {update.summary}")
        for quote in update.quotes:
            click.echo(f"  → \"{quote.text}\"")
            if quote.timestamp:
                click.echo(f"     @ {quote.timestamp} in {quote.source_file}")


@cli.command()
def devices() -> None:
    """List available camera and audio devices."""
    from record import list_avfoundation_devices

    click.echo("Scanning for AV devices...\n")
    cameras, audio_devices = list_avfoundation_devices()

    click.echo("📹 Video devices:")
    for cam in cameras:
        iphone_marker = " ← iPhone" if cam.is_iphone else ""
        click.echo(f"  [{cam.index}] {cam.name}{iphone_marker}")

    click.echo("\n🎤 Audio devices:")
    for dev in audio_devices:
        iphone_marker = " ← iPhone" if dev.is_iphone else ""
        click.echo(f"  [{dev.index}] {dev.name}{iphone_marker}")

    # Check for iPhone
    iphone_cams = [c for c in cameras if c.is_iphone]
    if not iphone_cams:
        click.echo("\n⚠️  No iPhone camera detected.")
        click.echo("   Make sure Continuity Camera is enabled and iPhone is unlocked.")
    else:
        click.echo(f"\n✓ iPhone camera ready: {iphone_cams[0].name}")


@cli.command()
@click.pass_context
def export_md(ctx: click.Context) -> None:
    """Export state as a readable Markdown file."""
    config = Config(ctx.obj["base_dir"])

    if not config.state_file.exists():
        click.echo("No diary entries yet.")
        return

    state_manager = StateManager(config.state_file)
    state = state_manager.state

    md_path = config.base_dir / "state.md"

    lines = ["# Diary State\n"]

    if state.entries:
        dates = [e.date for e in state.entries]
        lines.append(f"**Entries:** {len(state.entries)} | **Date range:** {min(dates)} to {max(dates)}\n")
    else:
        lines.append("No entries yet.\n")

    lines.append("\n## Active Arcs\n")

    for arc_name, arc in sorted(state.arcs.items()):
        if not arc.updates:
            continue

        latest = arc.updates[-1]
        lines.append(f"### {arc_name}")
        lines.append(f"*Last updated: {latest.date}*\n")

        for update in arc.updates[-5:]:  # Last 5 updates
            lines.append(f"**[{update.date}]** {update.summary}")
            for quote in update.quotes:
                ts = f" @ {quote.timestamp}" if quote.timestamp else ""
                lines.append(f"> \"{quote.text}\"{ts}")
            lines.append("")

    md_path.write_text("\n".join(lines))
    click.echo(f"Exported to: {md_path}")


if __name__ == "__main__":
    cli()
