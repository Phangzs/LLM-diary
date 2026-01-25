#!/usr/bin/env python3
"""
Diary processing pipeline.

Records video diaries, transcribes them locally with Whisper/Parakeet,
and uses a local LLM to tag, extract quotes, and maintain a living state document.
"""

import json
import subprocess
from datetime import date as date_type
from datetime import datetime, time as time_type, timedelta
from pathlib import Path

import click

from config import (
    Config,
    LLM_MODELS,
    WHISPER_MODELS,
    get_power_status,
    resolve_llm_model,
    resolve_whisper_model,
)
from llm import process_transcript_with_llm
from record import record_diary_entry
from state import StateManager
from transcribe import transcribe_audio


def parse_entry_datetime(
    filename_stem: str, day_boundary_hour: int = 4
) -> tuple[date_type, time_type | None]:
    """Parse date and time from filename, applying day boundary logic.

    If the recording time is before day_boundary_hour (e.g., 4am),
    the entry is attributed to the previous day.

    Returns (logical_date, actual_time).
    """
    try:
        # Parse full datetime from filename: "YYYY-MM-DD_HH-MM-SS"
        dt = datetime.strptime(filename_stem, "%Y-%m-%d_%H-%M-%S")
        actual_time = dt.time()

        # Apply day boundary: if before boundary hour, count as previous day
        if dt.hour < day_boundary_hour:
            logical_date = (dt - timedelta(days=1)).date()
        else:
            logical_date = dt.date()

        return logical_date, actual_time
    except ValueError:
        # Try just date format: "YYYY-MM-DD"
        try:
            date_str = filename_stem.split("_")[0]
            entry_date = datetime.strptime(date_str, "%Y-%m-%d").date()
            return entry_date, None
        except (ValueError, IndexError):
            return datetime.now().date(), None


def format_entry_datetime(entry_date: date_type, entry_time: time_type | None) -> str:
    """Format date and time for display. Shows 'YYYY-MM-DD HH:MM' or just 'YYYY-MM-DD'."""
    if entry_time:
        return f"{entry_date} {entry_time.strftime('%H:%M')}"
    return str(entry_date)


def extract_audio(video_path: Path, audio_path: Path) -> bool:
    """Extract audio from video using ffmpeg."""
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-i",
                str(video_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-y",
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


def unmark_as_processed(config: Config, video_filename: str) -> None:
    """Remove a video from the processed list."""
    processed_file = config.base_dir / ".processed"
    if processed_file.exists():
        lines = processed_file.read_text().strip().split("\n")
        lines = [l for l in lines if l and l != video_filename]
        if lines:
            processed_file.write_text("\n".join(lines) + "\n")
        else:
            processed_file.write_text("")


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

    stem = video_path.stem
    audio_path = config.audio_dir / f"{stem}.wav"
    transcript_path = config.transcripts_dir / f"{stem}.json"

    click.echo("→ Extracting audio...")
    if not extract_audio(video_path, audio_path):
        return False

    click.echo(f"→ Transcribing with {config.whisper_model.split('/')[-1]}...")
    transcript_result = transcribe_audio(audio_path, config.whisper_model)
    if transcript_result is None:
        click.echo("Error: Transcription failed", err=True)
        return False

    transcript_path.write_text(json.dumps(transcript_result, indent=2, ensure_ascii=False))

    full_text = transcript_result["text"]
    segments = transcript_result.get("segments", [])

    if verbose:
        click.echo(f"   Transcribed {len(full_text)} characters")

    # Resolve model (handle "auto" mode)
    if config.llm_model == "auto":
        is_plugged_in, battery_percent = get_power_status()
        actual_model = resolve_llm_model("auto", resolve_auto=True)
        power_status = "plugged in" if is_plugged_in else "on battery"
        click.echo(f"→ Processing with {actual_model} ({power_status}, {battery_percent}% battery)...")
    else:
        actual_model = config.llm_model
        click.echo(f"→ Processing with {actual_model}...")

    entry_date, entry_time = parse_entry_datetime(stem, config.day_boundary_hour)

    duration = get_video_duration(video_path)

    llm_result = process_transcript_with_llm(
        transcript_text=full_text,
        segments=segments,
        entry_date=entry_date,
        video_filename=video_path.name,
        duration_seconds=duration,
        model=actual_model,
        existing_tags=state_manager.get_all_tags(),
        user_name=config.user_name,
    )

    if llm_result is None:
        click.echo("Error: LLM processing failed", err=True)
        return False

    if verbose:
        click.echo(f"   Tags: {', '.join(llm_result.tags)}")
        click.echo(f"   Quotes: {len(llm_result.quotes)}")

    click.echo("→ Updating state...")
    # Build arc_contents from LLM result
    arc_contents = {
        tag: (arc.summary, arc.quotes)
        for tag, arc in llm_result.arcs.items()
    }
    state_manager.add_entry(
        date=entry_date,
        tags=llm_result.tags,
        overall_summary=llm_result.overall_summary,
        arc_contents=arc_contents,
        video_filename=video_path.name,
        transcript_filename=transcript_path.name,
        entry_time=entry_time,
        mood=llm_result.mood,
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
@click.option("--model", "-m", type=str, help="LLM model to use (e.g., qwen3, gemma3)")
@click.option("--whisper", "-w", type=str, help="Whisper model to use (e.g., parakeet, whisper)")
@click.pass_context
def process(ctx: click.Context, verbose: bool, dry_run: bool, model: str | None, whisper: str | None) -> None:
    """Process all unprocessed video files."""
    config = Config(ctx.obj["base_dir"])
    config.ensure_dirs()

    if model:
        config.llm_model = resolve_llm_model(model)
    if whisper:
        config.whisper_model = resolve_whisper_model(whisper)

    unprocessed = find_unprocessed_videos(config)

    if not unprocessed:
        click.echo("No new videos to process.")
        return

    click.echo(f"Found {len(unprocessed)} unprocessed video(s)")
    click.echo(f"Transcription: {config.whisper_model.split('/')[-1]}")
    if config.llm_model == "auto":
        is_plugged_in, battery_percent = get_power_status()
        actual = resolve_llm_model("auto", resolve_auto=True)
        status = "plugged in" if is_plugged_in else "on battery"
        click.echo(f"LLM: auto → {actual} ({status}, {battery_percent}%)")
    else:
        click.echo(f"LLM: {config.llm_model}")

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

    click.echo(f"Diary Status")
    click.echo(f"{'='*40}")
    if config.llm_model == "auto":
        is_plugged_in, battery_percent = get_power_status()
        actual = resolve_llm_model("auto", resolve_auto=True)
        status = "plugged in" if is_plugged_in else "on battery"
        click.echo(f"LLM: auto → {actual} ({status}, {battery_percent}%)")
    else:
        click.echo(f"LLM: {config.llm_model}")
    click.echo(f"Transcription: {config.whisper_model}")

    if not config.state_file.exists():
        click.echo("\nNo diary entries yet.")
        return

    state_manager = StateManager(config.state_file)
    state = state_manager.state

    click.echo(f"\nTotal entries: {len(state.entries)}")

    if state.entries:
        dates = [e.date for e in state.entries]
        click.echo(f"Date range: {min(dates)} to {max(dates)}")

    click.echo(f"\nActive arcs ({len(state.arcs)}):")
    for arc_name, arc in state.arcs.items():
        click.echo(f"  • {arc_name}: {len(arc.updates)} updates")
        if arc.updates:
            latest = arc.updates[-1]
            dt_str = format_entry_datetime(latest.date, latest.time)
            click.echo(f"    Latest ({dt_str}): {latest.summary[:60]}...")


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
@click.option("--duration", "-d", type=float, help="Max duration in seconds")
@click.option("--no-iphone", is_flag=True, help="Don't try to use iPhone camera")
@click.option("--no-fallback", is_flag=True, help="Don't fall back to built-in camera")
@click.option("--no-preview", is_flag=True, help="Skip framing preview")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--process/--no-process", default=True, help="Auto-process after recording")
@click.option("--model", "-m", type=str, help="LLM model to use")
@click.option("--whisper", "-w", type=str, help="Whisper model to use")
@click.pass_context
def record(
    ctx: click.Context,
    duration: float | None,
    no_iphone: bool,
    no_fallback: bool,
    no_preview: bool,
    verbose: bool,
    process: bool,
    model: str | None,
    whisper: str | None,
) -> None:
    """Record a video diary entry using iPhone or built-in camera."""
    config = Config(ctx.obj["base_dir"])
    config.ensure_dirs()

    if model:
        config.llm_model = resolve_llm_model(model)
    if whisper:
        config.whisper_model = resolve_whisper_model(whisper)

    click.echo("🎬 Starting diary recording\n")

    output_path = record_diary_entry(
        output_dir=config.raw_dir,
        use_iphone=not no_iphone,
        fallback_to_builtin=not no_fallback,
        duration=duration,
        preview=not no_preview,
        verbose=verbose,
    )

    if output_path is None:
        ctx.exit(1)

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
        dt_str = format_entry_datetime(update.date, update.time)
        click.echo(f"\n[{dt_str}]")
        click.echo(f"  {update.summary}")
        for quote in update.quotes:
            click.echo(f'  → "{quote.text}"')
            if quote.timestamp:
                click.echo(f"     @ {quote.timestamp} in {quote.source_file}")


@cli.command()
@click.option("--date", "-d", type=str, help="Delete entry by date (YYYY-MM-DD)")
@click.option("--last", "-l", is_flag=True, help="Delete most recent entry")
@click.option("--keep-files", is_flag=True, help="Keep video/audio/transcript files")
@click.option("--force", "-f", is_flag=True, help="Skip confirmation")
@click.pass_context
def delete(ctx: click.Context, date: str | None, last: bool, keep_files: bool, force: bool) -> None:
    """Delete a diary entry."""
    config = Config(ctx.obj["base_dir"])

    if not config.state_file.exists():
        click.echo("No diary entries yet.")
        return

    state_manager = StateManager(config.state_file)
    entries = state_manager.state.entries

    if not entries:
        click.echo("No entries to delete.")
        return

    target_entry = None

    if last:
        target_entry = entries[-1]
    elif date:
        try:
            target_date = date_type.fromisoformat(date)
            for e in entries:
                if e.date == target_date:
                    target_entry = e
                    break
            if target_entry is None:
                click.echo(f"No entry found for date: {date}")
                return
        except ValueError:
            click.echo(f"Invalid date format: {date}. Use YYYY-MM-DD.")
            return
    else:
        # Interactive selection
        click.echo("\nEntries:")
        for i, e in enumerate(entries):
            summary = e.summary[:50] + "..." if len(e.summary) > 50 else e.summary
            dt_str = format_entry_datetime(e.date, e.time)
            click.echo(f"  [{i+1}] {dt_str} - {summary}")

        click.echo()
        choice = click.prompt("Enter number to delete (0 to cancel)", type=int, default=0)
        if choice == 0 or choice > len(entries):
            click.echo("Cancelled.")
            return
        target_entry = entries[choice - 1]

    if target_entry is None:
        click.echo("Entry not found.")
        return

    # Show what will be deleted
    dt_str = format_entry_datetime(target_entry.date, target_entry.time)
    click.echo(f"\nWill delete:")
    click.echo(f"  Date: {dt_str}")
    click.echo(f"  Summary: {target_entry.summary}")
    click.echo(f"  Tags: {', '.join(target_entry.tags)}")
    click.echo(f"  Video: {target_entry.video_file}")

    if not force:
        if not click.confirm("\nAre you sure?"):
            click.echo("Cancelled.")
            return

    # Delete files unless --keep-files
    if not keep_files:
        video_path = config.raw_dir / target_entry.video_file
        transcript_path = config.transcripts_dir / target_entry.transcript_file
        audio_stem = Path(target_entry.video_file).stem
        audio_path = config.audio_dir / f"{audio_stem}.wav"

        for f in [video_path, transcript_path, audio_path]:
            if f.exists():
                f.unlink()
                click.echo(f"  Deleted: {f.name}")

    # Remove from state
    state_manager.state.entries.remove(target_entry)

    # Clean up arcs
    for tag in target_entry.tags:
        if tag in state_manager.state.arcs:
            arc = state_manager.state.arcs[tag]
            arc.updates = [u for u in arc.updates if u.video_file != target_entry.video_file]
            # Remove arc if empty
            if not arc.updates:
                del state_manager.state.arcs[tag]

    state_manager.save()

    # Remove from .processed
    unmark_as_processed(config, target_entry.video_file)

    click.echo(f"\n✓ Deleted entry from {dt_str}")


@cli.command()
@click.option("--output", "-o", type=click.Path(path_type=Path), help="Output file (default: stdout)")
@click.pass_context
def review(ctx: click.Context, output: Path | None) -> None:
    """Show full narrative view of all arcs (year-end review)."""
    config = Config(ctx.obj["base_dir"])

    if not config.state_file.exists():
        click.echo("No diary entries yet.")
        return

    state_manager = StateManager(config.state_file)
    state = state_manager.state

    if not state.entries:
        click.echo("No entries yet.")
        return

    lines: list[str] = []

    # Header
    dates = [e.date for e in state.entries]
    lines.append("=" * 60)
    lines.append(f"  DIARY REVIEW: {min(dates)} → {max(dates)}")
    lines.append(f"  {len(state.entries)} entries across {len(state.arcs)} arcs")
    lines.append("=" * 60)
    lines.append("")

    # Sort arcs by number of updates (most active first)
    sorted_arcs = sorted(
        state.arcs.items(),
        key=lambda x: len(x[1].updates),
        reverse=True,
    )

    for arc_name, arc in sorted_arcs:
        lines.append(f"\n## {arc_name} ({len(arc.updates)} updates)")
        lines.append("-" * 40)

        for update in arc.updates:
            dt_str = format_entry_datetime(update.date, update.time)
            lines.append(f"\n[{dt_str}]")
            lines.append(f"  {update.summary}")

            for quote in update.quotes:
                lines.append(f'  → "{quote.text}"')
                if quote.timestamp:
                    lines.append(f"     @ {quote.timestamp}")

        lines.append("")

    # Stats
    lines.append("=" * 60)
    lines.append("  STATS")
    lines.append("=" * 60)

    # Mood trend if available
    moods = [e.mood for e in state.entries if e.mood is not None]
    if moods:
        avg_mood = sum(moods) / len(moods)
        lines.append(f"  Average mood: {avg_mood:.1f}/5")

    # Most active arcs
    lines.append("\n  Most active arcs:")
    for arc_name, arc in sorted_arcs[:5]:
        lines.append(f"    • {arc_name}: {len(arc.updates)} entries")

    # Tag frequency by month (if enough data)
    if len(state.entries) >= 5:
        lines.append("\n  Timeline:")
        entries_by_month: dict[str, list[str]] = {}
        for e in state.entries:
            month_key = e.date.strftime("%Y-%m")
            if month_key not in entries_by_month:
                entries_by_month[month_key] = []
            entries_by_month[month_key].extend(e.tags)

        for month, tags in sorted(entries_by_month.items()):
            from collections import Counter
            tag_counts = Counter(tags)
            top_tags = ", ".join(f"{t}" for t, _ in tag_counts.most_common(3))
            lines.append(f"    {month}: {top_tags}")

    content = "\n".join(lines)

    if output:
        output.write_text(content)
        click.echo(f"Exported to: {output}")
    else:
        click.echo(content)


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

    iphone_cams = [c for c in cameras if c.is_iphone]
    if not iphone_cams:
        click.echo("\n⚠️  No iPhone camera detected.")
        click.echo("   Make sure Continuity Camera is enabled and iPhone is unlocked.")
    else:
        click.echo(f"\n✓ iPhone camera ready: {iphone_cams[0].name}")


@cli.command("config")
@click.option("--day-boundary", "-d", type=int, help="Set day boundary hour (0-12). Entries before this hour count as previous day.")
@click.option("--name", "-n", type=str, help="Set your name (used in summaries instead of 'the author').")
@click.pass_context
def config_cmd(ctx: click.Context, day_boundary: int | None, name: str | None) -> None:
    """View or set configuration options."""
    config = Config(ctx.obj["base_dir"])
    config.ensure_dirs()

    changed = False

    if day_boundary is not None:
        if not 0 <= day_boundary <= 12:
            click.echo("Day boundary must be between 0 and 12.")
            return
        config.day_boundary_hour = day_boundary
        click.echo(f"Day boundary set to: {day_boundary}:00")
        changed = True

    if name is not None:
        config.user_name = name
        click.echo(f"Name set to: {name}")
        changed = True

    if changed:
        config.save_config()
    else:
        click.echo("Configuration:")
        click.echo(f"  Name: {config.user_name or '(not set)'}")
        click.echo(f"  Day boundary: {config.day_boundary_hour}:00")
        click.echo(f"    (entries before {config.day_boundary_hour}:00 count as previous day)")


@cli.command()
@click.argument("model", required=False)
@click.option("--llm", "-l", "list_llm", is_flag=True, help="List LLM model aliases")
@click.option("--whisper", "-w", "whisper_model", type=str, help="Set whisper/transcription model")
@click.option("--list-whisper", is_flag=True, help="List whisper model aliases")
@click.pass_context
def model(ctx: click.Context, model: str | None, list_llm: bool, whisper_model: str | None, list_whisper: bool) -> None:
    """Get or set models. Use 'diary model <name>' to set LLM, '--whisper <name>' to set transcription."""
    config = Config(ctx.obj["base_dir"])
    config.ensure_dirs()

    if list_llm:
        click.echo("LLM model aliases:")
        for alias, full_name in LLM_MODELS.items():
            marker = " ← current" if full_name == config.llm_model else ""
            if alias == "auto":
                click.echo(f"  {alias}: llama (plugged in) / gemma3 (battery){marker}")
            else:
                click.echo(f"  {alias}: {full_name}{marker}")
        click.echo("\nYou can also use any Ollama model name directly.")
        return

    if list_whisper:
        click.echo("Whisper/ASR model aliases:")
        for alias, full_name in WHISPER_MODELS.items():
            marker = " ← current" if full_name == config.whisper_model else ""
            click.echo(f"  {alias}: {full_name}{marker}")
        click.echo("\nYou can also use any HuggingFace model name directly.")
        return

    changed = False

    if whisper_model:
        new_model = resolve_whisper_model(whisper_model)
        config.whisper_model = new_model
        click.echo(f"Whisper model set to: {new_model}")
        changed = True

    if model:
        new_model = resolve_llm_model(model)
        config.llm_model = new_model
        click.echo(f"LLM model set to: {new_model}")
        changed = True

    if changed:
        config.save_config()
    elif not list_llm and not list_whisper:
        if config.llm_model == "auto":
            is_plugged_in, battery_percent = get_power_status()
            actual = resolve_llm_model("auto", resolve_auto=True)
            status = "plugged in" if is_plugged_in else "on battery"
            click.echo(f"LLM: auto → {actual} ({status}, {battery_percent}%)")
        else:
            click.echo(f"LLM: {config.llm_model}")
        click.echo(f"Whisper: {config.whisper_model}")
        click.echo("\nUse 'diary model -l' to list LLM aliases")
        click.echo("Use 'diary model --list-whisper' to list transcription aliases")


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
        latest_dt = format_entry_datetime(latest.date, latest.time)
        lines.append(f"### {arc_name}")
        lines.append(f"*Last updated: {latest_dt}*\n")

        for update in arc.updates[-5:]:
            dt_str = format_entry_datetime(update.date, update.time)
            lines.append(f"**[{dt_str}]** {update.summary}")
            for quote in update.quotes:
                ts = f" @ {quote.timestamp}" if quote.timestamp else ""
                lines.append(f'> "{quote.text}"{ts}')
            lines.append("")

    md_path.write_text("\n".join(lines))
    click.echo(f"Exported to: {md_path}")


if __name__ == "__main__":
    cli()
