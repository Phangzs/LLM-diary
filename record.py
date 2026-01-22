"""Recording functionality using iPhone Continuity Camera via ffmpeg."""

import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import click


@dataclass
class CameraDevice:
    """A detected camera device."""

    index: int
    name: str
    is_iphone: bool


@dataclass
class AudioDevice:
    """A detected audio device."""

    index: int
    name: str
    is_iphone: bool


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available."""
    return shutil.which("ffmpeg") is not None


def list_avfoundation_devices() -> tuple[list[CameraDevice], list[AudioDevice]]:
    """
    List available AVFoundation devices on macOS.

    Returns tuple of (video_devices, audio_devices).
    """
    cameras: list[CameraDevice] = []
    audio_devices: list[AudioDevice] = []

    try:
        # ffmpeg outputs device list to stderr
        result = subprocess.run(
            [
                "ffmpeg",
                "-f",
                "avfoundation",
                "-list_devices",
                "true",
                "-i",
                "",
            ],
            capture_output=True,
            text=True,
        )

        output = result.stderr

        # Parse video devices
        video_section = False
        audio_section = False

        for line in output.split("\n"):
            if "AVFoundation video devices:" in line:
                video_section = True
                audio_section = False
                continue
            elif "AVFoundation audio devices:" in line:
                video_section = False
                audio_section = True
                continue

            # Match device lines like: [AVFoundation indev @ 0x...] [0] iPhone 17 Pro Camera
            match = re.search(r"\[(\d+)\]\s+(.+)", line)
            if match:
                index = int(match.group(1))
                name = match.group(2).strip()
                is_iphone = "iphone" in name.lower()

                if video_section:
                    cameras.append(CameraDevice(index=index, name=name, is_iphone=is_iphone))
                elif audio_section:
                    audio_devices.append(
                        AudioDevice(index=index, name=name, is_iphone=is_iphone)
                    )

    except subprocess.CalledProcessError:
        pass

    return cameras, audio_devices


def find_iphone_camera(cameras: list[CameraDevice]) -> CameraDevice | None:
    """Find iPhone camera from device list."""
    for cam in cameras:
        if cam.is_iphone:
            return cam
    return None


def find_iphone_audio(audio_devices: list[AudioDevice]) -> AudioDevice | None:
    """Find iPhone microphone from device list."""
    for dev in audio_devices:
        if dev.is_iphone:
            return dev
    return None


def test_camera_connection(camera_index: int, timeout: float = 5.0) -> bool:
    """
    Test if camera is actually streaming by recording a tiny sample.

    This helps detect when Continuity Camera claims to be connected but isn't
    actually streaming.
    """
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-f",
                "avfoundation",
                "-framerate",
                "30",
                "-t",
                "1",  # 1 second test
                "-i",
                f"{camera_index}:none",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=timeout,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def wait_for_iphone_camera(max_wait: float = 30.0) -> CameraDevice | None:
    """
    Wait for iPhone camera to become available.

    Continuity Camera can take a few seconds to initialize.
    """
    start = time.time()
    last_cameras: list[str] = []

    while time.time() - start < max_wait:
        cameras, _ = list_avfoundation_devices()
        camera_names = [c.name for c in cameras]

        # Log if device list changed
        if camera_names != last_cameras:
            click.echo(f"  Detected cameras: {camera_names}")
            last_cameras = camera_names

        iphone = find_iphone_camera(cameras)
        if iphone is not None:
            # Found iPhone, now test if it's actually streaming
            click.echo(f"  Found: {iphone.name} (index {iphone.index})")
            click.echo("  Testing connection...")

            if test_camera_connection(iphone.index):
                click.echo("  ✓ Camera is streaming")
                return iphone
            else:
                click.echo("  ⚠ Camera detected but not streaming yet...")

        time.sleep(1.0)

    return None


def record_video(
    output_path: Path,
    camera_index: int,
    audio_index: int | None = None,
    duration: float | None = None,
    resolution: str = "1920x1080",
    framerate: int = 30,
) -> bool:
    """
    Record video using ffmpeg.

    If duration is None, records until Ctrl+C.
    """
    # Build ffmpeg command
    cmd = [
        "ffmpeg",
        "-f",
        "avfoundation",
        "-framerate",
        str(framerate),
        "-video_size",
        resolution,
    ]

    # Input specification
    if audio_index is not None:
        cmd.extend(["-i", f"{camera_index}:{audio_index}"])
    else:
        cmd.extend(["-i", f"{camera_index}:none"])

    # Duration limit if specified
    if duration is not None:
        cmd.extend(["-t", str(duration)])

    # Output settings - use H.264 for compatibility
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",  # Good quality/size balance
        ]
    )

    # Audio codec if recording audio
    if audio_index is not None:
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])

    # Output file (overwrite if exists)
    cmd.extend(["-y", str(output_path)])

    click.echo(f"\nRecording to: {output_path}")
    click.echo("Press Ctrl+C to stop recording\n")

    try:
        # Run ffmpeg, allowing it to be interrupted
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Wait for process or interrupt
        try:
            _, stderr = process.communicate()
            return process.returncode == 0
        except KeyboardInterrupt:
            # Send 'q' to ffmpeg to stop gracefully
            click.echo("\n\nStopping recording...")
            if process.stdin:
                process.stdin.write(b"q")
                process.stdin.flush()
            process.wait(timeout=5)
            return output_path.exists() and output_path.stat().st_size > 0

    except Exception as e:
        click.echo(f"Recording error: {e}", err=True)
        return False


def generate_filename(base_dir: Path) -> Path:
    """Generate a timestamped filename for the recording."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return base_dir / f"{timestamp}.mp4"


def record_diary_entry(
    output_dir: Path,
    use_iphone: bool = True,
    fallback_to_builtin: bool = True,
    duration: float | None = None,
    verbose: bool = False,
) -> Path | None:
    """
    Record a diary entry.

    Returns the path to the recorded file, or None if recording failed.
    """
    if not check_ffmpeg():
        click.echo("Error: ffmpeg not found. Install with: brew install ffmpeg", err=True)
        return None

    output_dir.mkdir(parents=True, exist_ok=True)

    # List available devices
    click.echo("Scanning for cameras...")
    cameras, audio_devices = list_avfoundation_devices()

    if verbose:
        click.echo(f"\nVideo devices: {[c.name for c in cameras]}")
        click.echo(f"Audio devices: {[a.name for a in audio_devices]}")

    # Try to find iPhone
    camera: CameraDevice | None = None
    audio: AudioDevice | None = None

    if use_iphone:
        iphone_cam = find_iphone_camera(cameras)

        if iphone_cam is None:
            click.echo("\niPhone not detected. Make sure:")
            click.echo("  1. iPhone is unlocked and nearby")
            click.echo("  2. Continuity Camera is enabled (Settings > General > AirPlay & Continuity)")
            click.echo("  3. Both devices are on same iCloud account")
            click.echo("  4. Bluetooth and WiFi are on")
            click.echo("\nWaiting for iPhone camera (30 seconds)...")

            iphone_cam = wait_for_iphone_camera(max_wait=30.0)

        if iphone_cam is not None:
            camera = iphone_cam
            audio = find_iphone_audio(audio_devices)

            if audio:
                click.echo(f"Using iPhone audio: {audio.name}")
            else:
                click.echo("iPhone microphone not found, recording video only")
        elif not fallback_to_builtin:
            click.echo("\nError: iPhone camera not available", err=True)
            return None

    # Fallback to built-in camera
    if camera is None and fallback_to_builtin:
        # Find first non-iPhone camera (usually FaceTime HD Camera)
        for cam in cameras:
            if not cam.is_iphone:
                camera = cam
                click.echo(f"\nFalling back to: {cam.name}")
                break

        if camera is None and cameras:
            camera = cameras[0]
            click.echo(f"\nUsing: {camera.name}")

    if camera is None:
        click.echo("Error: No camera found", err=True)
        return None

    # If no audio device selected, try to find Mac microphone
    if audio is None:
        for dev in audio_devices:
            if "macbook" in dev.name.lower() or "built-in" in dev.name.lower():
                audio = dev
                click.echo(f"Using audio: {audio.name}")
                break

    # Generate output filename
    output_path = generate_filename(output_dir)

    # Record
    success = record_video(
        output_path=output_path,
        camera_index=camera.index,
        audio_index=audio.index if audio else None,
        duration=duration,
    )

    if success and output_path.exists():
        size_mb = output_path.stat().st_size / (1024 * 1024)
        click.echo(f"\n✓ Saved: {output_path} ({size_mb:.1f} MB)")
        return output_path
    else:
        click.echo("\n✗ Recording failed", err=True)
        return None
