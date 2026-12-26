"""Deterministic FFmpeg synthetic media generator for real-media integration tests."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np


def ensure_ffmpeg_available() -> str:
    """Return path to ffmpeg binary or raise RuntimeError."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg binary is required for media integration tests")
    return ffmpeg


def create_test_video(
    output_path: Path,
    duration_sec: float = 4.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    visual_mode: str = "testsrc",
    audio_mode: str = "tone",
    rotation_metadata: int = 0,
) -> Path:
    """Generate a deterministic real MP4 file using FFmpeg lavfi sources."""
    ffmpeg = ensure_ffmpeg_available()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if visual_mode == "testsrc":
        v_src = f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}"
    elif visual_mode == "black":
        v_src = f"color=c=black:s={width}x{height}:r={fps}:d={duration_sec}"
    elif visual_mode == "frozen":
        # Static solid frame repeated for duration
        v_src = f"color=c=0x2A5B84:s={width}x{height}:r={fps}:d={duration_sec}"
    elif visual_mode == "high_motion":
        # Fast-scrolling checkerboard pattern
        v_src = f"life=s={width}x{height}:r={fps}:ratio=0.45:mold=10,trim=duration={duration_sec}"
    else:
        v_src = f"smptebars=size={width}x{height}:rate={fps}:duration={duration_sec}"

    cmd: list[str] = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        v_src,
    ]

    has_audio = audio_mode != "none"
    if audio_mode == "tone":
        # Pulsing harmonic audio (audible, non-clipping)
        a_src = (
            f"sine=frequency=440:sample_rate=44100:duration={duration_sec},"
            "volume=0.35"
        )
        cmd.extend(["-f", "lavfi", "-i", a_src])
    elif audio_mode == "speech_cadence":
        # Modulated bursts simulating speech pauses & rhythm
        a_src = (
            f"aevalsrc=0.25*sin(2*PI*220*t)*gt(sin(2*PI*1.5*t)\\,-0.2):s=44100:d={duration_sec}"
        )
        cmd.extend(["-f", "lavfi", "-i", a_src])
    elif audio_mode == "clipped":
        # Intentionally heavily clipped wave for QC defect testing
        a_src = (
            f"aevalsrc=clip(2.5*sin(2*PI*330*t)\\,-1.0\\,1.0):s=44100:d={duration_sec}"
        )
        cmd.extend(["-f", "lavfi", "-i", a_src])
    elif audio_mode == "silence":
        a_src = f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=duration={duration_sec}"
        cmd.extend(["-f", "lavfi", "-i", a_src])

    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"])
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
    if rotation_metadata != 0:
        cmd.extend(["-metadata:s:v:0", f"rotate={rotation_metadata}"])

    cmd.append(str(output_path))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg media factory failed: {proc.stderr}")
    return output_path


def create_test_audio(
    output_path: Path,
    duration_sec: float = 4.0,
    frequency: int = 440,
) -> Path:
    """Generate a deterministic WAV audio fixture."""
    ffmpeg = ensure_ffmpeg_available()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={frequency}:sample_rate=44100:duration={duration_sec},volume=0.3",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, shell=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio factory failed: {proc.stderr}")
    return output_path


def _write_wav(path: Path, samples: np.ndarray, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def beat_track_samples(
    duration_sec: float,
    bpm: float,
    first_beat_sec: float = 0.1,
    drop_sec: float | None = None,
    breakdown_sec: float = 8.0,
    sr: int = 22050,
) -> np.ndarray:
    """Kick drum on every beat (bar starts louder); optional quiet breakdown ending in a drop."""
    n = int(duration_sec * sr)
    out = np.zeros(n, dtype=np.float64)
    klen = int(0.12 * sr)
    kt = np.arange(klen) / sr
    kick = np.sin(2 * np.pi * 60.0 * kt) * np.exp(-kt * 30.0)
    period = 60.0 / bpm
    k = 0
    while first_beat_sec + k * period < duration_sec:
        i = round((first_beat_sec + k * period) * sr)
        m = min(klen, n - i)
        if m > 0:
            out[i : i + m] += 0.8 * (1.0 if k % 4 == 0 else 0.7) * kick[:m]
        k += 1
    t = np.arange(n) / sr
    out += 0.1 * np.sin(2 * np.pi * 880.0 * t)
    if drop_sec is not None:
        rng = np.random.default_rng(7)
        quiet = 0.02 * np.sin(2 * np.pi * 1500.0 * t) + 0.002 * rng.standard_normal(n)
        out = np.where((t >= drop_sec - breakdown_sec) & (t < drop_sec), quiet, out)
    return out


def create_beat_track(
    output_path: Path,
    duration_sec: float = 48.0,
    bpm: float = 120.0,
    first_beat_sec: float = 0.1,
    drop_sec: float | None = None,
    breakdown_sec: float = 8.0,
) -> Path:
    """Write a music WAV whose tempo, beat phase and drop time are known exactly."""
    samples = beat_track_samples(duration_sec, bpm, first_beat_sec, drop_sec, breakdown_sec)
    return _write_wav(output_path, samples, 22050)


def impact_audio_samples(
    duration_sec: float, hit_times: list[float], sr: int = 48000, seed: int = 11
) -> np.ndarray:
    """Quiet ambience with a sharp, loud 30 ms burst (a bat-on-ball style hit) at each time."""
    rng = np.random.default_rng(seed)
    n = int(duration_sec * sr)
    t = np.arange(n) / sr
    white = rng.standard_normal(n)
    bed = np.convolve(white, np.ones(8) / 8.0, mode="same") + 0.3 * white
    x = 0.004 * bed + 0.02 * np.sin(2 * np.pi * 200.0 * t)
    burst_len = int(0.030 * sr)
    decay = np.exp(-np.arange(burst_len) / (0.004 * sr))
    for when in hit_times:
        start = int(when * sr)
        m = min(burst_len, n - start)
        if m > 0:
            x[start : start + m] += 0.9 * rng.uniform(-1.0, 1.0, m) * decay[:m]
    return np.clip(x, -1.0, 1.0)


def create_impact_clip(
    output_path: Path,
    duration_sec: float,
    hit_times: list[float],
    hue_deg: int = 0,
    fps: int = 30,
    width: int = 640,
    height: int = 360,
    seed: int = 11,
) -> Path:
    """Moving test pattern (tinted by hue_deg so clips differ) with audible hits at hit_times."""
    ffmpeg = ensure_ffmpeg_available()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wav = _write_wav(
        output_path.with_suffix(".hits.wav"),
        impact_audio_samples(duration_sec, hit_times, seed=seed),
        48000,
    )
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi",
        "-i", f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec},hue=h={hue_deg}",
        "-i", str(wav),
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", str(output_path),
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=False)
    wav.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg impact clip factory failed: {proc.stderr}")
    return output_path
