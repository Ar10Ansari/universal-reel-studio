"""Safe FFmpeg 16 kHz mono WAV extractor for speech and DSP analysis."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from app.config.settings import AppSettings
from app.models.media import MediaAsset
from app.security.paths import validate_contained_path


class AudioExtractionError(RuntimeError):
    """Raised when extracting PCM audio from a source asset fails."""


def extract_audio_wav(
    asset: MediaAsset,
    settings: AppSettings,
    ffmpeg_path: str | None = None,
) -> Path | None:
    """Extract 16 kHz mono 16-bit PCM WAV into processing/tmp/ without modifying source."""
    if not asset.has_audio:
        return None

    project_tmp = validate_contained_path(asset.project_id, settings.tmp_dir)
    project_tmp.mkdir(parents=True, exist_ok=True)
    target_wav = validate_contained_path(
        f"{asset.asset_id}_{asset.sha256_prefix}.wav",
        project_tmp,
    )
    if target_wav.exists() and target_wav.stat().st_size > 44:
        return target_wav

    binary = ffmpeg_path or shutil.which("ffmpeg")
    if not binary:
        raise AudioExtractionError("ffmpeg executable not found on PATH")

    tmp_wav = target_wav.with_suffix(".tmp.wav")
    tmp_wav.unlink(missing_ok=True)

    cmd = [
        binary,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        asset.source_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(tmp_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, shell=False)
    if proc.returncode != 0 or not tmp_wav.exists():
        tmp_wav.unlink(missing_ok=True)
        raise AudioExtractionError(f"Audio extraction failed for {asset.filename}: {proc.stderr}")

    tmp_wav.replace(target_wav)
    return target_wav
