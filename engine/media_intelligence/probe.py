"""FFprobe metadata extraction with safe rational FPS and rotation handling."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from app.models.media import MediaAsset, MediaType


class MediaProbeError(RuntimeError):
    """Raised when FFprobe fails or returns unparseable metadata."""


def _parse_fps(raw_rate: str | None) -> float:
    if not raw_rate or raw_rate in {"0/0", "N/A"}:
        return 0.0
    try:
        return round(float(Fraction(raw_rate)), 3)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _extract_rotation(video_stream: dict[str, Any]) -> int:
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(str(tags["rotate"])))
        except ValueError:
            pass
    for side_data in video_stream.get("side_data_list") or []:
        if "rotation" in side_data:
            try:
                return int(float(str(side_data["rotation"])))
            except ValueError:
                pass
    return 0


def _extract_bit_depth(video_stream: dict[str, Any]) -> int:
    """Bit depth from bits_per_raw_sample, falling back to the pixel format name."""
    raw = video_stream.get("bits_per_raw_sample")
    try:
        if raw and int(raw) >= 8:
            return min(16, int(raw))
    except (TypeError, ValueError):
        pass
    pix_fmt = str(video_stream.get("pix_fmt") or "")
    for depth in (16, 14, 12, 10):
        if f"p{depth}" in pix_fmt or f"{depth}le" in pix_fmt or f"{depth}be" in pix_fmt:
            return depth
    return 8


def _is_variable_frame_rate(video_stream: dict[str, Any]) -> bool:
    """Flag VFR sources whose nominal and average frame rates disagree by more than 1%."""
    nominal = _parse_fps(video_stream.get("r_frame_rate"))
    average = _parse_fps(video_stream.get("avg_frame_rate"))
    if nominal <= 0.0 or average <= 0.0:
        return False
    return abs(nominal - average) / max(nominal, average) > 0.01


def _clean_color_tag(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    return text if text and text not in {"unknown", "unspecified", "reserved"} else None


def _extract_safe_tags(format_tags: dict[str, Any]) -> dict[str, str]:
    allow_keys = {
        "creation_time",
        "location",
        "location-eng",
        "com.apple.quicktime.location.ISO6709",
        "title",
        "encoder",
    }
    cleaned: dict[str, str] = {}
    for key, value in format_tags.items():
        if key in allow_keys and value is not None:
            cleaned[str(key)] = str(value)[:160]
    return cleaned


def probe_media_asset(asset: MediaAsset, ffprobe_path: str | None = None) -> MediaAsset:
    """Populate stream metadata on MediaAsset using FFprobe without altering the file."""
    binary = ffprobe_path or shutil.which("ffprobe")
    if not binary:
        raise MediaProbeError("ffprobe executable not found on PATH")

    source = Path(asset.source_path)
    if not source.exists():
        raise MediaProbeError(f"Media file not found: {source}")

    cmd = [
        binary,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(source),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, shell=False)
    if proc.returncode != 0:
        raise MediaProbeError(f"ffprobe failed on {source.name}: {proc.stderr.strip()}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProbeError(f"Invalid ffprobe JSON for {source.name}") from exc

    streams: list[dict[str, Any]] = payload.get("streams") or []
    fmt: dict[str, Any] = payload.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = 0.0
    if fmt.get("duration"):
        try:
            duration = max(0.0, float(fmt["duration"]))
        except (TypeError, ValueError):
            duration = 0.0

    width = 0
    height = 0
    fps = 0.0
    rotation = 0
    codec_video: str | None = None
    pix_fmt: str | None = None
    bit_depth = 8
    color_transfer: str | None = None
    color_primaries: str | None = None
    color_space: str | None = None
    is_vfr = False
    if video_stream:
        pix_fmt = video_stream.get("pix_fmt")
        bit_depth = _extract_bit_depth(video_stream)
        color_transfer = _clean_color_tag(video_stream.get("color_transfer"))
        color_primaries = _clean_color_tag(video_stream.get("color_primaries"))
        color_space = _clean_color_tag(video_stream.get("color_space"))
        is_vfr = _is_variable_frame_rate(video_stream)
        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
        fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
        rotation = _extract_rotation(video_stream)
        codec_video = video_stream.get("codec_name")
        if abs(rotation) in {90, 270} and width > 0 and height > 0:
            width, height = height, width
        if duration <= 0.0 and video_stream.get("duration"):
            duration = max(0.0, float(video_stream["duration"]))

    codec_audio = audio_stream.get("codec_name") if audio_stream else None
    has_audio = audio_stream is not None
    media_type = MediaType.VIDEO if video_stream else MediaType.AUDIO
    tags = _extract_safe_tags(fmt.get("tags") or {})

    return asset.model_copy(
        update={
            "media_type": media_type,
            "duration_sec": round(duration, 3),
            "width": width,
            "height": height,
            "fps": fps,
            "codec_video": codec_video,
            "codec_audio": codec_audio,
            "has_audio": has_audio,
            "rotation_deg": rotation,
            "pix_fmt": pix_fmt,
            "bit_depth": bit_depth,
            "color_transfer": color_transfer,
            "color_primaries": color_primaries,
            "color_space": color_space,
            "is_variable_frame_rate": is_vfr,
            "metadata_tags": tags,
        }
    )
