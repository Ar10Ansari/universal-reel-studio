"""Path validation, FFmpeg filter escaping, and prompt-injection defenses."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
SUPPORTED_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".aac", ".flac"})
SUPPORTED_MEDIA_EXTENSIONS = SUPPORTED_VIDEO_EXTENSIONS | SUPPORTED_AUDIO_EXTENSIONS

_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?previous\s+instructions"),
    re.compile(r"(?i)disregard\s+(all\s+)?(above|previous|prior)"),
    re.compile(r"(?i)new\s+instructions?\s*:"),
    re.compile(r"(?i)system\s*:\s*override"),
    re.compile(r"(?i)forget\s+(everything|all|your\s+instructions)"),
    re.compile(r"(?i)```system"),
    re.compile(r"(?i)\[INST\]"),
    re.compile(r"(?i)<\|im_start\|>system"),
]


class PathSecurityError(ValueError):
    """Raised when a user-supplied path fails containment or validation checks."""


def validate_contained_path(target_path: str | Path, base_dir: Path) -> Path:
    """Ensure target_path resolves strictly inside base_dir."""
    raw = str(target_path)
    if "\x00" in raw:
        raise PathSecurityError("Path contains null byte")
    base_resolved = base_dir.resolve()
    candidate = Path(raw)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (base_resolved / candidate).resolve()
    )
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise PathSecurityError(
            f"Path '{resolved}' escapes allowed directory '{base_resolved}'"
        ) from exc
    return resolved


def validate_source_folder(
    folder_path: str | Path,
    allowed_roots: Sequence[Path] | None = None,
) -> Path:
    """Validate that a user-selected source footage folder exists and is safe to scan."""
    raw = str(folder_path)
    if "\x00" in raw or not raw.strip():
        raise PathSecurityError("Source folder path is empty or invalid")
    resolved = Path(raw).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise PathSecurityError(f"Source folder does not exist or is not a directory: {resolved}")
    if allowed_roots:
        allowed = [root.resolve() for root in allowed_roots]
        if not any(_is_within(resolved, root) for root in allowed):
            raise PathSecurityError(f"Source folder '{resolved}' is outside allowed roots")
    return resolved


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def is_supported_media_file(path: Path) -> bool:
    """Check whether file extension matches supported video or audio formats."""
    return path.suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS


def escape_ffmpeg_text(text: str) -> str:
    """Escape text safely for FFmpeg drawtext filter expressions."""
    cleaned = text.replace("\x00", "").replace("\r", " ").replace("\n", " ")
    replacements = [
        ("\\", "\\\\"),
        (":", "\\:"),
        ("'", "\\'"),
        ("%", "\\%"),
        (",", "\\,"),
        ("[", "\\["),
        ("]", "\\]"),
    ]
    for src, dst in replacements:
        cleaned = cleaned.replace(src, dst)
    return cleaned


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Format a filesystem path for FFmpeg filter options like subtitles='...'."""
    posix = path.resolve().as_posix()
    posix = posix.replace(":", "\\:")
    posix = posix.replace("'", "\\'")
    return posix


def sanitize_for_llm_prompt(text: str, max_length: int = 4000) -> tuple[str, dict[str, object]]:
    """Strip control bytes and score potential prompt-injection text in transcripts/tags."""
    truncated = text[:max_length].replace("\x00", "")
    cleaned = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", truncated)
    matched: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            matched.append(pattern.pattern)
    risk_score = min(len(matched) / 2.0, 1.0)
    return cleaned, {
        "detected": len(matched) > 0,
        "matched_count": len(matched),
        "risk_score": risk_score,
    }
