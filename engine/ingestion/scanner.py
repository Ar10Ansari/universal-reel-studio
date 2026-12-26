"""Non-destructive media folder scanner and fast deterministic fingerprinting."""

from __future__ import annotations

import fnmatch
import hashlib
import logging
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from app.models.media import MediaAsset, MediaType
from app.security.paths import (
    SUPPORTED_AUDIO_EXTENSIONS,
    is_supported_media_file,
    validate_contained_path,
    validate_source_folder,
)

logger = logging.getLogger("reel_studio.ingestion")
_FAST_HASH_CHUNK = 1024 * 1024  # 1 MiB head + 1 MiB tail + size


def compute_fast_fingerprint(file_path: Path) -> str:
    """Compute a stable SHA-256 prefix without reading multi-GB videos entirely."""
    size = file_path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(str(size).encode("ascii"))
    with file_path.open("rb") as handle:
        if size <= _FAST_HASH_CHUNK * 2:
            while chunk := handle.read(65536):
                hasher.update(chunk)
        else:
            hasher.update(handle.read(_FAST_HASH_CHUNK))
            handle.seek(max(0, size - _FAST_HASH_CHUNK))
            hasher.update(handle.read(_FAST_HASH_CHUNK))
    return hasher.hexdigest()[:16]


def is_decodable_media(path: str | Path, ffprobe_path: str | None = None) -> bool:
    """Return False for truncated / container-less files; True when ffprobe is unavailable."""
    binary = ffprobe_path or shutil.which("ffprobe")
    if not binary:
        return True
    cmd = [
        binary, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=False)
    except FileNotFoundError:
        return True
    except (OSError, subprocess.TimeoutExpired):
        return False
    if proc.returncode != 0:
        return False
    try:
        duration = float(proc.stdout.strip().splitlines()[0].strip().rstrip(","))
    except (IndexError, ValueError):
        return False
    return duration > 0.0


def scan_footage_folder(
    project_id: str,
    source_folder: str | Path,
    allowed_roots: Sequence[Path] | None = None,
    exclude: Sequence[str] | None = None,
) -> list[MediaAsset]:
    """Recursively discover supported video/audio assets read-only.

    ``exclude`` holds file-name patterns (``CLIP_0104*``); matching files are left out.
    """
    root = validate_source_folder(source_folder, allowed_roots=allowed_roots)
    patterns = [p.strip().lower() for p in exclude or [] if p.strip()]
    discovered: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if not is_supported_media_file(path):
            continue
        if any(fnmatch.fnmatchcase(path.name.lower(), pat) for pat in patterns):
            logger.info("Leaving out excluded media file: %s", path.name)
            continue
        # Ensure symlinks inside folder cannot escape source_folder
        validate_contained_path(path, root)
        discovered.append(path)

    assets: list[MediaAsset] = []
    for media_path in discovered:
        try:
            stat = media_path.stat()
            if stat.st_size <= 0:
                logger.warning("Skipping zero-byte media file: %s", media_path.name)
                continue
            resolved = media_path.resolve()
            fingerprint = compute_fast_fingerprint(media_path)
        except OSError as exc:
            logger.warning("Skipping unreadable media file %s: %s", media_path.name, exc)
            continue
        if not is_decodable_media(media_path):
            logger.warning("Skipping undecodable media file: %s", media_path.name)
            continue
        scoped_digest = hashlib.sha256(
            f"{project_id}:{fingerprint}:{resolved}".encode()
        ).hexdigest()[:12]
        asset_id = f"asset_{scoped_digest}"
        media_type = (
            MediaType.AUDIO
            if media_path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
            else MediaType.VIDEO
        )
        assets.append(
            MediaAsset(
                asset_id=asset_id,
                project_id=project_id,
                source_path=str(resolved),
                filename=media_path.name,
                sha256_prefix=fingerprint,
                file_size_bytes=stat.st_size,
                media_type=media_type,
            )
        )
    return assets
