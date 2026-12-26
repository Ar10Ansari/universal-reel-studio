"""Safe yt-dlp ingestion for explicitly permitted HTTPS footage and reference media."""

from __future__ import annotations

import ipaddress
import shutil
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from app.security.paths import PathSecurityError, validate_contained_path

TargetMediaKind = Literal["raw_footage", "references"]


class DownloadRequest(BaseModel):
    """Validated user request to download permitted external footage or references."""

    url: str = Field(..., min_length=10, max_length=2000)
    permitted: bool = False
    target_kind: TargetMediaKind = "raw_footage"
    subfolder: str | None = Field(default=None, max_length=80)
    max_filesize_mb: int = Field(default=250, ge=5, le=2000)
    max_duration_sec: float = Field(default=600.0, ge=1.0, le=3600.0)


class DownloadResult(BaseModel):
    """Metadata and local workspace path for a downloaded media file."""

    source_url: str
    target_kind: TargetMediaKind
    saved_path: Path
    title: str
    duration_sec: float | None = None
    extractor: str | None = None


def _is_disallowed_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_permitted_media_url(raw_url: str) -> str:
    """Allow strictly public HTTPS URLs while blocking SSRF, loopback, and local schemes."""
    cleaned = raw_url.strip()
    if not cleaned or any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        raise ValueError("URL contains empty or unsafe characters")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError("Only public https:// URLs are supported for media download")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("URL is missing a valid hostname")
    if host in {"localhost", "ip6-localhost"} or host.endswith((".local", ".internal", ".lan")):
        raise ValueError(f"Refusing internal/local hostname: {host}")

    if _is_disallowed_ip(host):
        raise ValueError(f"Refusing non-public IP address host: {host}")

    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, proto=socket.IPPROTO_TCP)
        for info in infos:
            resolved_ip = str(info[4][0])
            if _is_disallowed_ip(resolved_ip):
                raise ValueError(f"Hostname resolves to restricted IP address: {resolved_ip}")
    except socket.gaierror:
        # Allow deferred resolution when offline (actual transfer fails gracefully if unreachable)
        pass

    return cleaned


def _resolve_target_directory(dest_root: Path, subfolder: str | None) -> Path:
    base = dest_root.resolve()
    base.mkdir(parents=True, exist_ok=True)
    if not subfolder or not subfolder.strip():
        return base
    cleaned = subfolder.strip().replace("\\", "/")
    target = validate_contained_path(cleaned, base)
    target.mkdir(parents=True, exist_ok=True)
    return target


def download_permitted_media(
    request: DownloadRequest,
    dest_root: Path,
    ffmpeg_path: str | None = None,
    ydl_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> DownloadResult:
    """Download explicitly permitted media via yt-dlp into raw footage/ or references/."""
    if not request.permitted:
        raise PermissionError(
            "Explicit user confirmation (permitted=True) is required before downloading media."
        )

    safe_url = validate_permitted_media_url(request.url)
    target_dir = _resolve_target_directory(dest_root, request.subfolder)

    resolved_ffmpeg = ffmpeg_path if ffmpeg_path is not None else shutil.which("ffmpeg")
    max_bytes = request.max_filesize_mb * 1024 * 1024

    def _duration_filter(info: dict[str, Any], *, incomplete: bool = False) -> str | None:
        if incomplete:
            return None
        dur = info.get("duration")
        if isinstance(dur, (int, float)) and dur > request.max_duration_sec:
            return f"Media duration {dur:.1f}s exceeds configured cap {request.max_duration_sec}s"
        return None

    opts: dict[str, Any] = {
        "format": (
            "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/"
            "b[height<=1080][ext=mp4]/b[ext=mp4]/b"
        ),
        "outtmpl": str(target_dir / "%(title).64s-%(id).16s.%(ext)s"),
        "noplaylist": True,
        "restrictfilenames": True,
        "max_filesize": max_bytes,
        "match_filter": _duration_filter,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 20,
        "retries": 2,
        "noprogress": True,
    }
    if resolved_ffmpeg:
        opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).parent)

    factory = ydl_factory
    if factory is None:
        import yt_dlp

        factory = yt_dlp.YoutubeDL

    with factory(opts) as ydl:
        info = ydl.extract_info(safe_url, download=True)

    if not isinstance(info, dict):
        raise RuntimeError("yt-dlp did not return media metadata")

    candidate_path: Path | None = None
    req_downloads = info.get("requested_downloads") or []
    if req_downloads and isinstance(req_downloads, list):
        fp = req_downloads[0].get("filepath")
        if fp:
            candidate_path = Path(str(fp))
    if candidate_path is None:
        ext = str(info.get("ext") or "mp4")
        title_fallback = ydl.prepare_filename(info) if hasattr(ydl, "prepare_filename") else ""
        if title_fallback:
            candidate_path = Path(title_fallback).with_suffix(f".{ext}")

    if candidate_path is None or not candidate_path.exists():
        raise RuntimeError("Downloaded media file was not materialized cleanly on disk")

    contained = validate_contained_path(candidate_path, dest_root)
    if not contained.is_file():
        raise PathSecurityError("Downloaded target is not a regular file")

    raw_dur = info.get("duration")
    dur_val = float(raw_dur) if isinstance(raw_dur, (int, float)) else None
    return DownloadResult(
        source_url=safe_url,
        target_kind=request.target_kind,
        saved_path=contained,
        title=str(info.get("title") or contained.stem)[:120],
        duration_sec=dur_val,
        extractor=str(info.get("extractor_key") or info.get("extractor") or "yt-dlp"),
    )
