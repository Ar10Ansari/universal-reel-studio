"""Lightweight proxy video generator for low-RAM CV/scene analysis."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from app.config.settings import AppSettings
from app.models.media import MediaAsset, MediaType
from app.security.paths import validate_contained_path
from engine.rendering.color import build_sdr_filters, output_color_args


class ProxyGenerationError(RuntimeError):
    """Raised when FFmpeg proxy transcoding fails."""


PROXY_MAX_FPS = 30
# Bump when the filter chain changes so stale cached proxies are regenerated.
PROXY_PIPELINE_VERSION = 2


def proxy_filename(asset: MediaAsset) -> str:
    """Cache filename; versioned so pre-tone-mapping proxies are not reused."""
    return f"{asset.asset_id}_{asset.sha256_prefix}_v{PROXY_PIPELINE_VERSION}.mp4"


def build_proxy_video_filter(asset: MediaAsset, proxy_height: int) -> str:
    """Return the -vf chain: fps cap, aspect-preserving scale, then HDR to SDR tone mapping."""
    # Preserve aspect ratio while capping vertical/short dimension cleanly (even dimensions)
    if asset.width >= asset.height:
        scale_filter = f"scale=-2:min({proxy_height}\\,ih)"
    else:
        scale_filter = f"scale=min({proxy_height}\\,iw):-2"
    # Cap only: forcing fps on 24/25 fps sources would duplicate frames (zero-motion pairs)
    fps_cap = [f"fps={PROXY_MAX_FPS}"] if float(asset.fps or 0.0) > PROXY_MAX_FPS + 0.5 else []
    return ",".join([*fps_cap, scale_filter, *build_sdr_filters(asset), "setsar=1"])


def _build_command(
    binary: str, asset: MediaAsset, vf: str, out_path: Path, hwaccel: bool
) -> list[str]:
    cmd = [binary, "-hide_banner", "-loglevel", "error", "-y"]
    if hwaccel:
        cmd += ["-hwaccel", "cuda"]
    cmd += [
        "-i", asset.source_path,
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "28",
        "-pix_fmt", "yuv420p",
        *output_color_args(),
        "-an",
        "-movflags", "+faststart",
        str(out_path),
    ]
    return cmd


def ensure_proxy_video(
    asset: MediaAsset,
    settings: AppSettings,
    ffmpeg_path: str | None = None,
) -> Path | None:
    """Create or reuse a fast 540p analysis proxy inside processing/proxies/."""
    if asset.media_type != MediaType.VIDEO or asset.height <= 0:
        return None

    project_proxy_dir = validate_contained_path(asset.project_id, settings.proxies_dir)
    project_proxy_dir.mkdir(parents=True, exist_ok=True)
    target_path = validate_contained_path(
        proxy_filename(asset),
        project_proxy_dir,
    )
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    binary = ffmpeg_path or shutil.which("ffmpeg")
    if not binary:
        raise ProxyGenerationError("ffmpeg executable not found on PATH")

    tmp_path = target_path.with_suffix(".tmp.mp4")
    vf = build_proxy_video_filter(asset, settings.proxy_height)
    timeout = max(180.0, 6.0 * float(asset.duration_sec or 0.0))
    stderr = ""
    for hwaccel in (True, False):
        tmp_path.unlink(missing_ok=True)
        cmd = _build_command(binary, asset, vf, tmp_path, hwaccel)
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout, shell=False
            )
        except subprocess.TimeoutExpired:
            stderr = f"timed out after {timeout:.0f}s"
            continue
        stderr = proc.stderr
        if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
            tmp_path.replace(target_path)
            return target_path

    tmp_path.unlink(missing_ok=True)
    raise ProxyGenerationError(f"Proxy generation failed for {asset.filename}: {stderr}")
