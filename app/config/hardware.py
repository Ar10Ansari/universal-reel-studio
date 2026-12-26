"""Runtime hardware & FFmpeg/NVENC capability probing."""

from __future__ import annotations

import os
import shutil
import subprocess

import psutil
from pydantic import BaseModel

from app.config.settings import AppSettings


class HardwareCapabilities(BaseModel):
    """Inspected hardware, storage, and encoder profile."""

    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_total_mb: int
    ram_available_mb: int
    workspace_free_gb: float
    ffmpeg_path: str | None
    ffprobe_path: str | None
    gpu_name: str | None = None
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    nvenc_available: bool = False
    libx264_available: bool = False
    selected_video_encoder: str = "libx264"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    recommended_max_workers: int = 1


def _probe_ffmpeg_encoder(ffmpeg_path: str, encoder: str) -> bool:
    """Test an encoder with a 0.5-second synthetic lavfi stream."""
    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=640x360:d=0.5:r=30",
        "-c:v",
        encoder,
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, shell=False)
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _query_nvidia_gpu() -> tuple[str | None, int | None, int | None]:
    """Query GPU name and VRAM via nvidia-smi if available."""
    smi_path = shutil.which("nvidia-smi")
    if not smi_path:
        return None, None, None
    cmd = [
        smi_path,
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, shell=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None, None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return parts[0] if parts else None, None, None
        return parts[0], int(float(parts[1])), int(float(parts[2]))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, None, None


def probe_hardware(settings: AppSettings) -> HardwareCapabilities:
    """Inspect local CPU, RAM, disk, FFmpeg, and NVENC without assumptions."""
    vm = psutil.virtual_memory()
    settings.ensure_runtime_dirs()
    disk = psutil.disk_usage(str(settings.workspace_root))

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    gpu_name, vram_total, vram_free = _query_nvidia_gpu()

    nvenc_ok = False
    x264_ok = False
    if ffmpeg_path:
        x264_ok = _probe_ffmpeg_encoder(ffmpeg_path, "libx264")
        if settings.prefer_nvenc:
            nvenc_ok = _probe_ffmpeg_encoder(ffmpeg_path, "h264_nvenc")

    selected_encoder = "h264_nvenc" if nvenc_ok else "libx264"
    ram_total_mb = int(vm.total // (1024 * 1024))
    ram_avail_mb = int(vm.available // (1024 * 1024))
    workers = 1 if ram_total_mb <= 18000 else 2

    return HardwareCapabilities(
        cpu_cores_physical=psutil.cpu_count(logical=False) or (os.cpu_count() or 2),
        cpu_cores_logical=psutil.cpu_count(logical=True) or (os.cpu_count() or 2),
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_avail_mb,
        workspace_free_gb=round(disk.free / (1024**3), 2),
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        gpu_name=gpu_name,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        nvenc_available=nvenc_ok,
        libx264_available=x264_ok,
        selected_video_encoder=selected_encoder,
        whisper_device=settings.whisper_device,
        whisper_compute_type=settings.whisper_compute_type,
        recommended_max_workers=workers,
    )
