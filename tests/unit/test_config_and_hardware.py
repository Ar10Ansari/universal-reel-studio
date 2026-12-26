"""Unit tests for configuration, hardware probing, and workspace cache isolation."""

from __future__ import annotations

import os
from pathlib import Path

from app.config.hardware import HardwareCapabilities, probe_hardware
from app.config.settings import AppSettings


def test_settings_default_paths_inside_workspace(tmp_path: Path) -> None:
    settings = AppSettings(workspace_root=tmp_path)
    settings.ensure_runtime_dirs()

    assert settings.data_dir == tmp_path / "data"
    assert settings.raw_footage_dir == tmp_path / "raw footage"
    assert settings.references_dir == tmp_path / "references"
    assert settings.export_dir == tmp_path / "export"
    assert settings.processing_dir == tmp_path / "processing"
    assert settings.proxies_dir == tmp_path / "processing" / "proxies"
    assert settings.tmp_dir == tmp_path / "processing" / "tmp"
    # Backward-compatible aliases resolve cleanly to new root structure
    assert settings.input_dir == settings.raw_footage_dir
    assert settings.output_dir == settings.export_dir
    assert settings.reels_output_dir == tmp_path / "export" / "reels"
    assert settings.shorts_output_dir == tmp_path / "export" / "shorts"
    assert settings.previews_dir == tmp_path / "export" / "previews"
    assert settings.thumbnails_dir == tmp_path / "export" / "thumbnails"
    assert settings.reports_dir == tmp_path / "export" / "reports"
    assert settings.creative_reports_dir == tmp_path / "export" / "creative_reports"
    assert settings.project_export_dir("p1") == tmp_path / "export" / "p1"
    assert settings.project_reels_dir("p1") == tmp_path / "export" / "p1" / "reels"
    assert settings.project_shorts_dir("p1") == tmp_path / "export" / "p1" / "shorts"
    assert settings.project_previews_dir("p1") == tmp_path / "export" / "p1" / "previews"
    assert settings.project_thumbnails_dir("p1") == tmp_path / "export" / "p1" / "thumbnails"
    assert settings.project_reports_dir("p1") == tmp_path / "export" / "p1" / "reports"
    assert (
        settings.project_creative_reports_dir("p1")
        == tmp_path / "export" / "p1" / "creative_reports"
    )
    assert settings.project_revisions_dir("p1") == tmp_path / "export" / "p1" / "revisions"
    assert settings.db_path == tmp_path / "data" / "reel_studio.db"
    assert settings.raw_footage_dir.exists()
    assert settings.references_dir.exists()
    assert settings.export_dir.exists()
    assert settings.hf_cache_dir.exists()
    assert settings.tmp_dir.exists()


def test_apply_process_env_sets_workspace_caches(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    settings = AppSettings(workspace_root=tmp_path)
    settings.ensure_runtime_dirs()
    settings.apply_runtime_env()

    assert Path(os.environ["HF_HOME"]) == settings.hf_cache_dir
    assert Path(os.environ["TORCH_HOME"]) == settings.torch_cache_dir


def test_hardware_probe_handles_nvenc_fallback(monkeypatch, tmp_path: Path) -> None:
    settings = AppSettings(workspace_root=tmp_path, prefer_nvenc=True)

    monkeypatch.setattr("app.config.hardware.shutil.which", lambda cmd: f"C:/bin/{cmd}.exe")
    monkeypatch.setattr(
        "app.config.hardware._probe_ffmpeg_encoder",
        lambda ffmpeg_path, enc: enc == "libx264",
    )
    monkeypatch.setattr(
        "app.config.hardware._query_nvidia_gpu",
        lambda: ("NVIDIA GeForce GTX 1650", 4096, 2900),
    )

    caps = probe_hardware(settings)
    assert isinstance(caps, HardwareCapabilities)
    assert caps.nvenc_available is False
    assert caps.libx264_available is True
    assert caps.selected_video_encoder == "libx264"
    assert caps.whisper_compute_type == "int8"


def test_hardware_probe_selects_nvenc_when_verified(monkeypatch, tmp_path: Path) -> None:
    settings = AppSettings(workspace_root=tmp_path, prefer_nvenc=True)

    monkeypatch.setattr("app.config.hardware.shutil.which", lambda cmd: f"C:/bin/{cmd}.exe")
    monkeypatch.setattr(
        "app.config.hardware._probe_ffmpeg_encoder",
        lambda ffmpeg_path, enc: enc in {"h264_nvenc", "libx264"},
    )
    monkeypatch.setattr(
        "app.config.hardware._query_nvidia_gpu",
        lambda: ("NVIDIA GeForce GTX 1650", 4096, 2900),
    )

    caps = probe_hardware(settings)
    assert caps.nvenc_available is True
    assert caps.selected_video_encoder == "h264_nvenc"
