"""Integration tests for FFprobe metadata extraction and proxy generation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app.config.settings import AppSettings
from engine.ingestion.scanner import scan_footage_folder
from engine.media_intelligence.probe import probe_media_asset
from engine.media_intelligence.proxy import ensure_proxy_video
from tests.fixtures.media_factory import create_test_audio, create_test_video


@pytest.mark.integration
def test_probe_and_proxy_generation_with_real_media(tmp_path: Path) -> None:
    footage_dir = tmp_path / "footage"
    workspace = tmp_path / "ws"
    settings = AppSettings(workspace_root=workspace, proxy_height=360)
    settings.ensure_runtime_dirs()

    clip_path = create_test_video(
        footage_dir / "ride_01.mp4",
        duration_sec=2.5,
        width=1280,
        height=720,
        fps=30,
        visual_mode="testsrc",
        audio_mode="tone",
    )
    audio_path = create_test_audio(footage_dir / "mic_01.wav", duration_sec=2.0)

    orig_sha = hashlib.sha256(clip_path.read_bytes()).hexdigest()

    assets = scan_footage_folder("proj_int", footage_dir)
    assert len(assets) == 2

    probed = [probe_media_asset(a) for a in assets]
    video_asset = next(a for a in probed if a.filename == "ride_01.mp4")
    audio_asset = next(a for a in probed if a.filename == "mic_01.wav")

    assert video_asset.duration_sec == pytest.approx(2.5, abs=0.2)
    assert video_asset.width == 1280
    assert video_asset.height == 720
    assert video_asset.fps == pytest.approx(30.0, abs=0.5)
    assert video_asset.has_audio is True
    assert video_asset.codec_video is not None

    assert audio_asset.duration_sec == pytest.approx(2.0, abs=0.2)
    assert audio_asset.has_audio is True
    assert audio_asset.width == 0

    proxy_path = ensure_proxy_video(video_asset, settings)
    assert proxy_path is not None
    assert proxy_path.exists()
    assert proxy_path.parent.parent == settings.proxies_dir

    # Caching: calling again reuses existing proxy
    proxy_path_2 = ensure_proxy_video(video_asset, settings)
    assert proxy_path_2 == proxy_path

    # Audio-only assets do not produce video proxies
    assert ensure_proxy_video(audio_asset, settings) is None

    # Original source file remains completely unmodified
    assert hashlib.sha256(clip_path.read_bytes()).hexdigest() == orig_sha
    assert audio_path.exists()
