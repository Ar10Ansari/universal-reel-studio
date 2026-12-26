"""Integration tests for combined media + audio intelligence extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config.settings import AppSettings
from engine.audio_intelligence.acoustics import analyze_wav_acoustics
from engine.audio_intelligence.extractor import extract_audio_wav
from engine.audio_intelligence.transcriber import NullTranscriber
from engine.ingestion.scanner import scan_footage_folder
from engine.media_intelligence.probe import probe_media_asset
from engine.media_intelligence.proxy import ensure_proxy_video
from engine.media_intelligence.scenes import detect_scenes
from engine.media_intelligence.visual_analyzer import analyze_visual_scenes
from tests.fixtures.media_factory import create_test_video


@pytest.mark.integration
def test_media_and_audio_intelligence_pipeline(tmp_path: Path) -> None:
    footage = tmp_path / "footage"
    ws = tmp_path / "ws"
    settings = AppSettings(workspace_root=ws, proxy_height=360)
    settings.ensure_runtime_dirs()

    create_test_video(
        footage / "vlog_sample.mp4",
        duration_sec=3.0,
        width=1280,
        height=720,
        visual_mode="testsrc",
        audio_mode="speech_cadence",
    )

    assets = [probe_media_asset(a) for a in scan_footage_folder("p1", footage)]
    asset = assets[0]
    proxy = ensure_proxy_video(asset, settings)
    asset = asset.model_copy(update={"proxy_path": str(proxy) if proxy else None})

    spans = detect_scenes(asset)
    scenes = analyze_visual_scenes(asset, spans)
    assert len(scenes) >= 1
    assert 0.0 <= scenes[0].subject_center_x <= 1.0

    wav = extract_audio_wav(asset, settings)
    assert wav is not None and wav.exists()
    audio_analysis = analyze_wav_acoustics(asset.asset_id, wav)
    assert audio_analysis.rms_db > -50.0
    assert len(audio_analysis.acoustic_events) >= 1

    # Verify transcriber protocol cleanly integrates
    transcript = NullTranscriber().transcribe(wav)
    assert transcript == []
