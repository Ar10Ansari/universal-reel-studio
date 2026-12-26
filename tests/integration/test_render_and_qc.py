"""Integration tests for real FFmpeg 1080x1920 rendering and 12-point QC validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config.hardware import probe_hardware
from app.config.settings import AppSettings
from app.models.common import GraphicsIntensity, PlatformTarget
from app.models.plan import CaptionSpec, EditDecisionPlan, TimelineSegmentPlan, TransitionType
from app.models.project import BrandConfig, ProjectResponse
from engine.audio_intelligence.acoustics import analyze_wav_acoustics
from engine.audio_intelligence.extractor import extract_audio_wav
from engine.clip_selection.scorer import ScoringWeights, score_narrative_candidates
from engine.creative_director.director import build_edit_decision_plan
from engine.genre_detection.classifier import classify_project_genres
from engine.genre_detection.registry import GenreRegistry
from engine.ingestion.scanner import scan_footage_folder
from engine.media_intelligence.probe import probe_media_asset
from engine.media_intelligence.proxy import ensure_proxy_video
from engine.media_intelligence.scenes import detect_scenes
from engine.media_intelligence.visual_analyzer import analyze_visual_scenes
from engine.narrative.detector import detect_narrative_units
from engine.quality_control.checks import run_quality_control
from engine.reel_planner.feasibility import estimate_reel_feasibility
from engine.reel_planner.planner import build_reel_drafts
from engine.rendering.renderer import render_reel
from engine.rendering.reports import write_project_report
from tests.fixtures.media_factory import create_test_video


@pytest.mark.integration
def test_end_to_end_render_produces_valid_1080x1920_reel_and_passes_qc(tmp_path: Path) -> None:
    footage = tmp_path / "raw_footage"
    ws = tmp_path / "workspace"
    settings = AppSettings(workspace_root=ws, proxy_height=360)
    settings.ensure_runtime_dirs()

    create_test_video(
        footage / "01_intro_ride.mp4",
        duration_sec=3.0,
        width=1280,
        height=720,
        visual_mode="testsrc",
        audio_mode="speech_cadence",
    )
    create_test_video(
        footage / "02_peak_action.mp4",
        duration_sec=3.0,
        width=1280,
        height=720,
        visual_mode="high_motion",
        audio_mode="tone",
    )

    project = ProjectResponse(
        project_id="proj_render",
        name="Real Render Test",
        source_folder=str(footage),
        requested_reels=1,
        platforms=[PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS],
        graphics_intensity=GraphicsIntensity.BALANCED,
        brand=BrandConfig(creator_name="Test Studio", handle="@teststudio"),
    )

    assets = [probe_media_asset(a) for a in scan_footage_folder(project.project_id, footage)]
    updated_assets = []
    all_scenes = []
    all_audio = []
    for asset in assets:
        proxy = ensure_proxy_video(asset, settings)
        asset = asset.model_copy(update={"proxy_path": str(proxy) if proxy else None})
        updated_assets.append(asset)
        spans = detect_scenes(asset)
        all_scenes.extend(analyze_visual_scenes(asset, spans))
        wav = extract_audio_wav(asset, settings)
        if wav:
            all_audio.append(analyze_wav_acoustics(asset.asset_id, wav))

    registry = GenreRegistry.load_from_directory(Path("config/genres"))
    genre_pred = classify_project_genres(registry, updated_assets, all_scenes, all_audio)
    units = detect_narrative_units(updated_assets, all_scenes, all_audio)
    weights = ScoringWeights.load_from_yaml(Path("config/scoring_defaults.yaml"))
    candidates = score_narrative_candidates(units, all_scenes, all_audio, weights)
    feasibility = estimate_reel_feasibility(candidates, requested_reels=1)
    drafts = build_reel_drafts(project.project_id, candidates, feasibility, project.platforms)
    assert len(drafts) == 1

    plan = build_edit_decision_plan(
        project=project,
        genre_prediction=genre_pred,
        registry=registry,
        draft=drafts[0],
        assets=updated_assets,
        scenes=all_scenes,
        audio_analyses=all_audio,
    )

    hw = probe_hardware(settings)
    render_res = render_reel(
        plan=plan,
        assets=updated_assets,
        settings=settings,
        encoder=hw.selected_video_encoder,
    )
    assert render_res.video_path.exists()
    assert render_res.thumbnail_path.exists()

    # Probe rendered file to guarantee 1080x1920 vertical format
    probed_out = probe_media_asset(
        updated_assets[0].model_copy(update={"source_path": str(render_res.video_path)})
    )
    assert probed_out.width == 1080
    assert probed_out.height == 1920
    assert probed_out.has_audio is True

    qc = run_quality_control(
        plan=plan,
        all_plans=[plan],
        assets=updated_assets,
        render_result=render_res,
        allow_clip_reuse=False,
    )
    assert qc.passed is True, f"QC failed unexpectedly: {[c for c in qc.checks if not c.passed]}"
    assert len(qc.checks) == 12

    report_json, report_md = write_project_report(
        project=project,
        assets=updated_assets,
        genre_prediction=genre_pred,
        feasibility=feasibility,
        plans=[plan],
        qc_reports=[qc],
        settings=settings,
    )
    assert report_json.exists() and report_md.exists()


@pytest.mark.integration
def test_qc_catches_intentionally_injected_black_frame_defect(tmp_path: Path) -> None:
    footage = tmp_path / "defect_footage"
    ws = tmp_path / "ws_defect"
    settings = AppSettings(workspace_root=ws)
    settings.ensure_runtime_dirs()

    black_clip = create_test_video(
        footage / "black_defect.mp4",
        duration_sec=2.5,
        width=640,
        height=360,
        visual_mode="black",
        audio_mode="silence",
    )
    asset = probe_media_asset(scan_footage_folder("p_def", footage)[0])
    assert black_clip.exists()

    plan = EditDecisionPlan(
        reel_id="reel_defect",
        project_id="p_def",
        title="Defect Reel",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=2.5,
        genre="mixed",
        style_preset="balanced",
        hook_rationale="Defect test",
        timeline_segments=[
            TimelineSegmentPlan(
                asset_id=asset.asset_id,
                source_in=0.0,
                source_out=2.5,
                transition_in=TransitionType.HARD_CUT,
                rationale="Intentional defect test",
            )
        ],
        captions=CaptionSpec(enabled=False),
    )

    render_res = render_reel(plan=plan, assets=[asset], settings=settings, encoder="libx264")
    qc = run_quality_control(
        plan=plan,
        all_plans=[plan],
        assets=[asset],
        render_result=render_res,
        allow_clip_reuse=False,
    )
    assert qc.passed is False
    failed_names = {c.name for c in qc.checks if not c.passed}
    assert "black_frames" in failed_names
    assert "silence_and_clipping" in failed_names
