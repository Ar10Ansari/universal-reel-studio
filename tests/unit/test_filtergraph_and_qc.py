"""Unit tests for FFmpeg filtergraph builder and QC geometry/cross-reel checks."""

from __future__ import annotations

from pathlib import Path

from app.models.common import PlatformTarget
from app.models.media import MediaAsset, MediaType
from app.models.plan import (
    CaptionLine,
    CaptionSpec,
    EditDecisionPlan,
    TimelineSegmentPlan,
    TransitionType,
)
from engine.quality_control.checks import check_cross_reel_duplication, check_plan_safe_zones
from engine.rendering.filtergraph import build_ffmpeg_filtergraph


def test_filtergraph_handles_silent_and_audio_clips_safely(tmp_path: Path) -> None:
    a1 = MediaAsset(
        asset_id="a1",
        project_id="p1",
        source_path="D:/in/clip1.mp4",
        filename="clip1.mp4",
        sha256_prefix="h1",
        file_size_bytes=100,
        media_type=MediaType.VIDEO,
        duration_sec=5.0,
        width=1280,
        height=720,
        fps=30.0,
        has_audio=True,
    )
    a2 = MediaAsset(
        asset_id="a2",
        project_id="p1",
        source_path="D:/in/clip2.mp4",
        filename="clip2.mp4",
        sha256_prefix="h2",
        file_size_bytes=100,
        media_type=MediaType.VIDEO,
        duration_sec=5.0,
        width=1280,
        height=720,
        fps=30.0,
        has_audio=False,
    )
    plan = EditDecisionPlan(
        reel_id="r1",
        project_id="p1",
        title="Test Reel",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=6.0,
        genre="travel",
        style_preset="travel_montage",
        color_grade="vibrant_clean",
        hook_text="Mountain pass",
        hook_rationale="Opens on scenery",
        timeline_segments=[
            TimelineSegmentPlan(
                asset_id="a1",
                source_in=0.0,
                source_out=3.0,
                transition_in=TransitionType.HARD_CUT,
                rationale="Clip 1",
            ),
            TimelineSegmentPlan(
                asset_id="a2",
                source_in=0.0,
                source_out=3.0,
                transition_in=TransitionType.CROSS_DISSOLVE,
                rationale="Clip 2 silent b-roll",
            ),
        ],
        captions=CaptionSpec(
            enabled=True,
            lines=[CaptionLine(start_sec=0.2, end_sec=2.0, text="On the ridge")],
        ),
    )

    ass_path = tmp_path / "r1.ass"
    ass_path.write_text("[Script Info]\n", encoding="utf-8")

    spec = build_ffmpeg_filtergraph(
        plan=plan,
        asset_map={"a1": a1, "a2": a2},
        overlay_placements=[],
        ass_path=ass_path,
        sfx_paths={},
    )
    assert len(spec.input_args) >= 4
    assert "anullsrc" in spec.filter_script
    assert "crop=1080:1920" in spec.filter_script
    assert "alimiter" in spec.filter_script


def test_cross_reel_duplication_and_safe_zone_checks() -> None:
    p1 = EditDecisionPlan(
        reel_id="r1",
        project_id="p1",
        title="R1",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=4.0,
        genre="vlog",
        style_preset="flow",
        hook_rationale="hook",
        timeline_segments=[
            TimelineSegmentPlan(asset_id="a1", source_in=0.0, source_out=4.0, rationale="seg")
        ],
    )
    p2 = p1.model_copy(update={"reel_id": "r2", "title": "R2"})

    dup_res = check_cross_reel_duplication(p1, [p1, p2], allow_clip_reuse=False)
    assert dup_res.passed is False

    safe_res = check_plan_safe_zones(p1, [])
    assert safe_res.passed is True
