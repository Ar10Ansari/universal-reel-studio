"""Unit tests for configurable clip scoring and weight calibration."""

from __future__ import annotations

from pathlib import Path

from app.models.analysis import ClipSpanRef, NarrativeUnit
from app.models.common import CameraMotionType, StoryRole
from app.models.media import AudioAnalysis, SceneSegment
from engine.clip_selection.scorer import ScoringWeights, score_narrative_candidates


def test_scorer_excludes_black_or_frozen_and_applies_custom_weights(tmp_path: Path) -> None:
    _ = tmp_path
    weights = ScoringWeights.load_from_yaml(Path("config/scoring_defaults.yaml"))
    assert abs(sum(weights.normalized().values()) - 1.0) < 1e-6

    good_scene = SceneSegment(
        scene_id="s_good",
        asset_id="a1",
        start_sec=0.0,
        end_sec=6.0,
        sharpness_score=0.85,
        exposure_score=0.8,
        motion_score=0.45,
        camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
        has_face=True,
        perceptual_hash="aaaa000011112222",
    )
    bad_scene = SceneSegment(
        scene_id="s_black",
        asset_id="a1",
        start_sec=6.0,
        end_sec=10.0,
        sharpness_score=0.0,
        exposure_score=0.0,
        motion_score=0.0,
        is_black_or_blank=True,
        perceptual_hash="0000000000000000",
    )
    units = [
        NarrativeUnit(
            unit_id="u1",
            title="Strong hook",
            story_role=StoryRole.HOOK,
            chronology_group="g1",
            chronology_order=0,
            clip_spans=[ClipSpanRef(asset_id="a1", scene_id="s_good", start_sec=0.0, end_sec=6.0)],
            transcript_summary="Wait until you see what happens next!",
            duplicate_group_id="dup1",
            emotional_peaks=[2.0],
        ),
        NarrativeUnit(
            unit_id="u2",
            title="Dead frame",
            story_role=StoryRole.CONTEXT,
            chronology_group="g1",
            chronology_order=1,
            clip_spans=[
                ClipSpanRef(asset_id="a1", scene_id="s_black", start_sec=6.0, end_sec=10.0)
            ],
            duplicate_group_id="dup2",
        ),
    ]
    audio = [AudioAnalysis(asset_id="a1", audio_quality_score=0.82)]

    candidates = score_narrative_candidates(units, [good_scene, bad_scene], audio, weights)
    by_id = {c.narrative_unit.unit_id: c for c in candidates}
    assert by_id["u1"].usable_for_reel is True
    assert by_id["u1"].score.composite_score > 0.55
    assert by_id["u2"].usable_for_reel is False
    assert by_id["u2"].exclusion_reason is not None
