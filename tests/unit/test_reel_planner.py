"""Unit tests for Reel feasibility estimation and non-overlapping planning."""

from __future__ import annotations

from app.models.analysis import (
    CandidateMoment,
    ClipSpanRef,
    NarrativeUnit,
    ScoreBreakdown,
)
from app.models.common import PlatformTarget, StoryRole
from engine.reel_planner.feasibility import estimate_reel_feasibility
from engine.reel_planner.planner import build_reel_drafts


def _make_candidate(
    idx: int,
    dur: float,
    score: float,
    dup_group: str,
    role: StoryRole = StoryRole.DEVELOPMENT,
) -> CandidateMoment:
    return CandidateMoment(
        candidate_id=f"cand_{idx}",
        narrative_unit=NarrativeUnit(
            unit_id=f"u_{idx}",
            title=f"Moment {idx}",
            story_role=role,
            chronology_group="g1",
            chronology_order=idx,
            requires_chronology=True,
            clip_spans=[
                ClipSpanRef(
                    asset_id=f"a_{idx}",
                    scene_id=f"s_{idx}",
                    start_sec=0.0,
                    end_sec=dur,
                    chronology_timestamp=float(idx * 100),
                )
            ],
            duplicate_group_id=dup_group,
        ),
        score=ScoreBreakdown(
            storytelling_potential=score,
            visual_interest=score,
            audio_quality=score,
            emotional_impact=score,
            hook_potential=score,
            editing_suitability=score,
            composite_score=score,
        ),
        estimated_duration_sec=dur,
        usable_for_reel=True,
    )


def test_feasibility_recommends_three_instead_of_five_when_footage_is_limited() -> None:
    # 3 distinct usable clips + 2 duplicate retakes
    candidates = [
        _make_candidate(1, 14.0, 0.85, "dup_1", StoryRole.HOOK),
        _make_candidate(2, 13.0, 0.82, "dup_2", StoryRole.CLIMAX),
        _make_candidate(3, 12.0, 0.78, "dup_3", StoryRole.PAYOFF),
        _make_candidate(4, 13.0, 0.70, "dup_2", StoryRole.CLIMAX),  # duplicate retake
        _make_candidate(5, 12.0, 0.65, "dup_3", StoryRole.PAYOFF),  # duplicate retake
    ]

    report = estimate_reel_feasibility(candidates, requested_reels=5)
    assert report.requested_reels == 5
    assert report.recommended_reels == 3
    assert report.feasibility_status == "reduced"
    assert report.duplicate_clusters_merged == 2
    assert any("3" in r for r in report.reasons)


def test_planner_generates_distinct_non_overlapping_drafts_preserving_chronology() -> None:
    candidates = [
        _make_candidate(1, 9.0, 0.88, "dup_1", StoryRole.HOOK),
        _make_candidate(2, 8.0, 0.84, "dup_2", StoryRole.DEVELOPMENT),
        _make_candidate(3, 10.0, 0.81, "dup_3", StoryRole.CLIMAX),
        _make_candidate(4, 11.0, 0.79, "dup_4", StoryRole.PAYOFF),
        _make_candidate(5, 9.0, 0.76, "dup_5", StoryRole.HOOK),
        _make_candidate(6, 9.0, 0.74, "dup_6", StoryRole.PAYOFF),
    ]
    report = estimate_reel_feasibility(candidates, requested_reels=3)
    drafts = build_reel_drafts(
        project_id="proj_1",
        candidates=candidates,
        feasibility=report,
        platforms=[PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS],
    )
    assert len(drafts) == report.recommended_reels

    used_scenes: set[str] = set()
    for draft in drafts:
        orders = [c.narrative_unit.chronology_order for c in draft.candidates]
        assert orders == sorted(orders)  # Chronological order preserved
        for c in draft.candidates:
            sid = c.narrative_unit.clip_spans[0].scene_id
            assert sid not in used_scenes
            used_scenes.add(sid)


def test_single_reel_curated_planner_excludes_obstructed_and_diversifies_scales() -> None:
    from app.models.media import SceneSegment

    cands = [
        _make_candidate(1, 5.0, 0.90, "dup_1", StoryRole.HOOK),
        _make_candidate(2, 5.0, 0.85, "dup_2", StoryRole.DEVELOPMENT),
        _make_candidate(3, 5.0, 0.80, "dup_3", StoryRole.CLIMAX),
        _make_candidate(4, 5.0, 0.78, "dup_4", StoryRole.PAYOFF),
    ]
    scenes = [
        SceneSegment(
            scene_id="s_1",
            asset_id="a_1",
            start_sec=0.0,
            end_sec=5.0,
            shot_scale="wide",
            is_obstructed=True,  # Must be skipped!
            obstruction_ratio=0.80,
        ),
        SceneSegment(
            scene_id="s_2",
            asset_id="a_2",
            start_sec=0.0,
            end_sec=5.0,
            shot_scale="wide",
            sharpness_score=0.8,
        ),
        SceneSegment(
            scene_id="s_3",
            asset_id="a_3",
            start_sec=0.0,
            end_sec=5.0,
            shot_scale="close_up",
            sharpness_score=0.85,
        ),
        SceneSegment(
            scene_id="s_4",
            asset_id="a_4",
            start_sec=0.0,
            end_sec=5.0,
            shot_scale="detail",
            sharpness_score=0.82,
        ),
    ]
    report = estimate_reel_feasibility(cands, requested_reels=1)
    drafts = build_reel_drafts(
        project_id="proj_single",
        candidates=cands,
        feasibility=report,
        platforms=[PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS],
        target_count=1,
        scenes=scenes,
    )
    assert len(drafts) == 1
    chosen_ids = {c.narrative_unit.clip_spans[0].scene_id for c in drafts[0].candidates}
    assert "s_1" not in chosen_ids
    assert chosen_ids >= {"s_2", "s_3"}
