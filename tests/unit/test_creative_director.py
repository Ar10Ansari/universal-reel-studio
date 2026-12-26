"""Unit tests for deterministic AI Creative Director and optional Gemini adapter."""

from __future__ import annotations

from pathlib import Path

from app.config.settings import AppSettings
from app.models.analysis import (
    CandidateMoment,
    ClipSpanRef,
    FeasibilityReport,
    GenrePrediction,
    NarrativeUnit,
    ScoreBreakdown,
)
from app.models.common import GraphicsIntensity, PlatformTarget, StoryRole
from app.models.media import (
    AudioAnalysis,
    AudioWord,
    MediaAsset,
    MediaType,
    SceneSegment,
    TranscriptSegment,
)
from app.models.plan import GraphicType, RevisionRequest
from app.models.project import BrandConfig, ProjectResponse
from engine.creative_director.director import build_edit_decision_plan, revise_edit_decision_plan
from engine.creative_director.gemini_adapter import GeminiCreativeAdapter
from engine.genre_detection.registry import GenreRegistry
from engine.reel_planner.planner import ReelPlanDraft


def _sample_inputs() -> tuple[
    ProjectResponse,
    GenrePrediction,
    GenreRegistry,
    ReelPlanDraft,
    list[MediaAsset],
    list[SceneSegment],
    list[AudioAnalysis],
]:
    project = ProjectResponse(
        project_id="proj_cd",
        name="Canyon Ride",
        source_folder="D:/footage",
        requested_reels=1,
        platforms=[PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS],
        graphics_intensity=GraphicsIntensity.BALANCED,
        verified_location="Nandi Hills",
        verified_stats={},
        brand=BrandConfig(creator_name="Rider", handle="@rider"),
    )
    registry = GenreRegistry.load_from_directory(Path("config/genres"))
    genre_pred = GenrePrediction(
        scores={"motovlogging": 0.85},
        primary_genre="motovlogging",
    )
    asset = MediaAsset(
        asset_id="a1",
        project_id="proj_cd",
        source_path="D:/footage/ride.mp4",
        filename="ride.mp4",
        sha256_prefix="hash1",
        file_size_bytes=5000,
        media_type=MediaType.VIDEO,
        duration_sec=14.0,
        width=1920,
        height=1080,
        fps=30.0,
        has_audio=True,
    )
    scene = SceneSegment(
        scene_id="s1",
        asset_id="a1",
        start_sec=0.0,
        end_sec=12.0,
        sharpness_score=0.8,
        exposure_score=0.8,
        motion_score=0.5,
        subject_center_x=0.62,
        subject_center_y=0.45,
        perceptual_hash="abcd1234abcd1234",
    )
    audio = AudioAnalysis(
        asset_id="a1",
        transcript_segments=[
            TranscriptSegment(
                start_sec=0.5,
                end_sec=4.0,
                text="Wait until you hear this downshift on the corner",
                words=[
                    AudioWord(word="Wait", start_sec=0.5, end_sec=0.8),
                    AudioWord(word="downshift", start_sec=2.1, end_sec=2.7),
                ],
            )
        ],
        bpm_estimate=128.0,
        beat_timestamps=[0.5, 1.0, 1.5, 2.0, 2.5],
        audio_quality_score=0.85,
    )
    cand = CandidateMoment(
        candidate_id="c1",
        narrative_unit=NarrativeUnit(
            unit_id="u1",
            title="Canyon Hook",
            story_role=StoryRole.HOOK,
            chronology_group="g1",
            chronology_order=0,
            clip_spans=[ClipSpanRef(asset_id="a1", scene_id="s1", start_sec=0.0, end_sec=12.0)],
            transcript_summary="Wait until you hear this downshift on the corner",
            duplicate_group_id="d1",
        ),
        score=ScoreBreakdown(
            storytelling_potential=0.85,
            visual_interest=0.8,
            audio_quality=0.85,
            emotional_impact=0.8,
            hook_potential=0.9,
            editing_suitability=0.8,
            composite_score=0.84,
        ),
        estimated_duration_sec=12.0,
        usable_for_reel=True,
    )
    feasibility = FeasibilityReport(
        requested_reels=1,
        recommended_reels=1,
        feasibility_status="full",
        total_source_duration_sec=14.0,
        usable_duration_sec=12.0,
        distinct_story_count=1,
    )
    _ = feasibility
    draft = ReelPlanDraft(
        reel_id="reel_01",
        reel_index=1,
        title="Reel 1: Canyon Hook",
        candidates=[cand],
        target_duration_sec=12.0,
        platform_targets=project.platforms,
    )
    return project, genre_pred, registry, draft, [asset], [scene], [audio]


def test_creative_director_builds_valid_plan_and_enforces_verified_overlays() -> None:
    project, genre_pred, registry, draft, assets, scenes, audios = _sample_inputs()
    plan = build_edit_decision_plan(
        project=project,
        genre_prediction=genre_pred,
        registry=registry,
        draft=draft,
        assets=assets,
        scenes=scenes,
        audio_analyses=audios,
    )

    assert plan.export_width == 1080
    assert plan.export_height == 1920
    assert plan.genre == "motovlogging"
    assert len(plan.timeline_segments) == 1
    assert plan.timeline_segments[0].crop_center_x == 0.62
    assert len(plan.captions.lines) >= 1
    assert plan.sound_design.music_recommendation is not None
    assert plan.sound_design.music_recommendation.embed_unlicensed_audio is False

    # Location card allowed because verified_location was supplied
    loc_cards = [g for g in plan.graphics if g.graphic_type == GraphicType.LOCATION_CARD]
    assert len(loc_cards) == 1
    assert loc_cards[0].verified_data is True

    # Scoreboard MUST NOT be fabricated when verified_stats is empty
    scoreboards = [g for g in plan.graphics if g.graphic_type == GraphicType.SCOREBOARD]
    assert len(scoreboards) == 0

    # Revision adjusts plan cleanly
    revised = revise_edit_decision_plan(
        plan,
        RevisionRequest(
            feedback_text="Make it slower and minimal graphics",
            pacing_delta="slower",
            graphics_intensity="minimal",
        ),
    )
    assert revised.revision == 2
    assert revised.timeline_segments[0].speed < 1.0


def test_gemini_adapter_refuses_external_call_without_consent_or_key(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = AppSettings(workspace_root=tmp_path)
    adapter = GeminiCreativeAdapter(settings)

    project, genre_pred, registry, draft, assets, scenes, audios = _sample_inputs()
    plan = build_edit_decision_plan(
        project=project,
        genre_prediction=genre_pred,
        registry=registry,
        draft=draft,
        assets=assets,
        scenes=scenes,
        audio_analyses=audios,
    )

    # allow_external_ai is False -> adapter must remain off
    out_plan, used = adapter.maybe_refine_plan(project, plan, transcripts=["test"])
    assert used is False
    assert out_plan == plan

    # Even if allow_external_ai=True, missing GEMINI_API_KEY skips safely without error
    consented = project.model_copy(update={"allow_external_ai": True})
    out_plan2, used2 = adapter.maybe_refine_plan(consented, plan, transcripts=["test"])
    assert used2 is False
    assert out_plan2 == plan


def test_director_filters_noisy_transcripts_and_raw_iso6709_gps() -> None:
    project, genre_pred, registry, draft, assets, scenes, _audios = _sample_inputs()
    noisy_project = project.model_copy(update={"verified_location": None})
    noisy_asset = assets[0].model_copy(
        update={"metadata_tags": {"com.apple.quicktime.location.ISO6709": "+28.6974+077.1477/"}}
    )
    noisy_audio = AudioAnalysis(
        asset_id="a1",
        transcript_segments=[
            TranscriptSegment(
                start_sec=0.5,
                end_sec=3.0,
                text="Start, start, start, start",
                words=[
                    AudioWord(word="Start,", start_sec=0.5, end_sec=0.8, probability=0.35),
                    AudioWord(word="start,", start_sec=0.9, end_sec=1.2, probability=0.35),
                    AudioWord(word="start,", start_sec=1.3, end_sec=1.6, probability=0.35),
                    AudioWord(word="start", start_sec=1.7, end_sec=2.0, probability=0.35),
                ],
            )
        ],
        audio_quality_score=0.4,
    )
    plan = build_edit_decision_plan(
        project=noisy_project,
        genre_prediction=genre_pred,
        registry=registry,
        draft=draft,
        assets=[noisy_asset],
        scenes=scenes,
        audio_analyses=[noisy_audio],
    )
    assert len(plan.captions.lines) == 0
    assert "Start, start" not in plan.hook_text
    assert all(g.graphic_type != GraphicType.LOCATION_CARD for g in plan.graphics)


def _untitled_sports_plan(intensity: GraphicsIntensity = GraphicsIntensity.BALANCED):  # type: ignore[no-untyped-def]
    project, _genre, registry, draft, assets, scenes, _audios = _sample_inputs()
    untitled = project.model_copy(
        update={"name": "CLI Project", "verified_location": None, "graphics_intensity": intensity}
    )
    # Two clips shot hours apart: the case that used to be labelled "Dusk to Floodlights".
    clips = [
        assets[0].model_copy(update={"metadata_tags": {"creation_time": "2026-05-01T17:10:00Z"}}),
        assets[0].model_copy(
            update={
                "asset_id": "a2",
                "metadata_tags": {"creation_time": "2026-05-01T20:40:00Z"},
            }
        ),
    ]
    silent = AudioAnalysis(asset_id="a1", transcript_segments=[], audio_quality_score=0.4)
    return build_edit_decision_plan(
        project=untitled,
        genre_prediction=GenrePrediction(scores={"sports": 0.9}, primary_genre="sports"),
        registry=registry,
        draft=draft,
        assets=clips,
        scenes=scenes,
        audio_analyses=[silent],
    )


def test_director_never_invents_a_title_for_untitled_footage() -> None:
    plan = _untitled_sports_plan()
    assert plan.hook_text == ""
    assert all(g.graphic_type != GraphicType.KINETIC_TITLE for g in plan.graphics)
    shown = " ".join(f"{g.title} {g.subtitle or ''}" for g in plan.graphics).lower()
    for invented in ("floodlights", "day to night", "session"):
        assert invented not in shown
    assert plan.title  # the plan itself still has a readable working title


def test_director_uses_the_project_name_when_the_user_gave_one() -> None:
    project, genre_pred, registry, draft, assets, scenes, _audios = _sample_inputs()
    silent = AudioAnalysis(asset_id="a1", transcript_segments=[], audio_quality_score=0.4)
    plan = build_edit_decision_plan(
        project=project,
        genre_prediction=genre_pred,
        registry=registry,
        draft=draft,
        assets=assets,
        scenes=scenes,
        audio_analyses=[silent],
    )
    assert plan.hook_text == "Canyon Ride"


def test_styled_transitions_are_an_accent_and_hard_cuts_the_default() -> None:
    from types import SimpleNamespace

    from app.models.plan import TransitionType
    from engine.creative_director.director import _choose_transition

    preset = SimpleNamespace(preferred_transitions=["whip_pan", "flash_cut"])
    picks = [
        _choose_transition(preset, idx, GraphicsIntensity.BALANCED)  # type: ignore[arg-type]
        for idx in range(12)
    ]
    assert picks[0] == TransitionType.HARD_CUT
    styled = [i for i, t in enumerate(picks) if t != TransitionType.HARD_CUT]
    assert styled == [4, 8]
    assert picks[4] != picks[8]  # the accents still rotate through the preset's choices
    minimal = [
        _choose_transition(preset, idx, GraphicsIntensity.MINIMAL)  # type: ignore[arg-type]
        for idx in range(12)
    ]
    assert set(minimal) == {TransitionType.HARD_CUT}
