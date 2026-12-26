"""Unit tests for V2 beat-synced Creative Director, viral formats, and dialogue guard."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.models.analysis import (
    CandidateMoment,
    ClipSpanRef,
    GenrePrediction,
    NarrativeUnit,
    ScoreBreakdown,
)
from app.models.common import CameraMotionType, GraphicsIntensity, PlatformTarget, StoryRole
from app.models.media import (
    AcousticEvent,
    AudioAnalysis,
    MediaAsset,
    MediaType,
    SceneSegment,
    TranscriptSegment,
)
from app.models.plan import SoundDesignSpec
from app.models.project import BrandConfig, ProjectResponse
from engine.creative_director.director import build_edit_decision_plan
from engine.genre_detection.registry import GenreRegistry
from engine.music_intelligence import (
    AudioSegmentInfo,
    AudioSegmentKind,
    MusicCandidate,
    MusicMood,
    MusicTrackAnalysis,
)
from engine.reel_planner.planner import ReelPlanDraft


def _action_draft_and_media() -> tuple[
    ProjectResponse,
    GenrePrediction,
    GenreRegistry,
    ReelPlanDraft,
    list[MediaAsset],
    list[SceneSegment],
    list[AudioAnalysis],
]:
    project = ProjectResponse(
        project_id="proj_v2",
        name="Track Day Shorts",
        source_folder="D:/footage",
        requested_reels=1,
        platforms=[PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS],
        graphics_intensity=GraphicsIntensity.DYNAMIC,
        brand=BrandConfig(creator_name="Apex", handle="@apex"),
    )
    registry = GenreRegistry.load_from_directory(Path("config/genres"))
    genre_pred = GenrePrediction(scores={"sports": 0.9}, primary_genre="sports")
    assets = [
        MediaAsset(
            asset_id="a1",
            project_id="proj_v2",
            source_path="D:/footage/a1.mp4",
            filename="a1.mp4",
            sha256_prefix="h1",
            file_size_bytes=5000,
            media_type=MediaType.VIDEO,
            duration_sec=14.0,
            width=1920,
            height=1080,
            fps=30.0,
            has_audio=True,
        )
    ]
    scenes = [
        SceneSegment(
            scene_id="s1",
            asset_id="a1",
            start_sec=0.0,
            end_sec=4.2,
            motion_score=0.75,
            camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
        ),
        SceneSegment(
            scene_id="s2",
            asset_id="a1",
            start_sec=4.2,
            end_sec=9.0,
            motion_score=0.92,
            camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
        ),
    ]
    cands = [
        CandidateMoment(
            candidate_id="c1",
            narrative_unit=NarrativeUnit(
                unit_id="u1",
                title="Sprint Build-up",
                story_role=StoryRole.HOOK,
                chronology_group="g1",
                chronology_order=0,
                clip_spans=[ClipSpanRef(asset_id="a1", scene_id="s1", start_sec=0.0, end_sec=4.2)],
            ),
            score=ScoreBreakdown(
                storytelling_potential=0.82,
                visual_interest=0.85,
                audio_quality=0.8,
                emotional_impact=0.78,
                hook_potential=0.90,
                editing_suitability=0.85,
                composite_score=0.84,
            ),
            estimated_duration_sec=4.2,
        ),
        CandidateMoment(
            candidate_id="c2",
            narrative_unit=NarrativeUnit(
                unit_id="u2",
                title="Final Finish Kick",
                story_role=StoryRole.CLIMAX,
                chronology_group="g1",
                chronology_order=1,
                clip_spans=[ClipSpanRef(asset_id="a1", scene_id="s2", start_sec=4.2, end_sec=8.4)],
            ),
            score=ScoreBreakdown(
                storytelling_potential=0.88,
                visual_interest=0.92,
                audio_quality=0.82,
                emotional_impact=0.92,
                hook_potential=0.86,
                editing_suitability=0.88,
                composite_score=0.89,
            ),
            estimated_duration_sec=4.2,
        ),
    ]
    draft = ReelPlanDraft(
        reel_id="reel_v2_01",
        reel_index=1,
        title="Track Day Finish",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=10.0,
        candidates=cands,
    )
    audio = [
        AudioAnalysis(
            asset_id="a1",
            acoustic_events=[
                AcousticEvent(event_type="high_energy", start_sec=0.0, end_sec=8.5, confidence=0.85)
            ],
            bpm_estimate=130.0,
            beat_timestamps=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0],
            audio_quality_score=0.85,
        )
    ]
    return project, genre_pred, registry, draft, assets, scenes, audio


def test_sound_design_spec_rejects_unverified_licensed_mix() -> None:
    with pytest.raises(ValidationError, match="music_license_verified"):
        SoundDesignSpec(
            music_output_mode="licensed_music_mix",
            music_track_path="D:/music/song.wav",
            music_license_verified=False,
        )


def test_beat_synced_creative_director_produces_v2_brief_and_drop_sync() -> None:
    project, genre_pred, registry, draft, assets, scenes, audio = _action_draft_and_media()

    # Provide a verified user track with explicit beats and drop at 4.0s
    track_analysis = MusicTrackAnalysis(
        track_id="trk_drop",
        title="Stadium Drive",
        duration_sec=12.0,
        bpm_estimate=128.0,
        beat_timestamps=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0],
        downbeat_timestamps=[0.5, 2.5, 4.0, 6.0],
        avg_energy=0.84,
        mood_scores={MusicMood.ENERGETIC: 0.92, MusicMood.MOTIVATIONAL: 0.85},
        primary_mood=MusicMood.ENERGETIC,
        secondary_mood=MusicMood.MOTIVATIONAL,
        segments=[
            AudioSegmentInfo(
                segment_type=AudioSegmentKind.BUILD_UP,
                start_sec=1.5,
                end_sec=4.0,
                confidence=0.85,
            ),
            AudioSegmentInfo(
                segment_type=AudioSegmentKind.DROP,
                start_sec=4.0,
                end_sec=4.75,
                confidence=0.9,
            ),
        ],
        drop_timestamps=[4.0],
        climax_window=(4.0, 8.0),
        speech_friendliness=0.62,
    )
    music_cand = MusicCandidate(
        candidate_id="usr_stadium",
        title="Stadium Drive",
        artist="Local Creator Stem",
        source_type="user_uploaded",
        genre_tags=["sports", "motovlogging"],
        target_mood=MusicMood.ENERGETIC,
        secondary_mood=MusicMood.MOTIVATIONAL,
        bpm=128.0,
        bpm_range=(116, 140),
        energy_level=0.84,
        analysis=track_analysis,
        track_path="D:/fake/stadium.wav",
        license_status="user_verified",
        license_verified=True,
        licensing_notes="Owned stem",
        embed_allowed=True,
    )

    plan = build_edit_decision_plan(
        project=project,
        genre_prediction=genre_pred,
        registry=registry,
        draft=draft,
        assets=assets,
        scenes=scenes,
        audio_analyses=audio,
        music_candidates=[music_cand],
    )

    assert plan.pacing_bpm_sync is True
    assert plan.sound_design.music_output_mode == "licensed_music_mix"
    assert plan.creative_direction is not None
    cd = plan.creative_direction
    assert cd.detected_mood == "energetic"
    assert cd.story_format == "hook_payoff"
    assert cd.cover_thumbnail_concept
    assert cd.emotional_arc_summary
    assert len(cd.beat_sync_decisions) >= 1
    decision_types = {d.decision_type for d in cd.beat_sync_decisions}
    assert decision_types & {"beat_cut", "drop_transition", "slow_mo_emphasis", "build_up_ramp"}
    # Ensure either slow-mo, speed ramp, or freeze emphasis applied on non-dialogue sports segments
    assert any(
        s.speed != 1.0 or s.freeze_at_end_sec > 0.0 for s in plan.timeline_segments
    )


def test_dialogue_guard_protects_podcast_speech_from_mid_sentence_cuts() -> None:
    project, _genre_pred, registry, draft, assets, scenes, _ = _action_draft_and_media()
    podcast_genre = GenrePrediction(
        scores={"podcast_interview": 0.92},
        primary_genre="podcast_interview",
    )
    speech_audio = [
        AudioAnalysis(
            asset_id="a1",
            transcript_segments=[
                TranscriptSegment(
                    start_sec=0.4,
                    end_sec=8.3,
                    text=(
                        "We deliberately leave breathing room before delivering "
                        "the key takeaway cleanly."
                    ),
                )
            ],
            acoustic_events=[
                AcousticEvent(event_type="speech", start_sec=0.4, end_sec=8.3, confidence=0.95)
            ],
            bpm_estimate=118.0,
            beat_timestamps=[1.0, 2.0, 3.0, 3.8, 4.1, 5.0, 6.0, 7.0, 8.0],
            audio_quality_score=0.92,
        )
    ]

    plan = build_edit_decision_plan(
        project=project,
        genre_prediction=podcast_genre,
        registry=registry,
        draft=draft,
        assets=assets,
        scenes=[sc.model_copy(update={"motion_score": 0.15}) for sc in scenes],
        audio_analyses=speech_audio,
    )

    assert plan.creative_direction is not None
    assert plan.sound_design.music_output_mode == "clean_export"
    assert plan.sound_design.preserve_original_audio is True
    # Dialogue guard prevents aggressive speedup/slowdown over spoken dialogue
    assert all(0.92 <= s.speed <= 1.08 for s in plan.timeline_segments)
    assert all(s.freeze_at_end_sec == 0.0 for s in plan.timeline_segments)
    assert any(d.dialogue_guarded for d in plan.creative_direction.beat_sync_decisions)
