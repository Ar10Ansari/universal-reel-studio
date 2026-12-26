"""Unit tests for narrative segmentation, chronology preservation, and duplicate clustering."""

from __future__ import annotations

from pathlib import Path

from app.models.common import CameraMotionType, StoryRole
from app.models.media import (
    AcousticEvent,
    AudioAnalysis,
    MediaAsset,
    MediaType,
    SceneSegment,
    TranscriptSegment,
)
from engine.narrative.detector import detect_narrative_units


def test_narrative_preserves_chronology_and_clusters_duplicates(tmp_path: Path) -> None:
    assets = [
        MediaAsset(
            asset_id="a1",
            project_id="p1",
            source_path=str(tmp_path / "01_setup.mp4"),
            filename="01_setup.mp4",
            sha256_prefix="h1",
            file_size_bytes=500,
            media_type=MediaType.VIDEO,
            duration_sec=10.0,
            metadata_tags={"creation_time": "2026-10-01T10:00:00Z"},
        ),
        MediaAsset(
            asset_id="a2",
            project_id="p1",
            source_path=str(tmp_path / "02_climax.mp4"),
            filename="02_climax.mp4",
            sha256_prefix="h2",
            file_size_bytes=500,
            media_type=MediaType.VIDEO,
            duration_sec=10.0,
            metadata_tags={"creation_time": "2026-10-01T10:05:00Z"},
        ),
        MediaAsset(
            asset_id="a3",
            project_id="p1",
            source_path=str(tmp_path / "03_climax_retake.mp4"),
            filename="03_climax_retake.mp4",
            sha256_prefix="h3",
            file_size_bytes=500,
            media_type=MediaType.VIDEO,
            duration_sec=10.0,
            metadata_tags={"creation_time": "2026-10-01T10:06:00Z"},
        ),
    ]

    scenes = [
        SceneSegment(
            scene_id="s1",
            asset_id="a1",
            start_sec=0.0,
            end_sec=9.0,
            sharpness_score=0.7,
            exposure_score=0.8,
            motion_score=0.2,
            camera_motion_type=CameraMotionType.SMOOTH_PAN,
            perceptual_hash="00000000000000ff",
        ),
        SceneSegment(
            scene_id="s2",
            asset_id="a2",
            start_sec=0.0,
            end_sec=9.0,
            sharpness_score=0.8,
            exposure_score=0.85,
            motion_score=0.75,
            camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
            perceptual_hash="ffffffff00000000",
        ),
        SceneSegment(
            scene_id="s3",
            asset_id="a3",
            start_sec=0.0,
            end_sec=9.0,
            sharpness_score=0.78,
            exposure_score=0.82,
            motion_score=0.7,
            camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
            # Near-identical hash (1 bit difference) + overlapping transcript
            perceptual_hash="ffffffff00000001",
        ),
    ]

    audios = [
        AudioAnalysis(
            asset_id="a1",
            transcript_segments=[
                TranscriptSegment(
                    start_sec=0.2,
                    end_sec=4.0,
                    text="Wait until you see what happened at the summit today.",
                )
            ],
            acoustic_events=[
                AcousticEvent(event_type="speech", start_sec=0.2, end_sec=4.0, confidence=0.9)
            ],
            audio_quality_score=0.8,
        ),
        AudioAnalysis(
            asset_id="a2",
            transcript_segments=[
                TranscriptSegment(
                    start_sec=0.5,
                    end_sec=5.0,
                    text="We finally reached the top ridge and the view opened up!",
                )
            ],
            acoustic_events=[
                AcousticEvent(event_type="high_energy", start_sec=0.5, end_sec=5.0, confidence=0.9)
            ],
            audio_quality_score=0.85,
        ),
        AudioAnalysis(
            asset_id="a3",
            transcript_segments=[
                TranscriptSegment(
                    start_sec=0.5,
                    end_sec=5.0,
                    text="We finally reached the top ridge and the view opened up!",
                )
            ],
            acoustic_events=[
                AcousticEvent(event_type="high_energy", start_sec=0.5, end_sec=5.0, confidence=0.8)
            ],
            audio_quality_score=0.82,
        ),
    ]

    units = detect_narrative_units(assets, scenes, audios)
    assert len(units) == 3

    # Chronology order preserved: a1 comes before a2
    by_scene = {u.clip_spans[0].scene_id: u for u in units}
    assert by_scene["s1"].chronology_order < by_scene["s2"].chronology_order
    assert by_scene["s1"].story_role == StoryRole.HOOK
    assert by_scene["s2"].story_role in {StoryRole.CLIMAX, StoryRole.PAYOFF}

    # Duplicate cluster shared between s2 and s3
    assert by_scene["s2"].duplicate_group_id is not None
    assert by_scene["s2"].duplicate_group_id == by_scene["s3"].duplicate_group_id
    assert by_scene["s1"].duplicate_group_id != by_scene["s2"].duplicate_group_id
