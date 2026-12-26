"""Unit tests for extensible genre registry and multi-label genre classifier."""

from __future__ import annotations

from pathlib import Path

from app.models.common import CameraMotionType
from app.models.media import (
    AcousticEvent,
    AudioAnalysis,
    MediaAsset,
    MediaType,
    SceneSegment,
    TranscriptSegment,
)
from engine.genre_detection.classifier import classify_project_genres
from engine.genre_detection.registry import GenreRegistry


def test_registry_loads_default_and_custom_yaml_without_code_changes(tmp_path: Path) -> None:
    custom_dir = tmp_path / "genres"
    custom_dir.mkdir()
    (custom_dir / "drone_fpv.yaml").write_text(
        """
genres:
  drone_fpv:
    display_name: "FPV Drone Cinematics"
    keywords: ["fpv", "drone", "freestyle", "quad", "goggles"]
    acoustic_cues:
      engine_sound: 0.6
      high_energy: 0.4
    visual_cues:
      high_motion: 0.7
      bright_outdoor: 0.3
    editing_preset:
      style_preset: "fpv_flow"
      avg_cut_sec: 1.8
      preferred_transitions: ["whip_pan", "flash_cut"]
      caption_style: "minimal"
      color_grade: "cinematic_warm"
      hook_strategy: "dive_drop"
      music_mood: "electronic_drive"
      bpm_range: [125, 150]
""",
        encoding="utf-8",
    )

    registry = GenreRegistry.load_from_directory(
        Path("config/genres"),
        extra_dirs=[custom_dir],
    )
    assert "motovlogging" in registry.profiles
    assert "educational" in registry.profiles
    assert "drone_fpv" in registry.profiles


def test_classifier_multilabel_and_manual_override(tmp_path: Path) -> None:
    registry = GenreRegistry.load_from_directory(Path("config/genres"))
    asset = MediaAsset(
        asset_id="a1",
        project_id="p1",
        source_path=str(tmp_path / "mountain_ride_exhaust.mp4"),
        filename="mountain_ride_exhaust.mp4",
        sha256_prefix="hash1",
        file_size_bytes=1000,
        media_type=MediaType.VIDEO,
        duration_sec=15.0,
    )
    scenes = [
        SceneSegment(
            scene_id="s1",
            asset_id="a1",
            start_sec=0.0,
            end_sec=8.0,
            motion_score=0.62,
            camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
            visual_tags=["high_motion", "bright_outdoor"],
        )
    ]
    audio = AudioAnalysis(
        asset_id="a1",
        transcript_segments=[
            TranscriptSegment(
                start_sec=0.5,
                end_sec=4.0,
                text="Listen to this helmet exhaust sound on the canyon twisties ride!",
            )
        ],
        acoustic_events=[
            AcousticEvent(event_type="engine_sound", start_sec=0.0, end_sec=8.0, confidence=0.9)
        ],
    )

    pred = classify_project_genres(
        registry=registry,
        assets=[asset],
        scenes=scenes,
        audio_analyses=[audio],
    )
    assert pred.primary_genre == "motovlogging"
    assert pred.scores["motovlogging"] > 0.4
    assert pred.effective_genre == "motovlogging"

    pred_override = classify_project_genres(
        registry=registry,
        assets=[asset],
        scenes=scenes,
        audio_analyses=[audio],
        manual_override="travel",
    )
    assert pred_override.effective_genre == "travel"
    assert pred_override.manual_override == "travel"
