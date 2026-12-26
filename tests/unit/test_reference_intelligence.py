"""Unit tests for Task 4 Reference Intelligence and reference-inspired planning."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from app.models.analysis import (
    CandidateMoment,
    ClipSpanRef,
    GenrePrediction,
    NarrativeUnit,
    ScoreBreakdown,
)
from app.models.common import CameraMotionType, GraphicsIntensity, PlatformTarget, StoryRole
from app.models.media import AcousticEvent, AudioAnalysis, MediaAsset, MediaType, SceneSegment
from app.models.project import BrandConfig, ProjectResponse
from engine.creative_director.director import build_edit_decision_plan
from engine.genre_detection.registry import GenreRegistry
from engine.reel_planner.planner import ReelPlanDraft
from engine.reference_intelligence import scan_and_analyze_references


def _make_ref_video(path: Path, dur_sec: float = 4.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Two sharp color/pattern changes at t=1.5s and t=2.8s to simulate dynamic fast cuts
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=720x1280:rate=24:duration={dur_sec}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=160:duration={dur_sec}",
        "-vf",
        "eq=saturation=1.35:contrast=1.12",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=False)
    assert proc.returncode == 0, proc.stderr
    return path


def _make_warm_editorial_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((640, 360, 3), dtype=np.uint8)
    # Warm golden gradient body (RGB: high R, warm G, low B)
    arr[:, :, 0] = 220
    arr[:, :, 1] = 140
    arr[:, :, 2] = 65
    # High-contrast horizontal title band in middle region + corner watermark that should be ignored
    arr[240:280, 70:290] = [25, 25, 25]
    arr[250:270, 90:270] = [255, 250, 240]
    arr[0:30, 0:60] = [0, 255, 0]  # simulated corner logo -> outside center crop!
    Image.fromarray(arr).save(path)
    return path


def test_reference_scanner_analyzes_videos_images_and_subfolders(tmp_path: Path) -> None:
    refs_dir = tmp_path / "references"
    _make_ref_video(refs_dir / "fast_action" / "sample_ref.mp4", dur_sec=3.5)
    _make_warm_editorial_image(refs_dir / "branding" / "warm_typo.png")

    full_profile = scan_and_analyze_references(refs_dir, tmp_root=tmp_path / "tmp")
    assert full_profile.item_count == 2
    assert full_profile.video_count == 1
    assert full_profile.image_count == 1
    assert set(full_profile.subfolders) == {"fast_action", "branding"}
    assert len(full_profile.palette_hex) >= 2
    assert "inspiration_only" in full_profile.copyright_policy
    assert full_profile.inspiration_summary

    brand_only = scan_and_analyze_references(
        refs_dir,
        subfolder="branding",
        tmp_root=tmp_path / "tmp",
    )
    assert brand_only.item_count == 1
    assert brand_only.items[0].color_grade_preset == "cinematic_warm"
    assert brand_only.items[0].caption_zone in {"upper", "middle", "lower_safe"}


def test_reference_profile_shapes_original_creative_plan_preserving_copyright_and_speech(
    tmp_path: Path,
) -> None:
    refs_dir = tmp_path / "references"
    _make_warm_editorial_image(refs_dir / "warm_look" / "look_01.png")
    ref_profile = scan_and_analyze_references(refs_dir, tmp_root=tmp_path / "tmp")
    assert ref_profile.recommended_color_grade == "cinematic_warm"

    project = ProjectResponse(
        project_id="proj_ref",
        name="Travel Film",
        source_folder=str(tmp_path / "raw footage"),
        requested_reels=1,
        platforms=[PlatformTarget.INSTAGRAM_REELS],
        graphics_intensity=GraphicsIntensity.BALANCED,
        brand=BrandConfig(creator_name="Explorer", handle="@explore"),
    )
    registry = GenreRegistry.load_from_directory(Path("config/genres"))
    genre_pred = GenrePrediction(scores={"travel": 0.88}, primary_genre="travel")
    assets = [
        MediaAsset(
            asset_id="a1",
            project_id="proj_ref",
            source_path="D:/raw footage/trail.mp4",
            filename="trail.mp4",
            sha256_prefix="h1",
            file_size_bytes=5000,
            media_type=MediaType.VIDEO,
            duration_sec=10.0,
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
            end_sec=6.0,
            motion_score=0.55,
            camera_motion_type=CameraMotionType.SMOOTH_PAN,
        )
    ]
    cands = [
        CandidateMoment(
            candidate_id="c1",
            narrative_unit=NarrativeUnit(
                unit_id="u1",
                title="Summit Horizon",
                story_role=StoryRole.CLIMAX,
                chronology_group="g1",
                chronology_order=0,
                clip_spans=[ClipSpanRef(asset_id="a1", scene_id="s1", start_sec=0.0, end_sec=6.0)],
            ),
            score=ScoreBreakdown(
                storytelling_potential=0.85,
                visual_interest=0.85,
                audio_quality=0.8,
                emotional_impact=0.85,
                hook_potential=0.85,
                editing_suitability=0.85,
                composite_score=0.85,
            ),
            estimated_duration_sec=6.0,
        )
    ]
    draft = ReelPlanDraft(
        reel_id="reel_ref_01",
        reel_index=1,
        title="Summit Horizon",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=6.0,
        candidates=cands,
    )
    audios = [
        AudioAnalysis(
            asset_id="a1",
            acoustic_events=[
                AcousticEvent(event_type="ambient", start_sec=0.0, end_sec=6.0, confidence=0.8)
            ],
            audio_quality_score=0.82,
        )
    ]

    plan = build_edit_decision_plan(
        project=project,
        genre_prediction=genre_pred,
        registry=registry,
        draft=draft,
        assets=assets,
        scenes=scenes,
        audio_analyses=audios,
        reference_profile=ref_profile,
    )
    assert plan.color_grade == "cinematic_warm"
    assert plan.creative_direction is not None
    assert "reference" in plan.creative_direction.reference_inspiration_summary.lower()
    assert len(plan.creative_direction.reference_palette_hex) >= 1
    assert plan.sound_design.music_output_mode == "clean_export"
