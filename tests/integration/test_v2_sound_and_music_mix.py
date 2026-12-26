"""Unit & real-media FFmpeg integration tests for V2 Sound Design, Mixing, and Freeze Frames."""

from __future__ import annotations

import math
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from app.config.settings import AppSettings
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
from app.models.project import BrandConfig, ProjectResponse
from engine.creative_director.director import build_edit_decision_plan
from engine.genre_detection.registry import GenreRegistry
from engine.graphics.overlays import ensure_local_sfx_pack
from engine.music_intelligence import analyze_music_file, build_user_track_candidate
from engine.quality_control.checks import run_quality_control
from engine.reel_planner.planner import ReelPlanDraft
from engine.rendering.renderer import render_reel


def _make_tone_wav(path: Path, freq_hz: float, dur_sec: float = 6.0, amp: float = 0.55) -> Path:
    sr = 44100
    t = np.linspace(0, dur_sec, int(sr * dur_sec), endpoint=False)
    sig = amp * np.sin(2.0 * math.pi * freq_hz * t)
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_synthetic_clip(path: Path, dur_sec: float = 7.0) -> Path:
    cmd = [
        shutil.which("ffmpeg") or "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=1280x720:rate=30:duration={dur_sec}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=340:sample_rate=44100:duration={dur_sec}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=False)
    assert proc.returncode == 0, proc.stderr
    return path


def test_local_sfx_pack_includes_all_v2_effects(tmp_path: Path) -> None:
    sfx_v1 = ensure_local_sfx_pack(tmp_path / "sfx")
    assert set(sfx_v1.keys()) == {"whoosh", "riser", "pop"}

    sfx = ensure_local_sfx_pack(tmp_path / "sfx", include_v2=True)
    expected = {
        "whoosh",
        "riser",
        "pop",
        "impact",
        "bass_drop",
        "shutter_click",
        "chime_cue",
    }
    assert expected.issubset(set(sfx.keys()))
    for name in expected:
        assert sfx[name].exists()
        assert sfx[name].stat().st_size > 100


@pytest.mark.integration
def test_licensed_music_mix_freeze_frame_and_10pt_qc(tmp_path: Path) -> None:
    settings = AppSettings(workspace_root=tmp_path)
    settings.ensure_runtime_dirs()

    clip_path = _make_synthetic_clip(tmp_path / "clip.mp4", dur_sec=7.0)
    music_wav = _make_tone_wav(tmp_path / "music_bed.wav", freq_hz=110.0, dur_sec=8.0, amp=0.65)
    music_analysis = analyze_music_file(music_wav, track_id="usr_bed", title="Sub Bed")
    music_cand = build_user_track_candidate(
        track_path=music_wav,
        analysis=music_analysis,
        license_verified=True,
        license_terms="User owns synthetic stem",
        genre_tags=["sports", "educational"],
    )

    project = ProjectResponse(
        project_id="proj_mix",
        name="Sports Mix Test",
        source_folder=str(tmp_path),
        requested_reels=1,
        platforms=[PlatformTarget.INSTAGRAM_REELS],
        graphics_intensity=GraphicsIntensity.DYNAMIC,
        brand=BrandConfig(creator_name="Tester", handle="@tester"),
    )
    registry = GenreRegistry.load_from_directory(Path("config/genres"))
    genre_pred = GenrePrediction(scores={"sports": 0.9}, primary_genre="sports")
    asset = MediaAsset(
        asset_id="a1",
        project_id="proj_mix",
        source_path=str(clip_path),
        filename="clip.mp4",
        sha256_prefix="hashmix",
        file_size_bytes=clip_path.stat().st_size,
        media_type=MediaType.VIDEO,
        duration_sec=7.0,
        width=1280,
        height=720,
        fps=30.0,
        has_audio=True,
    )
    scenes = [
        SceneSegment(
            scene_id="s1",
            asset_id="a1",
            start_sec=0.0,
            end_sec=3.0,
            motion_score=0.75,
            camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
        ),
        SceneSegment(
            scene_id="s2",
            asset_id="a1",
            start_sec=3.0,
            end_sec=6.2,
            motion_score=0.90,
            camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
        ),
    ]
    cands = [
        CandidateMoment(
            candidate_id="c1",
            narrative_unit=NarrativeUnit(
                unit_id="u1",
                title="Opening Sprint",
                story_role=StoryRole.HOOK,
                chronology_group="g1",
                chronology_order=0,
                clip_spans=[ClipSpanRef(asset_id="a1", scene_id="s1", start_sec=0.0, end_sec=3.0)],
            ),
            score=ScoreBreakdown(
                storytelling_potential=0.85,
                visual_interest=0.85,
                audio_quality=0.8,
                emotional_impact=0.8,
                hook_potential=0.9,
                editing_suitability=0.85,
                composite_score=0.85,
            ),
            estimated_duration_sec=3.0,
        ),
        CandidateMoment(
            candidate_id="c2",
            narrative_unit=NarrativeUnit(
                unit_id="u2",
                title="Climax Finish",
                story_role=StoryRole.CLIMAX,
                chronology_group="g1",
                chronology_order=1,
                clip_spans=[ClipSpanRef(asset_id="a1", scene_id="s2", start_sec=3.0, end_sec=6.0)],
            ),
            score=ScoreBreakdown(
                storytelling_potential=0.9,
                visual_interest=0.9,
                audio_quality=0.85,
                emotional_impact=0.92,
                hook_potential=0.85,
                editing_suitability=0.9,
                composite_score=0.90,
            ),
            estimated_duration_sec=3.0,
        ),
    ]
    draft = ReelPlanDraft(
        reel_id="reel_mix_01",
        reel_index=1,
        title="Sports Action Cut",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=8.0,
        candidates=cands,
    )
    audio = [
        AudioAnalysis(
            asset_id="a1",
            transcript_segments=[
                TranscriptSegment(start_sec=0.2, end_sec=1.6, text="Watch this final corner.")
            ],
            acoustic_events=[
                AcousticEvent(event_type="high_energy", start_sec=2.0, end_sec=6.0, confidence=0.9)
            ],
            bpm_estimate=128.0,
            beat_timestamps=[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0],
            audio_quality_score=0.88,
        )
    ]

    plan = build_edit_decision_plan(
        project=project,
        genre_prediction=genre_pred,
        registry=registry,
        draft=draft,
        assets=[asset],
        scenes=scenes,
        audio_analyses=audio,
        music_candidates=[music_cand],
        music_intensity=0.50,
    )

    assert plan.sound_design.music_output_mode == "licensed_music_mix"
    assert plan.sound_design.sound_design_profile == "sports_v2"
    assert len(plan.sound_design.sfx_cues) >= 1

    rendered = render_reel(plan=plan, assets=[asset], settings=settings, encoder="libx264")
    assert rendered.video_path.exists()
    qc = run_quality_control(plan=plan, all_plans=[plan], assets=[asset], render_result=rendered)
    assert qc.passed, f"QC failed: {[(c.name, c.detail) for c in qc.checks if not c.passed]}"
