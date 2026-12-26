"""End to end: the automatic pipeline cuts a reel on the real beats of a licensed track."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config.settings import AppSettings
from app.models.common import GraphicsIntensity, PlatformTarget
from app.models.project import BrandConfig, ProjectCreate
from app.orchestrator.pipeline import StudioOrchestrator
from engine.audio_intelligence.transcriber import NullTranscriber
from engine.quality_control.beat_sync_check import (
    off_grid_sec,
    planned_cut_times,
    timeline_beat_phase,
)
from tests.fixtures.media_factory import create_beat_track, create_impact_clip

BPM = 120.0
PERIOD = 60.0 / BPM
FIRST_BEAT = 0.1
DROP_SEC = FIRST_BEAT + 32 * PERIOD  # after a 2-bar intro and a 6-bar breakdown


def _project(tmp_path: Path, clips: int = 8) -> tuple[StudioOrchestrator, str, Path]:
    footage = tmp_path / "footage"
    settings = AppSettings(workspace_root=tmp_path / "ws", proxy_height=360)
    settings.ensure_runtime_dirs()
    for i in range(clips):
        create_impact_clip(
            footage / f"{i + 1:02d}_nets.mp4",
            duration_sec=12.0,
            hit_times=[4.0, 8.5],
            # Clips next to each other in shooting order must look different: the reel shows
            # them back to back, and the cut detector cannot see a cut between look-alikes.
            hue_deg=(i * 135) % 360,
            fps=60 if i % 2 == 0 else 30,
            seed=20 + i,
        )
    orch = StudioOrchestrator(settings=settings, transcriber=NullTranscriber())
    project = orch.projects.create(
        ProjectCreate(
            name="Studio Session",
            source_folder=str(footage),
            requested_reels=1,
            target_duration_sec=16.0,
            platforms=[PlatformTarget.INSTAGRAM_REELS],
            graphics_intensity=GraphicsIntensity.BALANCED,
            brand=BrandConfig(creator_name="Nets", handle="@nets"),
        )
    )
    track = create_beat_track(
        tmp_path / "beat.wav",
        duration_sec=48.0,
        bpm=BPM,
        first_beat_sec=FIRST_BEAT,
        drop_sec=DROP_SEC,
        breakdown_sec=24 * PERIOD,
    )
    return orch, project.project_id, track


@pytest.mark.integration
def test_pipeline_cuts_on_the_beat_and_lands_the_drop_on_a_hit(tmp_path: Path) -> None:
    orch, project_id, track = _project(tmp_path)
    music = orch.register_user_music(
        project_id, "beat.wav", track.read_bytes(), True, "Synthetic test tone, own work"
    )
    assert music.analysis is not None and music.analysis.beat_grid is not None
    assert music.analysis.grid_drops[0].time_sec == pytest.approx(DROP_SEC, abs=0.02)

    result = orch.run_full_pipeline(project_id, selected_music_id=music.candidate_id)
    plan = result["plans"][0]
    qc = result["qc_reports"][0]
    lock = plan.beat_lock
    assert lock is not None, "the pipeline fell back to the classic planner"
    sd = plan.sound_design
    assert sd.music_output_mode == "licensed_music_mix" and sd.music_bpm == pytest.approx(BPM)

    # Every planned cut is on a beat of the music as it will play in the reel.
    phase = timeline_beat_phase(plan)
    assert phase is not None
    cuts = planned_cut_times(plan)
    assert len(cuts) >= 6
    assert all(off_grid_sec(t, PERIOD, phase) <= 1.0 / plan.export_fps for t in cuts)

    # The drop plays exactly when the reel's key moment is on screen.
    assert lock.drop_synced and lock.hero_time_sec is not None
    assert sd.music_start_sec + lock.hero_time_sec == pytest.approx(DROP_SEC, abs=0.02)
    hero = plan.timeline_segments[lock.hero_index]
    shown = sum(s.output_duration_sec for s in plan.timeline_segments[: lock.hero_index])
    hit = min((4.0, 8.5), key=lambda h: abs(shown + hero.source_to_output(h) - lock.hero_time_sec))
    assert shown + hero.source_to_output(hit) == pytest.approx(lock.hero_time_sec, abs=0.02)

    failed = [f"{c.name}: {c.detail}" for c in qc.checks if not c.passed]
    assert qc.passed, failed
    assert len(qc.checks) == 12

    # Measured on the rendered file: the audible beat sits on the planned grid.
    cqc = result["creative_qc_reports"][0]
    assert cqc.beat_sync is not None
    sync = cqc.beat_sync
    assert sync.planned_on_grid == 1.0
    assert sync.music_phase_worst_ms is not None and sync.music_phase_worst_ms <= 30.0
    assert sync.picture_cuts_found is not None
    assert sync.picture_cuts_found >= 0.6 * sync.planned_cuts
    rhythm = next(c for c in cqc.checks if c.name == "editing_rhythm")
    assert rhythm.passed, rhythm.detail

    artifact = result["artifacts"][0]
    assert Path(artifact.video_path).exists()
    assert artifact.duration_sec == pytest.approx(lock.total_beats * PERIOD, abs=0.08)
