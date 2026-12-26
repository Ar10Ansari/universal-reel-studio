"""Phase 10 integration tests: multi-reel generation, feasibility reduction, cancellation, RAM."""

from __future__ import annotations

import hashlib
from pathlib import Path

import psutil
import pytest

from app.config.settings import AppSettings
from app.models.common import GraphicsIntensity, JobStatus, PlatformTarget
from app.models.project import BrandConfig, ProjectCreate
from app.orchestrator.pipeline import PipelineCancelledError, StudioOrchestrator
from engine.audio_intelligence.transcriber import NullTranscriber
from tests.fixtures.media_factory import create_test_video


@pytest.mark.integration
def test_multi_reel_pipeline_respects_feasibility_memory_and_originals(tmp_path: Path) -> None:
    footage = tmp_path / "multi_footage"
    ws = tmp_path / "ws_multi"
    settings = AppSettings(workspace_root=ws, proxy_height=360)
    settings.ensure_runtime_dirs()

    # 3 distinct usable clips + 1 black defect clip -> requesting 5 must recommend <= 3
    clips = [
        create_test_video(
            footage / "01_sunrise_trail.mp4",
            duration_sec=6.5,
            width=1280,
            height=720,
            visual_mode="testsrc",
            audio_mode="speech_cadence",
        ),
        create_test_video(
            footage / "02_canyon_speed.mp4",
            duration_sec=6.5,
            width=1280,
            height=720,
            visual_mode="high_motion",
            audio_mode="tone",
        ),
        create_test_video(
            footage / "03_summit_view.mp4",
            duration_sec=6.5,
            width=1280,
            height=720,
            visual_mode="smptebars",
            audio_mode="speech_cadence",
        ),
        create_test_video(
            footage / "04_lens_cap_black.mp4",
            duration_sec=3.0,
            width=640,
            height=360,
            visual_mode="black",
            audio_mode="silence",
        ),
    ]
    hashes_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in clips}

    orch = StudioOrchestrator(settings=settings, transcriber=NullTranscriber())
    project = orch.projects.create(
        ProjectCreate(
            name="Multi Reel Endurance",
            source_folder=str(footage),
            requested_reels=5,
            platforms=[PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS],
            graphics_intensity=GraphicsIntensity.DYNAMIC,
            verified_location="Zoji La Pass",
            verified_stats={"Elevation": "3,528m"},
            brand=BrandConfig(creator_name="TrailLab", handle="@traillab"),
        )
    )

    result = orch.run_full_pipeline(project.project_id)
    summary = result["summary"]
    plans = result["plans"]
    qc_reports = result["qc_reports"]

    assert summary.feasibility.requested_reels == 5
    assert 1 <= summary.feasibility.recommended_reels <= 3
    assert summary.feasibility.feasibility_status == "reduced"
    assert len(plans) == summary.feasibility.recommended_reels
    failed = [
        f"{q.reel_id}:{c.name}:{c.detail}" for q in qc_reports for c in q.checks if not c.passed
    ]
    assert all(q.passed for q in qc_reports), failed

    # Confirm original footage untouched
    for p in clips:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes_before[p.name]

    # Confirm process RSS stays safely under target memory budget
    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    assert rss_mb < settings.max_memory_budget_mb


@pytest.mark.integration
def test_job_cancellation_stops_cleanly(tmp_path: Path) -> None:
    footage = tmp_path / "cancel_footage"
    ws = tmp_path / "ws_cancel"
    settings = AppSettings(workspace_root=ws)
    create_test_video(footage / "c1.mp4", duration_sec=2.0, width=640, height=360)

    orch = StudioOrchestrator(settings=settings, transcriber=NullTranscriber())
    proj = orch.projects.create(ProjectCreate(name="Cancel Test", source_folder=str(footage)))
    job = orch.jobs.create(proj.project_id)
    orch.jobs.request_cancel(job.job_id)

    with pytest.raises(PipelineCancelledError):
        orch.run_full_pipeline(proj.project_id, job_id=job.job_id)

    saved_job = orch.jobs.get(job.job_id)
    assert saved_job is not None
    assert saved_job.status == JobStatus.CANCELLED
