"""Unit tests for SQLite WAL repositories and crash recovery."""

from __future__ import annotations

from pathlib import Path

from app.db.database import Database
from app.db.repositories import (
    AnalysisCacheRepository,
    CreativeQCReportRepository,
    JobRepository,
    MediaRepository,
    PreferenceRepository,
    ProjectRepository,
    QCReportRepository,
    ReelPlanRepository,
    ReviewRepository,
    RevisionSnapshotRepository,
)
from app.models.common import ApprovalStatus, JobStage, JobStatus, PlatformTarget
from app.models.media import MediaAsset, MediaType
from app.models.plan import EditDecisionPlan, TimelineSegmentPlan
from app.models.project import ProjectCreate
from app.models.qc import (
    CreativeCheckResult,
    CreativeQCReport,
    QCCheckResult,
    QCReport,
    RevisionSnapshot,
)


def test_sqlite_wal_crud_and_crash_recovery(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    db.initialize()

    projects = ProjectRepository(db)
    jobs = JobRepository(db)
    media_repo = MediaRepository(db)
    cache_repo = AnalysisCacheRepository(db)
    plan_repo = ReelPlanRepository(db)
    qc_repo = QCReportRepository(db)
    review_repo = ReviewRepository(db)
    pref_repo = PreferenceRepository(db)

    project = projects.create(ProjectCreate(name="Bike Trip", source_folder=str(tmp_path)))
    assert project.requested_reels == 1
    assert project.max_revision_cycles == 3

    job = jobs.create(project.project_id)
    jobs.update_stage(job.job_id, JobStatus.RUNNING, JobStage.AUDIO_ANALYSIS, 42.0, {"step": "ok"})

    # Simulate unexpected process termination while RUNNING
    recovered = jobs.recover_interrupted_jobs()
    assert len(recovered) == 1
    assert recovered[0].status == JobStatus.PAUSED
    assert recovered[0].current_stage == JobStage.AUDIO_ANALYSIS

    # Media & analysis artifact cache
    asset = MediaAsset(
        asset_id="asset-1",
        project_id=project.project_id,
        source_path=str(tmp_path / "clip1.mp4"),
        filename="clip1.mp4",
        sha256_prefix="abc123",
        file_size_bytes=1024,
        media_type=MediaType.VIDEO,
        duration_sec=12.0,
    )
    media_repo.upsert_many([asset])
    assert len(media_repo.list_by_project(project.project_id)) == 1

    cache_repo.put(asset.asset_id, asset.sha256_prefix, "audio", {"bpm": 124.0})
    cached = cache_repo.get(asset.asset_id, asset.sha256_prefix, "audio")
    assert cached == {"bpm": 124.0}
    assert cache_repo.get(asset.asset_id, "different-hash", "audio") is None

    # Reel plan + QC + Review + Preference persistence
    plan = EditDecisionPlan(
        reel_id="reel-1",
        project_id=project.project_id,
        title="Twisties",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=11.0,
        genre="motovlogging",
        style_preset="dynamic",
        color_grade="vibrant_clean",
        hook_text="Watch this turn",
        hook_rationale="Sharp apex action",
        timeline_segments=[
            TimelineSegmentPlan(
                asset_id="asset-1",
                source_in=0.0,
                source_out=11.0,
                rationale="Clean run",
            )
        ],
    )
    plan_repo.save(plan)
    assert len(plan_repo.list_by_project(project.project_id)) == 1

    qc = QCReport(
        reel_id="reel-1",
        output_path=str(tmp_path / "out.mp4"),
        passed=True,
        checks=[QCCheckResult(name="resolution", passed=True, detail="1080x1920")],
    )
    qc_repo.save(qc)
    assert qc_repo.get_latest("reel-1") is not None

    review_repo.record(
        project.project_id,
        "reel-1",
        ApprovalStatus.REVISION_REQUESTED,
        "Slower pacing please",
    )
    reviews = review_repo.list_by_project(project.project_id)
    assert len(reviews) == 1
    assert reviews[0]["status"] == ApprovalStatus.REVISION_REQUESTED.value

    pref_repo.set_preferences({"pacing_bias": "relaxed", "caption_style": "minimal"})
    assert pref_repo.get_preferences()["pacing_bias"] == "relaxed"

    cqc_repo = CreativeQCReportRepository(db)
    cqc = CreativeQCReport(
        reel_id="reel-1",
        revision=1,
        output_path=str(tmp_path / "out.mp4"),
        technical_passed=True,
        creative_passed=True,
        overall_score=0.88,
        checks=[
            CreativeCheckResult(
                name="hook_strength", passed=True, score=0.9, detail="Sharp open"
            )
        ],
    )
    cqc_repo.save(cqc)
    loaded_cqc = cqc_repo.get_latest("reel-1")
    assert loaded_cqc is not None and loaded_cqc.creative_passed is True

    rev_repo = RevisionSnapshotRepository(db)
    rev_repo.save(
        RevisionSnapshot(
            project_id=project.project_id,
            reel_id="reel-1",
            revision=1,
            video_path=str(tmp_path / "rev1.mp4"),
            thumbnail_path=str(tmp_path / "rev1.jpg"),
            technical_passed=True,
            creative_passed=True,
            creative_score=0.88,
            summary_note="Initial render",
        )
    )
    assert len(rev_repo.list_by_project(project.project_id)) == 1
