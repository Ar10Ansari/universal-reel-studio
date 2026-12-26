"""Unit tests for workspace folder restructuring and non-destructive DB/path migration."""

from __future__ import annotations

from pathlib import Path

from app.config.migration import migrate_workspace_layout
from app.config.settings import AppSettings
from app.db.database import Database
from app.db.repositories import MediaRepository, ProjectRepository, ReelPlanRepository
from app.models.common import ApprovalStatus, PlatformTarget
from app.models.media import MediaAsset, MediaType
from app.models.plan import EditDecisionPlan, TimelineSegmentPlan
from app.models.project import ProjectCreate
from app.models.qc import RenderArtifact


def test_migration_backs_up_db_moves_legacy_files_and_updates_sqlite(tmp_path: Path) -> None:
    # Seed legacy V1/V2 directory layout cleanly
    legacy_in = tmp_path / "input"
    legacy_in.mkdir(parents=True)
    raw_clip = legacy_in / "ride.mp4"
    raw_clip.write_bytes(b"RAW_BYTES")

    legacy_out = tmp_path / "output"
    (legacy_out / "reels" / "proj_1").mkdir(parents=True)
    (legacy_out / "thumbnails" / "proj_1").mkdir(parents=True)
    (legacy_out / "reports").mkdir(parents=True)

    old_video = legacy_out / "reels" / "proj_1" / "proj_1_reel_01_rev1.mp4"
    old_video.write_bytes(b"RENDER_MP4")
    old_thumb = legacy_out / "thumbnails" / "proj_1" / "proj_1_reel_01_rev1.jpg"
    old_thumb.write_bytes(b"THUMB_JPG")
    old_report = legacy_out / "reports" / "proj_1_report.md"
    old_report.write_text("# Old Report", encoding="utf-8")
    old_creative = legacy_out / "reports" / "proj_1_proj_1_reel_01_creative_report.json"
    old_creative.write_text("{}", encoding="utf-8")

    settings = AppSettings(workspace_root=tmp_path)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    (settings.config_dir / "genres").mkdir(parents=True, exist_ok=True)
    (settings.config_dir / "scoring_defaults.yaml").write_text("version: 1", encoding="utf-8")

    db = Database(settings.db_path)
    db.initialize()
    proj = ProjectRepository(db).create(ProjectCreate(name="Legacy", source_folder=str(legacy_in)))
    MediaRepository(db).upsert_many(
        [
            MediaAsset(
                asset_id="a1",
                project_id=proj.project_id,
                source_path=str(raw_clip),
                filename="ride.mp4",
                sha256_prefix="abc",
                file_size_bytes=9,
                media_type=MediaType.VIDEO,
            )
        ]
    )
    ReelPlanRepository(db).save(
        EditDecisionPlan(
            reel_id="proj_1_reel_01",
            project_id=proj.project_id,
            title="Legacy Reel",
            platform_targets=[PlatformTarget.INSTAGRAM_REELS],
            target_duration_sec=12.0,
            genre="mixed",
            style_preset="balanced_universal",
            hook_rationale="Anchor highlight",
            timeline_segments=[
                TimelineSegmentPlan(
                    asset_id="a1",
                    source_in=0.0,
                    source_out=6.0,
                    rationale="Legacy segment",
                )
            ],
        )
    )
    ReelPlanRepository(db).save_render_artifact(
        RenderArtifact(
            reel_id="proj_1_reel_01",
            project_id=proj.project_id,
            revision=1,
            platform_target=PlatformTarget.INSTAGRAM_REELS,
            video_path=str(old_video),
            thumbnail_path=str(old_thumb),
            report_path=str(old_report),
            duration_sec=12.0,
            encoder_used="libx264",
            qc_passed=True,
            approval_status=ApprovalStatus.APPROVED,
        )
    )

    report = migrate_workspace_layout(settings, remove_empty_legacy=True)
    assert report.backup_dir.exists()
    assert (report.backup_dir / "reel_studio.db").exists()
    assert report.files_moved >= 5

    assert (settings.raw_footage_dir / "ride.mp4").read_bytes() == b"RAW_BYTES"
    assert (settings.project_reels_dir("proj_1") / "proj_1_reel_01_rev1.mp4").exists()
    assert (settings.project_thumbnails_dir("proj_1") / "proj_1_reel_01_rev1.jpg").exists()
    assert (settings.reports_dir / "proj_1_report.md").exists()
    assert (
        settings.creative_reports_dir / "proj_1_proj_1_reel_01_creative_report.json"
    ).exists()

    # Empty legacy dirs removed only once emptied safely
    assert not legacy_in.exists()
    assert not legacy_out.exists()

    # Verify DB records rewritten cleanly to new directories
    reloaded_proj = ProjectRepository(db).get(proj.project_id)
    assert reloaded_proj is not None
    assert Path(reloaded_proj.source_folder) == settings.raw_footage_dir
    reloaded_arts = ReelPlanRepository(db).list_render_artifacts(proj.project_id)
    assert str(settings.project_export_dir("proj_1")) in reloaded_arts[0].video_path
    assert str(settings.project_export_dir("proj_1")) in reloaded_arts[0].thumbnail_path
