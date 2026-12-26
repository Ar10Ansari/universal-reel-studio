"""Integration tests for FastAPI lifecycle, real Reel generation, review, revision, and recovery."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config.settings import AppSettings
from app.db.database import Database
from app.db.repositories import JobRepository
from app.models.common import JobStage, JobStatus
from engine.audio_intelligence.transcriber import NullTranscriber
from tests.fixtures.media_factory import create_test_video


@pytest.mark.integration
def test_api_full_flow_review_revision_and_crash_recovery(tmp_path: Path) -> None:
    footage = tmp_path / "footage"
    ws = tmp_path / "ws"
    settings = AppSettings(workspace_root=ws, proxy_height=360)
    settings.ensure_runtime_dirs()

    create_test_video(
        footage / "clip_01.mp4",
        duration_sec=3.0,
        width=1280,
        height=720,
        visual_mode="testsrc",
        audio_mode="speech_cadence",
    )
    create_test_video(
        footage / "clip_02.mp4",
        duration_sec=3.0,
        width=1280,
        height=720,
        visual_mode="high_motion",
        audio_mode="tone",
    )

    # Pre-seed an interrupted RUNNING job to verify startup recovery
    db = Database(settings.db_path)
    db.initialize()
    from app.db.repositories import ProjectRepository
    from app.models.project import ProjectCreate

    seeded_proj = ProjectRepository(db).create(
        ProjectCreate(name="Crashed Proj", source_folder=str(footage))
    )
    crashed_job = JobRepository(db).create(seeded_proj.project_id)
    JobRepository(db).update_stage(crashed_job.job_id, JobStatus.RUNNING, JobStage.RENDERING, 90.0)

    app = create_app(settings=settings, transcriber=NullTranscriber())
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        health_json = health.json()
        assert crashed_job.job_id in health_json["recovered_jobs"]

        # Create real project via API
        create_resp = client.post(
            "/api/projects",
            json={
                "name": "API Studio Test",
                "source_folder": str(footage),
                "requested_reels": 5,
                "platforms": ["instagram_reels", "youtube_shorts"],
            },
        )
        assert create_resp.status_code == 201
        project_id = create_resp.json()["project"]["project_id"]

        # Run full pipeline synchronously for test verification
        run_resp = client.post(
            f"/api/projects/{project_id}/run",
            json={"background": False},
        )
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        # Footage has 2 distinct 3s clips (< 5 Reels), so feasibility recommends < 5
        assert run_data["summary"]["feasibility"]["recommended_reels"] <= 2
        assert len(run_data["plans"]) >= 1

        reel_id = run_data["plans"][0]["reel_id"]

        # Stream generated MP4 and thumbnail via API
        vid_resp = client.get(f"/api/projects/{project_id}/media/{reel_id}/video")
        assert vid_resp.status_code == 200
        assert len(vid_resp.content) > 1000

        thumb_resp = client.get(f"/api/projects/{project_id}/media/{reel_id}/thumbnail")
        assert thumb_resp.status_code == 200

        # Request revision -> re-render
        rev_resp = client.post(
            f"/api/projects/{project_id}/reels/{reel_id}/revise",
            json={
                "feedback_text": "Slightly slower pacing with minimal overlays",
                "pacing_delta": "slower",
                "graphics_intensity": "minimal",
            },
        )
        assert rev_resp.status_code == 200
        assert rev_resp.json()["plan"]["revision"] == 2
        assert rev_resp.json()["qc"]["passed"] is True

        # Approve all generated Reels
        reels_resp = client.get(f"/api/projects/{project_id}/reels")
        assert reels_resp.status_code == 200
        for p in reels_resp.json()["plans"]:
            app_resp = client.post(
                f"/api/projects/{project_id}/reels/{p['reel_id']}/review",
                json={"status": "approved", "feedback_text": "Clean pacing"},
            )
            assert app_resp.status_code == 200

        # Preferences updated transparently
        prefs_resp = client.get("/api/preferences")
        assert prefs_resp.status_code == 200
        assert prefs_resp.json()["preferences"]["total_approved"] >= 1
        assert prefs_resp.json()["preferences"]["pacing_bias"] == "relaxed"

        # Invalid source path rejected cleanly
        bad_proj = client.post(
            "/api/projects",
            json={"name": "Bad", "source_folder": str(tmp_path / "missing_dir")},
        )
        assert bad_proj.status_code == 400
