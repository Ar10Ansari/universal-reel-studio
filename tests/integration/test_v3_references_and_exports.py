"""Integration tests for V3 folder layout, reference analysis, URL safety, and originals."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.main import create_app
from app.config.settings import AppSettings
from engine.audio_intelligence.transcriber import NullTranscriber
from tests.fixtures.media_factory import create_test_video


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.integration
def test_v3_reference_driven_workflow_export_structure_and_original_safety(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "studio"
    settings = AppSettings(workspace_root=ws, proxy_height=360)
    settings.ensure_runtime_dirs()

    # 1. Populate 'raw footage/' and 'references/'
    raw_clip = settings.raw_footage_dir / "camera_a" / "take_01.mp4"
    create_test_video(
        raw_clip,
        duration_sec=3.5,
        width=1280,
        height=720,
        visual_mode="high_motion",
        audio_mode="speech_cadence",
    )
    raw_hash_before = _sha256(raw_clip)

    ref_img = settings.references_dir / "mood_warm" / "ref_frame.png"
    ref_img.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((320, 180, 3), dtype=np.uint8)
    arr[:, :, 0] = 225
    arr[:, :, 1] = 145
    arr[:, :, 2] = 60
    Image.fromarray(arr).save(ref_img)
    ref_hash_before = _sha256(ref_img)

    app = create_app(settings=settings, transcriber=NullTranscriber())
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        defaults = health.json()["default_paths"]
        assert defaults["raw_footage_dir"] == str(settings.raw_footage_dir)
        assert defaults["references_dir"] == str(settings.references_dir)
        assert defaults["export_dir"] == str(settings.export_dir)

        # URL ingestion guard checks
        denied = client.post(
            "/api/media/ingest-url",
            json={"url": "https://example.org/demo.mp4", "permitted": False},
        )
        assert denied.status_code == 403

        ssrf = client.post(
            "/api/media/ingest-url",
            json={"url": "https://127.0.0.1/internal.mp4", "permitted": True},
        )
        assert ssrf.status_code == 400

        # Create project defaulting to raw footage/ & references/
        create_resp = client.post(
            "/api/projects",
            json={
                "name": "V3 Studio Workflow",
                "source_folder": "raw footage",
                "reference_subfolder": "mood_warm",
                "requested_reels": 1,
                "platforms": ["instagram_reels", "youtube_shorts"],
            },
        )
        assert create_resp.status_code == 201
        project_id = create_resp.json()["project"]["project_id"]

        # Analyze project (scans both raw footage & references separately)
        an_resp = client.post(f"/api/projects/{project_id}/analyze")
        assert an_resp.status_code == 200
        ref_profile = an_resp.json()["reference_profile"]
        assert ref_profile["item_count"] == 1
        assert ref_profile["recommended_color_grade"] == "cinematic_warm"

        # Run full pipeline -> outputs must live neatly inside export/ subfolders per project
        run_resp = client.post(f"/api/projects/{project_id}/run", json={"background": False})
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        plan = run_data["plans"][0]
        reel_id = plan["reel_id"]
        assert plan["color_grade"] == "cinematic_warm"
        assert "mood_warm" in ref_profile["subfolders"] or ref_profile["item_count"] == 1
        assert plan["creative_direction"]["reference_inspiration_summary"]

        # Verify organized per-project export/<project_id>/ structure & Single-Reel deliverables
        final_rev = plan["revision"]
        assert (
            settings.project_reels_dir(project_id) / f"{reel_id}_rev{final_rev}.mp4"
        ).exists()
        assert (
            settings.project_shorts_dir(project_id) / f"{reel_id}_rev{final_rev}.mp4"
        ).exists()
        assert (
            settings.project_previews_dir(project_id) / f"{reel_id}_rev{final_rev}_preview.mp4"
        ).exists()
        assert (
            settings.project_thumbnails_dir(project_id) / f"{reel_id}_rev{final_rev}.jpg"
        ).exists()
        assert (settings.project_reports_dir(project_id) / f"{project_id}_report.json").exists()
        assert (settings.project_reports_dir(project_id) / f"{project_id}_report.md").exists()
        creative_dir = settings.project_creative_reports_dir(project_id)
        assert (creative_dir / f"{reel_id}_creative_report.json").exists()
        assert (creative_dir / f"{reel_id}_creative_report.md").exists()
        assert (creative_dir / "edit_decision_plan.json").exists()
        rev_dir = settings.project_revisions_dir(project_id) / f"rev_{final_rev}"
        assert (rev_dir / f"{reel_id}_rev{final_rev}_storyboard.jpg").exists()
        assert (rev_dir / f"{reel_id}_rev{final_rev}.fcpxml").exists()
        assert len(run_data.get("creative_qc_reports", [])) == 1
        assert len(run_data.get("revisions", [])) >= 1

        # Preview & Storyboard stream endpoints work cleanly
        prev_resp = client.get(f"/api/projects/{project_id}/media/{reel_id}/preview")
        assert prev_resp.status_code == 200
        assert len(prev_resp.content) > 500
        sb_resp = client.get(
            f"/api/projects/{project_id}/media/{reel_id}/storyboard?revision=1"
        )
        assert sb_resp.status_code == 200
        assert len(sb_resp.content) > 500

        # Partial targeted revision preserves timeline cuts when requested
        orig_segments = list(plan["timeline_segments"])
        rev_resp = client.post(
            f"/api/projects/{project_id}/reels/{reel_id}/revise",
            json={
                "feedback_text": "Update hook typography only",
                "hook_text_override": "Targeted Hook Polish",
                "color_grade_override": "warm_travel",
                "preserve_timeline": True,
            },
        )
        assert rev_resp.status_code == 200
        rev_json = rev_resp.json()
        assert rev_json["plan"]["hook_text"] == "Targeted Hook Polish"
        assert rev_json["plan"]["color_grade"] == "warm_travel"
        assert len(rev_json["plan"]["timeline_segments"]) == len(orig_segments)
        assert rev_json["plan"]["timeline_segments"][0]["asset_id"] == orig_segments[0]["asset_id"]
        assert rev_json["creative_qc"] is not None
        assert len(rev_json["revisions"]) >= 2

    # Original raw footage and reference assets are completely untouched
    assert _sha256(raw_clip) == raw_hash_before
    assert _sha256(ref_img) == ref_hash_before
