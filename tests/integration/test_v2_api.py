"""Integration tests for V2 Creative Intelligence API, Music Upload, Licensing, and Reports."""

from __future__ import annotations

import base64
import math
import wave
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config.settings import AppSettings
from engine.audio_intelligence.transcriber import NullTranscriber
from tests.fixtures.media_factory import create_test_video


def _wav_bytes(bpm: float = 124.0, dur_sec: float = 4.0) -> bytes:
    sr = 22050
    n = int(sr * dur_sec)
    sig = np.zeros(n, dtype=np.float32)
    step = 60.0 / bpm
    idx = 0
    while idx * step < dur_sec:
        s = int(idx * step * sr)
        plen = min(int(0.15 * sr), n - s)
        if plen > 5:
            tau = np.arange(plen, dtype=np.float32) / sr
            sig[s : s + plen] += 0.7 * np.exp(-12.0 * tau) * np.sin(2.0 * math.pi * 100.0 * tau)
        idx += 1
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.mark.integration
def test_v2_creative_api_music_upload_licensing_and_reports(tmp_path: Path) -> None:
    footage = tmp_path / "footage"
    ws = tmp_path / "ws"
    settings = AppSettings(workspace_root=ws, proxy_height=360)
    settings.ensure_runtime_dirs()

    create_test_video(
        footage / "action_clip.mp4",
        duration_sec=3.5,
        width=1280,
        height=720,
        visual_mode="high_motion",
        audio_mode="speech_cadence",
    )

    app = create_app(settings=settings, transcriber=NullTranscriber())
    with TestClient(app) as client:
        # 1. Music catalog exposes clean non-copyright directions
        cat = client.get("/api/music/catalog")
        assert cat.status_code == 200
        items = cat.json()["candidates"]
        assert len(items) >= 12
        assert all(i["embed_allowed"] is False for i in items)

        # 2. Refresh trends safely offline
        tr = client.post("/api/trends/refresh", json={})
        assert tr.status_code == 200
        tr_data = tr.json()["summary"]
        assert tr_data["live_providers_verified"] == 0
        assert tr_data["total_entries"] >= 12

        # 3. Create project and test music upload + licensing guard
        proj_resp = client.post(
            "/api/projects",
            json={
                "name": "V2 Creative Studio",
                "source_folder": str(footage),
                "requested_reels": 1,
                "platforms": ["instagram_reels"],
            },
        )
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["project"]["project_id"]

        b64_wav = base64.b64encode(_wav_bytes(124.0, 4.0)).decode("ascii")
        # Must reject unverified track
        bad_up = client.post(
            f"/api/projects/{project_id}/music/upload",
            json={
                "filename": "my_stem.wav",
                "content_base64": b64_wav,
                "license_verified": False,
                "license_terms": "Unconfirmed",
            },
        )
        assert bad_up.status_code == 400

        # Must reject disallowed file extension
        bad_ext = client.post(
            f"/api/projects/{project_id}/music/upload",
            json={
                "filename": "script.exe",
                "content_base64": b64_wav,
                "license_verified": True,
                "license_terms": "Owned",
            },
        )
        assert bad_ext.status_code == 400

        # Accept verified music upload and run DSP analysis
        good_up = client.post(
            f"/api/projects/{project_id}/music/upload",
            json={
                "filename": "creator_beat.wav",
                "content_base64": b64_wav,
                "license_verified": True,
                "license_terms": "Creator owns master",
                "title": "Creator Drive",
                "artist": "Studio Artist",
            },
        )
        assert good_up.status_code == 201
        uploaded_cand = good_up.json()["candidate"]
        assert uploaded_cand["license_verified"] is True
        assert uploaded_cand["analysis"]["bpm_estimate"] is not None

        # 4. Run pipeline cleanly and fetch per-Reel Creative Decision Report
        run_resp = client.post(f"/api/projects/{project_id}/run", json={"background": False})
        assert run_resp.status_code == 200
        plan = run_resp.json()["plans"][0]
        reel_id = plan["reel_id"]
        assert plan["creative_direction"] is not None

        rep = client.get(f"/api/projects/{project_id}/reels/{reel_id}/creative-report")
        assert rep.status_code == 200
        rep_json = rep.json()
        assert rep_json["report"]["reel_id"] == reel_id
        assert "creative_reasoning" in rep_json["report"]
        assert "Story Summary" in rep_json["markdown"]

        # 5. Apply user music selection + intensity + preserve_original_audio override
        upd = client.post(
            f"/api/projects/{project_id}/reels/{reel_id}/creative",
            json={
                "selected_music_id": uploaded_cand["candidate_id"],
                "music_output_mode": "licensed_music_mix",
                "music_intensity": 0.6,
                "preserve_original_audio": False,
                "regenerate": True,
                "rerender": True,
            },
        )
        assert upd.status_code == 200
        upd_data = upd.json()
        assert upd_data["plan"]["sound_design"]["music_output_mode"] == "licensed_music_mix"
        assert upd_data["plan"]["sound_design"]["preserve_original_audio"] is False
        assert upd_data["qc"]["passed"] is True

        # 6. Disable music cleanly without re-render failure
        dis = client.post(
            f"/api/projects/{project_id}/reels/{reel_id}/creative",
            json={
                "music_output_mode": "disabled",
                "music_intensity": 0.0,
                "preserve_original_audio": True,
                "regenerate": True,
                "rerender": False,
            },
        )
        assert dis.status_code == 200
        assert dis.json()["plan"]["sound_design"]["music_output_mode"] == "disabled"
