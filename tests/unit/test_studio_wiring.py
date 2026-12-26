"""How the studio edit is wired in: switches, cached tracks, cancelling, fallbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.config.settings import AppSettings
from app.models.common import JobStatus, PlatformTarget
from app.models.media import MediaAsset, MediaType
from app.models.motion import MotionTrack
from app.models.plan import CaptionLine, CaptionSpec, GraphicOverlaySpec, GraphicType
from app.models.project import ProjectCreate
from app.orchestrator.pipeline import PipelineCancelledError, StudioOrchestrator
from engine.audio_intelligence.transcriber import NullTranscriber
from engine.graphics import kinetic
from engine.media_intelligence import motion_track
from engine.rendering import renderer
from tests.unit.test_director_beat_plan import _build


def _studio(tmp_path: Path, **project: Any) -> tuple[StudioOrchestrator, str]:
    settings = AppSettings(workspace_root=tmp_path / "ws")
    settings.ensure_runtime_dirs()
    orch = StudioOrchestrator(settings=settings, transcriber=NullTranscriber())
    made = orch.projects.create(
        ProjectCreate(
            name="Wiring",
            source_folder=str(tmp_path),
            platforms=[PlatformTarget.INSTAGRAM_REELS],
            **project,
        )
    )
    return orch, made.project_id


def _asset(project_id: str) -> MediaAsset:
    return MediaAsset(
        asset_id="asset_a", project_id=project_id, filename="a.mp4", source_path="a.mp4",
        sha256_prefix="0" * 16, media_type=MediaType.VIDEO, file_size_bytes=1, duration_sec=4.0,
        width=1080, height=1920, fps=30.0,
    )  # fmt: skip


def _track() -> MotionTrack:
    return MotionTrack(asset_id="asset_a", rate=15.0)


def test_tracks_are_measured_once_and_a_failure_never_stops_the_reel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, pid = _studio(tmp_path)
    calls: list[int] = []

    def measure(assets: list[MediaAsset], **_kw: Any) -> dict[str, MotionTrack]:
        calls.append(len(assets))
        return {"asset_a": _track()}

    monkeypatch.setattr(motion_track, "track_clips", measure)
    first = orch._motion_tracks(pid, [_asset(pid)])
    again = orch._motion_tracks(pid, [_asset(pid)])
    assert calls == [1]  # the second call came from the cache
    assert first == again

    def broken(_assets: list[MediaAsset], **_kw: Any) -> dict[str, MotionTrack]:
        raise RuntimeError("decoder gave up")

    monkeypatch.setattr(motion_track, "track_clips", broken)
    other = _asset(pid).model_copy(update={"asset_id": "asset_b", "sha256_prefix": "1" * 16})
    assert orch._motion_tracks(pid, [other]) == {}


def test_a_cancelled_tracking_run_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, pid = _studio(tmp_path)
    monkeypatch.setattr(motion_track, "track_clips", lambda _a, **_k: {"asset_a": _track()})
    orch._motion_tracks(pid, [_asset(pid)], cancel_check=lambda: True)
    seen: list[int] = []
    monkeypatch.setattr(motion_track, "track_clips", lambda _a, **_k: seen.append(1) or {})
    orch._motion_tracks(pid, [_asset(pid)])
    assert seen == [1]


def test_the_classic_style_and_the_reference_switch_are_respected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, pid = _studio(tmp_path, edit_style="classic", reference_mode="off")
    project = orch.projects.get(pid)
    assert project is not None
    assert orch._studio_edit(project, "sports", [_asset(pid)], None) is None
    monkeypatch.setattr(
        orch, "get_project_reference_profile", lambda _pid: pytest.fail("references are off")
    )
    assert orch._reference_for(project) is None


def test_a_cancel_during_the_render_ends_as_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, pid = _studio(tmp_path)
    job = orch.jobs.create(pid)
    monkeypatch.setattr(orch, "run_analysis", lambda *_a, **_k: None)
    monkeypatch.setattr(orch, "generate_plans", lambda *_a, **_k: [])

    def render(*_a: Any, **_k: Any) -> None:
        orch.jobs.request_cancel(job.job_id)
        raise renderer.RenderError("Render cancelled while pre-rendering segments")

    monkeypatch.setattr(orch, "render_and_qc_all", render)
    with pytest.raises(PipelineCancelledError):
        orch.run_full_pipeline(pid, job_id=job.job_id)
    after = orch.jobs.get(job.job_id)
    assert after is not None
    assert after.status == JobStatus.CANCELLED


def test_type_that_cannot_be_animated_falls_back_to_the_still_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("no font has these letters")

    monkeypatch.setattr(kinetic, "render_title_clip", broken)
    monkeypatch.setattr(kinetic, "render_caption_clips", broken)
    card = GraphicOverlaySpec(
        overlay_id="t", graphic_type=GraphicType.KINETIC_TITLE, start_sec=0.2, end_sec=2.0,
        title="One more turn", animation="rise", rationale="test title",
    )  # fmt: skip
    lines = [CaptionLine(start_sec=0.0, end_sec=1.0, text="hello there")]
    captions = CaptionSpec(enabled=True, lines=lines, animation="word_pop")
    plan = _build().model_copy(update={"captions": captions})
    assert renderer._animated_placement(card, plan, tmp_path, "ffmpeg") is None
    assert renderer._animated_captions(plan, tmp_path, "ffmpeg") is None
    still = card.model_copy(update={"animation": ""})
    assert renderer._animated_placement(still, plan, tmp_path, "ffmpeg") is None
