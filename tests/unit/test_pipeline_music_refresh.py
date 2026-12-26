"""Old music analysis is refreshed before planning, and a bad track never stops the job."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config.settings import AppSettings
from app.models.common import PlatformTarget
from app.models.project import ProjectCreate
from app.orchestrator import pipeline
from app.orchestrator.pipeline import StudioOrchestrator
from engine.audio_intelligence.transcriber import NullTranscriber
from engine.music_intelligence.analyzer import ANALYSIS_VERSION
from tests.fixtures.media_factory import create_beat_track


@pytest.fixture
def studio(tmp_path: Path) -> tuple[StudioOrchestrator, str, Path]:
    """An orchestrator, a project and the sidecar of one registered track made stale."""
    settings = AppSettings(workspace_root=tmp_path / "ws")
    settings.ensure_runtime_dirs()
    orch = StudioOrchestrator(settings=settings, transcriber=NullTranscriber())
    project = orch.projects.create(
        ProjectCreate(
            name="Refresh",
            source_folder=str(tmp_path),
            requested_reels=1,
            platforms=[PlatformTarget.INSTAGRAM_REELS],
        )
    )
    track = create_beat_track(tmp_path / "beat.wav", duration_sec=24.0, bpm=120.0)
    orch.register_user_music(project.project_id, "beat.wav", track.read_bytes(), True, "own work")
    sidecar = next((settings.user_music_dir / project.project_id).glob("*.music.json"))
    old = json.loads(sidecar.read_text(encoding="utf-8"))
    old["bpm"] = 126.3  # the rough tempo an old analysis stored
    old["analysis"].update(
        {"analysis_version": 0, "beat_grid": None, "grid_drops": [], "grid_blocks": []}
    )
    sidecar.write_text(json.dumps(old), encoding="utf-8")
    pipeline._MUSIC_REFRESH_FAILED.clear()
    return orch, project.project_id, sidecar


def test_stale_analysis_is_redone_once(
    studio: tuple[StudioOrchestrator, str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, project_id, sidecar = studio
    stale = next(c for c in orch.get_project_music_pool(project_id) if c.track_path)
    assert stale.analysis is not None and stale.analysis.beat_grid is None

    assert orch.refresh_project_music_analysis(project_id) == 1
    fresh = next(c for c in orch.get_project_music_pool(project_id) if c.track_path)
    assert fresh.analysis is not None and fresh.analysis.analysis_version == ANALYSIS_VERSION
    grid = fresh.analysis.beat_grid
    assert grid is not None and grid.bpm == pytest.approx(120.0, abs=0.2)
    assert fresh.bpm == pytest.approx(120.0, abs=0.2)  # the candidate follows the measurement
    assert fresh.candidate_id == stale.candidate_id and fresh.license_verified
    assert not list(sidecar.parent.glob("*.tmp"))

    def never(*_a: object, **_k: object) -> None:
        raise AssertionError("an up-to-date track must not be analysed again")

    monkeypatch.setattr(pipeline, "analyze_music_file", never)
    assert orch.refresh_project_music_analysis(project_id) == 0


def test_unreadable_sidecar_and_missing_track_are_skipped(
    studio: tuple[StudioOrchestrator, str, Path],
) -> None:
    orch, project_id, sidecar = studio
    (sidecar.parent / "broken.wav.music.json").write_text("{not json", encoding="utf-8")
    gone = json.loads(sidecar.read_text(encoding="utf-8"))
    gone["track_path"] = str(sidecar.parent / "deleted.wav")
    (sidecar.parent / "deleted.wav.music.json").write_text(json.dumps(gone), encoding="utf-8")
    assert orch.refresh_project_music_analysis(project_id) == 1  # only the real track
    assert orch.refresh_project_music_analysis("proj_without_music") == 0


def test_failing_analysis_keeps_the_old_data_and_is_not_retried(
    studio: tuple[StudioOrchestrator, str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, project_id, sidecar = studio
    before = sidecar.read_text(encoding="utf-8")
    calls = 0

    def broken(*_a: object, **_k: object) -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("decoder crashed")

    monkeypatch.setattr(pipeline, "analyze_music_file", broken)
    assert orch.refresh_project_music_analysis(project_id) == 0
    assert orch.refresh_project_music_analysis(project_id) == 0
    assert calls == 1  # the same unchanged file is not tried again in this process
    assert sidecar.read_text(encoding="utf-8") == before
