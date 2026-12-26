"""What happens to a reel after it was first made: re-cuts, revisions, music changes, uploads."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.config.settings import AppSettings
from app.models.common import PlatformTarget
from app.models.plan import EditDecisionPlan, RevisionRequest
from app.models.project import ProjectCreate
from app.models.qc import CreativeQCReport, QCReport, RevisionSnapshot
from app.orchestrator import pipeline
from app.orchestrator.pipeline import StudioOrchestrator, _beat_planning_scope
from engine.audio_intelligence.transcriber import NullTranscriber
from tests.fixtures.media_factory import create_beat_track
from tests.unit.test_director_beat_plan import _build
from tests.unit.test_pipeline_revision_choice import _run


@pytest.fixture
def studio(tmp_path: Path) -> tuple[StudioOrchestrator, str]:
    settings = AppSettings(workspace_root=tmp_path / "ws")
    settings.ensure_runtime_dirs()
    orch = StudioOrchestrator(settings=settings, transcriber=NullTranscriber())
    project = orch.projects.create(
        ProjectCreate(
            name="Lifecycle",
            source_folder=str(tmp_path),
            requested_reels=1,
            platforms=[PlatformTarget.INSTAGRAM_REELS],
        )
    )
    pipeline._MUSIC_REFRESH_FAILED.clear()
    return orch, project.project_id


def _locked(project_id: str, reel: int = 1) -> EditDecisionPlan:
    """A beat-locked plan as the director makes it, filed under the given project."""
    return _build().model_copy(
        update={"project_id": project_id, "reel_id": f"{project_id}_reel_{reel:02d}"}
    )


def _snapshot(plan: EditDecisionPlan, revision: int) -> RevisionSnapshot:
    return RevisionSnapshot(
        project_id=plan.project_id,
        reel_id=plan.reel_id,
        revision=revision,
        video_path=f"rev{revision}.mp4",
        thumbnail_path="thumb.jpg",
    )


def test_a_single_draft_still_stays_clear_of_what_other_reels_show() -> None:
    summary: Any = SimpleNamespace(candidates=["every scored moment"])
    draft: Any = SimpleNamespace(reel_id="r1", candidates=[])
    claimed = [("clip_22", 3.0, 4.5)]
    strict: Any = SimpleNamespace(allow_clip_reuse=False)
    assert _beat_planning_scope(strict, summary, [draft], draft, claimed) == (
        summary.candidates, claimed,
    )  # fmt: skip
    assert _beat_planning_scope(strict, summary, [draft], draft, []) == (summary.candidates, None)
    sharing: Any = SimpleNamespace(allow_clip_reuse=True)
    assert _beat_planning_scope(sharing, summary, [draft], draft, claimed) == (
        summary.candidates, None,
    )  # fmt: skip


def test_recuts_rebuild_the_reels_that_were_really_generated(
    studio: tuple[StudioOrchestrator, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, pid = studio
    one, two, stale = _locked(pid, 1), _locked(pid, 2), _locked(pid, 3)
    for plan in (one, two, stale):
        orch.plans.save(plan)
    # Never recorded (an older project): every other stored reel counts as claimed.
    assert orch._generated_reel_ids(pid) == []
    everything = len(two.timeline_segments) + len(stale.timeline_segments)
    assert len(orch._claimed_by_other_reels(pid, one.reel_id)) == everything
    # The last run made two reels although the project asks for one; reel 3 is from before.
    orch.cache.put(pid, pipeline._GENERATION_KEY, pipeline._GENERATION_TYPE,
                   {"reel_ids": [one.reel_id, two.reel_id]})  # fmt: skip
    claimed = orch._claimed_by_other_reels(pid, one.reel_id)
    assert claimed == [(t.asset_id, t.source_in, t.source_out) for t in two.timeline_segments]
    asked: dict[str, Any] = {}

    def fake_drafts(**kw: Any) -> list[Any]:
        asked.update(kw)
        return []

    monkeypatch.setattr(pipeline, "build_reel_drafts", fake_drafts)
    project = orch.projects.get(pid)
    assert project is not None and project.requested_reels == 1
    summary: Any = SimpleNamespace(candidates=[], feasibility=None)
    orch._draft_for_reel(project, one, summary, [], None)
    assert asked["target_count"] == 2


def test_a_revision_after_the_loop_shipped_an_earlier_cut_gets_an_unused_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Revisions 2 and 3 scored worse, so revision 1 shipped; their files and rows remain.
    orch, shipped, rendered = _run(tmp_path, monkeypatch, {1: 0.90, 2: 0.60, 3: 0.50, 4: 0.95})
    assert shipped.revision == 1 and rendered == [1, 2, 3]
    for number in rendered:
        orch.revision_snapshots.save(_snapshot(shipped, number))
    assert orch._next_revision(shipped) == 4
    monkeypatch.setattr(pipeline, "write_reel_creative_report", lambda *_a, **_kw: None)
    monkeypatch.setattr(orch, "_write_canonical_edl", lambda *_a, **_kw: None)
    revised, _artifact, _qc = orch.revise_and_rerender(
        shipped.project_id, shipped.reel_id, RevisionRequest(feedback_text="warmer colour")
    )
    assert revised.revision == 4 and rendered == [1, 2, 3, 4]
    stored = orch.plans.get(shipped.reel_id)
    assert stored is not None and stored.revision == 4


def test_the_repair_loop_never_reuses_a_number_from_an_earlier_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, shipped, rendered = _run(tmp_path, monkeypatch, {1: 0.90, 2: 0.60, 3: 0.50})
    for number in rendered:
        orch.revision_snapshots.save(_snapshot(shipped, number))
    # The loop runs again from the shipped revision 1: its repairs must not become 2 and 3.
    rendered.clear()
    scores = {1: 0.90, 4: 0.60, 5: 0.50}

    def fake_render(**kw: Any) -> Any:
        cut: EditDecisionPlan = kw["plan"]
        rendered.append(cut.revision)
        orch.revision_snapshots.save(_snapshot(cut, cut.revision))
        qc = QCReport(reel_id=cut.reel_id, output_path=f"rev{cut.revision}.mp4", passed=True)
        cqc = CreativeQCReport(
            reel_id=cut.reel_id,
            revision=cut.revision,
            output_path=f"rev{cut.revision}.mp4",
            technical_passed=True,
            creative_passed=True,
            overall_score=scores[cut.revision],
            weaknesses=["one soft shot"],
        )
        return None, qc, cqc, []

    monkeypatch.setattr(orch, "_render_evaluate_and_save", fake_render)
    job = orch.jobs.create(shipped.project_id)
    summary: Any = SimpleNamespace(candidates=[], genre_prediction=None, feasibility=None)
    orch.render_and_qc_all(shipped.project_id, job.job_id, [shipped], summary)
    assert rendered == [1, 4, 5]


def test_a_recut_never_moves_a_reel_onto_another_track(
    studio: tuple[StudioOrchestrator, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, pid = studio
    plan = _locked(pid)
    assert plan.beat_lock is not None
    project = orch.projects.get(pid)
    draft: Any = SimpleNamespace(reel_id=plan.reel_id, candidates=[])
    summary: Any = SimpleNamespace(candidates=[], genre_prediction=None)
    monkeypatch.setattr(orch.cache, "get_project_summary", lambda _pid: summary)
    monkeypatch.setattr(orch, "_draft_for_reel", lambda *_a, **_kw: ([draft], draft))
    monkeypatch.setattr(orch, "get_project_reference_profile", lambda _pid=None: None)
    monkeypatch.setattr(orch, "get_project_music_pool", lambda _pid=None: [])
    faster = plan.model_copy(
        update={"beat_lock": plan.beat_lock.model_copy(update={"pace": 1})}
    )
    monkeypatch.setattr(pipeline, "build_edit_decision_plan", lambda **_kw: faster)
    assert orch._replan_beat_pace(project, plan, 1) is faster  # type: ignore[arg-type]
    # The reel's own track left the pool, so the director fell back to another one.
    elsewhere = faster.model_copy(
        update={
            "beat_lock": plan.beat_lock.model_copy(update={"music_candidate_id": "usr_other"})
        }
    )
    monkeypatch.setattr(pipeline, "build_edit_decision_plan", lambda **_kw: elsewhere)
    assert orch._replan_beat_pace(project, plan, 1) is None  # type: ignore[arg-type]


def test_music_turned_down_to_nothing_on_a_kept_timeline_is_treated_as_no_music(
    studio: tuple[StudioOrchestrator, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, pid = studio
    plan = _locked(pid)
    orch.plans.save(plan)
    assert any(s.mute_audio or s.audio_gain_db != 0.0 for s in plan.timeline_segments)
    monkeypatch.setattr(pipeline, "write_reel_creative_report", lambda *_a, **_kw: None)
    after, _artifact, _qc = orch.update_reel_creative_plan(
        pid, plan.reel_id, music_intensity=0.0, regenerate=False, rerender=False
    )
    sound = after.sound_design
    assert sound.music_output_mode == "clean_export" and sound.music_track_path is None
    assert after.beat_lock is None and "no longer carries music" in after.beat_note
    assert all(not s.mute_audio and s.audio_gain_db == 0.0 for s in after.timeline_segments)
    assert after.creative_direction is not None
    kinds = {d.decision_type for d in after.creative_direction.beat_sync_decisions}
    assert not kinds & {"beat_cut", "drop_transition"}
    # A quiet but audible level keeps the reel as it is.
    orch.plans.save(plan)
    quiet, _artifact, _qc = orch.update_reel_creative_plan(
        pid, plan.reel_id, music_intensity=0.2, regenerate=False, rerender=False
    )
    assert quiet.beat_lock is not None and quiet.sound_design.music_intensity == 0.2
    assert quiet.timeline_segments == plan.timeline_segments


def test_a_report_never_shows_another_revisions_measurements(
    studio: tuple[StudioOrchestrator, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    orch, pid = studio
    plan = _locked(pid)
    orch.plans.save(plan)

    def reviews(revision: int) -> tuple[QCReport, CreativeQCReport]:
        out = f"rev{revision}.mp4"
        qc = QCReport(reel_id=plan.reel_id, revision=revision, output_path=out, passed=True)
        cqc = CreativeQCReport(
            reel_id=plan.reel_id, revision=revision, output_path=out,
            technical_passed=True, creative_passed=True, overall_score=0.9,
        )  # fmt: skip
        return qc, cqc

    qc1, cqc1 = reviews(1)
    orch.qc_reports.save(qc1)
    orch.creative_qc_reports.save(cqc1)
    seen: list[tuple[Any, Any]] = []

    def fake_report(_plan: Any, _project: Any, _settings: Any, **kw: Any) -> tuple[Path, Path]:
        seen.append((kw.get("qc"), kw.get("creative_qc")))
        base = orch.settings.tmp_dir
        (base / "r.json").write_text("{}", encoding="utf-8")
        (base / "r.md").write_text("report", encoding="utf-8")
        return base / "r.json", base / "r.md"

    monkeypatch.setattr(pipeline, "write_reel_creative_report", fake_report)
    orch.get_reel_creative_report(pid, plan.reel_id)
    assert seen[-1][0] is not None and seen[-1][1] is not None  # revision 1: its own reviews
    # The plan moves on to revision 2 without a render: revision 1's numbers do not apply.
    orch.plans.save(plan.model_copy(update={"revision": 2}))
    orch.get_reel_creative_report(pid, plan.reel_id)
    assert seen[-1] == (None, None)
    # A technical report stored before revisions were recorded is matched through its file.
    old = QCReport(reel_id=plan.reel_id, output_path="rev2.mp4", passed=True)
    orch.qc_reports.save(old)
    orch.creative_qc_reports.save(reviews(2)[1])
    orch.get_reel_creative_report(pid, plan.reel_id)
    assert seen[-1][0] is not None and seen[-1][0].output_path == "rev2.mp4"
    assert seen[-1][1] is not None and seen[-1][1].revision == 2


def test_new_audio_under_an_old_name_never_replaces_the_track_a_reel_is_cut_to(
    studio: tuple[StudioOrchestrator, str], tmp_path: Path
) -> None:
    orch, pid = studio
    first = create_beat_track(tmp_path / "a.wav", duration_sec=24.0, bpm=120.0).read_bytes()
    second = create_beat_track(tmp_path / "b.wav", duration_sec=24.0, bpm=100.0).read_bytes()
    one = orch.register_user_music(pid, "night_drive.wav", first, True, "own work")
    # A re-edit uploaded under the same name: stored timing of the first must stay true.
    two = orch.register_user_music(pid, "night_drive.wav", second, True, "own work")
    assert one.track_path and two.track_path and one.track_path != two.track_path
    assert one.candidate_id != two.candidate_id
    assert Path(one.track_path).read_bytes() == first
    assert Path(two.track_path).name == "night_drive_2.wav"
    assert one.bpm == pytest.approx(120.0, abs=0.5) and two.bpm == pytest.approx(100.0, abs=0.5)
    assert two.title == one.title  # the numbered file name is not shown as the title
    # The very same audio again is the same track, not a third copy.
    again = orch.register_user_music(pid, "night_drive.wav", second, True, "own work")
    assert again.track_path == two.track_path
    folder = orch.settings.user_music_dir / pid
    assert sorted(p.name for p in folder.glob("*.wav")) == ["night_drive.wav", "night_drive_2.wav"]


def test_an_upload_that_cannot_be_read_is_refused_and_leaves_nothing_behind(
    studio: tuple[StudioOrchestrator, str],
) -> None:
    orch, pid = studio
    broken = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 10  # a WAV header cut off early
    with pytest.raises(ValueError, match="could not be read"):
        orch.register_user_music(pid, "broken.wav", broken, True, "own work")
    folder = orch.settings.user_music_dir / pid
    assert list(folder.glob("broken*")) == []
    assert orch.get_project_music_pool(pid) is not None
    assert not any(c.title == "Broken" for c in orch.get_project_music_pool(pid))
