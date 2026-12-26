"""The review loop ships the best cut it rendered; a revision that buys nothing is dropped."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.config.settings import AppSettings
from app.models.common import ApprovalStatus, PlatformTarget
from app.models.plan import EditDecisionPlan, SoundDesignSpec, TimelineSegmentPlan
from app.models.project import ProjectCreate
from app.models.qc import CreativeQCReport, QCReport, RenderArtifact
from app.orchestrator import pipeline
from app.orchestrator.pipeline import StudioOrchestrator
from engine.audio_intelligence.transcriber import NullTranscriber


def _run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scores: dict[int, float]
) -> tuple[StudioOrchestrator, EditDecisionPlan, list[int]]:
    """Run the loop with scripted review scores per revision. Returns the shipped plan."""
    settings = AppSettings(workspace_root=tmp_path / "ws")
    settings.ensure_runtime_dirs()
    orch = StudioOrchestrator(settings=settings, transcriber=NullTranscriber())
    project = orch.projects.create(
        ProjectCreate(
            name="Loop",
            source_folder=str(tmp_path),
            requested_reels=1,
            platforms=[PlatformTarget.INSTAGRAM_REELS],
        )
    )
    reel_id = f"{project.project_id}_reel_01"
    plan = EditDecisionPlan(
        reel_id=reel_id,
        project_id=project.project_id,
        title="Loop",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=3.0,
        genre="sports",
        style_preset="cinematic",
        hook_text="Hook",
        hook_rationale="Because",
        timeline_segments=[
            TimelineSegmentPlan(asset_id="a1", source_in=0.0, source_out=3.0, rationale="only")
        ],
        sound_design=SoundDesignSpec(),
    )
    rendered: list[int] = []

    def fake_render(**kw: Any) -> tuple[None, QCReport, CreativeQCReport, list[RenderArtifact]]:
        cut: EditDecisionPlan = kw["plan"]
        rendered.append(cut.revision)
        qc = QCReport(reel_id=reel_id, output_path=f"rev{cut.revision}.mp4", passed=True)
        cqc = CreativeQCReport(
            reel_id=reel_id,
            revision=cut.revision,
            output_path=f"rev{cut.revision}.mp4",
            technical_passed=True,
            creative_passed=True,
            overall_score=scores[cut.revision],
            weaknesses=["one soft shot"],
        )
        art = RenderArtifact(
            reel_id=reel_id,
            project_id=project.project_id,
            revision=cut.revision,
            platform_target=PlatformTarget.INSTAGRAM_REELS,
            video_path=f"rev{cut.revision}.mp4",
            thumbnail_path="thumb.jpg",
            report_path="report.md",
            duration_sec=3.0,
            encoder_used="libx264",
            qc_passed=True,
            creative_qc_passed=True,
            creative_score=scores[cut.revision],
            approval_status=ApprovalStatus.PENDING_REVIEW,
        )
        orch.qc_reports.save(qc)
        orch.creative_qc_reports.save(cqc)
        orch.plans.save_render_artifact(art)
        return None, qc, cqc, [art]

    def fake_fix(plan: EditDecisionPlan, **_kw: Any) -> tuple[EditDecisionPlan, list[str]]:
        return plan.model_copy(update={"revision": plan.revision + 1}), ["swapped a shot"]

    monkeypatch.setattr(orch, "_render_evaluate_and_save", fake_render)
    monkeypatch.setattr(pipeline, "apply_targeted_creative_fixes", fake_fix)
    monkeypatch.setattr(pipeline, "write_project_report", lambda **_kw: None)
    monkeypatch.setattr(
        pipeline, "probe_hardware", lambda _s: SimpleNamespace(selected_video_encoder="libx264")
    )
    monkeypatch.setattr(orch, "get_project_reference_profile", lambda _pid=None: None)
    orch.plans.save(plan)
    job = orch.jobs.create(project.project_id)
    plans = [plan]
    summary: Any = SimpleNamespace(candidates=[], genre_prediction=None, feasibility=None)
    orch.render_and_qc_all(project.project_id, job.job_id, plans, summary)
    return orch, plans[0], rendered


@pytest.mark.parametrize(
    ("scores", "shipped"),
    [
        ({1: 0.80, 2: 0.80, 3: 0.70}, 1),  # a tie buys nothing: the earlier cut stays
        ({1: 0.70, 2: 0.85, 3: 0.85}, 2),  # better, then a tie: the first of the best
        ({1: 0.70, 2: 0.75, 3: 0.90}, 3),  # each one better: the last
        ({1: 0.90, 2: 0.60, 3: 0.50}, 1),  # revisions made it worse
    ],
)
def test_the_best_rendered_cut_ships_and_becomes_the_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scores: dict[int, float], shipped: int
) -> None:
    orch, plan, rendered = _run(tmp_path, monkeypatch, scores)
    assert rendered == [1, 2, 3]
    assert plan.revision == shipped
    stored = orch.plans.get(plan.reel_id)
    assert stored is not None and stored.revision == shipped
    # Everything a reader asks for as "latest" belongs to the cut that shipped.
    review = orch.creative_qc_reports.get_latest(plan.reel_id)
    assert review is not None and review.revision == shipped
    assert review.overall_score == scores[shipped]
    tech = orch.qc_reports.get_latest(plan.reel_id)
    assert tech is not None and tech.output_path == f"rev{shipped}.mp4"
    artifacts = orch.plans.list_render_artifacts(plan.project_id)
    assert [a.revision for a in artifacts] == [shipped]
    assert artifacts[0].video_path == f"rev{shipped}.mp4"
