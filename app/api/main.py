"""Localhost-bound FastAPI backend for Universal AI Reel Studio."""

from __future__ import annotations

import base64
import binascii
import os
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config.hardware import probe_hardware
from app.config.logging import configure_logging
from app.config.migration import migrate_workspace_layout
from app.config.settings import AppSettings
from app.models.common import ApprovalStatus
from app.models.plan import MusicOutputMode, RevisionRequest
from app.models.project import ProjectCreate, ProjectUpdate
from app.orchestrator.pipeline import StudioOrchestrator
from app.security.paths import PathSecurityError, validate_contained_path, validate_source_folder
from engine.audio_intelligence.transcriber import TranscriberProtocol
from engine.creative_director.edit_style import load_styles
from engine.ingestion.downloader import TargetMediaKind
from engine.rendering.resolve_export import probe_davinci_resolve


class RunRequest(BaseModel):
    """Parameters to launch planning/rendering after or alongside analysis."""

    target_count: int | None = Field(default=None, ge=1, le=25)
    background: bool = False


class ReviewDecisionPayload(BaseModel):
    """Manual approval or rejection verdict for a rendered Reel."""

    status: ApprovalStatus
    feedback_text: str = Field(default="", max_length=1000)


class MusicUploadPayload(BaseModel):
    """Base64-encoded user audio upload with explicit licensing confirmation."""

    filename: str = Field(..., min_length=3, max_length=160)
    content_base64: str = Field(..., min_length=4)
    license_verified: bool = False
    license_terms: str = Field(default="", max_length=400)
    title: str | None = Field(default=None, max_length=120)
    artist: str | None = Field(default=None, max_length=120)


class CreativeOverridePayload(BaseModel):
    """User creative adjustment or regeneration controls for a Reel."""

    selected_music_id: str | None = None
    music_output_mode: MusicOutputMode | None = None
    music_intensity: float = Field(default=0.45, ge=0.0, le=1.0)
    preserve_original_audio: bool = True
    regenerate: bool = True
    rerender: bool = True


class TrendRefreshPayload(BaseModel):
    """Optional filters for refreshing trends across configured providers."""

    genre: str | None = None
    platform: str | None = None


class ReferenceAnalyzePayload(BaseModel):
    """Optional overrides when scanning creative reference media."""

    references_folder: str | None = None
    subfolder: str | None = None


class UrlIngestPayload(BaseModel):
    """Permitted external HTTPS media ingestion request via yt-dlp."""

    url: str = Field(..., min_length=10, max_length=2000)
    permitted: bool = False
    target_kind: TargetMediaKind = "raw_footage"
    subfolder: str | None = Field(default=None, max_length=80)


def _get_orch(request: Request) -> StudioOrchestrator:
    return request.app.state.orchestrator  # type: ignore[no-any-return]


OrchDep = Annotated[StudioOrchestrator, Depends(_get_orch)]


def create_app(
    settings: AppSettings | None = None,
    transcriber: TranscriberProtocol | None = None,
) -> FastAPI:
    """Create FastAPI app instance with isolated settings and single-worker executor."""
    cfg = settings or AppSettings()
    cfg.ensure_runtime_dirs()
    cfg.apply_runtime_env()
    configure_logging(cfg.logs_dir)

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reel-worker")
    orch = StudioOrchestrator(cfg, transcriber=transcriber)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        recovered = orch.recover_on_startup()
        application.state.recovered_jobs = [j.job_id for j in recovered]
        application.state.orchestrator = orch
        application.state.executor = executor
        yield
        executor.shutdown(wait=False)

    app = FastAPI(
        title="Universal AI Reel Studio API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.orchestrator = orch
    app.state.executor = executor
    app.state.recovered_jobs = []

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    def health(studio: OrchDep, request: Request) -> dict[str, Any]:
        hw = probe_hardware(studio.settings)
        return {
            "status": "ok",
            "hardware": hw.model_dump(),
            "recovered_jobs": getattr(request.app.state, "recovered_jobs", []),
            "gemini_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "default_paths": {
                "raw_footage_dir": str(studio.settings.raw_footage_dir),
                "references_dir": str(studio.settings.references_dir),
                "export_dir": str(studio.settings.export_dir),
            },
        }

    @app.get("/api/genres")
    def list_genres(studio: OrchDep) -> dict[str, Any]:
        return {
            "genres": [p.model_dump() for p in studio.registry.profiles.values()],
        }

    @app.get("/api/trends")
    def list_trends(
        studio: OrchDep,
        genre: str | None = None,
        include_stale: bool = True,
    ) -> dict[str, Any]:
        matches = studio.trends.query(genre=genre, include_stale=include_stale)
        return {"trends": [m.model_dump() for m in matches]}

    @app.post("/api/trends/refresh")
    def refresh_trends(body: TrendRefreshPayload, studio: OrchDep) -> dict[str, Any]:
        summary = studio.refresh_trends(genre=body.genre, platform=body.platform)
        return {"summary": summary.model_dump()}

    @app.get("/api/music/catalog")
    def list_music_catalog(
        studio: OrchDep,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        candidates = studio.get_project_music_pool(project_id=project_id)
        return {"candidates": [c.model_dump() for c in candidates]}

    @app.get("/api/preferences")
    def get_preferences(studio: OrchDep) -> dict[str, Any]:
        return {
            "preferences": studio.calibrator.get_effective_preferences(),
            "weights": studio.calibrator.get_effective_weights().normalized(),
        }

    @app.get("/api/projects")
    def list_projects(studio: OrchDep) -> dict[str, Any]:
        return {"projects": [p.model_dump() for p in studio.projects.list_all()]}

    @app.get("/api/edit-styles")
    def list_edit_styles() -> dict[str, Any]:
        """Edit styles a project may name, with the genres that pick them automatically."""
        return {
            "styles": [
                {"name": s.name, "label": s.label or s.name, "genres": s.genres}
                for s in load_styles().values()
            ]
        }

    def _require_known_style(name: str | None) -> None:
        if name is not None and name not in {"auto", "classic", *load_styles()}:
            raise HTTPException(status_code=422, detail=f"Unknown edit style '{name}'")

    @app.post("/api/projects", status_code=status.HTTP_201_CREATED)
    def create_project(payload: ProjectCreate, studio: OrchDep) -> dict[str, Any]:
        _require_known_style(payload.edit_style)
        raw_src = payload.source_folder.strip()
        if raw_src in {"", "raw footage", "raw_footage"}:
            raw_src = str(studio.settings.raw_footage_dir)
        try:
            validated_folder = validate_source_folder(raw_src)
            validated_refs = (
                str(validate_source_folder(payload.references_folder))
                if payload.references_folder
                else str(studio.settings.references_dir)
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        safe_payload = payload.model_copy(
            update={"source_folder": str(validated_folder), "references_folder": validated_refs}
        )
        project = studio.projects.create(safe_payload)
        return {"project": project.model_dump()}

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str, studio: OrchDep) -> dict[str, Any]:
        project = studio.projects.get(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        return {"project": project.model_dump()}

    @app.patch("/api/projects/{project_id}")
    def update_project(
        project_id: str,
        patch: ProjectUpdate,
        studio: OrchDep,
    ) -> dict[str, Any]:
        _require_known_style(patch.edit_style)
        updated = studio.projects.update(project_id, patch)
        if updated is None:
            raise HTTPException(status_code=404, detail="Project not found")
        return {"project": updated.model_dump()}

    @app.get("/api/references")
    def get_references_profile(
        studio: OrchDep,
        project_id: str | None = None,
        subfolder: str | None = None,
    ) -> dict[str, Any]:
        try:
            profile = studio.analyze_project_references(project_id=project_id, subfolder=subfolder)
        except PathSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"reference_profile": profile.model_dump()}

    @app.post("/api/projects/{project_id}/references/analyze")
    def analyze_project_references(
        project_id: str,
        body: ReferenceAnalyzePayload,
        studio: OrchDep,
    ) -> dict[str, Any]:
        if studio.projects.get(project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found")
        try:
            profile = studio.analyze_project_references(
                project_id=project_id,
                references_folder=body.references_folder,
                subfolder=body.subfolder,
            )
        except PathSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"reference_profile": profile.model_dump()}

    @app.post("/api/media/ingest-url", status_code=status.HTTP_201_CREATED)
    def ingest_permitted_url(body: UrlIngestPayload, studio: OrchDep) -> dict[str, Any]:
        try:
            res = studio.ingest_permitted_url(
                url=body.url,
                permitted=body.permitted,
                target_kind=body.target_kind,
                subfolder=body.subfolder,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, PathSecurityError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"download": res.model_dump()}

    @app.post("/api/workspace/migrate")
    def migrate_workspace(
        studio: OrchDep,
        remove_empty_legacy: bool = False,
    ) -> dict[str, Any]:
        report = migrate_workspace_layout(
            studio.settings,
            remove_empty_legacy=remove_empty_legacy,
        )
        return {"migration": report.model_dump()}

    @app.post("/api/projects/{project_id}/analyze")
    def analyze_project(project_id: str, studio: OrchDep) -> dict[str, Any]:
        if studio.projects.get(project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found")
        job = studio.jobs.create(project_id)
        summary = studio.run_analysis(project_id, job_id=job.job_id)
        ref_profile = studio.get_project_reference_profile(project_id)
        return {
            "job_id": job.job_id,
            "summary": summary.model_dump(),
            "reference_profile": ref_profile.model_dump() if ref_profile else None,
        }

    @app.post("/api/projects/{project_id}/run")
    def run_project(
        project_id: str,
        body: RunRequest,
        studio: OrchDep,
        request: Request,
    ) -> dict[str, Any]:
        if studio.projects.get(project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found")
        job = studio.jobs.create(project_id)
        if body.background:
            pool: ThreadPoolExecutor = request.app.state.executor
            pool.submit(
                studio.run_full_pipeline,
                project_id,
                job.job_id,
                body.target_count,
            )
            return {"job_id": job.job_id, "status": "queued"}

        result = studio.run_full_pipeline(
            project_id,
            job_id=job.job_id,
            target_count=body.target_count,
        )
        return {
            "job_id": job.job_id,
            "summary": result["summary"].model_dump(),
            "plans": [p.model_dump() for p in result["plans"]],
            "artifacts": [a.model_dump() for a in result["artifacts"]],
            "qc_reports": [q.model_dump() for q in result["qc_reports"]],
            "creative_qc_reports": [
                c.model_dump() for c in result.get("creative_qc_reports", [])
            ],
            "revisions": [r.model_dump() for r in result.get("revisions", [])],
        }

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, studio: OrchDep) -> dict[str, Any]:
        job = studio.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job.model_dump()}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, studio: OrchDep) -> dict[str, Any]:
        if not studio.jobs.request_cancel(job_id):
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job_id": job_id, "cancel_requested": True}

    @app.get("/api/projects/{project_id}/summary")
    def get_summary(project_id: str, studio: OrchDep) -> dict[str, Any]:
        summary = studio.cache.get_project_summary(project_id)
        if summary is None:
            raise HTTPException(status_code=404, detail="Analysis summary not found")
        return {"summary": summary.model_dump()}

    @app.get("/api/projects/{project_id}/reels")
    def list_project_reels(project_id: str, studio: OrchDep) -> dict[str, Any]:
        if studio.projects.get(project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found")
        plans = studio.plans.list_by_project(project_id)
        artifacts = studio.plans.list_render_artifacts(project_id)
        qc_map: dict[str, Any] = {}
        cqc_map: dict[str, Any] = {}
        for p in plans:
            qc = studio.qc_reports.get_latest(p.reel_id)
            if qc:
                qc_map[p.reel_id] = qc.model_dump()
            cqc = studio.creative_qc_reports.get_latest(p.reel_id)
            if cqc:
                cqc_map[p.reel_id] = cqc.model_dump()
        revisions = studio.revision_snapshots.list_by_project(project_id)
        return {
            "plans": [p.model_dump() for p in plans],
            "artifacts": [a.model_dump() for a in artifacts],
            "qc_reports": qc_map,
            "creative_qc_reports": cqc_map,
            "revisions": [r.model_dump() for r in revisions],
            "resolve_status": probe_davinci_resolve(),
        }

    @app.get("/api/projects/{project_id}/revisions")
    def list_project_revisions(project_id: str, studio: OrchDep) -> dict[str, Any]:
        if studio.projects.get(project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found")
        revisions = studio.revision_snapshots.list_by_project(project_id)
        return {"revisions": [r.model_dump() for r in revisions]}

    @app.post("/api/projects/{project_id}/reels/{reel_id}/review")
    def review_reel(
        project_id: str,
        reel_id: str,
        body: ReviewDecisionPayload,
        studio: OrchDep,
    ) -> dict[str, Any]:
        try:
            return studio.submit_review(
                project_id,
                reel_id,
                body.status,
                feedback_text=body.feedback_text,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/reels/{reel_id}/revise")
    def revise_reel(
        project_id: str,
        reel_id: str,
        body: RevisionRequest,
        studio: OrchDep,
    ) -> dict[str, Any]:
        try:
            revised, artifact, qc = studio.revise_and_rerender(project_id, reel_id, body)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        cqc = studio.creative_qc_reports.get_latest(reel_id)
        revisions = studio.revision_snapshots.list_by_reel(reel_id)
        return {
            "plan": revised.model_dump(),
            "artifact": artifact.model_dump(),
            "qc": qc.model_dump(),
            "creative_qc": cqc.model_dump() if cqc else None,
            "revisions": [r.model_dump() for r in revisions],
        }

    @app.post("/api/projects/{project_id}/music/upload", status_code=status.HTTP_201_CREATED)
    def upload_project_music(
        project_id: str,
        body: MusicUploadPayload,
        studio: OrchDep,
    ) -> dict[str, Any]:
        try:
            raw_bytes = base64.b64decode(body.content_base64.encode("ascii"), validate=True)
        except (ValueError, binascii.Error) as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 audio payload") from exc

        try:
            candidate = studio.register_user_music(
                project_id=project_id,
                filename=body.filename,
                raw_bytes=raw_bytes,
                license_verified=body.license_verified,
                license_terms=body.license_terms,
                title=body.title,
                artist=body.artist,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PathSecurityError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"candidate": candidate.model_dump()}

    @app.post("/api/projects/{project_id}/reels/{reel_id}/creative")
    def update_reel_creative(
        project_id: str,
        reel_id: str,
        body: CreativeOverridePayload,
        studio: OrchDep,
    ) -> dict[str, Any]:
        try:
            plan, artifact, qc = studio.update_reel_creative_plan(
                project_id=project_id,
                reel_id=reel_id,
                selected_music_id=body.selected_music_id,
                music_output_mode=body.music_output_mode,
                music_intensity=body.music_intensity,
                preserve_original_audio=body.preserve_original_audio,
                regenerate=body.regenerate,
                rerender=body.rerender,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PathSecurityError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        cqc = studio.creative_qc_reports.get_latest(reel_id) if qc else None
        revisions = studio.revision_snapshots.list_by_reel(reel_id)
        return {
            "plan": plan.model_dump(),
            "artifact": artifact.model_dump() if artifact else None,
            "qc": qc.model_dump() if qc else None,
            "creative_qc": cqc.model_dump() if cqc else None,
            "revisions": [r.model_dump() for r in revisions],
        }

    @app.get("/api/projects/{project_id}/reels/{reel_id}/creative-report")
    def get_reel_creative_report(
        project_id: str,
        reel_id: str,
        studio: OrchDep,
    ) -> dict[str, Any]:
        try:
            report_json, report_md = studio.get_reel_creative_report(project_id, reel_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"report": report_json, "markdown": report_md}

    @app.get("/api/projects/{project_id}/reference-video")
    def serve_reference_video(project_id: str, studio: OrchDep) -> FileResponse:
        project = studio.projects.get(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        refs_root = Path(project.references_folder or studio.settings.references_dir)
        search_root = (
            refs_root / project.reference_subfolder
            if project.reference_subfolder
            else refs_root
        )
        if not search_root.exists():
            raise HTTPException(status_code=404, detail="References directory not found")
        video_exts = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
        ref_files = sorted(
            p
            for p in search_root.rglob("*")
            if p.is_file() and p.suffix.lower() in video_exts
        )
        if not ref_files:
            raise HTTPException(status_code=404, detail="No reference video available")
        try:
            safe_path = validate_contained_path(ref_files[0], refs_root)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return FileResponse(path=safe_path, media_type="video/mp4", filename=safe_path.name)

    @app.get("/api/projects/{project_id}/media/{reel_id}/{kind}")
    def serve_output_media(
        project_id: str,
        reel_id: str,
        kind: str,
        studio: OrchDep,
        revision: int | None = None,
    ) -> FileResponse:
        if kind not in {"video", "thumbnail", "preview", "storyboard"}:
            raise HTTPException(status_code=400, detail="Unsupported media kind")
        raw_path: str | None = None
        if revision is not None:
            snaps = [
                s
                for s in studio.revision_snapshots.list_by_reel(reel_id)
                if s.revision == revision
            ]
            if not snaps:
                raise HTTPException(status_code=404, detail="Revision snapshot not found")
            snap = snaps[-1]
            if kind == "video":
                raw_path = snap.video_path
            elif kind == "thumbnail":
                raw_path = snap.thumbnail_path
            elif kind == "storyboard":
                raw_path = snap.storyboard_path
            else:
                raw_path = snap.preview_path or snap.video_path
        else:
            artifacts = [
                a
                for a in studio.plans.list_render_artifacts(project_id)
                if a.reel_id == reel_id
            ]
            if not artifacts:
                raise HTTPException(status_code=404, detail="Rendered Reel not found")
            if kind == "video":
                raw_path = artifacts[0].video_path
            elif kind == "thumbnail":
                raw_path = artifacts[0].thumbnail_path
            elif kind == "storyboard":
                raw_path = artifacts[0].storyboard_path
            else:
                raw_path = artifacts[0].preview_path or artifacts[0].video_path

        if not raw_path:
            raise HTTPException(status_code=404, detail=f"Missing {kind} artifact")
        try:
            safe_path = validate_contained_path(Path(raw_path), studio.settings.export_dir)
        except PathSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not safe_path.exists():
            raise HTTPException(status_code=404, detail="Output file missing")
        media_type = "image/jpeg" if kind in {"thumbnail", "storyboard"} else "video/mp4"
        return FileResponse(path=safe_path, media_type=media_type, filename=safe_path.name)

    dist_dir = cfg.workspace_root / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="studio-ui")

    return app


app = create_app()
