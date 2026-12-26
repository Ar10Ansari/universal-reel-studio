"""SQLite persistence repositories with crash recovery and preference storage."""

from __future__ import annotations

import json
import uuid
from typing import Any

from pydantic import BaseModel

from app.db.database import Database
from app.models.analysis import ProjectAnalysisSummary
from app.models.common import ApprovalStatus, JobStage, JobStatus, utc_now_iso
from app.models.media import MediaAsset
from app.models.plan import EditDecisionPlan
from app.models.project import ProjectCreate, ProjectResponse, ProjectUpdate
from app.models.qc import CreativeQCReport, QCReport, RenderArtifact, RevisionSnapshot


class JobRecord(BaseModel):
    """Persisted pipeline execution job state."""

    job_id: str
    project_id: str
    status: JobStatus
    current_stage: JobStage
    progress_pct: float = 0.0
    cancel_requested: bool = False
    checkpoint: dict[str, Any] = {}
    error_message: str | None = None
    created_at: str
    updated_at: str


class ProjectRepository:
    """CRUD operations for projects."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, payload: ProjectCreate) -> ProjectResponse:
        project_id = f"proj_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        record = ProjectResponse(
            project_id=project_id,
            created_at=now,
            updated_at=now,
            **payload.model_dump(),
        )
        config_json = record.model_dump_json()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    project_id, name, source_folder, config_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (project_id, record.name, record.source_folder, config_json, now, now),
            )
        return record

    def get(self, project_id: str) -> ProjectResponse | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT config_json FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if row is None:
                return None
            proj = ProjectResponse.model_validate_json(row["config_json"])
            latest_job = conn.execute(
                """
                SELECT job_id, status FROM jobs
                WHERE project_id = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (project_id,),
            ).fetchone()
            if latest_job:
                proj.latest_job_id = str(latest_job["job_id"])
                proj.latest_job_status = JobStatus(str(latest_job["status"]))
            return proj

    def list_all(self) -> list[ProjectResponse]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT project_id FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        results: list[ProjectResponse] = []
        for row in rows:
            proj = self.get(str(row["project_id"]))
            if proj is not None:
                results.append(proj)
        return results

    def update(self, project_id: str, patch: ProjectUpdate) -> ProjectResponse | None:
        existing = self.get(project_id)
        if existing is None:
            return None
        updates = patch.model_dump(exclude_none=True)
        merged = existing.model_copy(update={**updates, "updated_at": utc_now_iso()})
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE projects
                SET name = ?, config_json = ?, updated_at = ?
                WHERE project_id = ?
                """,
                (merged.name, merged.model_dump_json(), merged.updated_at, project_id),
            )
        return merged


class JobRepository:
    """Durable job state tracking, cancellation, and crash recovery."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, project_id: str) -> JobRecord:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        job = JobRecord(
            job_id=job_id,
            project_id=project_id,
            status=JobStatus.QUEUED,
            current_stage=JobStage.INGESTION,
            progress_pct=0.0,
            cancel_requested=False,
            checkpoint={},
            created_at=now,
            updated_at=now,
        )
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, project_id, status, current_stage, progress_pct,
                    cancel_requested, checkpoint_json, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.job_id,
                    job.project_id,
                    job.status.value,
                    job.current_stage.value,
                    job.progress_pct,
                    0,
                    "{}",
                    None,
                    now,
                    now,
                ),
            )
        return job

    def get(self, job_id: str) -> JobRecord | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return self._row_to_model(row)

    def update_stage(
        self,
        job_id: str,
        status: JobStatus,
        stage: JobStage,
        progress_pct: float,
        checkpoint: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> JobRecord | None:
        now = utc_now_iso()
        ckpt_json = json.dumps(checkpoint or {}, ensure_ascii=True)
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, current_stage = ?, progress_pct = ?,
                    checkpoint_json = ?, error_message = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status.value,
                    stage.value,
                    max(0.0, min(100.0, progress_pct)),
                    ckpt_json,
                    error_message,
                    now,
                    job_id,
                ),
            )
        return self.get(job_id)

    def request_cancel(self, job_id: str) -> bool:
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET cancel_requested = 1, updated_at = ? WHERE job_id = ?",
                (utc_now_iso(), job_id),
            )
            return cur.rowcount > 0

    def is_cancel_requested(self, job_id: str) -> bool:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT cancel_requested FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return bool(row and row["cancel_requested"])

    def recover_interrupted_jobs(self) -> list[JobRecord]:
        """Transition any jobs stuck in RUNNING after a crash to PAUSED for safe resume."""
        now = utc_now_iso()
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT job_id FROM jobs WHERE status = ?",
                (JobStatus.RUNNING.value,),
            ).fetchall()
            if not rows:
                return []
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, error_message = ?, updated_at = ?
                WHERE status = ?
                """,
                (
                    JobStatus.PAUSED.value,
                    "Interrupted by process shutdown; ready to resume from checkpoint.",
                    now,
                    JobStatus.RUNNING.value,
                ),
            )
        recovered: list[JobRecord] = []
        for row in rows:
            job = self.get(str(row["job_id"]))
            if job is not None:
                recovered.append(job)
        return recovered

    @staticmethod
    def _row_to_model(row: Any) -> JobRecord:
        return JobRecord(
            job_id=str(row["job_id"]),
            project_id=str(row["project_id"]),
            status=JobStatus(str(row["status"])),
            current_stage=JobStage(str(row["current_stage"])),
            progress_pct=float(row["progress_pct"]),
            cancel_requested=bool(row["cancel_requested"]),
            checkpoint=json.loads(str(row["checkpoint_json"] or "{}")),
            error_message=row["error_message"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


class MediaRepository:
    """Stores discovered MediaAsset metadata per project."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert_many(self, assets: list[MediaAsset]) -> None:
        now = utc_now_iso()
        with self.db.connect() as conn:
            for asset in assets:
                conn.execute(
                    """
                    INSERT INTO media_assets (
                        asset_id, project_id, sha256_prefix, source_path, asset_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(asset_id) DO UPDATE SET
                        sha256_prefix = excluded.sha256_prefix,
                        source_path = excluded.source_path,
                        asset_json = excluded.asset_json
                    """,
                    (
                        asset.asset_id,
                        asset.project_id,
                        asset.sha256_prefix,
                        asset.source_path,
                        asset.model_dump_json(),
                        now,
                    ),
                )

    def list_by_project(self, project_id: str) -> list[MediaAsset]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT asset_json FROM media_assets WHERE project_id = ? ORDER BY created_at",
                (project_id,),
            ).fetchall()
        return [MediaAsset.model_validate_json(str(r["asset_json"])) for r in rows]


class AnalysisCacheRepository:
    """Fingerprint-keyed cache of visual/audio/scene analysis results for resume & speed."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def put(
        self,
        asset_id: str,
        sha256_prefix: str,
        artifact_type: str,
        payload: dict[str, Any] | BaseModel,
    ) -> None:
        payload_json = (
            payload.model_dump_json()
            if isinstance(payload, BaseModel)
            else json.dumps(payload, ensure_ascii=True)
        )
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_artifacts (
                    asset_id, sha256_prefix, artifact_type, payload_json, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(asset_id, sha256_prefix, artifact_type) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (asset_id, sha256_prefix, artifact_type, payload_json, utc_now_iso()),
            )

    def get(self, asset_id: str, sha256_prefix: str, artifact_type: str) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT payload_json FROM analysis_artifacts
                WHERE asset_id = ? AND sha256_prefix = ? AND artifact_type = ?
                """,
                (asset_id, sha256_prefix, artifact_type),
            ).fetchone()
            if row is None:
                return None
            return dict(json.loads(str(row["payload_json"])))

    def save_project_summary(self, summary: ProjectAnalysisSummary) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO project_summaries (project_id, summary_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    summary_json = excluded.summary_json,
                    updated_at = excluded.updated_at
                """,
                (summary.project_id, summary.model_dump_json(), utc_now_iso()),
            )

    def get_project_summary(self, project_id: str) -> ProjectAnalysisSummary | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT summary_json FROM project_summaries WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if row is None:
                return None
            return ProjectAnalysisSummary.model_validate_json(str(row["summary_json"]))


class ReelPlanRepository:
    """Stores validated EditDecisionPlan JSON and rendered output artifacts."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, plan: EditDecisionPlan) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO reel_plans (reel_id, project_id, revision, plan_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(reel_id) DO UPDATE SET
                    revision = excluded.revision,
                    plan_json = excluded.plan_json,
                    updated_at = excluded.updated_at
                """,
                (
                    plan.reel_id,
                    plan.project_id,
                    plan.revision,
                    plan.model_dump_json(),
                    utc_now_iso(),
                ),
            )

    def get(self, reel_id: str) -> EditDecisionPlan | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT plan_json FROM reel_plans WHERE reel_id = ?",
                (reel_id,),
            ).fetchone()
            if row is None:
                return None
            return EditDecisionPlan.model_validate_json(str(row["plan_json"]))

    def list_by_project(self, project_id: str) -> list[EditDecisionPlan]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT plan_json FROM reel_plans WHERE project_id = ? ORDER BY reel_id",
                (project_id,),
            ).fetchall()
        return [EditDecisionPlan.model_validate_json(str(r["plan_json"])) for r in rows]

    def save_render_artifact(self, artifact: RenderArtifact) -> None:
        output_id = f"{artifact.reel_id}_{artifact.platform_target.value}"
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO render_outputs (
                    output_id, reel_id, project_id, platform_target,
                    artifact_json, approval_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(output_id) DO UPDATE SET
                    artifact_json = excluded.artifact_json,
                    approval_status = excluded.approval_status,
                    created_at = excluded.created_at
                """,
                (
                    output_id,
                    artifact.reel_id,
                    artifact.project_id,
                    artifact.platform_target.value,
                    artifact.model_dump_json(),
                    artifact.approval_status.value,
                    artifact.created_at,
                ),
            )

    def list_render_artifacts(self, project_id: str) -> list[RenderArtifact]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT artifact_json FROM render_outputs WHERE project_id = ? ORDER BY reel_id",
                (project_id,),
            ).fetchall()
        return [RenderArtifact.model_validate_json(str(r["artifact_json"])) for r in rows]

    def update_artifact_approval(self, reel_id: str, status: ApprovalStatus) -> None:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT output_id, artifact_json FROM render_outputs WHERE reel_id = ?",
                (reel_id,),
            ).fetchall()
            for row in rows:
                art = RenderArtifact.model_validate_json(str(row["artifact_json"]))
                art.approval_status = status
                conn.execute(
                    """
                    UPDATE render_outputs
                    SET approval_status = ?, artifact_json = ?
                    WHERE output_id = ?
                    """,
                    (status.value, art.model_dump_json(), str(row["output_id"])),
                )


class QCReportRepository:
    """Stores automated quality control run history."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, report: QCReport) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO qc_reports (reel_id, passed, report_json, checked_at)
                VALUES (?, ?, ?, ?)
                """,
                (report.reel_id, int(report.passed), report.model_dump_json(), report.checked_at),
            )

    def get_latest(self, reel_id: str) -> QCReport | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM qc_reports WHERE reel_id = ? ORDER BY id DESC LIMIT 1",
                (reel_id,),
            ).fetchone()
            if row is None:
                return None
            return QCReport.model_validate_json(str(row["report_json"]))


class CreativeQCReportRepository:
    """Stores separated Creative Quality Gate reports and weaknesses per revision."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, report: CreativeQCReport) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO creative_qc_reports (
                    reel_id, revision, creative_passed, overall_score, report_json, checked_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    report.reel_id,
                    report.revision,
                    int(report.creative_passed),
                    report.overall_score,
                    report.model_dump_json(),
                    report.checked_at,
                ),
            )

    def get_latest(self, reel_id: str) -> CreativeQCReport | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM creative_qc_reports "
                "WHERE reel_id = ? ORDER BY id DESC LIMIT 1",
                (reel_id,),
            ).fetchone()
            if row is None:
                return None
            return CreativeQCReport.model_validate_json(str(row["report_json"]))

    def list_by_reel(self, reel_id: str) -> list[CreativeQCReport]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT report_json FROM creative_qc_reports "
                "WHERE reel_id = ? ORDER BY revision ASC, id ASC",
                (reel_id,),
            ).fetchall()
        return [CreativeQCReport.model_validate_json(str(r["report_json"])) for r in rows]


class RevisionSnapshotRepository:
    """Stores preserved revision metadata for iterative side-by-side comparison."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, snapshot: RevisionSnapshot) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO revision_snapshots (
                    project_id, reel_id, revision, snapshot_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    snapshot.project_id,
                    snapshot.reel_id,
                    snapshot.revision,
                    snapshot.model_dump_json(),
                    snapshot.created_at,
                ),
            )

    def list_by_project(self, project_id: str) -> list[RevisionSnapshot]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT snapshot_json FROM revision_snapshots WHERE project_id = ? "
                "ORDER BY revision ASC, id ASC",
                (project_id,),
            ).fetchall()
        return [RevisionSnapshot.model_validate_json(str(r["snapshot_json"])) for r in rows]

    def list_by_reel(self, reel_id: str) -> list[RevisionSnapshot]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT snapshot_json FROM revision_snapshots WHERE reel_id = ? "
                "ORDER BY revision ASC, id ASC",
                (reel_id,),
            ).fetchall()
        return [RevisionSnapshot.model_validate_json(str(r["snapshot_json"])) for r in rows]


class ReviewRepository:
    """Audit trail of manual approval, rejection, and revision feedback."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def record(
        self,
        project_id: str,
        reel_id: str,
        status: ApprovalStatus,
        feedback_text: str = "",
        revision_payload: dict[str, Any] | None = None,
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO review_decisions (
                    project_id, reel_id, status, feedback_text, revision_payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    reel_id,
                    status.value,
                    feedback_text,
                    json.dumps(revision_payload or {}, ensure_ascii=True),
                    utc_now_iso(),
                ),
            )

    def list_by_project(self, project_id: str) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM review_decisions WHERE project_id = ? ORDER BY id DESC",
                (project_id,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "project_id": str(r["project_id"]),
                "reel_id": str(r["reel_id"]),
                "status": str(r["status"]),
                "feedback_text": str(r["feedback_text"]),
                "revision_payload": json.loads(str(r["revision_payload_json"])),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]


class PreferenceRepository:
    """Persists learned creator preferences and scoring calibration weights."""

    PREF_KEY = "creator_preferences"
    WEIGHTS_KEY = "scoring_weights"

    def __init__(self, db: Database) -> None:
        self.db = db

    def get_preferences(self) -> dict[str, Any]:
        return self._get_json(self.PREF_KEY, {})

    def set_preferences(self, prefs: dict[str, Any]) -> None:
        self._set_json(self.PREF_KEY, prefs)

    def get_scoring_weights(self) -> dict[str, float]:
        raw = self._get_json(self.WEIGHTS_KEY, {})
        return {str(k): float(v) for k, v in raw.items()}

    def set_scoring_weights(self, weights: dict[str, float]) -> None:
        self._set_json(self.WEIGHTS_KEY, weights)

    def _get_json(self, key: str, default: dict[str, Any]) -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM creator_preferences WHERE pref_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return dict(default)
            return dict(json.loads(str(row["value_json"])))

    def _set_json(self, key: str, payload: dict[str, Any]) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO creator_preferences (pref_key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(pref_key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(payload, ensure_ascii=True), utc_now_iso()),
            )
