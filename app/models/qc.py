"""Quality control and rendered export artifact models."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.models.common import ApprovalStatus, PlatformTarget, utc_now_iso


class QCCheckResult(BaseModel):
    """Single automated quality check finding."""

    name: str
    passed: bool
    severity: str = "error"  # error | warning
    detail: str
    measured_value: str | None = None


class QCReport(BaseModel):
    """Complete 12-point automated quality inspection report for a rendered Reel."""

    reel_id: str
    revision: int | None = Field(default=None, description="Plan revision that was checked")
    output_path: str
    checked_at: str = Field(default_factory=utc_now_iso)
    passed: bool
    checks: list[QCCheckResult] = Field(default_factory=list)
    warnings_count: int = Field(default=0, ge=0)
    errors_count: int = Field(default=0, ge=0)


class CreativeCheckResult(BaseModel):
    """Single measurable creative evaluation check separated from technical QC."""

    name: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    severity: str = "error"  # error | warning
    detail: str
    weakness: str | None = None
    recommended_fix: str | None = None
    affected_segment_idx: int | None = None


class BeatSyncMeasure(BaseModel):
    """How well a beat-locked reel sits on its music: the plan, the sound and the picture."""

    planned_cuts: int = 0
    planned_on_grid: float = Field(default=1.0, ge=0.0, le=1.0)
    music_phase_worst_ms: float | None = None  # audible beat against the planned grid
    music_phase_spread_ms: float | None = None  # None = could not be measured
    # False: the sound was examined and carries no beat at the planned tempo (track missing,
    # inaudible or another tempo). None: the sound could not be examined at all.
    music_beat_found: bool | None = None
    picture_cuts_found: int | None = None  # planned cuts confirmed in the rendered picture
    picture_cuts_unmatched: int | None = None  # other scene changes seen (information only)


class CreativeQCReport(BaseModel):
    """Separate Creative Quality Gate evaluating all 12 editorial dimensions."""

    reel_id: str
    revision: int = 1
    output_path: str
    checked_at: str = Field(default_factory=utc_now_iso)
    technical_passed: bool
    creative_passed: bool
    overall_score: float = Field(ge=0.0, le=1.0)
    checks: list[CreativeCheckResult] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    storyboard_path: str | None = None
    beat_sync: BeatSyncMeasure | None = None


class RevisionSnapshot(BaseModel):
    """Preserved historical revision artifact metadata for side-by-side comparison."""

    project_id: str
    reel_id: str
    revision: int = Field(ge=1)
    video_path: str
    preview_path: str | None = None
    thumbnail_path: str
    storyboard_path: str | None = None
    technical_passed: bool = False
    creative_passed: bool = False
    creative_score: float = Field(default=0.0, ge=0.0, le=1.0)
    weaknesses_targeted: list[str] = Field(default_factory=list)
    summary_note: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class RenderArtifact(BaseModel):
    """Rendered output metadata awaiting manual review and export."""

    reel_id: str
    project_id: str
    revision: int = 1
    platform_target: PlatformTarget
    video_path: str
    thumbnail_path: str
    preview_path: str | None = None
    report_path: str
    storyboard_path: str | None = None
    duration_sec: float = Field(ge=0.0)
    encoder_used: str
    qc_passed: bool
    creative_qc_passed: bool = False
    creative_score: float = Field(default=0.0, ge=0.0, le=1.0)
    approval_status: ApprovalStatus = ApprovalStatus.PENDING_REVIEW
    created_at: str = Field(default_factory=utc_now_iso)
