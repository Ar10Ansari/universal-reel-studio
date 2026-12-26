"""Shared enums and helpers across Universal AI Reel Studio."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp string."""
    return datetime.now(UTC).isoformat()


class PlatformTarget(StrEnum):
    """Supported short-form vertical destinations."""

    INSTAGRAM_REELS = "instagram_reels"
    YOUTUBE_SHORTS = "youtube_shorts"


class GraphicsIntensity(StrEnum):
    """User-configurable visual overlay density."""

    MINIMAL = "minimal"
    BALANCED = "balanced"
    DYNAMIC = "dynamic"


class JobStatus(StrEnum):
    """Lifecycle status of an editing pipeline job."""

    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStage(StrEnum):
    """Ordered pipeline stages for progress reporting and crash recovery."""

    INGESTION = "ingestion"
    PROBE_AND_PROXY = "probe_and_proxy"
    VISUAL_ANALYSIS = "visual_analysis"
    AUDIO_ANALYSIS = "audio_analysis"
    GENRE_DETECTION = "genre_detection"
    NARRATIVE_DETECTION = "narrative_detection"
    CLIP_SELECTION = "clip_selection"
    REEL_PLANNING = "reel_planning"
    CREATIVE_DIRECTION = "creative_direction"
    GRAPHICS_AND_CAPTIONS = "graphics_and_captions"
    RENDERING = "rendering"
    QUALITY_CONTROL = "quality_control"
    APPROVAL_GATE = "approval_gate"
    FINAL_EXPORT = "final_export"


class ApprovalStatus(StrEnum):
    """Manual review verdict for each generated Reel."""

    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REVISION_REQUESTED = "revision_requested"
    REJECTED = "rejected"


class CameraMotionType(StrEnum):
    """Classified dominant camera movement within a scene."""

    STATIC = "static"
    SMOOTH_PAN = "smooth_pan"
    DYNAMIC_ACTION = "dynamic_action"
    SHAKY_HANDHELD = "shaky_handheld"


class StoryRole(StrEnum):
    """Narrative function of a detected moment or scene."""

    HOOK = "hook"
    CONTEXT = "context"
    DEVELOPMENT = "development"
    CLIMAX = "climax"
    PAYOFF = "payoff"
    STANDALONE = "standalone"
