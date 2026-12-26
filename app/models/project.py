"""Project, branding, and configuration contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.common import GraphicsIntensity, JobStatus, PlatformTarget, utc_now_iso


class BrandConfig(BaseModel):
    """Creator visual identity applied consistently across generated Reels."""

    creator_name: str = Field(default="Reel Studio Creator", min_length=1, max_length=80)
    handle: str = Field(default="", max_length=64)
    primary_color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    accent_color: str = Field(default="#F59E0B", pattern=r"^#[0-9A-Fa-f]{6}$")
    font_family: str = Field(default="Segoe UI", max_length=64)
    watermark_text: str = Field(default="", max_length=48)
    cta_text: str = Field(default="Follow for more", max_length=80)


class ProjectBase(BaseModel):
    """Common project fields."""

    name: str = Field(..., min_length=1, max_length=120)
    source_folder: str = Field(default="raw footage", min_length=1)
    references_folder: str | None = Field(
        default=None,
        description="Optional folder of reference videos/images for creative inspiration",
    )
    reference_subfolder: str | None = Field(default=None, max_length=120)
    requested_reels: int = Field(default=1, ge=1, le=25)
    editing_approach: Literal["auto", "creative_director", "manual_guided"] = Field(
        default="creative_director"
    )
    reference_mode: Literal["reference_driven", "auto", "off"] = Field(
        default="reference_driven"
    )
    edit_style: str = Field(
        default="classic",
        min_length=1,
        max_length=64,
        description=(
            "Edit style of beat-cut reels: 'auto' picks one for the genre, 'classic' is the "
            "plain cut, anything else names a style from config/styles"
        ),
    )
    manual_approval_required: bool = Field(default=True)
    platforms: list[PlatformTarget] = Field(
        default_factory=lambda: [PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS],
        min_length=1,
    )
    max_revision_cycles: int = Field(default=3, ge=1, le=3)
    music_selection_mode: Literal["ai_auto", "licensed_only", "clean_export", "disabled"] = Field(
        default="ai_auto"
    )
    target_duration_mode: Literal["auto", "custom"] = Field(default="auto")
    target_duration_sec: float | None = Field(default=None, ge=5.0, le=180.0)
    graphics_intensity: GraphicsIntensity = Field(default=GraphicsIntensity.BALANCED)
    manual_genre_override: str | None = Field(default=None, max_length=64)
    allow_external_ai: bool = Field(
        default=False,
        description="Explicit user consent required before sending transcripts/metadata to Gemini",
    )
    allow_clip_reuse: bool = Field(
        default=False,
        description="Whether separate Reels may reuse overlapping primary clip spans",
    )
    exclude_files: list[str] = Field(
        default_factory=list,
        max_length=200,
        description="File-name patterns (for example CLIP_0104*) that are never ingested",
    )
    verified_location: str | None = Field(
        default=None,
        max_length=100,
        description="Optional user-verified location label for map/location graphics",
    )
    verified_stats: dict[str, str] = Field(
        default_factory=dict,
        description="Optional user-verified stats for scoreboards or data graphics",
    )
    brand: BrandConfig = Field(default_factory=BrandConfig)


class ProjectCreate(ProjectBase):
    """Payload to create a new Reel Studio project."""


class ProjectUpdate(BaseModel):
    """Partial update payload for project configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=120)
    requested_reels: int | None = Field(default=None, ge=1, le=25)
    platforms: list[PlatformTarget] | None = Field(default=None, min_length=1)
    target_duration_mode: Literal["auto", "custom"] | None = None
    target_duration_sec: float | None = Field(default=None, ge=5.0, le=180.0)
    graphics_intensity: GraphicsIntensity | None = None
    manual_genre_override: str | None = None
    editing_approach: Literal["auto", "creative_director", "manual_guided"] | None = None
    reference_mode: Literal["reference_driven", "auto", "off"] | None = None
    edit_style: str | None = Field(default=None, min_length=1, max_length=64)
    max_revision_cycles: int | None = Field(default=None, ge=1, le=3)
    music_selection_mode: Literal[
        "ai_auto", "licensed_only", "clean_export", "disabled"
    ] | None = None
    allow_external_ai: bool | None = None
    allow_clip_reuse: bool | None = None
    verified_location: str | None = None
    verified_stats: dict[str, str] | None = None
    references_folder: str | None = None
    reference_subfolder: str | None = None
    brand: BrandConfig | None = None


class ProjectResponse(ProjectBase):
    """Persisted project representation."""

    project_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    latest_job_id: str | None = None
    latest_job_status: JobStatus | None = None
