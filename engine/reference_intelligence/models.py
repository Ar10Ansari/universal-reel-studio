"""Domain schemas for Task 4 Reference Intelligence & style inspiration analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ReferenceItemAnalysis(BaseModel):
    """Creative characteristics extracted from a single reference video or image."""

    reference_id: str
    source_path: str
    filename: str
    subfolder: str = "root"
    media_kind: Literal["video", "image"]
    duration_sec: float = Field(default=0.0, ge=0.0)
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    shot_count: int = Field(default=1, ge=1)
    avg_shot_duration_sec: float | None = Field(default=None, ge=0.0)
    cuts_per_minute: float | None = Field(default=None, ge=0.0)
    dominant_transitions: list[str] = Field(default_factory=list)
    color_grade_preset: str = "natural_balanced"
    dominant_palette_hex: list[str] = Field(default_factory=list)
    saturation_score: float = Field(default=0.5, ge=0.0, le=1.0)
    contrast_score: float = Field(default=0.5, ge=0.0, le=1.0)
    warmth_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    caption_zone: Literal["upper", "middle", "lower_safe"] = "lower_safe"
    typography_style: str = "bold_highlight"
    graphics_intensity_hint: Literal["minimal", "balanced", "dynamic"] = "balanced"
    camera_motion_style: str = "smooth_pan"
    composition_focus: tuple[float, float] = (0.5, 0.5)
    reference_bpm: float | None = Field(default=None, ge=40.0, le=220.0)
    audio_energy: float = Field(default=0.0, ge=0.0, le=1.0)
    summary_notes: str = ""


class ProjectReferenceProfile(BaseModel):
    """Aggregated reference inspiration blueprint compared against user footage."""

    references_dir: str
    subfolder_filter: str | None = None
    item_count: int = 0
    video_count: int = 0
    image_count: int = 0
    subfolders: list[str] = Field(default_factory=list)
    items: list[ReferenceItemAnalysis] = Field(default_factory=list)
    pace_category: Literal["fast_kinetic", "dynamic", "measured", "cinematic_slow"] = "dynamic"
    recommended_avg_cut_sec: float = Field(default=2.5, ge=0.8, le=10.0)
    cuts_per_minute: float = Field(default=24.0, ge=1.0)
    preferred_transitions: list[str] = Field(default_factory=lambda: ["hard_cut"])
    recommended_color_grade: str = "natural_balanced"
    palette_hex: list[str] = Field(default_factory=list)
    recommended_caption_style: str = "bold_highlight"
    recommended_caption_zone: Literal["upper", "middle", "lower_safe"] = "lower_safe"
    recommended_graphics_intensity: Literal["minimal", "balanced", "dynamic"] = "balanced"
    camera_motion_style: str = "smooth_pan"
    reference_bpm: float | None = None
    sound_design_hint: str = ""
    copyright_policy: str = "inspiration_only_no_watermarks_logos_or_cloning"
    inspiration_summary: str = "No external references analyzed yet."
