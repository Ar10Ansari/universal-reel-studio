"""Genre, narrative, scoring, and feasibility analysis contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.models.common import StoryRole


class GenrePrediction(BaseModel):
    """Multi-label genre classification output with optional manual override."""

    scores: dict[str, float] = Field(default_factory=dict)
    primary_genre: str = "mixed"
    secondary_genres: list[str] = Field(default_factory=list)
    manual_override: str | None = None
    evidence: list[str] = Field(default_factory=list)

    @property
    def effective_genre(self) -> str:
        return self.manual_override or self.primary_genre


class ClipSpanRef(BaseModel):
    """Reference to a contiguous span within a MediaAsset."""

    asset_id: str
    scene_id: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    chronology_timestamp: float | None = None


class NarrativeUnit(BaseModel):
    """Coherent story segment or multi-clip sequence."""

    unit_id: str
    title: str
    story_role: StoryRole
    chronology_group: str
    chronology_order: int = 0
    requires_chronology: bool = True
    clip_spans: list[ClipSpanRef] = Field(min_length=1)
    transcript_summary: str = ""
    duplicate_group_id: str | None = None
    emotional_peaks: list[float] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    """Transparent, calibratable 6-factor scoring breakdown."""

    storytelling_potential: float = Field(ge=0.0, le=1.0)
    visual_interest: float = Field(ge=0.0, le=1.0)
    audio_quality: float = Field(ge=0.0, le=1.0)
    emotional_impact: float = Field(ge=0.0, le=1.0)
    hook_potential: float = Field(ge=0.0, le=1.0)
    editing_suitability: float = Field(ge=0.0, le=1.0)
    composite_score: float = Field(ge=0.0, le=1.0)
    weights_used: dict[str, float] = Field(default_factory=dict)


class CandidateMoment(BaseModel):
    """Scored candidate story moment eligible for Reel planning."""

    candidate_id: str
    narrative_unit: NarrativeUnit
    score: ScoreBreakdown
    estimated_duration_sec: float = Field(gt=0.0)
    usable_for_reel: bool = True
    exclusion_reason: str | None = None


class FeasibilityReport(BaseModel):
    """Honest estimate of how many distinct high-quality Reels the footage supports."""

    requested_reels: int = Field(ge=1)
    recommended_reels: int = Field(ge=0)
    feasibility_status: Literal["full", "reduced", "insufficient"]
    total_source_duration_sec: float = Field(ge=0.0)
    usable_duration_sec: float = Field(ge=0.0)
    distinct_story_count: int = Field(ge=0)
    duplicate_clusters_merged: int = Field(default=0, ge=0)
    reasons: list[str] = Field(default_factory=list)


class ProjectAnalysisSummary(BaseModel):
    """Inspectable summary returned to the user before rendering."""

    project_id: str
    asset_count: int
    video_count: int
    audio_count: int
    total_duration_sec: float
    scene_count: int
    transcript_word_count: int
    genre_prediction: GenrePrediction
    feasibility: FeasibilityReport
    candidates: list[CandidateMoment] = Field(default_factory=list)
