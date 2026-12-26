"""Domain contracts for V2 AI Music Intelligence and compatibility scoring."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from engine.music_intelligence.tempo import BeatGrid, DropPoint, GridBlock, MusicSection


class MusicMood(StrEnum):
    """Twelve core musical moods supported across analysis, catalog, and UI."""

    CINEMATIC = "cinematic"
    EMOTIONAL = "emotional"
    DARK = "dark"
    ENERGETIC = "energetic"
    MOTIVATIONAL = "motivational"
    RELAXED = "relaxed"
    SUSPENSEFUL = "suspenseful"
    ROMANTIC = "romantic"
    PLAYFUL = "playful"
    AGGRESSIVE = "aggressive"
    INSPIRATIONAL = "inspirational"
    ATMOSPHERIC = "atmospheric"


class AudioSegmentKind(StrEnum):
    """Structural energy phases inside a musical track."""

    INTRO = "intro"
    BUILD_UP = "build_up"
    DROP = "drop"
    CLIMAX = "climax"
    BREAKDOWN = "breakdown"
    GROOVE = "groove"
    OUTRO = "outro"


class AudioSegmentInfo(BaseModel):
    """Detected structural segment within a music file."""

    segment_type: AudioSegmentKind
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    avg_energy_db: float = -60.0
    energy_slope_db_per_sec: float = 0.0
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    notes: str = ""

    @model_validator(mode="after")
    def _validate_bounds(self) -> AudioSegmentInfo:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must exceed start_sec")
        return self


class MusicTrackAnalysis(BaseModel):
    """Local DSP extraction result for a music candidate or user audio track."""

    track_id: str
    title: str = "Untitled Track"
    artist: str | None = None
    source_path: str | None = None
    duration_sec: float = Field(default=0.0, ge=0.0)
    bpm_estimate: float | None = Field(default=None, ge=40.0, le=220.0)
    beat_timestamps: list[float] = Field(default_factory=list)
    downbeat_timestamps: list[float] = Field(default_factory=list)
    energy_curve: list[tuple[float, float]] = Field(default_factory=list)
    avg_energy: float = Field(default=0.0, ge=0.0, le=1.0)
    dynamic_range_db: float = Field(default=0.0, ge=0.0)
    spectral_centroid_hz: float = Field(default=0.0, ge=0.0)
    low_band_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    high_band_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    percussive_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    mood_scores: dict[MusicMood, float] = Field(default_factory=dict)
    primary_mood: MusicMood = MusicMood.ATMOSPHERIC
    secondary_mood: MusicMood | None = None
    segments: list[AudioSegmentInfo] = Field(default_factory=list)
    drop_timestamps: list[float] = Field(default_factory=list)
    climax_window: tuple[float, float] | None = None
    speech_friendliness: float = Field(default=0.7, ge=0.0, le=1.0)
    # Beat-accurate data (analysis_version >= 2). drop_timestamps above is the older coarse
    # list on a 0.25 s lattice; grid_drops are located to the beat of beat_grid.
    beat_grid: BeatGrid | None = None
    sections: list[MusicSection] = Field(default_factory=list)
    grid_drops: list[DropPoint] = Field(default_factory=list)
    grid_blocks: list[GridBlock] = Field(default_factory=list)
    analysis_version: int = 0


class EmotionalToneProfile(BaseModel):
    """Narrative emotional arc derived from the Reel's visual and acoustic flow."""

    entry_mood: MusicMood
    peak_mood: MusicMood
    exit_mood: MusicMood
    intensity_trajectory: Literal[
        "rising_climax",
        "sustained_high",
        "reflective_wave",
        "punchy_hook_payoff",
    ] = "punchy_hook_payoff"
    arc_summary: str


class FootageMusicProfile(BaseModel):
    """Musical needs extracted from the footage belonging to one planned Reel."""

    reel_id: str
    effective_genre: str
    mood_scores: dict[MusicMood, float] = Field(default_factory=dict)
    primary_mood: MusicMood
    secondary_mood: MusicMood | None = None
    emotional_tone: EmotionalToneProfile
    target_bpm_range: tuple[int, int] = (95, 130)
    ideal_bpm: float = Field(default=112.0, ge=50.0, le=200.0)
    energy_target: float = Field(default=0.6, ge=0.0, le=1.0)
    visual_cut_density_per_min: float = Field(default=24.0, ge=0.0)
    speech_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    dialogue_heavy: bool = False
    preserve_engine_audio: bool = False
    preserve_ambient_audio: bool = False
    climax_time_ratio: float = Field(default=0.65, ge=0.0, le=1.0)
    beat_windows_sec: list[float] = Field(default_factory=list)
    reasoning: str = ""


class MusicCompatibilityBreakdown(BaseModel):
    """Seven-criterion music compatibility breakdown for transparent matching."""

    mood_compatibility: float = Field(ge=0.0, le=1.0)
    genre_compatibility: float = Field(ge=0.0, le=1.0)
    bpm_suitability: float = Field(ge=0.0, le=1.0)
    emotional_impact: float = Field(ge=0.0, le=1.0)
    story_compatibility: float = Field(ge=0.0, le=1.0)
    beat_alignment_opportunities: float = Field(ge=0.0, le=1.0)
    speech_and_ambient_compatibility: float = Field(ge=0.0, le=1.0)
    composite_score: float = Field(ge=0.0, le=1.0)
    weights_used: dict[str, float] = Field(default_factory=dict)


MusicCandidateSourceType = Literal[
    "catalog_direction",
    "user_uploaded",
    "royalty_free_local",
    "platform_trend",
]

MusicLicenseStatus = Literal[
    "clean_recommendation",
    "user_verified",
    "royalty_free_verified",
    "unverified_reference",
]


class MusicCandidate(BaseModel):
    """Normalized music option (local analyzed audio or platform direction reference)."""

    candidate_id: str
    title: str
    artist: str | None = None
    source_type: MusicCandidateSourceType = "catalog_direction"
    genre_tags: list[str] = Field(default_factory=list)
    target_mood: MusicMood = MusicMood.ENERGETIC
    secondary_mood: MusicMood | None = None
    bpm: float | None = Field(default=None, ge=40.0, le=220.0)
    bpm_range: tuple[int, int] = (95, 130)
    energy_level: float = Field(default=0.65, ge=0.0, le=1.0)
    speech_friendliness: float = Field(default=0.7, ge=0.0, le=1.0)
    analysis: MusicTrackAnalysis | None = None
    track_path: str | None = None
    platform_reference: str | None = None
    source_url: str | None = None
    license_status: MusicLicenseStatus = "clean_recommendation"
    license_verified: bool = False
    licensing_notes: str = (
        "Direction recommendation only; add platform-licensed music in Instagram/YouTube "
        "or supply your own licensed track."
    )
    embed_allowed: bool = False


class MusicMatchResult(BaseModel):
    """Best-matched music direction or licensed track with explanation."""

    candidate: MusicCandidate
    compatibility: MusicCompatibilityBreakdown
    recommended_output_mode: Literal["clean_export", "licensed_music_mix"] = "clean_export"
    selection_reasoning: str
    runner_ups: list[tuple[str, float]] = Field(default_factory=list)
