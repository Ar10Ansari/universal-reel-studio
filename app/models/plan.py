"""Structured EditDecisionPlan JSON boundary between AI and FFmpeg rendering."""

from __future__ import annotations

import itertools
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.models.common import PlatformTarget
from app.models.motion import (
    CameraKey,
    CaptionWord,
    ColorMatch,
    GainPoint,
    JoinHalf,
    Punch,
    SoundAnchor,
    VelocityKey,
    velocity_offset,
    velocity_time,
)
from app.models.project import BrandConfig


class TransitionType(StrEnum):
    """Supported deterministic FFmpeg clip transitions."""

    HARD_CUT = "hard_cut"
    CROSS_DISSOLVE = "cross_dissolve"
    WHIP_PAN = "whip_pan"
    FLASH_CUT = "flash_cut"
    ZOOM_PUNCH = "zoom_punch"
    DIP_TO_BLACK = "dip_to_black"


class GraphicType(StrEnum):
    """Reusable vertical motion graphics catalog primitives."""

    KINETIC_TITLE = "kinetic_title"
    LOWER_THIRD = "lower_third"
    CALLOUT = "callout"
    LOCATION_CARD = "location_card"
    SCOREBOARD = "scoreboard"
    DATA_CARD = "data_card"
    PRODUCT_CALLOUT = "product_callout"
    CTA_CARD = "cta_card"


class SpeedRampPoint(BaseModel):
    """Speed that applies from ``source_sec`` (absolute source time) until the next point."""

    source_sec: float = Field(ge=0.0)
    speed: float = Field(ge=0.1, le=4.0)


MIN_SPEED_PIECE_SEC = 1e-3


def speed_pieces(
    segment: TimelineSegmentPlan,
    source_in: float | None = None,
    source_out: float | None = None,
) -> list[tuple[float, float, float]]:
    """Constant-speed pieces ``(source_start, source_end, speed)`` in absolute source seconds.

    The one definition of how a speed ramp splits a clip, shared by the plan and the renderer:
    ramp points strictly inside the range split it, the last ramp point at or before
    ``source_in`` sets the starting speed, and pieces shorter than 1 ms are dropped.
    """
    start = segment.source_in if source_in is None else source_in
    end = segment.source_out if source_out is None else source_out
    if segment.velocity:
        return _velocity_pieces(segment, start, end)
    ordered = sorted(segment.speed_ramp, key=lambda p: p.source_sec)
    current = segment.speed
    for point in ordered:
        if point.source_sec <= start:
            current = point.speed
    pieces: list[tuple[float, float, float]] = []
    cursor = start
    for point in ordered:
        if not start < point.source_sec < end:
            continue
        if point.source_sec - cursor >= MIN_SPEED_PIECE_SEC:
            pieces.append((cursor, point.source_sec, current))
        cursor, current = point.source_sec, point.speed
    if end - cursor >= MIN_SPEED_PIECE_SEC:
        pieces.append((cursor, end, current))
    return pieces


RAMP_STEPS = 4  # an eased ramp is described to piecewise consumers in this many steps


def _velocity_pieces(
    segment: TimelineSegmentPlan, start: float, end: float
) -> list[tuple[float, float, float]]:
    """A velocity curve as constant-speed pieces, for consumers that cannot follow a curve.

    Every piece covers exactly the source and timeline time the curve covers there, so lengths
    agree to the microsecond.  Source handles outside the shot play at the speed of that end.
    """
    keys = segment.velocity
    span = segment.source_out - segment.source_in
    duration = segment.moving_duration_sec
    marks = {0.0, duration}
    for a, b in itertools.pairwise(keys):
        steps = RAMP_STEPS if abs(a.speed - b.speed) > 1e-6 else 1
        marks.update(a.t + (b.t - a.t) * n / steps for n in range(steps + 1))
    times = sorted(t for t in marks if 0.0 <= t <= duration + 1e-9)
    pieces: list[tuple[float, float, float]] = []
    t0, s0 = 0.0, 0.0
    for t1 in times[1:]:
        s1 = span if t1 >= duration - 1e-9 else min(span, velocity_offset(keys, t1))
        if s1 - s0 < MIN_SPEED_PIECE_SEC and t1 < duration - 1e-9:
            continue  # too short to stand alone: it joins the next piece
        speed = (s1 - s0) / max(1e-9, t1 - t0)
        if pieces and (abs(pieces[-1][2] - speed) < 1e-6 or s1 - s0 < MIN_SPEED_PIECE_SEC):
            head, _, _ = pieces[-1]
            begun = sum((q[1] - q[0]) / q[2] for q in pieces[:-1])
            whole = segment.source_in + s1
            pieces[-1] = (head, whole, (whole - head) / max(1e-9, t1 - begun))
        else:
            pieces.append((segment.source_in + s0, segment.source_in + s1, speed))
        t0, s0 = t1, s1
    if not pieces:
        return [(start, end, keys[0].speed)]
    pieces[0] = (start, pieces[0][1], pieces[0][2])
    pieces[-1] = (pieces[-1][0], end, pieces[-1][2])
    return [p for p in pieces if p[1] - p[0] >= MIN_SPEED_PIECE_SEC]


class TimelineSegmentPlan(BaseModel):
    """Single timeline clip placement with 9:16 crop, motion, and transition."""

    asset_id: str
    source_in: float = Field(ge=0.0)
    source_out: float = Field(gt=0.0)
    speed: float = Field(default=1.0, ge=0.1, le=4.0)
    speed_ramp: list[SpeedRampPoint] = Field(
        default_factory=list,
        description="Optional piecewise speed changes inside the clip (velocity edit)",
    )
    exposure_ev: float = Field(default=0.0, ge=-2.0, le=2.0)
    zoom_from: float | None = Field(default=None, ge=1.0, le=2.5)
    zoom_to: float | None = Field(default=None, ge=1.0, le=2.5)
    transition_duration_sec: float = Field(default=0.25, ge=0.05, le=1.5)
    mute_audio: bool = False
    crop_center_x: float = Field(default=0.5, ge=0.0, le=1.0)
    crop_center_y: float = Field(default=0.5, ge=0.0, le=1.0)
    zoom_effect: str = Field(
        default="none", description="none, gentle_push_in, punch_in, snap_punch_out"
    )
    color_grade_preset: str | None = Field(
        default=None, description="Optional per-clip color grade key from filtergraph presets"
    )
    motion_blur: bool = Field(
        default=False, description="Apply subtle optical motion blur on fast strikes/swings"
    )
    freeze_at_end_sec: float = Field(default=0.0, ge=0.0, le=3.0)
    transition_in: TransitionType = Field(default=TransitionType.HARD_CUT)
    audio_gain_db: float = Field(default=0.0, ge=-24.0, le=12.0)
    audio_advance_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=0.2,
        description=(
            "Play the clip's own sound this much earlier. Sound from a subject filmed from a "
            "distance arrives late (about 3 ms per metre); this cancels that delay."
        ),
    )
    rationale: str = Field(..., min_length=3)
    # --- Motion engine (all optional; see app.models.motion for the conventions) ---
    role: str = Field(default="", description="Story role: hook, prep, ready, action, hero, ...")
    velocity: list[VelocityKey] = Field(
        default_factory=list,
        description="Eased speed over timeline time; replaces speed and speed_ramp when set",
    )
    camera: list[CameraKey] = Field(default_factory=list, description="Framing over time")
    punches: list[Punch] = Field(default_factory=list)
    join_in: JoinHalf | None = Field(default=None, description="Move that settles into this shot")
    join_out: JoinHalf | None = Field(default=None, description="Move that leaves this shot")
    match: ColorMatch | None = Field(default=None, description="Shot-to-shot colour correction")
    sound_anchor: SoundAnchor | None = Field(
        default=None, description="Clip sound at natural speed, pinned to a moment of the shot"
    )
    shutter: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Motion blur: open share of a frame (0.5 = 180)"
    )

    @model_validator(mode="after")
    def _validate_trim(self) -> TimelineSegmentPlan:
        if self.source_out <= self.source_in:
            raise ValueError("source_out must be strictly greater than source_in")
        for name in ("velocity", "camera"):
            times = [key.t for key in getattr(self, name)]
            if any(b <= a for a, b in itertools.pairwise(times)):
                raise ValueError(f"{name} keys must be in time order without repeats")
        return self

    @property
    def uses_motion(self) -> bool:
        """True when the shot needs the frame-by-frame motion renderer."""
        return bool(
            self.velocity
            or self.camera
            or self.punches
            or self.join_in
            or self.join_out
            or self.match
            or self.sound_anchor
            or self.shutter > 0.0
        )

    @property
    def moving_duration_sec(self) -> float:
        """Timeline length of the moving part (without the freeze) of a velocity shot."""
        span = self.source_out - self.source_in
        last = self.velocity[-1]
        played = velocity_offset(self.velocity, last.t)
        if span >= played:
            return last.t + (span - played) / last.speed
        return velocity_time(self.velocity, span, last.t)

    @property
    def output_duration_sec(self) -> float:
        """Length of the shot on the timeline: every speed piece at its own speed, plus freeze."""
        if self.velocity:
            return self.moving_duration_sec + self.freeze_at_end_sec
        if not self.speed_ramp:
            return ((self.source_out - self.source_in) / self.speed) + self.freeze_at_end_sec
        # Same arithmetic as the renderer's pieces (relative to source_in), so both agree exactly.
        moving = sum(
            ((end - self.source_in) - (start - self.source_in)) / speed
            for start, end, speed in speed_pieces(self)
        )
        return moving + self.freeze_at_end_sec

    def source_to_output(self, source_sec: float) -> float:
        """Seconds from the start of the shot at which ``source_sec`` is shown.

        Clamped to the moving part: a moment before ``source_in`` maps to 0.0 and a moment after
        ``source_out`` maps to where the freeze (if any) begins.
        """
        moment = min(max(source_sec, self.source_in), self.source_out)
        if self.velocity:
            return velocity_time(self.velocity, moment - self.source_in, self.moving_duration_sec)
        if not self.speed_ramp:
            return (moment - self.source_in) / self.speed
        shown: list[float] = []
        for start, end, speed in speed_pieces(self):
            if moment <= start:
                break
            reached = min(moment, end)
            shown.append(((reached - self.source_in) - (start - self.source_in)) / speed)
        # Summed like output_duration_sec, so source_out lands exactly where the freeze begins.
        return sum(shown, 0.0)


class CaptionLine(BaseModel):
    """Single timed caption cue aligned to speech."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    text: str = Field(..., min_length=1)
    highlight_word: str | None = None
    words: list[CaptionWord] = Field(
        default_factory=list, description="Word timings for animated captions"
    )

    @model_validator(mode="after")
    def _check_times(self) -> CaptionLine:
        if self.end_sec <= self.start_sec:
            raise ValueError("Caption end_sec must exceed start_sec")
        return self


class CaptionSpec(BaseModel):
    """Animated caption styling and safe-zone positioning."""

    enabled: bool = True
    style: str = Field(default="bold_highlight")
    font_size: int = Field(default=54, ge=28, le=96)
    safe_margin_bottom_px: int = Field(default=440, ge=360, le=700)
    lines: list[CaptionLine] = Field(default_factory=list)
    animation: str = Field(
        default="", description="Animated caption style (engine.graphics.kinetic); empty = ASS"
    )


class GraphicOverlaySpec(BaseModel):
    """Timed visual graphic overlay generated by Pillow/SVG library."""

    overlay_id: str
    graphic_type: GraphicType
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    title: str = Field(..., min_length=1, max_length=90)
    subtitle: str = Field(default="", max_length=140)
    anchor_x: float = Field(default=0.5, ge=0.1, le=0.9)
    anchor_y: float = Field(default=0.22, ge=0.12, le=0.72)
    verified_data: bool = Field(
        default=True,
        description="Must be True for location_card and scoreboard data provenance",
    )
    data_source: str | None = None
    stats_items: dict[str, str] = Field(default_factory=dict)
    style: str = Field(
        default="default", description="Title style key (see engine.graphics.titles)"
    )
    motion: str = Field(default="none", description="Entrance motion: none, rise, drop")
    fade_in_sec: float = Field(default=0.0, ge=0.0, le=2.0)
    fade_out_sec: float = Field(default=0.0, ge=0.0, le=2.0)
    animation: str = Field(
        default="", description="Animated title style (engine.graphics.kinetic); empty = still card"
    )
    accent_times: list[float] = Field(
        default_factory=list, description="Reel seconds at which the title reacts (beats, hits)"
    )
    rationale: str = Field(..., min_length=3)

    @model_validator(mode="after")
    def _enforce_data_provenance(self) -> GraphicOverlaySpec:
        if self.end_sec <= self.start_sec:
            raise ValueError("Overlay end_sec must exceed start_sec")
        if (
            self.graphic_type in {GraphicType.LOCATION_CARD, GraphicType.SCOREBOARD}
            and not self.verified_data
        ):
            raise ValueError(
                f"{self.graphic_type.value} requires verified_data=True with provenance"
            )
        return self


MusicOutputMode = Literal["clean_export", "licensed_music_mix", "disabled"]

StoryFormatPattern = Literal[
    "hook_payoff",
    "curiosity_gap",
    "story_progression",
    "unexpected_twist",
    "loop_friendly_ending",
    "educational_breakdown",
]


class BeatSyncDecision(BaseModel):
    """Single documented rhythm/beat alignment or dialogue-guard creative choice."""

    timestamp_sec: float = Field(ge=0.0)
    decision_type: Literal[
        "beat_cut",
        "drop_transition",
        "build_up_ramp",
        "slow_mo_emphasis",
        "freeze_frame",
        "kinetic_caption_accent",
        "dialogue_pause_preserved",
    ]
    beat_snapped_from_sec: float | None = Field(default=None, ge=0.0)
    dialogue_guarded: bool = False
    rationale: str


class CreativeDirectionSummary(BaseModel):
    """Comprehensive V2 creative intelligence direction and storytelling blueprint."""

    detected_mood: str = "energetic"
    secondary_mood: str | None = None
    emotional_arc_summary: str = ""
    story_format: StoryFormatPattern = "story_progression"
    story_structure: str = ""
    hook_strategy: str = ""
    editing_style: str = ""
    caption_strategy: str = ""
    transition_plan: str = ""
    graphics_plan: str = ""
    suggested_title: str = ""
    cover_thumbnail_concept: str = ""
    music_candidate_id: str | None = None
    music_direction_title: str = ""
    music_compatibility_score: float = Field(default=0.75, ge=0.0, le=1.0)
    music_energy: float = Field(default=0.6, ge=0.0, le=1.0)
    music_bpm: float | None = None
    music_selection_reasoning: str = ""
    beat_sync_decisions: list[BeatSyncDecision] = Field(default_factory=list)
    reference_inspiration_summary: str = ""
    reference_palette_hex: list[str] = Field(default_factory=list)
    reference_caption_zone: str = ""
    creative_reasoning: str = ""


class MusicRecommendation(BaseModel):
    """Non-copyright-embedding audio direction or verified licensed track recommendation."""

    mood: str
    bpm_range: tuple[int, int] = (95, 130)
    reference_style: str
    embed_unlicensed_audio: bool = False
    note: str = "Clean speech/SFX export provided; add platform-licensed music in IG/YT."
    candidate_id: str | None = None
    compatibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    energy_level: float | None = Field(default=None, ge=0.0, le=1.0)
    license_status: str = "clean_recommendation"


class SoundDesignSpec(BaseModel):
    """Audio mixing, SFX cues, licensing output mode, and music guidance."""

    normalize_lufs: float = Field(default=-14.0, ge=-24.0, le=-9.0)
    duck_ambient_during_speech: bool = True
    sfx_cues: list[dict[str, float | str]] = Field(default_factory=list)
    music_recommendation: MusicRecommendation | None = None
    music_output_mode: MusicOutputMode = "clean_export"
    music_track_path: str | None = None
    music_intensity: float = Field(default=0.45, ge=0.0, le=1.0)
    music_start_sec: float = Field(default=0.0, ge=0.0, description="In-point inside the track")
    music_gain_db: float | None = Field(
        default=None, ge=-30.0, le=6.0, description="Explicit bed gain; overrides music_intensity"
    )
    music_fade_in_sec: float = Field(default=0.04, ge=0.0, le=5.0)
    music_fade_out_sec: float = Field(default=0.55, ge=0.0, le=8.0)
    music_bpm: float | None = Field(default=None, ge=40.0, le=220.0)
    music_first_beat_sec: float | None = Field(
        default=None, ge=0.0, description="Time of a beat inside the track (beat-grid phase)"
    )
    true_peak_limit_db: float = Field(default=-1.0, ge=-6.0, le=-0.1)
    preserve_original_audio: bool = True
    music_license_verified: bool = False
    music_license_terms: str = ""
    sound_design_profile: str = "universal_balanced"
    sound_design_notes: str = ""
    dialogue_duck_windows: list[tuple[float, float]] = Field(default_factory=list)
    music_curve: list[GainPoint] = Field(
        default_factory=list, description="Extra music gain over the reel (lead-in ride, dips)"
    )
    designed_sfx: bool = Field(
        default=False,
        description="Cues are designed sounds placed by their peak (engine cue sheet)",
    )

    @model_validator(mode="after")
    def _validate_music_licensing(self) -> SoundDesignSpec:
        if self.music_output_mode == "licensed_music_mix":
            if not self.music_license_verified:
                raise ValueError(
                    "Cannot enable licensed_music_mix without music_license_verified=True"
                )
            if not self.music_track_path:
                raise ValueError("licensed_music_mix requires music_track_path")
        return self


class BeatLock(BaseModel):
    """Stored fact that the timeline was cut on a music beat grid (beat 0 at timeline 0.0)."""

    bpm: float = Field(gt=0.0)
    beat_period_sec: float = Field(gt=0.0)
    total_beats: float = Field(gt=0.0)
    hero_index: int | None = None
    hero_time_sec: float | None = None
    drop_track_sec: float | None = None
    drop_synced: bool = False
    music_candidate_id: str | None = None
    pace: int = Field(default=0, ge=-1, le=1, description="-1 slower, 0 normal, 1 faster shots")
    pinned_indices: list[int] = Field(
        default_factory=list,
        description="Shots whose camera-audio hit sits on a beat; they must not be re-cut",
    )


class EditDecisionPlan(BaseModel):
    """Validated editing specification emitted by AI Creative Director and run by FFmpeg."""

    reel_id: str
    project_id: str
    revision: int = Field(default=1, ge=1)
    title: str = Field(..., min_length=1, max_length=120)
    platform_targets: list[PlatformTarget] = Field(min_length=1)
    target_duration_sec: float = Field(gt=0.0, le=180.0)
    genre: str
    style_preset: str
    color_grade: str = "natural_balanced"
    tone_map_operator: str = Field(default="hable", description="HDR->SDR: hable, mobius, bt2390")
    tone_map_peak_nits: int = Field(default=100, ge=50, le=1000)
    visual_effects: list[str] = Field(
        default_factory=list,
        description="subtle_glow, film_grain, light_leak, motion_blur_whip",
    )
    pacing_bpm_sync: bool = False
    hook_text: str = Field(default="", max_length=120)
    hook_rationale: str = Field(..., min_length=3)
    timeline_segments: list[TimelineSegmentPlan] = Field(min_length=1)
    captions: CaptionSpec = Field(default_factory=CaptionSpec)
    graphics: list[GraphicOverlaySpec] = Field(default_factory=list)
    sound_design: SoundDesignSpec = Field(default_factory=SoundDesignSpec)
    brand: BrandConfig = Field(default_factory=BrandConfig)
    export_width: int = Field(default=1080)
    export_height: int = Field(default=1920)
    export_fps: int = Field(default=30, ge=24, le=60)
    trend_references: list[str] = Field(default_factory=list)
    creative_direction: CreativeDirectionSummary | None = None
    ai_source: str = Field(default="local_creative_director")
    beat_lock: BeatLock | None = None
    beat_note: str = Field(
        default="", description="Why the reel was, or was not, cut on the music's beats"
    )
    edit_style: str = Field(
        default="", description="Edit style the finishing pass applied; empty = classic finish"
    )
    bed_levels: bool = Field(
        default=False,
        description="Camera sound was muted or levelled shot by shot to sit under the music",
    )

    @model_validator(mode="after")
    def _validate_canvas(self) -> EditDecisionPlan:
        if self.export_width != 1080 or self.export_height != 1920:
            raise ValueError("Vertical Reel exports must target 1080x1920 (9:16)")
        return self

    @property
    def beat_locked(self) -> bool:
        """True when the cuts sit on a stored beat grid."""
        return self.beat_lock is not None


class RevisionRequest(BaseModel):
    """Structured manual or iterative-review feedback requesting targeted Reel revision."""

    feedback_text: str = Field(..., min_length=3, max_length=1000)
    pacing_delta: str | None = Field(default=None, description="faster, slower, keep")
    graphics_intensity: str | None = Field(default=None, description="minimal, balanced, dynamic")
    caption_enabled: bool | None = None
    style_override: str | None = None
    color_grade_override: str | None = None
    hook_text_override: str | None = Field(default=None, max_length=120)
    music_output_mode: MusicOutputMode | None = None
    music_candidate_id: str | None = None
    music_intensity: float | None = Field(default=None, ge=0.0, le=1.0)
    preserve_original_audio: bool | None = None
    preserve_timeline: bool = Field(
        default=False,
        description="Apply audio/color/hook/graphics edits without rebuilding timeline cuts",
    )
    music_only: bool = Field(
        default=False,
        description="Update music mix only while keeping cuts and graphics untouched",
    )
