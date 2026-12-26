"""Edit styles: the taste of a genre, written down as numbers the planner and finish can follow.

A style says how long shots are (in beats), how strongly speed ramps, how the camera behaves, how
often two shots are joined by a move, what the type and the sound do, and which look is used.
Styles live in ``config/styles/*.yaml``; adding a genre needs no code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from app.models.motion import JoinKind

STYLE_DIR = Path(__file__).resolve().parents[2] / "config" / "styles"
FALLBACK_STYLE = "universal"


class RhythmStyle(BaseModel):
    """Shot lengths in beats.  Phrases are whole bars and are used in turn."""

    cold_open: list[float] = Field(
        default_factory=list, description="Opening shots that show the best action first"
    )
    lead: list[list[float]] = Field(
        default_factory=lambda: [[4.0, 4.0]], description="Phrases before the drop, in order"
    )
    lead_out: list[float] = Field(
        default_factory=lambda: [2.0, 2.0], description="Last shots before the hero: they tighten"
    )
    body: list[list[float]] = Field(default_factory=lambda: [[2.0, 2.0, 4.0]])
    closing: float = Field(default=8.0, gt=0.0, description="Length of the last shot")
    min_shot_sec: float = Field(default=0.45, ge=0.25, le=3.0)
    max_shot_sec: float = Field(default=5.0, ge=1.0, le=5.8)
    order: Literal["story", "as_shot", "energy"] = "story"
    max_per_clip: int = Field(default=3, ge=1, le=8)


class RampStyle(BaseModel):
    """Speed around a hit: rush in, hang on the contact, come back."""

    share: float = Field(default=0.5, ge=0.0, le=1.0, description="Share of hit shots ramped")
    approach: float = Field(default=1.5, ge=0.5, le=4.0)
    hit: float = Field(default=0.5, ge=0.2, le=1.5)
    leave: float = Field(default=1.0, ge=0.3, le=4.0)
    ease_in_sec: float = Field(default=0.16, ge=0.03, le=1.0)
    hold_sec: float = Field(default=0.35, ge=0.0, le=2.0)
    ease_out_sec: float = Field(default=0.25, ge=0.03, le=1.5)
    calm_speed: float = Field(default=1.0, ge=0.4, le=2.0, description="Speed of quiet shots")


class CameraStyle(BaseModel):
    """Framing and camera energy."""

    follow: float = Field(default=0.8, ge=0.0, le=1.0, description="How closely it follows")
    action_fill: float = Field(
        default=0.62, ge=0.2, le=1.0, description="Subject height in an action shot (of frame)"
    )
    calm_fill: float = Field(default=0.55, ge=0.2, le=1.0)
    max_zoom: float = Field(default=1.9, ge=1.0, le=3.0)
    drift: float = Field(default=0.05, ge=0.0, le=0.3, description="Slow push on calm shots")
    beat_punch: float = Field(default=0.0, ge=0.0, le=0.2)
    hit_punch: float = Field(default=0.08, ge=0.0, le=0.4)
    hit_shake_px: float = Field(default=8.0, ge=0.0, le=60.0)
    hero_punch: float = Field(default=0.16, ge=0.0, le=0.5)
    hero_shake_px: float = Field(default=18.0, ge=0.0, le=80.0)
    hero_flash: float = Field(default=0.0, ge=0.0, le=1.0)
    shutter: float = Field(default=0.5, ge=0.0, le=1.0)


class JoinStyle(BaseModel):
    """How shots are joined.  A clean hard cut is always the most common join."""

    share: float = Field(default=0.25, ge=0.0, le=0.6, description="Share of cuts with a move")
    kinds: dict[JoinKind, float] = Field(default={"whip": 0.6, "push": 0.4})
    sec: float = Field(default=0.16, ge=0.04, le=0.6)
    into_hero: JoinKind | None = "push"
    amount: float = Field(default=1.0, ge=0.0, le=2.0)


class LookStyle(BaseModel):
    """Colour and texture."""

    look: str = "clean"
    match_strength: float = Field(default=0.7, ge=0.0, le=1.0)
    effects: list[str] = Field(default_factory=list)


class TypeStyle(BaseModel):
    """Animated type."""

    title: str = "rise"
    captions: str = "word_pop"
    end_card: str = "sign_off"
    accent: str | None = Field(default=None, description="Overrides the brand accent colour")
    upper: bool = True


class SoundStyle(BaseModel):
    """Designed sound: levels are peaks in dBFS before the master, 0 disables nothing."""

    density: float = Field(default=0.6, ge=0.0, le=1.0, description="Share of moments with sound")
    whoosh_db: float = Field(default=-12.0, ge=-40.0, le=0.0)
    impact_db: float = Field(default=-7.0, ge=-40.0, le=0.0)
    sub_db: float = Field(default=-9.0, ge=-40.0, le=0.0)
    tick_db: float = Field(default=-20.0, ge=-40.0, le=0.0)
    riser_db: float = Field(default=-13.0, ge=-40.0, le=0.0)
    riser_beats: float = Field(default=4.0, ge=0.0, le=16.0)
    lead_lift_db: float = Field(
        default=5.0, ge=0.0, le=12.0, description="Most the quiet bars before a drop are raised"
    )
    dip_db: float = Field(default=-10.0, ge=-40.0, le=0.0, description="Music dip before the drop")
    dip_beats: float = Field(default=1.0, ge=0.0, le=4.0)


class EditStyle(BaseModel):
    """One complete edit style."""

    name: str
    label: str = ""
    genres: list[str] = Field(default_factory=list)
    rhythm: RhythmStyle = Field(default_factory=RhythmStyle)
    ramp: RampStyle = Field(default_factory=RampStyle)
    camera: CameraStyle = Field(default_factory=CameraStyle)
    joins: JoinStyle = Field(default_factory=JoinStyle)
    look: LookStyle = Field(default_factory=LookStyle)
    type: TypeStyle = Field(default_factory=TypeStyle)
    sound: SoundStyle = Field(default_factory=SoundStyle)
    notes: list[str] = Field(
        default_factory=list, description="What changed the style, for the report"
    )

    @model_validator(mode="after")
    def _whole_bars(self) -> EditStyle:
        for phrase in [*self.rhythm.lead, *self.rhythm.body]:
            if not phrase or abs(sum(phrase) / 4.0 - round(sum(phrase) / 4.0)) > 1e-6:
                raise ValueError(f"{self.name}: phrase {phrase} is not a whole number of bars")
        return self


def load_styles(folder: Path | None = None) -> dict[str, EditStyle]:
    """Every style in the folder, by name.  A built-in universal style is always present."""
    styles: dict[str, EditStyle] = {
        FALLBACK_STYLE: EditStyle(name=FALLBACK_STYLE, label="Universal", genres=["mixed"])
    }
    base = folder or STYLE_DIR
    if base.is_dir():
        for path in sorted(base.glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for name, spec in (raw.get("styles") or {}).items():
                styles[str(name)] = EditStyle.model_validate({"name": str(name), **(spec or {})})
    return styles


def style_for(genre: str, wanted: str | None = None, folder: Path | None = None) -> EditStyle:
    """The named style, or the first style that lists the genre, or the universal one."""
    styles = load_styles(folder)
    if wanted:
        if wanted not in styles:
            raise ValueError(f"Unknown edit style '{wanted}'. Choose from: {', '.join(styles)}")
        return styles[wanted]
    for style in styles.values():
        if genre in style.genres:
            return style
    return styles[FALLBACK_STYLE]
