"""Motion vocabulary of the edit plan: velocity curves, camera keys, joins, punches, colour match.

Everything here is plain data with safe defaults.  A shot that sets none of it is rendered exactly
as before; a shot that sets any of it is rendered by ``engine.motion.shot_renderer``.

Conventions used by every module that reads or writes these models:

* ``t`` is always SECONDS ON THE TIMELINE FROM THE START OF THE SHOT (0 = the shot's first frame).
* ``x``/``y`` are the CENTRE of the picture window as a share of the upright source picture (0..1),
  not a pan fraction.  The renderer keeps the window inside the picture.
* ``zoom`` 1.0 is the largest 9:16 window that fits in the source; 2.0 shows half of that.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field, model_validator

JoinKind = Literal["whip", "push", "pull", "spin", "flash", "dip", "shake"]
JoinDirection = Literal["left", "right", "up", "down", "cw", "ccw", "none"]


class VelocityKey(BaseModel):
    """Playback speed at a moment of the shot; between keys the speed eases smoothly."""

    t: float = Field(ge=0.0)
    speed: float = Field(ge=0.1, le=8.0)


class CameraKey(BaseModel):
    """Framing at a moment of the shot; between keys the camera glides (no overshoot)."""

    t: float = Field(ge=0.0)
    zoom: float = Field(default=1.0, ge=1.0, le=4.0)
    x: float = Field(default=0.5, ge=0.0, le=1.0)
    y: float = Field(default=0.5, ge=0.0, le=1.0)
    roll: float = Field(default=0.0, ge=-20.0, le=20.0)


class Punch(BaseModel):
    """A hit on the picture: a quick zoom that settles, with optional shake and flash."""

    t: float = Field(ge=0.0)
    zoom: float = Field(default=0.08, ge=0.0, le=0.5, description="Extra zoom at the hit")
    decay_sec: float = Field(default=0.28, ge=0.03, le=2.0)
    shake_px: float = Field(default=0.0, ge=0.0, le=80.0, description="At 1080 px picture width")
    shake_decay_sec: float = Field(default=0.22, ge=0.03, le=1.5)
    flash: float = Field(default=0.0, ge=0.0, le=1.0)


class JoinHalf(BaseModel):
    """One side of a transition, played inside a single shot next to a frame-exact hard cut.

    ``join_out`` on one shot and ``join_in`` on the next make one continuous move: the picture
    accelerates out of the first shot and settles into the second.  ``direction`` is the way the
    PICTURE CONTENT travels on screen, and both halves of a pair carry the same direction.
    """

    kind: JoinKind
    direction: JoinDirection = "none"
    sec: float = Field(default=0.16, ge=0.03, le=0.8)
    amount: float = Field(default=1.0, ge=0.0, le=2.0)


class ColorMatch(BaseModel):
    """Small per-shot correction that brings neighbouring shots together before the look."""

    gain_r: float = Field(default=1.0, ge=0.5, le=2.0)
    gain_g: float = Field(default=1.0, ge=0.5, le=2.0)
    gain_b: float = Field(default=1.0, ge=0.5, le=2.0)
    gamma: float = Field(default=1.0, ge=0.5, le=2.0, description=">1 lifts the mid-tones")
    contrast: float = Field(default=1.0, ge=0.6, le=1.6)
    saturation: float = Field(default=1.0, ge=0.3, le=1.8)


class SoundAnchor(BaseModel):
    """Play the clip's own sound at natural speed, with ``source_sec`` heard at ``t``."""

    t: float = Field(ge=0.0)
    source_sec: float = Field(ge=0.0)


class GainPoint(BaseModel):
    """A point of a gain curve in dB on the timeline of the REEL; straight lines in between."""

    t: float = Field(ge=0.0)
    gain_db: float = Field(ge=-60.0, le=12.0)


class CaptionWord(BaseModel):
    """One spoken word on the timeline of the reel."""

    text: str = Field(..., min_length=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)


class MotionTrack(BaseModel):
    """What happens inside a clip over time, sampled at an even rate on the proxy.

    All lists have the same length.  Positions and sizes are shares of the upright picture.
    """

    asset_id: str
    rate: float = Field(gt=0.0, description="Samples per second")
    cx: list[float] = Field(default_factory=list, description="Subject centre x")
    cy: list[float] = Field(default_factory=list, description="Subject centre y")
    w: list[float] = Field(default_factory=list, description="Subject width")
    h: list[float] = Field(default_factory=list, description="Subject height")
    conf: list[float] = Field(default_factory=list, description="0..1 trust in the subject")
    action: list[float] = Field(
        default_factory=list, description="0..1 movement of the subject itself, camera removed"
    )
    cam_x: list[float] = Field(
        default_factory=list, description="Picture content travel, widths per second (+ = right)"
    )
    cam_y: list[float] = Field(
        default_factory=list, description="Picture content travel, heights per second (+ = down)"
    )
    shake: list[float] = Field(default_factory=list, description="0..1 fast camera jitter")
    sharp: list[float] = Field(
        default_factory=list, description="Sharpness against the clip's own typical value (1.0)"
    )
    luma: list[float] = Field(default_factory=list, description="Mean brightness 0..1")
    blocked: list[float] = Field(
        default_factory=list, description="0..1 view blocked or lost (post, hand, whip, black)"
    )

    @model_validator(mode="after")
    def _same_length(self) -> MotionTrack:
        n = len(self.cx)
        for name in (
            "cy", "w", "h", "conf", "action", "cam_x", "cam_y", "shake", "sharp", "luma", "blocked"
        ):
            if len(getattr(self, name)) != n:
                raise ValueError(f"MotionTrack.{name} has a different length from cx")
        return self

    @property
    def samples(self) -> int:
        return len(self.cx)

    @property
    def duration_sec(self) -> float:
        return self.samples / self.rate if self.samples else 0.0

    def index(self, source_sec: float) -> int:
        """Sample index nearest to a source time, kept inside the track."""
        return max(0, min(self.samples - 1, round(source_sec * self.rate)))


# --- velocity curves -------------------------------------------------------------------------
# Speed is a function of TIMELINE time.  Between two keys it follows a smoothstep, so the
# picture eases in and out of slow motion; before the first and after the last key it holds.
# The source position is the exact integral, in closed form: a planned moment can be placed on
# a beat to the microsecond and the shot's length never depends on how strongly it is ramped.


def velocity_speed(keys: Sequence[VelocityKey], t: float) -> float:
    """Playback speed at ``t``."""
    if not keys:
        return 1.0
    if t <= keys[0].t:
        return keys[0].speed
    for a, b in itertools.pairwise(keys):
        if t < b.t:
            u = (t - a.t) / (b.t - a.t)
            return a.speed + (b.speed - a.speed) * u * u * (3.0 - 2.0 * u)
    return keys[-1].speed


def velocity_offset(keys: Sequence[VelocityKey], t: float) -> float:
    """Source seconds played between the start of the shot and ``t``."""
    if t <= 0.0:
        return 0.0
    if not keys:
        return t
    total = min(t, keys[0].t) * keys[0].speed
    for a, b in itertools.pairwise(keys):
        if t <= a.t:
            return total
        span = b.t - a.t
        if span <= 0.0:
            continue
        u = min(1.0, (t - a.t) / span)
        total += span * (a.speed * u + (b.speed - a.speed) * (u**3 - u**4 / 2.0))
    if t > keys[-1].t:
        total += (t - keys[-1].t) * keys[-1].speed
    return total


def velocity_time(keys: Sequence[VelocityKey], offset: float, duration: float) -> float:
    """Timeline time at which ``offset`` source seconds have been played (0..duration)."""
    if offset <= 0.0:
        return 0.0
    if velocity_offset(keys, duration) <= offset:
        return duration
    lo, hi = 0.0, duration
    for _ in range(60):  # speeds are positive, so the offset only grows: bisection is exact
        mid = (lo + hi) / 2.0
        if velocity_offset(keys, mid) < offset:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0
