"""The virtual camera of one shot: framing keys, punches, shake and both halves of a join.

Three layers sit on top of each other:

1. **Framing** (``CameraKey`` list, or the older crop/zoom fields): where the window is.  Always
   inside the picture.
2. **Punches**: a zoom hit that belongs to the framing, and a shake that moves the finished picture.
3. **Joins**: the picture as a whole flies, zooms or rolls next to a hard cut.

Layers 2 (shake) and 3 may look past the edge of the source and then see a mirrored border.

Joins are built around the SPEED AT THE CUT, not around a distance.  One shot cannot see its
neighbour, so the speed depends only on kind and amount and never on the half's length: a 0.12 s
exit and a 0.25 s entrance still meet at exactly the same screen speed.  The length then decides
how far the picture travels.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.interpolate import PchipInterpolator

from app.models.motion import CameraKey, JoinHalf, Punch
from app.models.plan import TimelineSegmentPlan

FloatArray = npt.NDArray[np.float64]

OUT_W, OUT_H = 1080, 1920
ASPECT = OUT_W / OUT_H

# Screen speed at the cut for amount 1.  Whips in output pixels per second (the frame is taller
# than it is wide, so a vertical whip is a little faster to feel the same), zooms in e-folds per
# second, rolls in radians per second.
WHIP_SPEED_X = 15.0 * OUT_W
WHIP_SPEED_Y = 10.5 * OUT_H
PUSH_RATE = 8.5
SPIN_RATE = math.radians(760.0)
# Exits accelerate with u^3; entrances settle with a longer, softer tail.
EASE_OUT_POWER = 3.0
EASE_IN_POWER = 4.0
OVERSHOOT_SHARE = 0.10  # of the travel, per unit of amount above 1

FLASH_STOPS = 3.2  # exposure lift at the cut for amount 1
PUNCH_FLASH_STOPS = 2.4
PUNCH_FLASH_DECAY_SEC = 0.16
JOLT_PX = 46.0  # largest shift of a "shake" join at amount 1
JOLT_DECAY_SEC = 0.24
SHAKE_RATE_HZ = 13.0
SHAKE_ROLL_DEG_PER_PX = 0.035
SETTLED = 3.0  # exp(-3): "decay" times say when a hit has settled to 5 %
PUNCH_ENLARGE = 1.2  # most a punch may enlarge pixels for its few frames
JOIN_SHUTTER = 0.8  # a move across a cut needs a wide open shutter to read as one streak

MOVING_JOINS = frozenset({"whip", "push", "pull", "spin", "shake"})
CONTENT_WAY = {
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "up": (0.0, -1.0),
    "down": (0.0, 1.0),
}


@dataclass(frozen=True)
class WorkWindow:
    """The part of the source the renderer has in memory, and at which size.

    The upright source is scaled to ``scaled_w`` x ``scaled_h``; the working picture is the
    ``width`` x ``height`` rectangle of it that starts at ``crop_x``, ``crop_y``.
    """

    source_w: int
    source_h: int
    scaled_w: int
    scaled_h: int
    crop_x: int
    crop_y: int
    width: int
    height: int
    out_w: int = OUT_W
    out_h: int = OUT_H

    @classmethod
    def full(
        cls, source_w: int, source_h: int, out_w: int = OUT_W, out_h: int = OUT_H
    ) -> WorkWindow:
        """The whole source at its own size."""
        return cls(source_w, source_h, source_w, source_h, 0, 0, source_w, source_h, out_w, out_h)

    @property
    def scale_x(self) -> float:
        return self.scaled_w / self.source_w

    @property
    def scale_y(self) -> float:
        return self.scaled_h / self.source_h


@dataclass(frozen=True)
class Framing:
    """Window centre in source pixels, zoom and roll (radians, clockwise content) over time."""

    x: FloatArray
    y: FloatArray
    zoom: FloatArray
    roll: FloatArray


@dataclass(frozen=True)
class ScreenMove:
    """How the finished picture moves as a whole: pixels, zoom factor and roll, over time."""

    x: FloatArray
    y: FloatArray
    zoom: FloatArray
    roll: FloatArray


def window_size(source_w: int, source_h: int) -> tuple[float, float]:
    """Width and height in source pixels of the largest 9:16 window (zoom 1)."""
    height = min(float(source_h), source_w / ASPECT)
    return height * ASPECT, height


def _seed(*parts: object) -> int:
    text = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def smooth_noise(seed: int, x: FloatArray) -> FloatArray:
    """Repeatable noise in -1..1 with smooth curves between random values at whole ``x``.

    At ``x = 0`` it is always near full strength, so a shake starts with a jolt and not by luck.
    """
    last = 2 + max(8, math.ceil(float(np.max(np.abs(x), initial=0.0))))
    rng = np.random.default_rng(seed)
    knots = rng.uniform(-1.0, 1.0, 2 * last + 1)
    knots[last] = math.copysign(rng.uniform(0.85, 1.0), knots[last])
    # The next knots swing to the other side: a jolt rebounds, it does not drift.
    knots[last + 1] = -math.copysign(rng.uniform(0.5, 0.9), knots[last])
    knots[last - 1] = -math.copysign(rng.uniform(0.3, 0.7), knots[last])
    base = np.floor(x).astype(int)
    u = x - base
    p0, p1, p2, p3 = (knots[np.clip(base + k + last, 0, 2 * last)] for k in (-1, 0, 1, 2))
    curve = p1 + 0.5 * u * (
        p2 - p0 + u * (2 * p0 - 5 * p1 + 4 * p2 - p3 + u * (3 * (p1 - p2) + p3 - p0))
    )
    return np.asarray(np.clip(curve, -1.0, 1.0), dtype=np.float64)


def _key_curve(times: FloatArray, values: FloatArray, duration: float) -> PchipInterpolator:
    """Monotone cubic through the keys.  Holds before the first and after the last key.

    A hold inside the shot counts as part of the curve, so the camera eases out of and into it
    instead of starting and stopping with a jerk.
    """
    if times[0] > 1e-6:
        times, values = np.r_[times[0] - 1.0, times], np.r_[values[0], values]
    if times[-1] < duration - 1e-6:
        times, values = np.r_[times, times[-1] + 1.0], np.r_[values, values[-1]]
    return PchipInterpolator(times, values)


class _KeyedFraming:
    """Camera keys as smooth curves; zoom is interpolated in log space."""

    def __init__(self, keys: Sequence[CameraKey], duration: float) -> None:
        self._first, self._last = keys[0].t, keys[-1].t
        times = np.array([k.t for k in keys], dtype=np.float64)
        columns = {
            "x": [k.x for k in keys],
            "y": [k.y for k in keys],
            "zoom": [math.log(k.zoom) for k in keys],
            "roll": [math.radians(k.roll) for k in keys],
        }
        self._fixed = {name: float(values[0]) for name, values in columns.items()}
        self._curves = {
            name: _key_curve(times, np.array(values, dtype=np.float64), duration)
            for name, values in columns.items()
            if len(keys) > 1 and max(values) - min(values) > 1e-12
        }

    @property
    def still(self) -> bool:
        return not self._curves

    def at(self, name: str, times: FloatArray) -> FloatArray:
        curve = self._curves.get(name)
        if curve is None:
            return np.full(len(times), self._fixed[name])
        return np.asarray(curve(np.clip(times, self._first, self._last)), dtype=np.float64)


def legacy_zoom(
    segment: TimelineSegmentPlan, times: FloatArray, frame_count: int, fps: int
) -> FloatArray:
    """The older zoom fields as a curve, equal to what ``segments._zoom_expression`` draws."""
    frame = np.maximum(0.0, times * fps)
    u = np.minimum(1.0, frame / max(1, frame_count - 1))
    eased = u * u * (3.0 - 2.0 * u)
    if segment.zoom_from is not None or segment.zoom_to is not None:
        z0 = segment.zoom_from if segment.zoom_from is not None else 1.0
        z1 = segment.zoom_to if segment.zoom_to is not None else 1.0
        return z0 + (z1 - z0) * eased
    effect = segment.zoom_effect
    if effect == "gentle_push_in" and frame_count >= fps:
        return 1.0 + 0.05 * eased
    if effect == "punch_in" and frame_count >= fps:
        return 1.0 + 0.08 * eased
    if effect == "snap_punch_out" and frame_count >= int(fps * 0.8):
        snap = max(2, round(fps * 0.26))
        return 1.0 + 0.10 * np.maximum(0.0, 1.0 - frame / snap) ** 2
    return np.ones(len(times))


def punch_envelope(since: FloatArray, decay_sec: float, attack_sec: float) -> FloatArray:
    """0 before the hit, 1 exactly on it, settled to 5 % after ``decay_sec``.

    The attack takes one frame: the frame of the hit is the biggest one, the frame before it is
    still untouched, and motion blur draws what lies between.
    """
    rise = np.clip(1.0 + since / max(1e-6, attack_sec), 0.0, 1.0)
    fall = np.exp(-SETTLED * np.maximum(0.0, since) / decay_sec)
    return np.asarray(np.where(since < 0.0, rise * rise, fall), dtype=np.float64)


@dataclass(frozen=True)
class _Half:
    """One join half on the shot's clock."""

    spec: JoinHalf
    entering: bool
    cut: float  # shot time of the cut: 0 for join_in, the duration for join_out

    def progress(self, times: FloatArray) -> FloatArray:
        """0 where the half leaves the picture alone, 1 on the cut, a little above 1 past it."""
        distance = times - self.cut if self.entering else self.cut - times
        return np.asarray(np.maximum(0.0, 1.0 - distance / self.spec.sec), dtype=np.float64)

    def travel(self, times: FloatArray, speed: float) -> FloatArray:
        """Signed distance from rest, for a move that crosses the cut at ``speed`` per second.

        Past the cut (the shutter of the first and last frame reaches over it) the move simply
        keeps its speed, which is what the neighbouring shot shows there.
        """
        u = self.progress(times)
        power = EASE_IN_POWER if self.entering else EASE_OUT_POWER
        full = speed * self.spec.sec / power
        inside = np.minimum(u, 1.0)
        dist = full * inside**power + speed * self.spec.sec * (u - inside)
        extra = self.spec.amount - 1.0
        if self.entering and extra > 0.0:
            # A strong move swings a little past its resting place and comes back.  The swing
            # starts with zero speed at the cut, so the speeds still match there.
            w = 1.0 - inside
            swing = np.sin(math.pi * np.clip((w - 0.35) / 0.65, 0.0, 1.0)) ** 2
            dist = dist - OVERSHOOT_SHARE * extra * full * swing
        return np.asarray(-dist if self.entering else dist, dtype=np.float64)


class CameraPath:
    """Everything that moves the picture of one shot, as functions of shot time (seconds)."""

    def __init__(
        self,
        segment: TimelineSegmentPlan,
        duration_sec: float,
        fps: int,
        source_w: int,
        source_h: int,
    ) -> None:
        if source_w <= 0 or source_h <= 0:
            raise ValueError("The camera needs the size of the upright source picture")
        self.segment = segment
        self.duration = max(1.0 / fps, float(duration_sec))
        self.fps = fps
        self.source_w, self.source_h = source_w, source_h
        self.window_w, self.window_h = window_size(source_w, source_h)
        self._keys = _KeyedFraming(segment.camera, self.duration) if segment.camera else None
        self._halves = [
            _Half(spec, entering, cut)
            for spec, entering, cut in (
                (segment.join_in, True, 0.0),
                (segment.join_out, False, self.duration),
            )
            if spec is not None
        ]
        self._shake_seed = _seed(segment.asset_id, f"{segment.source_in:.3f}")

    # --- framing --------------------------------------------------------------------------

    def _punch_zoom(self, times: FloatArray) -> FloatArray:
        gain = np.ones(len(times))
        for punch in self.segment.punches:
            if punch.zoom > 0.0:
                gain *= 1.0 + punch.zoom * self._envelope(punch, times, punch.decay_sec)
        return gain

    def _envelope(self, punch: Punch, times: FloatArray, decay_sec: float) -> FloatArray:
        return punch_envelope(times - punch.t, decay_sec, 1.0 / self.fps)

    def framing(self, times: FloatArray) -> Framing:
        """The window with punches applied, always inside the picture (joins and shake excluded)."""
        times = np.asarray(times, dtype=np.float64)
        punch = self._punch_zoom(times)
        if self._keys is not None:
            zoom = np.exp(self._keys.at("zoom", times)) * punch
            roll = self._keys.at("roll", times)
            x = self._keys.at("x", times) * self.source_w
            y = self._keys.at("y", times) * self.source_h
        else:
            frames = max(1, round(self.duration * self.fps))
            zoom = legacy_zoom(self.segment, times, frames, self.fps) * punch
            roll = np.zeros(len(times))
            # The older crop centre is a share of the free travel, not a position.
            free_x = self.source_w - self.window_w / zoom
            free_y = self.source_h - self.window_h / zoom
            x = free_x * self.segment.crop_center_x + self.window_w / zoom / 2.0
            y = free_y * self.segment.crop_center_y + self.window_h / zoom / 2.0
        # A rolled window needs a larger box; when the picture is too small for it, zoom in just
        # enough that no corner leaves the picture.
        cos, sin = np.abs(np.cos(roll)), np.abs(np.sin(roll))
        box_w = self.window_w * cos + self.window_h * sin
        box_h = self.window_w * sin + self.window_h * cos
        zoom = np.maximum(zoom, np.maximum(box_w / self.source_w, box_h / self.source_h))
        half_w, half_h = box_w / zoom / 2.0, box_h / zoom / 2.0
        return Framing(
            x=np.clip(x, half_w, np.maximum(half_w, self.source_w - half_w)),
            y=np.clip(y, half_h, np.maximum(half_h, self.source_h - half_h)),
            zoom=zoom,
            roll=roll,
        )

    # --- shake and joins ------------------------------------------------------------------

    def _shake(self, times: FloatArray, move: ScreenMove) -> None:
        for n, punch in enumerate(self.segment.punches):
            if punch.shake_px <= 0.0:
                continue
            since = times - punch.t
            size = punch.shake_px * self._envelope(punch, times, punch.shake_decay_sec)
            self._jolt(move, since, size, _seed(self._shake_seed, n))

    @staticmethod
    def _jolt(move: ScreenMove, since: FloatArray, size: FloatArray, seed: int) -> None:
        """Add a decaying random movement of up to ``size`` pixels to ``move`` in place."""
        beat = since * SHAKE_RATE_HZ
        move.x[:] += size * 0.8 * smooth_noise(_seed(seed, "x"), beat)
        move.y[:] += size * smooth_noise(_seed(seed, "y"), beat)
        roll = np.radians(size * SHAKE_ROLL_DEG_PER_PX)
        move.roll[:] += roll * smooth_noise(_seed(seed, "r"), beat * 0.8)

    def _join(self, half: _Half, times: FloatArray, move: ScreenMove) -> None:
        kind, amount = half.spec.kind, half.spec.amount
        if kind == "whip":
            way_x, way_y = CONTENT_WAY.get(half.spec.direction, CONTENT_WAY["left"])
            move.x[:] += way_x * half.travel(times, WHIP_SPEED_X * amount)
            move.y[:] += way_y * half.travel(times, WHIP_SPEED_Y * amount)
        elif kind in ("push", "pull"):
            sense = 1.0 if kind == "push" else -1.0
            move.zoom[:] *= np.exp(sense * half.travel(times, PUSH_RATE * amount))
        elif kind == "spin":
            sense = -1.0 if half.spec.direction == "ccw" else 1.0
            move.roll[:] += sense * half.travel(times, SPIN_RATE * amount)
        elif kind == "shake":
            # Both halves read one and the same noise on a clock that is 0 on the cut, so the
            # picture is displaced by the same amount on either side of it.
            since = times - half.cut
            lead = np.minimum(1.0, half.progress(times)) ** EASE_OUT_POWER
            settle = np.exp(-SETTLED * np.maximum(0.0, since) / JOLT_DECAY_SEC)
            fade = np.minimum(1.0, 2.0 * half.progress(times)) if half.entering else lead
            size = JOLT_PX * amount * settle * fade
            self._jolt(move, since, np.asarray(size, dtype=np.float64), _seed("join-shake"))

    def screen_move(self, times: FloatArray) -> ScreenMove:
        """Shake and joins together: how the finished picture moves as a whole."""
        times = np.asarray(times, dtype=np.float64)
        n = len(times)
        move = ScreenMove(np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n))
        self._shake(times, move)
        for half in self._halves:
            self._join(half, times, move)
        return move

    # --- what the renderer asks for -------------------------------------------------------

    def matrices(self, times: FloatArray, work: WorkWindow) -> FloatArray:
        """n x 2 x 3 matrices from OUTPUT pixel index to WORKING PICTURE pixel index.

        Use them with ``cv2.warpAffine(..., flags=... | cv2.WARP_INVERSE_MAP)``.  Pixel centres
        are taken into account, so an unmoved window at the right size is an exact copy.
        """
        times = np.asarray(times, dtype=np.float64)
        frame, move = self.framing(times), self.screen_move(times)
        per_px = self.window_w / (work.out_w * frame.zoom * move.zoom)  # source px per output px
        angle = -(frame.roll + move.roll)
        cos, sin = np.cos(angle) * per_px, np.sin(angle) * per_px
        # Joins and shake are written for a 1080 px wide picture.
        shrink = work.out_w / OUT_W
        px = work.out_w / 2.0 + move.x * shrink - 0.5
        py = work.out_h / 2.0 + move.y * shrink - 0.5
        out = np.empty((len(times), 2, 3), dtype=np.float64)
        out[:, 0, 0], out[:, 0, 1] = cos * work.scale_x, -sin * work.scale_x
        out[:, 1, 0], out[:, 1, 1] = sin * work.scale_y, cos * work.scale_y
        out[:, 0, 2] = (frame.x - cos * px + sin * py) * work.scale_x - work.crop_x - 0.5
        out[:, 1, 2] = (frame.y - sin * px - cos * py) * work.scale_y - work.crop_y - 0.5
        return out

    def exposure(self, times: FloatArray) -> FloatArray:
        """Gain on the light of the picture: 1 untouched, above 1 a flash, 0 black."""
        times = np.asarray(times, dtype=np.float64)
        stops = np.zeros(len(times))
        for punch in self.segment.punches:
            if punch.flash > 0.0:
                fall = min(PUNCH_FLASH_DECAY_SEC, punch.decay_sec)
                stops += PUNCH_FLASH_STOPS * punch.flash * self._envelope(punch, times, fall)
        dark = np.ones(len(times))
        for half in self._halves:
            u = np.minimum(1.0, half.progress(times))
            if half.spec.kind == "flash":
                stops += FLASH_STOPS * half.spec.amount * u**EASE_OUT_POWER
            elif half.spec.kind == "dip":
                depth = min(1.0, half.spec.amount)
                dark *= 1.0 - depth * (1.0 - (1.0 - u) ** 2)
        return np.asarray(np.exp2(stops) * dark, dtype=np.float64)

    def in_join(self, times: FloatArray) -> npt.NDArray[np.bool_]:
        """True where a join is moving the picture (blur has to carry it)."""
        times = np.asarray(times, dtype=np.float64)
        moving = np.zeros(len(times), dtype=bool)
        for half in self._halves:
            if half.spec.kind in MOVING_JOINS:
                moving |= half.progress(times) > 0.0
        return moving

    def detail_zoom(self, times: FloatArray) -> float:
        """The zoom the working picture must have real pixels for.

        A small punch is not counted: it lasts a few frames, blurred and shaking, and paying for
        it would make every calm frame of the shot slower and a little softer.
        """
        times = np.asarray(times, dtype=np.float64)
        zoom = self.framing(times).zoom
        calm = zoom / self._punch_zoom(times)
        return float(max(np.max(calm), np.max(zoom) / PUNCH_ENLARGE))

    def rest_matrix(self, work: WorkWindow) -> FloatArray | None:
        """The matrix of a camera that never moves by itself, or None when the framing moves."""
        if self._keys is not None:
            still = self._keys.still
        else:
            ends = np.linspace(0.0, self.duration, 7)
            frames = max(1, round(self.duration * self.fps))
            still = bool(np.ptp(legacy_zoom(self.segment, ends, frames, self.fps)) < 1e-9)
        if not still:
            return None
        quiet = CameraPath(
            self.segment.model_copy(
                update={"punches": [], "join_in": None, "join_out": None}
            ),
            self.duration, self.fps, self.source_w, self.source_h,
        )  # fmt: skip
        return np.asarray(quiet.matrices(np.zeros(1), work)[0], dtype=np.float64)
