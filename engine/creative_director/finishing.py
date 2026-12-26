"""The finishing pass: what an editor does once the cut is locked.

``finish_plan`` takes a plan whose shots, lengths and beats are settled and adds the craft: framing
that finds and follows the subject, a hit on the picture where the bat meets the ball, a few moves
across cuts that have a reason for one, matched colour and a look, animated type that keeps clear
of faces, a cue sheet and the ride of the music.  It never changes a shot's length, order, source
range, speed or pinned hit, and every addition can be taken off again (``strip_motion``).

Order of work
-------------
1. **Read**: the clip tracks are looked up through each shot's speed curve, so everything below
   thinks in seconds of the reel.  A track that jumps about or is unsure is not believed, and such
   a shot is simply held.
2. **Sizes**: how tight every shot may be framed, then one choice for the whole reel in which
   neighbours differ.
3. **Camera**: a few keys per shot.  Inside a slack zone the frame stands still.
4. **Hits, joins, colour, type, sound**, each with its reasons written into the plan's notes.

Everything is decided from numbers and is the same for the same input and ``seed``.
"""

from __future__ import annotations

import itertools
import logging
import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, overload

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter1d, median_filter

from app.models.common import PlatformTarget
from app.models.media import AudioAnalysis, MediaAsset
from app.models.motion import (
    CameraKey,
    JoinDirection,
    JoinHalf,
    JoinKind,
    MotionTrack,
    Punch,
    velocity_offset,
)
from app.models.plan import (
    BeatLock,
    CaptionSpec,
    CreativeDirectionSummary,
    EditDecisionPlan,
    GraphicOverlaySpec,
    GraphicType,
    TimelineSegmentPlan,
    TransitionType,
    speed_pieces,
)
from engine.creative_director.edit_style import EditStyle
from engine.graphics.safe_zones import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    clamp_box_to_safe_zone,
    get_effective_safe_bounds,
)
from engine.music_intelligence.tempo import MusicSection

logger = logging.getLogger("reel_studio.finishing")

FloatArray = npt.NDArray[np.float64]
Rect = tuple[float, float, float, float]  # x0, y0, x1, y1

# --- how a track is read --------------------------------------------------------------------------
VIEW_RATE = 20.0  # looks per second of the reel
MIN_TRUST = 0.3  # a subject box below this is a guess
STEADY_SHARE = 0.6  # of the shot in which the subject has to be known before the frame closes in
JUMP_SEC = 0.2  # a box that moves by its own size within this time has changed its subject
# Boxes sit tight on the clothes and lose hair, helmet and shoes now and then: room added around
# them, as a share of their size.
HEAD_ROOM, FOOT_ROOM, SIDE_ROOM = 0.08, 0.07, 0.08
TALL = 1.05  # real height of the subject against the box
HEAD_SHARE = 0.26  # upper part of the body that must never be cut or covered

# --- framing --------------------------------------------------------------------------------------
DETAIL_LIMIT = 1.15  # most a source pixel may be enlarged by the framing
ZOOM_STEP = 1.06
HEAD_MARGIN = 0.045  # clear picture above the head, in frame heights
# A body is shown whole or cut between waist and thigh, never at the knees or ankles.
WAIST, THIGH = 0.5, 0.74  # shares of the body's height from the top
KEY_SPACING_SEC = 0.45
MAX_GLIDE = 0.75  # fastest the frame may travel, in frame widths per second
MAX_GLIDE_CHANGE = 3.0  # ... and how fast that may change, per second
STILL_RANGE = 0.04  # a path shorter than this (in frame widths) is a locked-off frame
SAME_CLIP_CHANGE, OTHER_CLIP_CHANGE = math.log(1.4), math.log(1.22)  # wanted change of size

# How large a kind of shot is framed against the style's fill.
ROLE_SIZE = {
    "hero": 1.08, "hook": 1.05, "detail": 1.3, "portrait": 1.18, "reaction": 1.1,
    "ready": 0.95, "release": 0.8,
}  # fmt: skip
ACTIVE_ROLES = frozenset({"action", "hero", "hook"})
OPENING_ROLES = frozenset({"hook"})
CLOSING_ROLES = frozenset({"release"})
WIDE_ROLES = frozenset({"establish"})  # a shot that shows the place stays wide

# --- hits and joins -------------------------------------------------------------------------------
MIN_JOIN_SHOT_SEC = 0.6
MIN_REASON = 0.7  # a move across a cut needs at least this good a reason
SHOW_MOTION = 0.18  # frame widths per second from which the eye reads a movement
FLASH_GAP_SEC = 1.0
MAX_FLASHES = 3  # in the whole reel

GROUP_WORDS = {"hook": "the opening", "story": "the story", "action": "the action",
               "end": "the ending"}  # fmt: skip


# --- 1. read --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _View:
    """What the track says about one shot, sampled evenly over its time on screen.

    Places and sizes are shares of the upright picture, speeds are per second OF THE REEL.
    """

    t: FloatArray
    cx: FloatArray
    cy: FloatArray
    w: FloatArray
    h: FloatArray
    trust: FloatArray
    action: FloatArray
    cam_x: FloatArray
    cam_y: FloatArray
    steady: bool  # one subject, known for most of the shot

    @property
    def top(self) -> FloatArray:
        return np.clip(self.cy - self.h * (0.5 + HEAD_ROOM), 0.0, 1.0)

    @property
    def bottom(self) -> FloatArray:
        return np.clip(self.cy + self.h * (0.5 + FOOT_ROOM), 0.0, 1.0)

    @property
    def left(self) -> FloatArray:
        return np.clip(self.cx - self.w * (0.5 + SIDE_ROOM), 0.0, 1.0)

    @property
    def right(self) -> FloatArray:
        return np.clip(self.cx + self.w * (0.5 + SIDE_ROOM), 0.0, 1.0)

    @property
    def head(self) -> FloatArray:
        """Lower edge of the part that must stay visible."""
        return self.top + HEAD_SHARE * (self.bottom - self.top)


@dataclass(frozen=True)
class _Shot:
    """One shot of the reel with everything the pass knows about it."""

    index: int
    segment: TimelineSegmentPlan
    start: float
    sec: float
    source_w: int
    source_h: int
    view: _View | None
    active: bool  # movement is what the shot is about
    group: str  # hook, story, action, end
    hero: bool
    hit: float | None = None  # seconds into the shot of the real contact
    power: float = 0.0  # 0..1 how strong it is

    @property
    def end(self) -> float:
        return self.start + self.sec

    @property
    def window(self) -> tuple[float, float]:
        """Size of the zoom-1 window as shares of the picture."""
        high = min(float(self.source_h), self.source_w * 16.0 / 9.0)
        return high * 9.0 / 16.0 / self.source_w, high / self.source_h

    @property
    def zoom_limit(self) -> float:
        """Tightest framing the source has pixels for."""
        return max(1.0, self.window[1] * self.source_h / CANVAS_HEIGHT * DETAIL_LIMIT)

    @property
    def subject(self) -> _View | None:
        """The view when the subject can be believed, else None."""
        return self.view if self.view is not None and self.view.steady else None


def _source_times(segment: TimelineSegmentPlan, t: FloatArray) -> FloatArray:
    """Source second shown at each shot time (a freeze holds the last one)."""
    at = np.clip(t, 0.0, segment.output_duration_sec - segment.freeze_at_end_sec)
    if segment.velocity:
        played = np.array([velocity_offset(segment.velocity, float(x)) for x in at])
    elif segment.speed_ramp:
        shown, source = [0.0], [0.0]
        for begin, end, speed in speed_pieces(segment):
            shown.append(shown[-1] + (end - begin) / speed)
            source.append(end - segment.source_in)
        played = np.interp(at, shown, source)
    else:
        played = at * segment.speed
    return np.asarray(np.minimum(segment.source_in + played, segment.source_out), dtype=np.float64)


def _soften(values: FloatArray, trust: FloatArray, width: float) -> FloatArray:
    """Smooth a reading over time, counting each sample as much as it is trusted."""
    weight = trust + 1e-3
    total = gaussian_filter1d(weight, width, mode="nearest")
    return np.asarray(gaussian_filter1d(values * weight, width, mode="nearest") / total)


def _stays_on_subject(t: FloatArray, src: FloatArray, box: dict[str, FloatArray]) -> bool:
    """False when the box leaps: then it has gone over to something else."""
    pace = float(np.median(np.diff(src) / np.diff(t))) if len(t) > 1 else 1.0
    step = max(1, round(JUMP_SEC * VIEW_RATE / max(0.25, pace)))
    if len(t) <= step:
        return True
    for place, size in (("cx", "w"), ("cy", "h")):
        moved = np.abs(box[place][step:] - box[place][:-step])
        if np.any(moved > 0.9 * np.maximum(box[size][step:], box[size][:-step])):
            return False
    return True


def _read_view(segment: TimelineSegmentPlan, sec: float, track: MotionTrack | None) -> _View | None:
    if track is None or track.samples < 3 or sec <= 0.0:
        return None
    t = np.linspace(0.0, sec, max(8, round(sec * VIEW_RATE) + 1))
    src = _source_times(segment, t)
    clock = np.arange(track.samples) / track.rate

    def read(name: str) -> FloatArray:
        values = np.interp(src, clock, np.asarray(getattr(track, name), dtype=np.float64))
        return np.asarray(values, dtype=np.float64)

    trust = np.clip(read("conf") * (1.0 - read("blocked")), 0.0, 1.0)
    box = {k: np.asarray(median_filter(read(k), 5, mode="nearest")) for k in ("cx", "cy", "w", "h")}
    known = float(np.mean(trust >= MIN_TRUST))
    steady = known >= STEADY_SHARE and _stays_on_subject(t, src, box)
    width = 0.12 * VIEW_RATE
    clean = {k: _soften(v, trust, width) for k, v in box.items()}
    speed = np.gradient(src, t)
    return _View(
        t=t, cx=clean["cx"], cy=clean["cy"], w=np.maximum(0.02, clean["w"]),
        h=np.maximum(0.02, clean["h"]), trust=trust, action=read("action"),
        cam_x=read("cam_x") * speed, cam_y=read("cam_y") * speed, steady=steady,
    )  # fmt: skip


def _is_active(segment: TimelineSegmentPlan, pinned: bool, view: _View | None) -> bool:
    if segment.role:
        return segment.role in ACTIVE_ROLES
    return pinned or (view is not None and float(np.mean(view.action)) >= 0.45)


def _group(segment: TimelineSegmentPlan, index: int, count: int, active: bool) -> str:
    """Part of the story a shot belongs to; without roles, its place and movement decide."""
    if segment.role in OPENING_ROLES:
        return "hook"
    if segment.role in CLOSING_ROLES or (not segment.role and index == count - 1):
        return "end"
    return "action" if active else "story"


def _find_hit(
    segment: TimelineSegmentPlan, start: float, sec: float, lock: BeatLock | None, index: int,
    view: _View | None, impacts: Sequence[Any],
) -> tuple[float, float] | None:  # fmt: skip
    """(shot second, strength) of the contact this shot was cut around, or None."""
    heard = [
        (segment.source_to_output(e.time_sec) - segment.audio_advance_sec, float(e.strength))
        for e in impacts
        if segment.source_in < e.time_sec < segment.source_out
    ]
    at: float | None = None
    if lock is not None:
        if index == lock.hero_index and lock.hero_time_sec is not None:
            at = lock.hero_time_sec - start
        elif index in lock.pinned_indices:
            at = segment.sound_anchor.t if segment.sound_anchor is not None else None
            if at is None:
                period = lock.beat_period_sec
                on_beat = [
                    (power, x) for x, power in heard
                    if abs((start + x) / period - round((start + x) / period)) * period <= 0.02
                ]
                at = max(on_beat)[1] if on_beat else None
    elif segment.sound_anchor is not None:
        at = segment.sound_anchor.t
    elif view is not None:
        # Without a beat lock only a sound that goes with a burst of movement is a contact.
        seen = [
            (power, x) for x, power in heard
            if power >= 0.6 and _action_near(view, x) >= 0.55
        ]  # fmt: skip
        at = max(seen)[1] if seen else None
    if at is None or not 0.0 <= at < sec:
        return None
    sound = max((power for x, power in heard if abs(x - at) <= 0.03), default=0.6)
    move = _action_near(view, at) if view is not None else 0.6
    return at, min(1.0, 0.55 * sound + 0.45 * move)


def _action_near(view: _View, at: float) -> float:
    near = np.abs(view.t - at) <= 0.22
    return float(np.max(view.action[near])) if np.any(near) else 0.0


def _read_shots(
    plan: EditDecisionPlan, assets: Mapping[str, MediaAsset], tracks: Mapping[str, MotionTrack],
    audio: Mapping[str, AudioAnalysis],
) -> list[_Shot]:  # fmt: skip
    lock, count = plan.beat_lock, len(plan.timeline_segments)
    shots: list[_Shot] = []
    start = 0.0
    for i, segment in enumerate(plan.timeline_segments):
        sec = segment.output_duration_sec
        asset = assets.get(segment.asset_id)
        view = _read_view(segment, sec, tracks.get(segment.asset_id))
        pinned = lock is not None and (i in lock.pinned_indices or i == lock.hero_index)
        active = _is_active(segment, pinned, view)
        heard = audio.get(segment.asset_id)
        hit = _find_hit(segment, start, sec, lock, i, view, heard.impact_events if heard else ())
        shots.append(_Shot(
            index=i, segment=segment, start=start, sec=sec,
            source_w=asset.width if asset and asset.width > 0 else CANVAS_WIDTH,
            source_h=asset.height if asset and asset.height > 0 else CANVAS_HEIGHT,
            view=view, active=active, group=_group(segment, i, count, active),
            hero=lock is not None and i == lock.hero_index,
            hit=hit[0] if hit else None, power=hit[1] if hit else 0.0,
        ))  # fmt: skip
        start += sec
    return shots


# --- 2. sizes and 3. camera -----------------------------------------------------------------------


def _hats(t: FloatArray, knots: FloatArray) -> FloatArray:
    """Weights that turn values at the knots into values at ``t`` (straight lines between)."""
    unit = np.eye(len(knots))
    return np.stack([np.interp(t, knots, row) for row in unit], axis=1)


def _glide(
    t: FloatArray, want: FloatArray, trust: FloatArray, slack: float, follow: float
) -> tuple[FloatArray, FloatArray]:
    """Key times and values of a calm path that keeps ``want`` within ``slack``.

    Units are frame sizes.  The path is the smoothest one that fits: nothing pulls on it while the
    subject is inside the slack zone, so small wobble leaves it standing still.
    """
    count = max(2, round(float(t[-1]) / KEY_SPACING_SEC) + 1)
    knots = np.linspace(0.0, float(t[-1]), count)
    weight = np.where(trust >= MIN_TRUST, trust, 0.0) / len(t)
    if float(weight.sum()) <= 0.0:
        weight = np.full(len(t), 1.0 / len(t))
    middle = float(np.average(want, weights=weight))
    hats = _hats(t, knots)
    gap = knots[1] - knots[0]
    slope = np.diff(np.eye(count), axis=0) / gap
    bend = np.diff(np.eye(count), n=2, axis=0) / gap**2
    path = np.full(count, middle)
    stiff = 1.0 / max(0.25, follow)
    for _ in range(6):
        calm = stiff * (3e-3 * slope.T @ slope + 1.2e-3 * bend.T @ bend) / count
        pull = hats.T * weight
        solve = np.linalg.solve(pull @ hats + calm + 1e-9 * np.eye(count), pull)
        path = np.full(count, middle)
        for _ in range(40):
            now = hats @ path
            step = solve @ np.clip(now, want - slack, want + slack) - path
            path = path + step
            if float(np.max(np.abs(step))) < 1e-5:
                break
        speed = float(np.max(np.abs(slope @ path)))
        change = float(np.max(np.abs(bend @ path), initial=0.0))
        if speed <= MAX_GLIDE and change <= MAX_GLIDE_CHANGE:
            break
        stiff *= 3.0
    if float(np.ptp(path)) < STILL_RANGE:
        return knots[:1], np.array([float(np.average(hats @ path, weights=weight))])
    return knots, path


@dataclass(frozen=True)
class _Path:
    """The centre of the window over a shot at one zoom."""

    zoom: float
    tx: FloatArray
    x: FloatArray
    ty: FloatArray
    y: FloatArray

    def at(self, t: FloatArray) -> tuple[FloatArray, FloatArray]:
        return np.interp(t, self.tx, self.x), np.interp(t, self.ty, self.y)


def _keep_inside(centre: FloatArray, size: float) -> FloatArray:
    half = min(0.5, size / 2.0)
    return np.asarray(np.clip(centre, half, 1.0 - half), dtype=np.float64)


def _wish(
    shot: _Shot, view: _View, zoom: float, slack: float
) -> tuple[FloatArray, FloatArray]:
    """Where the window would like to be at every moment; ``slack`` is how far it may be off."""
    wide, high = shot.window[0] / zoom, shot.window[1] / zoom
    # Part of the operator's own composition is kept: a subject filmed at the left looks right.
    place = np.clip(0.55 * (view.cx - 0.5) / wide, -0.13, 0.13)
    # Room in the direction the subject moves through the scene, whoever does the moving.
    drive = float(np.average(np.gradient(view.cx, view.t) - view.cam_x, weights=view.trust + 1e-3))
    lead = 0.0
    if abs(drive) / wide >= SHOW_MOTION:
        lead = math.copysign(min(0.10, 0.12 * abs(drive) / wide), drive)
    x = view.cx - (place - lead) * wide
    middle = (view.top + view.bottom) / 2.0 - 0.02 * high
    y = np.minimum(middle, view.top + (0.5 - HEAD_MARGIN - slack - 0.01) * high)
    return _keep_inside(x, wide), _keep_inside(y, high)


def _path_at(shot: _Shot, view: _View, zoom: float, follow: float) -> _Path:
    wide, high = shot.window[0] / zoom, shot.window[1] / zoom
    slack = 0.035 + 0.10 * (1.0 - follow)
    x, y = _wish(shot, view, zoom, 0.6 * slack)
    tx, px = _glide(view.t, x / wide, view.trust, slack, follow)
    ty, py = _glide(view.t, y / high, view.trust, 0.6 * slack, follow)
    return _Path(zoom, tx, _keep_inside(px * wide, wide), ty, _keep_inside(py * high, high))


def _path_fits(shot: _Shot, view: _View, path: _Path) -> bool:
    """True when head and body stay inside the frame for the whole shot."""
    wide, high = shot.window[0] / path.zoom, shot.window[1] / path.zoom
    x, y = path.at(view.t)
    known = view.trust >= MIN_TRUST
    if not np.any(known):
        return path.zoom <= 1.0 + 1e-9

    def share_ok(ok: npt.NDArray[np.bool_]) -> float:
        return float(np.mean(ok[known]))

    top, low = y - high / 2.0, y + high / 2.0
    left, right = x - wide / 2.0, x + wide / 2.0
    # What already touches the edge of the picture cannot be given more air.
    head_ok = top <= np.maximum(0.0, view.top - HEAD_MARGIN * high) + 1e-6
    centre_ok = (view.cx - 0.3 * view.w >= left) & (view.cx + 0.3 * view.w <= right)
    if share_ok(head_ok & centre_ok) < 0.98:
        return False
    # The box reaches as far as an outstretched arm or a bat; its last bit may leave the frame.
    reach = 0.43 if shot.active else 0.36
    sides_ok = (left <= np.maximum(0.0, view.cx - reach * view.w) + 1e-6) & (
        right >= np.minimum(1.0, view.cx + reach * view.w) - 1e-6
    )
    if share_ok(sides_ok) < 0.88:
        return False
    if share_ok(low >= np.minimum(1.0, view.bottom) - 1e-6) >= 0.92:
        return True
    if shot.active:
        return False  # footwork is half of the movement
    tall = view.bottom - view.top
    cut_off = view.bottom >= 0.985  # the picture itself ends before the feet do
    neat = (low >= view.top + WAIST * tall) & ((low <= view.top + THIGH * tall) | cut_off)
    return share_ok(neat) >= 0.85


@dataclass(frozen=True)
class _Framing:
    """The zooms a shot may have, each with its finished path, and the size it wants."""

    paths: tuple[_Path, ...]  # zoom 1 first; empty when there is no subject to frame
    want: float = 0.0  # height of the subject in the frame
    first: float = 0.0  # height of the subject in the picture at both ends of the shot
    last: float = 0.0


def _framing_choices(shot: _Shot, style: EditStyle) -> _Framing:
    view = shot.subject
    if view is None:
        return _Framing(())
    camera = style.camera
    known = view.trust + 1e-3
    tall = float(np.average(view.h, weights=known)) * TALL
    scale = 1.0 / shot.window[1]  # picture heights to frame heights at zoom 1
    edge = max(1, len(view.t) // 5)
    fill = camera.action_fill if shot.active else camera.calm_fill
    want = fill * ROLE_SIZE.get(shot.segment.role, 1.0)
    limit = min(camera.max_zoom, shot.zoom_limit)
    if shot.segment.role in WIDE_ROLES:
        limit, want = min(limit, 1.12), tall * scale
    zooms = [1.0]
    while zooms[-1] * ZOOM_STEP <= limit + 1e-9:
        zooms.append(zooms[-1] * ZOOM_STEP)
    paths: list[_Path] = []
    for zoom in zooms:
        if zoom > 1.0 and zoom * tall * scale > 1.45 * want:
            break
        path = _path_at(shot, view, zoom, camera.follow)
        if zoom > 1.0 and not _path_fits(shot, view, path):
            continue  # a tighter frame can fit where this one could not, but rarely
        paths.append(path)
    return _Framing(
        tuple(paths), want,
        float(np.mean(view.h[:edge])) * TALL * scale, float(np.mean(view.h[-edge:])) * TALL * scale,
    )  # fmt: skip


def _choose_sizes(shots: Sequence[_Shot], choices: Sequence[_Framing]) -> list[_Path | None]:
    """One framing per shot for the whole reel: near the wanted size, and different next door."""
    if not shots:
        return []

    def own(choice: _Framing) -> FloatArray:
        if not choice.paths:
            return np.zeros(1)
        middle = math.sqrt(max(1e-6, choice.first * choice.last))
        sizes = np.array([p.zoom for p in choice.paths]) * middle
        return np.asarray(np.log(sizes / choice.want) ** 2)

    def ends(choice: _Framing, first: bool) -> FloatArray | None:
        if not choice.paths:
            return None
        height = choice.first if first else choice.last
        return np.asarray(np.log(np.array([p.zoom for p in choice.paths]) * height))

    cost = own(choices[0])
    back: list[npt.NDArray[np.int64]] = []
    for (a, one), (b, two) in itertools.pairwise(zip(shots, choices, strict=True)):
        leaving, entering, mine = ends(one, False), ends(two, True), own(two)
        step = np.zeros((len(cost), len(mine)))
        if leaving is not None and entering is not None:
            same = a.segment.asset_id == b.segment.asset_id
            wish, weight = (SAME_CLIP_CHANGE, 0.45) if same else (OTHER_CLIP_CHANGE, 0.16)
            change = np.abs(entering[None, :] - leaving[:, None])
            step = weight * np.maximum(0.0, wish - change) / wish
        total = cost[:, None] + step
        back.append(np.argmin(total, axis=0))
        cost = np.min(total, axis=0) + mine
    pick = int(np.argmin(cost))
    picks = [pick]
    for best in reversed(back):
        pick = int(best[pick])
        picks.append(pick)
    picks.reverse()
    return [c.paths[k] if c.paths else None for c, k in zip(choices, picks, strict=True)]


def _drift(shot: _Shot, style: EditStyle, zoom: float, inward: bool) -> tuple[float, float]:
    """Zoom at the start and the end of a shot that slowly pushes in (or eases out)."""
    amount = style.camera.drift * min(1.6, max(0.35, shot.sec / 2.5))
    if shot.active and not shot.hero:
        amount = 0.0  # the movement in the picture is enough, and its hit needs a firm frame
    if amount < 0.004 or shot.sec < 0.7:
        return zoom, zoom
    top = max(zoom, min(style.camera.max_zoom, shot.zoom_limit))
    low = max(1.0, zoom / math.sqrt(1.0 + amount))
    high = min(max(top, 1.0 + amount), low * (1.0 + amount))
    return (low, high) if inward else (high, low)


def _camera_keys(
    shot: _Shot, path: _Path | None, style: EditStyle, inward: bool
) -> list[CameraKey]:
    """The framing of one shot as few keys as it needs."""
    if path is None:
        x, y = _safe_centre(shot)
        path = _Path(1.0, np.zeros(1), np.array([x]), np.zeros(1), np.array([y]))
    begin, end = _drift(shot, style, path.zoom, inward)
    times = np.unique(np.concatenate([path.tx, path.ty]))
    if len(times) == 1 and abs(begin - end) > 1e-6:
        times = np.array([0.0, shot.sec])
    xs, ys = path.at(times)
    keys: list[CameraKey] = []
    for t, x, y in zip(times, xs, ys, strict=True):
        share = float(t) / max(1e-6, shot.sec)
        zoom = begin * (end / begin) ** share
        wide, high = shot.window[0] / zoom, shot.window[1] / zoom
        keys.append(CameraKey(
            t=round(float(t), 4),
            zoom=round(zoom, 5),
            x=round(float(_keep_inside(np.array([x]), wide)[0]), 5),
            y=round(float(_keep_inside(np.array([y]), high)[0]), 5),
        ))  # fmt: skip
    return keys


def _safe_centre(shot: _Shot) -> tuple[float, float]:
    """Where to look when the subject is not known: a trusted middle, else the planner's crop."""
    view, (wide, high) = shot.view, shot.window
    if view is not None and float(np.mean(view.trust >= MIN_TRUST)) >= 0.3:
        known = view.trust >= MIN_TRUST
        x, y = float(np.median(view.cx[known])), float(np.median(view.cy[known]))
    else:
        # The planner's crop is a share of the free travel, not a place in the picture.
        x = wide / 2.0 + (1.0 - wide) * shot.segment.crop_center_x
        y = high / 2.0 + (1.0 - high) * shot.segment.crop_center_y
    return min(1.0, max(0.0, x)), min(1.0, max(0.0, y))


def _add_camera(shots: list[_Shot], style: EditStyle, seed: int) -> list[_Shot]:
    choices = [_framing_choices(shot, style) for shot in shots]
    picks = _choose_sizes(shots, choices)
    out: list[_Shot] = []
    calm_seen = 0
    for shot, path in zip(shots, picks, strict=True):
        inward = True
        if not shot.active:
            # Mostly in; every third calm shot eases out, and so does a last look at the place.
            inward = shot.group != "end" and (calm_seen + seed) % 3 != 2
            calm_seen += 1
        keys = _camera_keys(shot, path, style, inward)
        out.append(replace(shot, segment=shot.segment.model_copy(update={"camera": keys})))
    return out


@dataclass(frozen=True)
class _Window:
    """What the frame shows of the picture at given moments of a shot."""

    x: FloatArray
    y: FloatArray
    wide: FloatArray
    high: FloatArray


def _window_at(shot: _Shot, t: FloatArray) -> _Window:
    keys = shot.segment.camera
    if not keys:
        x, y = _safe_centre(shot)
        ones = np.ones(len(t))
        return _Window(ones * x, ones * y, ones * shot.window[0], ones * shot.window[1])
    times = np.array([k.t for k in keys])
    zoom = np.exp(np.interp(t, times, np.log([k.zoom for k in keys])))
    return _Window(
        np.interp(t, times, [k.x for k in keys]), np.interp(t, times, [k.y for k in keys]),
        shot.window[0] / zoom, shot.window[1] / zoom,
    )  # fmt: skip


# --- 4a. hits -------------------------------------------------------------------------------------


def _head_air(shot: _Shot, at: float) -> float:
    """Most a hit may zoom in at a moment without pushing the head out of the frame."""
    view = shot.subject
    if view is None:
        return 0.12
    window = _window_at(shot, np.array([at]))
    k = int(np.argmin(np.abs(view.t - at)))
    middle, high = float(window.y[0]), float(window.high[0])
    reach = middle - float(view.top[k]) * 0.75 - float(view.cy[k] - view.h[k] / 2.0) * 0.25
    return high / 2.0 / reach - 1.0 if reach > 1e-6 else 0.5


def _punch(shot: _Shot, style: EditStyle) -> Punch:
    camera = style.camera
    if shot.hero:
        zoom, shake, flash, decay = (
            camera.hero_punch, camera.hero_shake_px, camera.hero_flash, 0.42,
        )  # fmt: skip
    else:
        size = 0.65 + 0.5 * shot.power
        zoom, shake, flash, decay = (
            camera.hit_punch * size, camera.hit_shake_px * size, 0.0, 0.28,
        )  # fmt: skip
    zoom = min(zoom, max(0.03, _head_air(shot, shot.hit or 0.0)))
    # The shake must stay inside what the punch crops away, or the picture's edge shows.
    return Punch(
        t=round(shot.hit or 0.0, 4), zoom=round(zoom, 4), decay_sec=decay,
        shake_px=round(min(shake, 0.45 * zoom * CANVAS_WIDTH), 2),
        shake_decay_sec=0.32 if shot.hero else 0.2, flash=round(flash, 3),
    )  # fmt: skip


def _hits_to_mark(shots: Sequence[_Shot], style: EditStyle) -> set[int]:
    """The contacts that get a punch: the hero always, then the strongest, never three in a row."""
    camera = style.camera
    # A hit right at a cut has no time to be seen: the cut is the accent there.
    found = [s for s in shots if s.hit is not None and not s.hero and 0.1 <= s.hit <= s.sec - 0.2]
    marked = {
        s.index for s in shots
        if s.hero and s.hit is not None and max(camera.hero_punch, camera.hero_shake_px) > 0.0
    }  # fmt: skip
    if camera.hit_punch <= 0.0 and camera.hit_shake_px <= 0.0:
        return marked
    share = min(0.75, 5.0 * camera.hit_punch)
    budget = math.ceil(share * len(found) - 1e-9)
    # The opening gets a small head start: its hits have to stop the thumb.
    for shot in sorted(found, key=lambda s: (-(s.power + 0.15 * (s.group == "hook")), s.index)):
        if budget <= 0:
            break
        i = shot.index
        if any({i + a, i + b} <= marked for a, b in ((-2, -1), (-1, 1), (1, 2))):
            continue
        marked.add(i)
        budget -= 1
    return marked


def _beat_punches(shot: _Shot, style: EditStyle, lock: BeatLock) -> list[Punch]:
    """A small pulse on every other beat of a longer shot without a contact of its own."""
    size, period = style.camera.beat_punch, lock.beat_period_sec
    if size <= 0.0 or shot.sec < 3.0 * period or shot.hit is not None or shot.group == "end":
        return []
    out: list[Punch] = []
    for beat in range(math.ceil(shot.start / period - 1e-6), math.floor(shot.end / period) + 1):
        at = beat * period - shot.start
        if beat % 2 == 0 and 0.2 <= at <= shot.sec - 0.25:
            strong = 1.0 if beat % 4 == 0 else 0.65
            out.append(Punch(t=round(at, 4), zoom=round(size * strong, 4), decay_sec=0.24))
    return out


def _add_hits(shots: list[_Shot], style: EditStyle, lock: BeatLock | None) -> list[_Shot]:
    marked = _hits_to_mark(shots, style)
    after = lock.hero_time_sec if lock is not None and lock.hero_time_sec is not None else 0.0
    out: list[_Shot] = []
    for shot in shots:
        punches: list[Punch] = []
        if shot.index in marked:
            punches = [_punch(shot, style)]
        elif lock is not None and shot.start >= after:
            punches = _beat_punches(shot, style, lock)
        out.append(replace(shot, segment=shot.segment.model_copy(update={"punches": punches})))
    return out


# --- 4b. joins ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Motion:
    """How the picture moves on screen at one end of a shot, in frame widths per second."""

    x: float = 0.0
    y: float = 0.0

    @property
    def size(self) -> float:
        return math.hypot(self.x, self.y)


def _screen_motion(shot: _Shot, at_end: bool) -> _Motion:
    """Camera travel plus what the subject does, as seen through the framing."""
    view = shot.view
    if view is None:
        return _Motion()
    near = view.t >= shot.sec - 0.35 if at_end else view.t <= 0.35
    window = _window_at(shot, view.t)
    pan_x = view.cam_x - np.gradient(window.x, view.t)
    pan_y = view.cam_y - np.gradient(window.y, view.t)
    sum_x, sum_y = pan_x / window.wide, pan_y / window.high * 16.0 / 9.0
    if view.steady:
        own_x = np.gradient(view.cx - window.x, view.t) / window.wide
        own_y = np.gradient(view.cy - window.y, view.t) / window.high * 16.0 / 9.0
        sum_x, sum_y = sum_x + 0.8 * own_x, sum_y + 0.8 * own_y
    return _Motion(float(np.mean(sum_x[near])), float(np.mean(sum_y[near])))


def _agreement(a: _Motion, b: _Motion) -> float:
    """1 when both move the same way, -1 when opposite, 0 when one of them hardly moves."""
    if min(a.size, b.size) < SHOW_MOTION:
        return 0.0
    return (a.x * b.x + a.y * b.y) / (a.size * b.size)


def _way(motion: _Motion) -> JoinDirection:
    # Heads turn sideways: up and down only when that is plainly how the picture moves.
    if abs(motion.y) > 2.0 * abs(motion.x) and abs(motion.y) >= 0.45:
        return "down" if motion.y > 0.0 else "up"
    return "right" if motion.x > 0.0 else "left"


_WAY_WORDS = {"left": "to the left", "right": "to the right", "up": "upwards", "down": "downwards"}


@dataclass(frozen=True)
class _Join:
    """A move worth having across one cut."""

    cut: int  # index of the shot it leads into
    kind: JoinKind
    direction: JoinDirection
    worth: float
    why: str


def _subject_height(shot: _Shot, at_end: bool) -> float | None:
    view = shot.subject
    if view is None:
        return None
    k = -1 if at_end else 0
    window = _window_at(shot, view.t)
    return float(view.h[k] / window.high[k])


def _reasons(
    a: _Shot, b: _Shot, sections: Sequence[float], into_hero: bool = True
) -> list[tuple[float, str, str]]:
    """(weight, what, words) of everything that speaks for a move into ``b``."""
    out: list[tuple[float, str, str]] = []
    if b.hero and not into_hero:
        return out  # this style cuts to its high point without announcing it
    if b.hero:
        out.append((3.0, "hero", "into the hero shot"))
    if any(abs(b.start - s) <= 0.1 for s in sections):
        out.append((1.3, "section", "into a new part of the music"))
    if a.group != b.group and (a.group == "hook" or b.group == "end"):
        out.append((1.1, "chapter", f"from {GROUP_WORDS[a.group]} into {GROUP_WORDS[b.group]}"))
    leaving, entering = _screen_motion(a, True), _screen_motion(b, False)
    match = _agreement(leaving, entering)
    if match > 0.5:
        pace = min(1.0, min(leaving.size, entering.size) / 0.5)
        words = f"both shots already move {_WAY_WORDS[_way(leaving)]}"
        out.append((0.45 + 0.75 * match * pace, "motion", words))
    before, after = _subject_height(a, True), _subject_height(b, False)
    if before and after and max(before, after) / min(before, after) >= 1.7:
        words = "from a wide view to a close one" if after > before else "from close to wide"
        out.append((0.75, "size", words))
    return out


def _suits(a: _Shot, b: _Shot, reasons: set[str]) -> dict[JoinKind, tuple[float, JoinDirection]]:
    """How well each kind of move fits this cut (0..1), with its direction."""
    leaving, entering = _screen_motion(a, True), _screen_motion(b, False)
    match = _agreement(leaving, entering)
    lead = _Motion(leaving.x + 0.6 * entering.x, leaving.y + 0.6 * entering.y)
    whip = 0.0
    if match >= 0.0 and lead.size >= SHOW_MOTION:
        whip = min(1.0, 0.35 + 0.8 * lead.size) * (1.0 if match > 0.5 else 0.6)
    before, after = _subject_height(a, True), _subject_height(b, False)
    change = math.log(after / before) if before and after else 0.0
    busy = a.active and b.active
    room = a.segment.camera[-1].zoom if a.segment.camera else 1.0
    quiet = not b.active
    return {
        "whip": (whip, _way(lead)),
        "push": (min(1.0, 0.5 + 0.5 * max(0.0, change) + 0.25 * b.active), "none"),
        # Zooming out of a full frame would show past the edge of the picture.
        "pull": (min(1.0, 0.45 + 0.6 * max(0.0, -change)) * (1.0 if room >= 1.15 else 0.5), "none"),
        "spin": (0.55 if busy and match >= 0.0 else 0.0, "ccw" if lead.x < 0.0 else "cw"),
        "flash": (0.75 if reasons & {"section", "chapter", "hero"} else 0.0, "none"),
        "dip": (0.8 if quiet and reasons & {"chapter", "section"} else 0.0, "none"),
        "shake": (0.6 if b.hit is not None and b.hit <= 0.5 else 0.15, "none"),
    }


def _join_for(
    a: _Shot, b: _Shot, style: EditStyle, sections: Sequence[float], luck: Mapping[JoinKind, float]
) -> _Join | None:
    """The best move into ``b``, or None when a clean cut is the better join."""
    if min(a.sec, b.sec) < MIN_JOIN_SHOT_SEC - 1e-6:
        return None
    if b.segment.transition_in != TransitionType.HARD_CUT:
        return None  # this cut already has a transition of the classic planner
    reasons = _reasons(a, b, sections, style.joins.into_hero is not None)
    if not reasons:
        return None
    top = max(reasons)
    worth = top[0] + 0.3 * (sum(r[0] for r in reasons) - top[0])
    if worth < MIN_REASON:
        return None
    suits = _suits(a, b, {r[1] for r in reasons})
    into = style.joins.into_hero if b.hero else None
    if into is not None and suits[into][0] > 0.0:
        return _Join(b.index, into, suits[into][1], worth, top[2])
    marks = {
        kind: weight * suits[kind][0] * luck.get(kind, 1.0)
        for kind, weight in style.joins.kinds.items()
        if weight > 0.0
    }
    if top[1] == "motion":  # the reason is the direction, so only a move that has one will do
        marks = {k: v for k, v in marks.items() if k == "whip"}
    if top[1] == "size":  # going closer is a push, going back is a pull
        marks = {k: v for k, v in marks.items() if k == ("pull" if "to wide" in top[2] else "push")}
    if not marks or max(marks.values()) <= 0.0:
        return None
    kind = max(marks, key=lambda k: (marks[k], k))
    return _Join(b.index, kind, suits[kind][1], worth, top[2])


def _half_lengths(a: _Shot, b: _Shot, sec: float) -> tuple[float, float] | None:
    """Seconds of the leaving and the arriving half, clear of the hits of both shots."""
    leave, arrive = min(sec, 0.3 * a.sec), min(1.35 * sec, 0.32 * b.sec)
    if a.hit is not None:
        leave = min(leave, a.sec - a.hit - 0.12)
    if b.hit is not None:
        arrive = min(arrive, b.hit - 0.06)
    if min(leave, arrive) < 0.07:
        return None
    return round(leave, 4), round(arrive, 4)


def _crowding(join: _Join, chosen: Sequence[_Join]) -> float:
    """What a move loses for having another one close by: next door it is ruled out."""
    gap = min((abs(join.cut - other.cut) for other in chosen), default=9)
    return math.inf if gap < 2 else 0.35 if gap == 2 else 0.0


def _choose_joins(
    shots: Sequence[_Shot], style: EditStyle, sections: Sequence[float], seed: int
) -> list[_Join]:
    cuts = list(itertools.pairwise(shots))
    budget = math.floor(style.joins.share * len(cuts) + 0.5)
    if style.joins.share <= 0.0 or not cuts:
        return []
    budget = max(1, budget)
    rng = np.random.default_rng(seed)
    found: list[_Join] = []
    for a, b in cuts:
        luck = {k: 1.0 + 0.08 * float(rng.uniform(-1.0, 1.0)) for k in sorted(style.joins.kinds)}
        join = _join_for(a, b, style, sections, luck)
        if join is not None and _half_lengths(a, b, style.joins.sec) is not None:
            found.append(join)
    chosen: list[_Join] = []
    flashes = [
        s.start + p.t for s in shots for p in s.segment.punches if p.flash > 0.0
    ]  # fmt: skip
    while found and len(chosen) < budget:
        # The best one next; close to a move that is already there it has to be better still.
        join = max(found, key=lambda j: (j.worth - _crowding(j, chosen), -j.cut))
        found.remove(join)
        if join.worth - _crowding(join, chosen) < MIN_REASON:
            break
        if join.kind == "flash":
            at = shots[join.cut].start
            if len(flashes) >= MAX_FLASHES or any(abs(at - f) < FLASH_GAP_SEC for f in flashes):
                continue
            flashes.append(at)
        chosen.append(join)
    return sorted(chosen, key=lambda j: j.cut)


def _add_joins(shots: list[_Shot], joins: Sequence[_Join], style: EditStyle) -> list[_Shot]:
    out = list(shots)
    for join in joins:
        a, b = out[join.cut - 1], out[join.cut]
        halves = _half_lengths(a, b, style.joins.sec)
        if halves is None:
            continue
        amount = min(2.0, style.joins.amount * (1.15 if b.hero else 1.0))
        leave, arrive = (
            JoinHalf(kind=join.kind, direction=join.direction, sec=sec, amount=round(amount, 3))
            for sec in halves
        )
        out[join.cut - 1] = replace(a, segment=a.segment.model_copy(update={"join_out": leave}))
        out[join.cut] = replace(b, segment=b.segment.model_copy(update={"join_in": arrive}))
    return out


def _add_shutter(shots: list[_Shot], style: EditStyle) -> list[_Shot]:
    """Motion blur where something really moves faster than the camera recorded it."""
    out: list[_Shot] = []
    for shot in shots:
        seg = shot.segment
        fast = max([k.speed for k in seg.velocity] or [seg.speed]) > 1.1
        fast = fast or any(p.speed > 1.1 for p in seg.speed_ramp)
        moving = fast or seg.join_in or seg.join_out or (seg.punches and shot.active)
        shutter = style.camera.shutter if moving else 0.0
        out.append(replace(shot, segment=seg.model_copy(update={"shutter": shutter})))
    return out


# --- 4c. colour -----------------------------------------------------------------------------------


def _add_match(
    plan: EditDecisionPlan, assets: Mapping[str, MediaAsset], tracks: Mapping[str, MotionTrack],
    style: EditStyle,
) -> tuple[EditDecisionPlan, str]:  # fmt: skip
    """Bring the shots together before the look; the plan is unchanged when that fails."""
    if style.look.match_strength <= 0.0:
        return plan, "colours as filmed"
    try:
        from engine.motion.grade import match_shots, shot_stats

        stats = shot_stats(plan, assets, tracks)
        found = match_shots(stats, style.look.match_strength, None)
    except Exception:  # colour matching is a refinement: a reel without it is still a reel
        logger.exception("Colour match skipped for %s", plan.reel_id)
        return plan, "shots not colour matched (the measurement failed)"
    neutral = type(found[0])() if found else None
    segments = [
        s.model_copy(update={"match": None if m == neutral else m})
        for s, m in zip(plan.timeline_segments, found, strict=True)
    ]
    count = sum(s.match is not None for s in segments)
    return plan.model_copy(update={"timeline_segments": segments}), (
        f"{count} of {len(segments)} shots colour matched"
    )


def _look_updates(plan: EditDecisionPlan, style: EditStyle, keep_look: bool) -> dict[str, Any]:
    """The style's look and texture, unless someone chose a grade on purpose."""
    if keep_look:
        return {}
    from engine.rendering.color import LOOK_ALIASES, LOOKS

    look = style.look.look
    if look not in LOOKS and look not in LOOK_ALIASES:
        logger.warning("Look '%s' of style '%s' is unknown; '%s' stays", look, style.name,
                       plan.color_grade)  # fmt: skip
        return {}
    segments = [
        s.model_copy(update={"color_grade_preset": None}) for s in plan.timeline_segments
    ]
    return {
        "color_grade": look, "visual_effects": list(style.look.effects),
        "timeline_segments": segments,
    }  # fmt: skip


# --- 4d. type -------------------------------------------------------------------------------------

# Approximate metrics of engine.graphics.kinetic: (width of a letter in cap heights, largest cap,
# space between lines in cap heights, widest block, most lines).
_TYPE_METRICS: dict[str, tuple[float, float, float, float, int]] = {
    "rise": (0.53, 196.0, 0.17, 1080.0, 3),
    "slam": (0.89, 190.0, 0.15, 760.0, 3),
    "track_in": (0.86, 118.0, 0.42, 760.0, 3),
    "wipe": (0.66, 170.0, 0.24, 1080.0, 3),
    "type_on": (0.53, 150.0, 0.20, 1080.0, 3),
    "outline_fill": (0.58, 196.0, 0.14, 1080.0, 3),
    "sign_off": (0.78, 62.0, 0.45, 1080.0, 2),
}
SLAM_FALL_SEC = 0.134  # a slam starts this long before it lands (graphics.kinetic)
# Quality control reads a headline between these heights as covering a head.
HEAD_BAND = (0.155, 0.425)
HEADLINES = frozenset({GraphicType.KINETIC_TITLE, GraphicType.LOWER_THIRD})
TABLES = frozenset({GraphicType.SCOREBOARD, GraphicType.DATA_CARD})  # drawn as still cards
CAPTION_HIGH = 270.0  # pixels two lines of spoken captions take above their bottom margin
MAX_HEAD_COVER, MAX_CHEST_COVER = 0.08, 0.5  # share of a title that may lie on head / on chest


def _title_size(title: str, sub: str, animation: str, room: float) -> tuple[float, float]:
    """Width and height in pixels a title will take, close to what the type engine sets."""
    letter, cap_max, lead, widest, most = _TYPE_METRICS.get(animation, _TYPE_METRICS["track_in"])
    parts = [p.split() for p in title.split("|") if p.strip()] or [["-"]]
    words = [w for p in parts for w in p]
    room = min(room, widest)
    options: list[list[list[str]]] = [parts] if len(parts) > 1 else []
    if not options:
        for lines in range(1, min(most, len(words)) + 1):
            for cuts in itertools.combinations(range(1, len(words)), lines - 1):
                edges = (0, *cuts, len(words))
                options.append([words[a:b] for a, b in itertools.pairwise(edges)])
    found: list[tuple[float, float, float]] = []
    for option in options:
        widths = [letter * len(" ".join(line)) for line in option]
        rows = len(option) + (len(option) - 1) * lead
        cap = min(cap_max, room / max(widths), 520.0 / rows)
        ragged = 1.0 - min(widths) / max(widths)
        score = cap * (1.0 - 0.18 * ragged) * 0.83 ** (len(option) - 1)
        found.append((score, cap * max(widths), cap * rows))
    # Where two ways to break the lines are about equal, room is kept for either; the margin
    # covers wide letters, tails and the tilt of a slam.
    close = [f for f in found if f[0] >= 0.95 * max(found)[0]]
    wide = min(room, 1.12 * max(f[1] for f in close))
    return wide, 1.1 * max(f[2] for f in close) + (90.0 if sub else 0.0)


def _title_rect(
    spec: GraphicOverlaySpec, animation: str, y: float, platforms: list[PlatformTarget]
) -> Rect:
    """Where the title's ink will be when it is anchored at height ``y``."""
    bounds = get_effective_safe_bounds(platforms)
    if animation:
        low = y * CANVAS_HEIGHT > bounds.right_rail_y - 60
        right = bounds.right_rail_x if low else bounds.max_x
        centre = spec.anchor_x * CANVAS_WIDTH
        room = 2.0 * min(centre - bounds.min_x, right - centre)
        if abs(spec.anchor_x - 0.5) > 0.06:
            room = float(right - bounds.min_x)
        title, sub = spec.title, spec.subtitle
        wide, high = _title_size(title, sub, animation, room)
    else:
        wide, high = 840.0, 140.0 + 62.0 * len(spec.stats_items)
    x0, y0 = clamp_box_to_safe_zone(
        round(spec.anchor_x * CANVAS_WIDTH - wide / 2.0), round(y * CANVAS_HEIGHT - high / 2.0),
        round(wide), round(high), platforms,
    )  # fmt: skip
    return float(x0), float(y0), x0 + wide, y0 + high


@dataclass(frozen=True)
class _Obstacles:
    """Where head and body are on screen, sampled over the whole reel (pixels, NaN = unknown)."""

    t: FloatArray
    head: FloatArray  # n x 4
    body: FloatArray
    captions: tuple[tuple[float, float], ...] = ()  # reel seconds with spoken words on screen
    captions_top: float = float(CANVAS_HEIGHT)

    def on_captions(self, rect: Rect, start: float, end: float) -> bool:
        """True when the title would lie on the spoken words."""
        if rect[3] <= self.captions_top:
            return False
        return any(start < b and a < end for a, b in self.captions)

    def cover(self, rect: Rect, start: float, end: float) -> tuple[float, float, float]:
        """Worst share of the title on a head, mean share on a chest and on a whole body."""
        inside = (self.t >= start - 1e-6) & (self.t <= end + 1e-6)
        if not np.any(inside):
            return 0.0, 0.0, 0.0
        head = _overlap(rect, self.head[inside])
        body = self.body[inside]
        chest = body.copy()
        chest[:, 1] = self.head[inside, 3]
        chest[:, 3] = body[:, 1] + 0.5 * (body[:, 3] - body[:, 1])
        worst = float(np.mean(np.sort(head)[-max(1, len(head) // 4) :]))
        return worst, float(np.mean(_overlap(rect, chest))), float(np.mean(_overlap(rect, body)))


def _overlap(rect: Rect, boxes: FloatArray) -> FloatArray:
    x = np.minimum(rect[2], boxes[:, 2]) - np.maximum(rect[0], boxes[:, 0])
    y = np.minimum(rect[3], boxes[:, 3]) - np.maximum(rect[1], boxes[:, 1])
    area = max(1.0, (rect[2] - rect[0]) * (rect[3] - rect[1]))
    return np.asarray(np.maximum(0.0, x) * np.maximum(0.0, y) / area)


# Without a track people are expected in the middle of the frame, head in the upper third.
_LIKELY_BODY = (302.0, 384.0, 778.0, 1536.0)
_LIKELY_HEAD = (356.0, 346.0, 724.0, 806.0)


def _obstacles(shots: Sequence[_Shot], captions: CaptionSpec) -> _Obstacles:
    times: list[FloatArray] = []
    heads: list[FloatArray] = []
    bodies: list[FloatArray] = []
    for shot in shots:
        view = shot.view
        if view is None:
            t = np.linspace(0.0, shot.sec, max(2, round(shot.sec * 10.0)))
            heads.append(np.tile(_LIKELY_HEAD, (len(t), 1)))
            bodies.append(np.tile(_LIKELY_BODY, (len(t), 1)))
            times.append(t + shot.start)
            continue
        window = _window_at(shot, view.t)

        def px(x: FloatArray, window: _Window = window) -> FloatArray:
            return (x - window.x + window.wide / 2.0) / window.wide * CANVAS_WIDTH

        def py(y: FloatArray, window: _Window = window) -> FloatArray:
            return (y - window.y + window.high / 2.0) / window.high * CANVAS_HEIGHT

        body = np.stack([px(view.left), py(view.top), px(view.right), py(view.bottom)], axis=1)
        # A head is narrower than the body, but it may be anywhere along the shoulders.
        head = np.stack([px(view.cx - 0.45 * view.w), py(view.top), px(view.cx + 0.45 * view.w),
                         py(view.head)], axis=1)  # fmt: skip
        unsure = view.trust < 0.2
        head[unsure], body[unsure] = _LIKELY_HEAD, _LIKELY_BODY
        heads.append(head)
        bodies.append(body)
        times.append(view.t + shot.start)
    spoken = [(line.start_sec, line.end_sec) for line in captions.lines if captions.enabled]
    return _Obstacles(
        np.concatenate(times), np.concatenate(heads), np.concatenate(bodies), tuple(spoken),
        CANVAS_HEIGHT - captions.safe_margin_bottom_px - CAPTION_HIGH,
    )  # fmt: skip


@dataclass(frozen=True)
class _Beats:
    """The grid titles move on: the music's beats, or half seconds when there are none."""

    period: float
    real: bool

    def snap(self, t: float) -> float:
        return round(t / self.period) * self.period

    def inside(self, start: float, end: float) -> list[float]:
        first = math.ceil(start / self.period - 1e-6)
        last = math.floor(end / self.period + 1e-6)
        return [n * self.period for n in range(first, last + 1)]


def _animation_for(spec: GraphicOverlaySpec, style: EditStyle) -> str:
    if spec.graphic_type in TABLES or spec.stats_items:
        return ""  # a table of numbers has to stand still to be read
    if spec.graphic_type == GraphicType.CTA_CARD:
        return style.type.end_card
    if spec.graphic_type == GraphicType.KINETIC_TITLE:
        return style.type.title
    return "track_in"  # names and places: smaller, quiet type


def _heights(spec: GraphicOverlaySpec) -> list[float]:
    """Anchor heights worth trying, inside the allowed range."""
    steps = [0.13, *(round(0.18 + 0.04 * n, 2) for n in range(14)), spec.anchor_y]
    steps = [y for y in steps if 0.12 <= y <= 0.72]
    if spec.graphic_type in HEADLINES:
        steps = [y for y in steps if not HEAD_BAND[0] <= y <= HEAD_BAND[1]]
    return sorted(set(steps))


def _reading_sec(spec: GraphicOverlaySpec) -> float:
    words = len(f"{spec.title} {spec.subtitle}".split())
    return max(1.1, 0.5 + 0.28 * words)


@dataclass(frozen=True)
class _Place:
    """One way to show a title."""

    cost: float
    start: float
    end: float
    y: float


def _place_title(
    spec: GraphicOverlaySpec, animation: str, beats: _Beats, cuts: Sequence[float],
    obstacles: _Obstacles, busy: Sequence[tuple[float, float]], platforms: list[PlatformTarget],
    total: float,
) -> _Place | None:  # fmt: skip
    """The time and height at which the title is readable and nobody is hidden behind it."""
    ends_reel = spec.graphic_type == GraphicType.CTA_CARD
    last = total - 0.1
    wanted = max(spec.end_sec - spec.start_sec, 1e-3)
    least = min(wanted, max(_reading_sec(spec), 2.0 * beats.period))
    first_beat = max(beats.period if beats.period >= 0.3 else 2.0 * beats.period, 0.12)
    starts = [
        t for t in beats.inside(max(first_beat, spec.start_sec - 0.6 * beats.period), last)
        if t <= spec.start_sec + max(1.2, 0.5 * wanted)
    ]  # fmt: skip
    if not starts:
        starts = [spec.start_sec]
    best: _Place | None = None
    for start in starts:
        stops = [last] if ends_reel else [
            t for t in beats.inside(start + least, last)
            if t <= max(spec.end_sec + 0.6 * beats.period, start + least + beats.period)
        ]  # fmt: skip
        for stop in stops:
            if stop - start < least - 1e-6 or any(start < b and a < stop for a, b in busy):
                continue
            late = abs(start - spec.start_sec) / max(1.0, wanted)
            short = max(0.0, wanted - (stop - start)) / wanted
            on_cut = any(abs(stop - c) <= 0.02 for c in cuts)
            timing = 0.18 * late + 0.22 * short - 0.05 * on_cut
            for y in _heights(spec):
                rect = _title_rect(spec, animation, y, platforms)
                head, chest, body = obstacles.cover(rect, start, stop)
                hidden = head > MAX_HEAD_COVER or chest > MAX_CHEST_COVER
                if hidden or obstacles.on_captions(rect, start, stop):
                    continue
                # Free picture first, legs if it must be, the chest only for want of anything else.
                cover = 5.0 * head + 0.6 * chest + 0.4 * body
                cost = timing + cover + 0.12 * abs(y - spec.anchor_y)
                if best is None or cost < best.cost - 1e-9:
                    best = _Place(cost, start, stop, y)
    return best


def _accents(animation: str, start: float, end: float, beats: _Beats,
             cuts: Sequence[float]) -> list[float]:  # fmt: skip
    """Moments a title answers to, for the animations that can."""
    if not beats.real:
        return [start] if animation == "slam" else []
    if animation == "slam":  # lands on the first, then gives a nudge with the cuts under it
        later = [c for c in cuts if start + 0.4 <= c < end - 0.3]
        return [start, *later[:3]]
    if animation in {"outline_fill", "type_on"}:
        return [t for t in beats.inside(start, end - 0.3)][:6]
    return []


def _finish_title(spec: GraphicOverlaySpec, animation: str, place: _Place, beats: _Beats,
                  cuts: Sequence[float]) -> GraphicOverlaySpec:  # fmt: skip
    start = place.start
    accents = [round(t, 4) for t in _accents(animation, start, place.end, beats, cuts)]
    if animation == "slam":
        start = max(0.0, start - SLAM_FALL_SEC)
    updates: dict[str, Any] = {
        "start_sec": round(start, 4), "end_sec": round(place.end, 4), "anchor_y": place.y,
        "animation": animation, "accent_times": accents,
    }  # fmt: skip
    if not animation:
        updates |= {"motion": "rise", "fade_in_sec": 0.2, "fade_out_sec": 0.16}
    return spec.model_copy(update=updates)


def _add_type(
    plan: EditDecisionPlan, shots: Sequence[_Shot], style: EditStyle
) -> tuple[EditDecisionPlan, list[str]]:
    """Animate the plan's own titles and put them where they hide nobody."""
    total = shots[-1].end
    lock = plan.beat_lock
    beats = _Beats(lock.beat_period_sec, True) if lock is not None else _Beats(0.5, False)
    cuts = [s.start for s in shots[1:]]
    obstacles = _obstacles(shots, plan.captions)
    notes: list[str] = []
    done: list[GraphicOverlaySpec] = []
    busy: list[tuple[float, float]] = []
    platforms = plan.platform_targets
    for spec in sorted(plan.graphics, key=lambda g: (g.start_sec, g.overlay_id)):
        animation = _animation_for(spec, style)
        place = _place_title(spec, animation, beats, cuts, obstacles, busy, platforms, total)
        if place is None:
            notes.append(f"'{spec.title}' left out: no place clear of the subject")
            continue
        busy.append((place.start, place.end))
        done.append(_finish_title(spec, animation, place, beats, cuts))
        grid = "on beats" if beats.real else "timed to the cut"
        notes.append(f"'{spec.title}' ({animation or 'still card'}) {place.start:.2f}-"
                     f"{place.end:.2f} s at {place.y:.0%} height, {grid}")  # fmt: skip
    updates: dict[str, Any] = {"graphics": done}
    if plan.captions.lines:
        captions = plan.captions.model_copy(update={"animation": style.type.captions})
        updates["captions"] = captions
    default_accent = type(plan.brand).model_fields["accent_color"].default
    if style.type.accent and plan.brand.accent_color == default_accent:
        updates["brand"] = plan.brand.model_copy(update={"accent_color": style.type.accent})
    return plan.model_copy(update=updates), notes


# --- 4e. sound ------------------------------------------------------------------------------------


def _add_sound(
    plan: EditDecisionPlan, style: EditStyle, audio: Mapping[str, AudioAnalysis],
    sections: Sequence[MusicSection],
) -> EditDecisionPlan:  # fmt: skip
    try:
        from engine.audio_intelligence.cue_sheet import build_cue_sheet

        impacts = {key: list(a.impact_events) for key, a in audio.items()}
        cues, curve = build_cue_sheet(plan, style, list(sections), impacts)
    except Exception:  # the camera sound and the music still carry the reel
        logger.exception("Cue sheet skipped for %s", plan.reel_id)
        return plan
    names = sorted({str(c.get("cue", "")).rsplit("_", 1)[0] for c in cues})
    heard = f"{len(cues)} designed sounds ({', '.join(names)})" if cues else "No designed sounds"
    ride = "; the music is eased under the lead-in and back for the drop" if curve else ""
    sound = plan.sound_design.model_copy(update={
        "sfx_cues": cues, "music_curve": curve, "designed_sfx": True,
        "sound_design_profile": style.name, "sound_design_notes": f"{heard}{ride}.",
    })  # fmt: skip
    return plan.model_copy(update={"sound_design": sound})


# --- notes ----------------------------------------------------------------------------------------


def _camera_note(shots: Sequence[_Shot]) -> str:
    # A push-in has two keys; more of them mean that the frame travels with someone.
    moving = sum(len(s.segment.camera) > 2 for s in shots)
    closer = sum(s.segment.camera[0].zoom >= 1.1 for s in shots if s.segment.camera)
    unknown = sum(s.subject is None for s in shots)
    hits = sum(s.hit is not None and bool(s.segment.punches) for s in shots)
    parts = [f"{closer} of {len(shots)} shots framed closer on the subject"]
    if moving:
        parts.append(f"the frame travels with the subject in {moving}")
    if unknown:
        parts.append(f"{unknown} held wide because the subject could not be placed for certain")
    if hits:
        parts.append(f"{hits} real hits marked with a punch")
    return "; ".join(parts)


def _join_note(shots: Sequence[_Shot], joins: Sequence[_Join]) -> str:
    cuts = len(shots) - 1
    if not joins:
        return f"{cuts} clean hard cuts, no moves."
    told = "; ".join(
        f"{j.kind}{' ' + j.direction if j.direction != 'none' else ''} at "
        f"{shots[j.cut].start:.2f} s ({j.why})"
        for j in joins
    )
    return f"{cuts - len(joins)} of {cuts} cuts are clean hard cuts; {len(joins)} moves: {told}."


def _with_notes(
    plan: EditDecisionPlan, style: EditStyle, shots: Sequence[_Shot], joins: Sequence[_Join],
    colour: str, titles: Sequence[str],
) -> EditDecisionPlan:  # fmt: skip
    told = plan.creative_direction or CreativeDirectionSummary()
    label = style.label or style.name
    update = {
        "editing_style": f"{label}: {_camera_note(shots)}; {colour}.",
        "transition_plan": _join_note(shots, joins),
        "graphics_plan": ("; ".join(titles) + ".") if titles else "No text on screen.",
    }
    return plan.model_copy(
        update={"creative_direction": told.model_copy(update=update), "edit_style": style.name}
    )


# --- public ---------------------------------------------------------------------------------------

_SEGMENT_FINISH: dict[str, Any] = {
    "camera": [], "punches": [], "join_in": None, "join_out": None, "match": None, "shutter": 0.0,
}  # fmt: skip


@overload
def strip_motion(item: TimelineSegmentPlan) -> TimelineSegmentPlan: ...
@overload
def strip_motion(item: EditDecisionPlan) -> EditDecisionPlan: ...
def strip_motion(
    item: TimelineSegmentPlan | EditDecisionPlan,
) -> TimelineSegmentPlan | EditDecisionPlan:
    """A copy without what the finishing pass adds.

    Speed curves and sound anchors belong to the cut and stay.  In a plan the title animations,
    the designed cues and the music curve go too; titles keep the time and place they were given,
    and the look stays, because what was there before is not known any more.
    """
    if isinstance(item, TimelineSegmentPlan):
        return item.model_copy(update=dict(_SEGMENT_FINISH))
    updates: dict[str, Any] = {
        "timeline_segments": [strip_motion(s) for s in item.timeline_segments],
        "graphics": [
            g.model_copy(update={"animation": "", "accent_times": []}) for g in item.graphics
        ],
        "captions": item.captions.model_copy(update={"animation": ""}),
        "edit_style": "",
    }
    if item.sound_design.designed_sfx:
        updates["sound_design"] = item.sound_design.model_copy(
            update={"sfx_cues": [], "music_curve": [], "designed_sfx": False}
        )
    return item.model_copy(update=updates)


def finish_plan(
    plan: EditDecisionPlan,
    assets: Sequence[MediaAsset],
    tracks: Mapping[str, MotionTrack],
    style: EditStyle,
    audio_analyses: Sequence[AudioAnalysis] = (),
    sections: Sequence[MusicSection] = (),
    seed: int = 0,
    keep_look: bool = False,
) -> EditDecisionPlan:
    """The plan with camera, hits, joins, colour, type and sound in the given style.

    Lengths, order, source ranges, speed curves, anchors and the beat lock come back untouched.
    ``tracks`` may miss some or all clips: those shots are held in a safe frame.  ``keep_look``
    leaves the colour grade and the effects alone (the user or a reference chose them).  The input
    plan is not changed; running the pass on its own result gives the same framing again.
    """
    base = strip_motion(plan)
    by_id = {a.asset_id: a for a in assets}
    audio = {a.asset_id: a for a in audio_analyses}
    luck = zlib.crc32(plan.reel_id.encode("utf-8")) + seed
    shots = _read_shots(base, by_id, tracks, audio)
    shots = _add_camera(shots, style, seed)
    shots = _add_hits(shots, style, base.beat_lock)
    joins = _choose_joins(shots, style, _section_cuts(base, sections), luck)
    shots = _add_shutter(_add_joins(shots, joins, style), style)

    out = base.model_copy(update={"timeline_segments": [s.segment for s in shots]})
    out = out.model_copy(update=_look_updates(out, style, keep_look))
    out, colour = _add_match(out, by_id, tracks, style)
    out, titles = _add_type(out, shots, style)
    out = _add_sound(out, style, audio, sections)
    out = _with_notes(out, style, shots, joins, colour, titles)
    return EditDecisionPlan.model_validate(out.model_dump())


def refresh_after_edit(
    plan: EditDecisionPlan,
    assets: Sequence[MediaAsset],
    tracks: Mapping[str, MotionTrack],
    style: EditStyle,
    audio_analyses: Sequence[AudioAnalysis] = (),
    sections: Sequence[MusicSection] = (),
    seed: int = 0,
    keep_look: bool = False,
) -> EditDecisionPlan:
    """Do the finish again after a shot was swapped, re-cut, or the music changed.

    A move joins two particular shots, neighbours are framed against each other and cues follow
    the cuts, so everything is worked out anew instead of patching one shot.
    """
    return finish_plan(
        plan, assets, tracks, style, audio_analyses, sections, seed=seed, keep_look=keep_look
    )


def _section_cuts(plan: EditDecisionPlan, sections: Sequence[MusicSection]) -> list[float]:
    """Reel seconds at which the music really changes."""
    sound = plan.sound_design
    if sound.music_output_mode != "licensed_music_mix":
        return []
    return [
        b.start_sec - sound.music_start_sec
        for a, b in itertools.pairwise(sections)
        if abs(b.energy_db - a.energy_db) >= 2.0 or a.label != b.label
    ]
