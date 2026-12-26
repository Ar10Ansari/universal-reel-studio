"""Story cut: chooses moments by looking at the picture and lays them on the music's beat grid.

The beat planner picks moments by sound alone.  This planner reads the motion tracks as well: a
heard hit counts only when the picture shows the action, every window is judged by what can be
seen in it, and each slot of the reel asks for the kind of shot the story needs there (the best
action first, preparation in the order it was shot, the hero on the drop, action alternating with
portraits and details, a calm closing shot).

The module is pure: no file access, no randomness.  It returns the same ``BeatTimeline`` as
``plan_beat_timeline`` with the same beat-lock guarantees, and raises ``BeatPlanRefused`` when the
footage cannot carry a good cut, so the caller can fall back to the older planner.

How it works
------------
1. ``_read_clips``     per clip: usable stretches, picture measures over time, pins (moments).
2. ``_layout``         the slots, from the style's rhythm, the tempo and the music's sections.
3. ``_offers``         for every slot the best windows of every clip, already cut to length.
4. ``_search``         a beam search picks one window per slot: worth of the shot, contrast with
                       its neighbours, order of the shoot, no repeated footage.
5. ``_finish``         exact segments, sound levels, pinned hits, notes.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt

from app.models.media import AudioAnalysis, MediaAsset, MediaType, SceneSegment
from app.models.motion import MotionTrack, SoundAnchor, VelocityKey, velocity_offset
from app.models.plan import TimelineSegmentPlan
from engine.creative_director.edit_style import EditStyle, RampStyle
from engine.music_intelligence.tempo import BeatGrid, DropPoint, GridBlock, MusicSection
from engine.reel_planner.beat_planner import (
    CLIP_HEAD_CLEAR_SEC,
    CLIP_TAIL_CLEAR_SEC,
    HIT_MIN_PEAK_DB,
    HIT_MIN_SHARPNESS,
    MAX_SILENT_SHOT_SEC,
    MAX_SPEECH_SHARE,
    MIN_GRID_CONFIDENCE,
    NOT_ENOUGH_MOMENTS,
    OTHER_REEL_OVERLAP_SEC,
    SAME_CLIP_GAP_SEC,
    BeatPlanRefused,
    BeatTimeline,
    Range,
    Slot,
    Source,
    beat_unit,
    camera_gain_db,
    choose_music_start,
)

FloatArray = npt.NDArray[np.float64]

# --- what counts as seen ------------------------------------------------------------------------
SEEN_BEFORE_SEC = 0.28  # the fastest movement comes up to this long before the heard hit
SEEN_AFTER_SEC = 0.14  # ... or this long after it
SEEN_MIN_ACTION = 0.26
SEEN_MIN_BURST = 0.12  # and it must stand out from the movement around it
SEEN_MIN_VISIBLE = 0.5
PEAK_MIN_ACTION = 0.45  # a moment without any sound must be a clear burst of movement
PEAK_MIN_BURST = 0.25
PIN_GAP_SEC = 1.2
RAMP_MIN_WORTH = 0.4
PINS_PER_CLIP = 8
SOFT_SCENE_MIN = 0.12  # a shot may run on into a softer scene of the same take ...
GOOD_SCENE_MIN = 0.22  # ... but most of it lies in one that quality control calls sharp
GOOD_SHARE = 0.6
DEAD_INTEREST = 0.24  # below this a frame shows nothing worth watching
MAX_DEAD_SHARE = 0.45
MAX_WILD_SHARE = 0.22

# --- speed --------------------------------------------------------------------------------------
MAX_VISIBLE_SPEED = 2.2
BUSY_APPROACH_SPEED = 1.25  # when the run-up itself is worth watching
SETTLE_SEC = 0.05  # the hit speed is reached this long before the contact

# --- search -------------------------------------------------------------------------------------
START_STEP_SEC = 0.2
OFFERS_PER_CLIP = 3
BEAM_WIDTH = 40
FEW_CLIPS = 5  # up to here footage is tight, and the search looks at twice as many ways
HERO_CHOICES = 3
CLOSER_CHOICES = 2
MAX_PER_CLIP_THIN = 14  # when there are too few clips to keep to the style's own limit
REUSE_COST = 0.3  # for every time a clip was already shown
STORY_SLACK = 0.14  # share of the shoot a shot may sit away from its place in the story
BODY_SLACK = 0.22  # after the drop the best moments matter more than their order
FAR = 1e6


@dataclass(frozen=True)
class _Pin:
    """A moment worth putting on a beat: a heard hit the picture confirms, or a burst of action."""

    clip: int
    at: float  # source seconds
    heard: bool
    worth: float  # 0..1 as an action moment
    strength: float  # 0..1 how strong the movement is
    peak_db: float = -60.0


@dataclass(frozen=True)
class _Clip:
    """One clip with everything the planner knows about it."""

    index: int  # position in the shoot
    asset: MediaAsset
    chains: tuple[tuple[float, float], ...]  # stretches of picture a shot may use
    good: tuple[tuple[float, float], ...]  # the sharp, clear part of them
    sense: _Sense
    min_speed: float  # slowest speed that shows real frames only
    pins: tuple[_Pin, ...] = ()
    prep: bool = False  # filmed before the first real action of the shoot
    late: float = 0.0  # 0..1 position in the shoot


@dataclass(frozen=True)
class _Frame:
    """A slot of the reel plus what the story asks for there."""

    slot: Slot
    phase: str  # cold, open, lead, tight, hero, body, last
    story_at: float = 0.5  # expected position in the shoot, 0..1


@dataclass(frozen=True)
class _Take:
    """One finished way to fill a slot: footage, speed curve and what it shows."""

    clip: int
    source_in: float
    source_out: float
    speed: float
    keys: tuple[VelocityKey, ...]
    pin: _Pin | None
    lead_beats: float | None
    role: str
    value: float
    place: float  # position in the shoot, 0..1
    size: float
    cx: float
    cy: float
    luma: float
    action: float


class _Sense:
    """Picture measures of one clip over time, with fast averages over any window."""

    def __init__(self, rate: float, series: dict[str, FloatArray]) -> None:
        self.rate = rate
        self.series = series
        self.n = len(next(iter(series.values())))
        self._steps = np.arange(self.n + 1, dtype=np.float64)
        self._sums = {
            name: np.concatenate(([0.0], np.cumsum(values))) for name, values in series.items()
        }

    def means(self, name: str, start: FloatArray, end: FloatArray) -> FloatArray:
        """Average of a measure over many windows at once (source seconds)."""
        sums = self._sums[name]
        # Sample k stands for the time around k / rate, hence the half sample.
        lo = np.interp(start * self.rate + 0.5, self._steps, sums)
        hi = np.interp(end * self.rate + 0.5, self._steps, sums)
        lo_at = np.clip(start * self.rate + 0.5, 0.0, self.n)
        hi_at = np.clip(end * self.rate + 0.5, 0.0, self.n)
        out: FloatArray = (hi - lo) / np.maximum(hi_at - lo_at, 1e-6)
        return out

    def mean(self, name: str, start: float, end: float) -> float:
        sums = self._sums[name]

        def upto(at: float) -> tuple[float, float]:
            pos = min(float(self.n), max(0.0, at * self.rate + 0.5))
            k = min(self.n - 1, int(pos))
            return pos, float(sums[k] + (sums[k + 1] - sums[k]) * (pos - k))

        (lo_at, lo), (hi_at, hi) = upto(start), upto(end)
        return (hi - lo) / max(hi_at - lo_at, 1e-6)

    def window(self, name: str, start: float, end: float) -> FloatArray:
        """The samples between two times (at least one)."""
        lo = max(0, min(self.n - 1, math.ceil(start * self.rate - 1e-6)))
        hi = max(lo + 1, min(self.n, math.floor(end * self.rate + 1e-6) + 1))
        return self.series[name][lo:hi]


# --- 1. reading the clips -----------------------------------------------------------------------


def _story_key(asset: MediaAsset) -> tuple[str, str, str]:
    """Shooting order; the random asset id decides only between files that are otherwise equal."""
    return (
        asset.metadata_tags.get("creation_time", ""),
        asset.filename.lower(),
        asset.asset_id,
    )


def _size_fit(size: FloatArray) -> FloatArray:
    """How well a subject of this height (share of the picture) reads on a phone."""
    out: FloatArray = np.interp(
        size, [0.05, 0.15, 0.24, 0.34, 0.45, 0.70, 0.90], [0.0, 0.25, 0.6, 0.9, 1.0, 1.0, 0.7]
    )
    return out


def _subject_swaps(
    cx: FloatArray, cy: FloatArray, cam_x: FloatArray, rate: float
) -> FloatArray:
    """1.0 around moments where the box leaps: somebody else stepped in, or the track slipped."""
    speed_x = np.diff(cx, prepend=cx[0]) * rate - cam_x
    leap = np.hypot(speed_x, np.diff(cy, prepend=cy[0]) * rate) > 1.1
    reach = max(1, round(0.2 * rate))
    spread = np.convolve(leap.astype(np.float64), np.ones(2 * reach + 1), "same")
    out: FloatArray = np.minimum(1.0, spread)
    return out


def _sense_from_track(track: MotionTrack) -> _Sense:
    """Turn a motion track into the few measures the planner scores with."""

    def arr(values: list[float]) -> FloatArray:
        return np.asarray(values, dtype=np.float64)

    conf, size, cx, cy = arr(track.conf), arr(track.h), arr(track.cx), arr(track.cy)
    action, shake, luma = arr(track.action), arr(track.shake), arr(track.luma)
    crisp = np.clip(arr(track.sharp) / 0.8, 0.0, 1.0)
    clear = 1.0 - np.clip(arr(track.blocked), 0.0, 1.0)
    travel = np.hypot(arr(track.cam_x), arr(track.cam_y))
    subject = np.clip(conf / 0.45, 0.0, 1.0) * clear
    # The box covers mainly the body, so the head needs some room above it.
    cut_top = np.clip((0.03 - (cy - 0.65 * size)) / 0.12, 0.0, 1.0)
    cut_side = np.clip((np.abs(cx - 0.5) - 0.32) / 0.12, 0.0, 1.0)
    cut = np.maximum(cut_top, cut_side)
    if float(np.mean(subject)) >= 0.3:
        visible = subject
        interest = subject * crisp * np.clip(0.55 * _size_fit(size) + 0.55 * action, 0.0, 1.0)
    else:
        # Scenery (a road, a landscape, a product table): judged by a clear, gliding view.
        visible = clear
        glide = np.clip(travel / 0.35, 0.0, 1.0)
        interest = clear * crisp * np.clip(0.38 + 0.3 * glide + 0.4 * action, 0.0, 1.0)
        size, cut = np.full_like(size, 0.2), np.zeros_like(size)
    lost = _subject_swaps(cx, cy, arr(track.cam_x), track.rate)
    wild = (
        (shake > 0.65) | (travel > 1.8) | (crisp < 0.45) | (luma < 0.05) | (lost > 0.5)
    ).astype(np.float64)
    return _Sense(
        track.rate,
        {
            "visible": visible, "size": size, "cx": cx, "cy": cy, "action": action,
            "steady": 1.0 - np.clip(shake, 0.0, 1.0), "crisp": crisp, "luma": luma, "cut": cut,
            "travel": np.clip(travel, 0.0, 1.5), "interest": interest,
            "dead": (interest < DEAD_INTEREST).astype(np.float64), "wild": wild,
        },
    )  # fmt: skip


def _sense_without_track(
    asset: MediaAsset, scenes: list[SceneSegment], audio: AudioAnalysis | None
) -> _Sense:
    """Stand-in measures for a clip nobody tracked: scenes say where, heard hits say when."""
    rate = 10.0
    n = max(2, math.ceil(asset.duration_sec * rate) + 1)
    times = np.arange(n) / rate
    action = np.full(n, 0.12)
    cx, cy = np.full(n, 0.5), np.full(n, 0.5)
    for scene in scenes:
        inside = (times >= scene.start_sec) & (times <= scene.end_sec)
        cx[inside], cy[inside] = scene.subject_center_x, scene.subject_center_y
    for event in audio.impact_events if audio is not None else []:
        if event.sharpness >= HIT_MIN_SHARPNESS and event.peak_db >= HIT_MIN_PEAK_DB:
            bump = 0.75 * event.sharpness * np.exp(-(((times - event.time_sec) / 0.18) ** 2))
            action = np.maximum(action, bump)
    flat = np.ones(n)
    return _Sense(
        rate,
        {
            "visible": flat, "size": 0.32 * flat, "cx": cx, "cy": cy, "action": action,
            "steady": 0.9 * flat, "crisp": flat, "luma": 0.4 * flat, "cut": 0.0 * flat,
            "travel": 0.0 * flat,
            "interest": np.clip(0.4 + 0.5 * action, 0.0, 1.0), "dead": 0.0 * flat,
            "wild": 0.0 * flat,
        },
    )  # fmt: skip


def _joined(ranges: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Ranges with directly adjoining neighbours melted together."""
    out: list[tuple[float, float]] = []
    for lo, hi in sorted(ranges):
        if out and lo - out[-1][1] < 0.05:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _usable_ranges(
    asset: MediaAsset, scenes: list[SceneSegment]
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """(stretches a shot may lie in, the sharp part of them), clear of the record button."""
    length = asset.duration_sec
    if scenes:
        clear = [
            s
            for s in scenes
            if not (s.is_black_or_blank or s.is_frozen or s.is_obstructed)
            and s.obstruction_ratio < 0.25
        ]
        chains = _joined(
            [(s.start_sec, s.end_sec) for s in clear if s.sharpness_score >= SOFT_SCENE_MIN]
        )
        good = _joined(
            [(s.start_sec, s.end_sec) for s in clear if s.sharpness_score >= GOOD_SCENE_MIN]
        )
    else:
        chains, good = [(0.0, length)], [(0.0, length)]
    # The first and last moments hold the record button being pressed; a short clip that
    # cannot spare them still loses its very edges.
    roomy = length - CLIP_HEAD_CLEAR_SEC - CLIP_TAIL_CLEAR_SEC >= 2.5
    head = CLIP_HEAD_CLEAR_SEC if roomy else 0.1
    tail = length - (CLIP_TAIL_CLEAR_SEC if roomy else 0.15)
    cut = [(max(lo, head), min(hi, tail)) for lo, hi in chains]
    return [(lo, hi) for lo, hi in cut if hi - lo >= 0.4], good


def _clean_speed(asset: MediaAsset, export_fps: int) -> float:
    """Slowest speed that never repeats a frame; 1.0 when the clip has no frames to spare."""
    if asset.fps < 1.6 * export_fps:
        return 1.0
    return max(0.5, 0.0 if asset.fps >= 50.0 else 1.0, 0.999 * export_fps / asset.fps)


def _burst(sense: _Sense, at: float) -> tuple[float, float]:
    """(strongest movement around a moment, how far it stands out from its surroundings)."""
    peak = float(np.max(sense.window("action", at - SEEN_BEFORE_SEC, at + SEEN_AFTER_SEC)))
    around = np.concatenate(
        [
            sense.window("action", at - 1.8, at - 0.4),
            sense.window("action", at + 0.4, at + 1.8),
        ]
    )
    return peak, peak - float(np.percentile(around, 50))


def _pin_worth(clip: _Clip, at: float, strength: float, burst: float, sound: float) -> float:
    """0..1: how good this moment looks as an action shot."""
    s = clip.sense
    near = (at - 0.5, at + 0.7)
    worth = (
        0.27 * strength
        + 0.23 * float(_size_fit(np.array([s.mean("size", *near)]))[0])
        + 0.17 * min(1.0, burst / 0.6)
        + 0.18 * sound
        + 0.08 * s.mean("steady", *near)
        + 0.07 * (1.0 if min(clip.asset.width, clip.asset.height) >= 1400 else 0.0)
    )
    worth -= 0.6 * s.mean("cut", at - 0.25, at + 0.4) + 0.6 * s.mean("wild", *near)
    return max(0.0, min(1.0, worth * s.mean("visible", *near)))


def _within(ranges: Sequence[tuple[float, float]], at: float) -> bool:
    return any(lo <= at <= hi for lo, hi in ranges)


def _spaced(pins: list[_Pin]) -> list[_Pin]:
    """The best pins, never two for the same action."""
    kept: list[_Pin] = []
    for pin in sorted(pins, key=lambda p: (-p.worth, p.at)):
        if all(abs(pin.at - k.at) >= PIN_GAP_SEC for k in kept):
            kept.append(pin)
    return kept[:PINS_PER_CLIP]


def _heard_pins(clip: _Clip, audio: AudioAnalysis | None, loudest_db: float) -> list[_Pin]:
    """Loud, sharp hits whose picture shows the action at the same time."""
    out: list[_Pin] = []
    if audio is None:
        return out
    head, tail = CLIP_HEAD_CLEAR_SEC, clip.asset.duration_sec - CLIP_TAIL_CLEAR_SEC
    for event in audio.impact_events:
        at = event.time_sec
        if event.sharpness < HIT_MIN_SHARPNESS or event.peak_db < HIT_MIN_PEAK_DB:
            continue
        if not head <= at <= tail or not _within(clip.good, at):
            continue
        peak, burst = _burst(clip.sense, at)
        if peak < SEEN_MIN_ACTION or burst < SEEN_MIN_BURST:
            continue  # heard but not seen: another court, a dropped bag, the wind
        if clip.sense.mean("visible", at - 0.3, at + 0.3) < SEEN_MIN_VISIBLE:
            continue
        # Footsteps and rattling straps are quieter than the real thing in the same footage.
        level = max(0.0, min(1.0, 1.0 + (event.peak_db - loudest_db) / 8.0))
        strength = max(0.0, min(1.0, (peak - 0.15) / 0.6))
        worth = _pin_worth(clip, at, strength, burst, 0.4 * event.sharpness + 0.6 * level)
        worth *= 0.5 + 0.5 * level
        out.append(_Pin(clip.index, at, True, worth, strength, event.peak_db))
    return out


def _seen_pins(clip: _Clip) -> list[_Pin]:
    """Bursts of movement nobody heard: a dance step, a jump, a turn."""
    action = clip.sense.series["action"]
    smooth = np.convolve(np.pad(action, 1, mode="edge"), np.array([0.25, 0.5, 0.25]), "valid")
    out: list[_Pin] = []
    for k in range(1, len(smooth) - 1):
        if smooth[k] < PEAK_MIN_ACTION or not smooth[k - 1] <= smooth[k] > smooth[k + 1]:
            continue
        at = k / clip.sense.rate
        if not _within(clip.chains, at) or not _within(clip.good, at):
            continue
        peak, burst = _burst(clip.sense, at)
        if burst < PEAK_MIN_BURST:
            continue
        if clip.sense.mean("visible", at - 0.3, at + 0.3) < SEEN_MIN_VISIBLE:
            continue
        strength = max(0.0, min(1.0, (peak - 0.15) / 0.6))
        worth = _pin_worth(clip, at, strength, burst, 0.0)
        out.append(_Pin(clip.index, at, False, worth, strength))
    return out


def _read_clips(
    assets: list[MediaAsset],
    tracks: dict[str, MotionTrack],
    scenes: list[SceneSegment],
    audio: dict[str, AudioAnalysis],
    export_fps: int,
) -> list[_Clip]:
    """Every usable clip in shooting order, with its measures and its pins."""
    by_asset: dict[str, list[SceneSegment]] = {}
    for scene in scenes:
        by_asset.setdefault(scene.asset_id, []).append(scene)
    ordered = sorted(
        (a for a in assets if a.media_type == MediaType.VIDEO and a.duration_sec > 0.0),
        key=_story_key,
    )
    peaks = [
        e.peak_db
        for a in ordered
        if a.asset_id in audio
        for e in audio[a.asset_id].impact_events
        if e.sharpness >= HIT_MIN_SHARPNESS and e.peak_db >= HIT_MIN_PEAK_DB
    ]
    loudest = float(np.percentile(peaks, 75)) if peaks else 0.0
    clips: list[_Clip] = []
    for index, asset in enumerate(ordered):
        own = sorted(by_asset.get(asset.asset_id, []), key=lambda s: s.start_sec)
        chains, good = _usable_ranges(asset, own)
        track = tracks.get(asset.asset_id)
        sense = (
            _sense_from_track(track)
            if track is not None and track.samples >= 3
            else _sense_without_track(asset, own, audio.get(asset.asset_id))
        )
        clip = _Clip(
            index=index,
            asset=asset,
            chains=tuple(chains),
            good=tuple(good),
            sense=sense,
            min_speed=_clean_speed(asset, export_fps),
            late=index / max(1, len(ordered) - 1),
        )
        heard = _spaced(_heard_pins(clip, audio.get(asset.asset_id), loudest))
        clips.append(replace(clip, pins=tuple(heard)))
    return _with_seen_pins(clips)


def _with_seen_pins(clips: list[_Clip]) -> list[_Clip]:
    """Add bursts of movement as pins, and mark what was filmed before the action began.

    Where the footage has plenty of heard hits, a silent burst is mostly walking or resetting,
    so it counts for less; in a dance or a ride there is no sound and bursts are all there is.
    """
    heard = sum(len(c.pins) for c in clips)
    trust = 1.0 if heard < 4 else 0.45
    out: list[_Clip] = []
    for clip in clips:
        seen = [
            replace(p, worth=trust * p.worth)
            for p in _seen_pins(clip)
            if all(abs(p.at - h.at) >= PIN_GAP_SEC for h in clip.pins)
        ]
        out.append(replace(clip, pins=(*clip.pins, *_spaced(seen)[:3])))
    strong = [c.index for c in out for p in c.pins if p.worth >= 0.5 and (p.heard or heard < 4)]
    first = min(strong, default=0)
    return [replace(c, prep=c.index < first) for c in out]


# --- 2. the slots -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Beats:
    """Tempo-dependent limits, all in whole beats."""

    period: float
    step: float  # cuts fall on multiples of this
    scale: float  # style beats are written for a middle tempo
    low: float  # shortest shot
    high: float  # longest shot

    def near(self, seconds: float, multiple: float | None = None) -> float:
        """Whole number of steps closest to a length in seconds (at least one step)."""
        m = multiple or self.step
        return max(m, math.floor(seconds / self.period / m + 0.5) * m)

    def cover(self, seconds: float) -> float:
        """Fewest beats that last at least this long."""
        return max(self.step, math.ceil(seconds / self.period / self.step - 1e-9) * self.step)

    def styled(self, beats: Sequence[float]) -> list[float]:
        """Shot lengths of the style at this tempo."""
        out = []
        for b in beats:
            whole = math.floor(b * self.scale / self.step + 0.5) * self.step
            out.append(min(self.high, max(self.low, whole)))
        return out


def _beats_for(grid: BeatGrid, style: EditStyle) -> _Beats:
    unit = beat_unit(grid.bpm)
    step = max(1.0, unit)  # never a cut on a half beat: quality control wants cuts on beats
    period = grid.beat_period_sec
    longest = min(style.rhythm.max_shot_sec, MAX_SILENT_SHOT_SEC)
    low = max(step, math.ceil(style.rhythm.min_shot_sec / period / step - 1e-6) * step)
    high = max(low, math.floor(longest / period / step + 1e-6) * step)
    return _Beats(period, step, unit, low, high)


def _slower(phrase: list[float], beats: _Beats) -> list[float]:
    """The same phrase with neighbouring short shots joined."""
    limit = min(beats.high, max(beats.low, beats.near(4.0)))
    out: list[float] = []
    joined = False  # a joined shot is not joined again
    for shot in phrase:
        if out and not joined and out[-1] + shot <= limit:
            out[-1] += shot
            joined = True
        else:
            out.append(shot)
            joined = False
    return out


def _faster(phrase: list[float], beats: _Beats) -> list[float]:
    """The same phrase with its longest shot cut in two."""
    longest = max(phrase)
    half = math.floor(longest / 2.0 / beats.step) * beats.step
    if half < max(beats.low, beats.cover(0.6)):
        return phrase
    at = len(phrase) - 1 - phrase[::-1].index(longest)
    return [*phrase[:at], half, longest - half, *phrase[at + 1 :]]


def _paced(phrase: list[float], pace: int, beats: _Beats) -> list[float]:
    for _ in range(abs(pace)):
        phrase = _slower(phrase, beats) if pace < 0 else _faster(phrase, beats)
    return phrase


def _fill(span: float, phrases: list[list[float]], beats: _Beats) -> list[float]:
    """Shots from the phrases in turn, exactly ``span`` beats long."""
    out: list[float] = []
    left = span
    for shot in itertools.chain.from_iterable(itertools.cycle(phrases)):
        if left <= 1e-9:
            break
        take = min(shot, left)
        rest = left - take
        if 1e-9 < rest < beats.low:  # what is left is no shot of its own
            take = left if left <= beats.high else left - beats.low
        out.append(take)
        left -= take
    return out


def _music_pace(sections: list[MusicSection], at: float, reference: float) -> int:
    """-1 where the music drops back, +1 where it builds up, 0 where it carries on."""
    inside = next((s for s in sections if s.start_sec <= at < s.end_sec), None)
    base = next((s for s in sections if s.start_sec <= reference < s.end_sec), None)
    if inside is None or base is None or inside is base:
        return 0
    if inside.label == "buildup":
        return 1
    if inside.label in {"breakdown", "intro", "outro"} or inside.energy_db < base.energy_db - 6.0:
        return -1
    return 1 if inside.energy_db > base.energy_db + 2.0 else 0


def _hero_beats(total: float, style: EditStyle, beats: _Beats) -> list[float]:
    """Bar lines the hero may sit on, the best place first."""
    cold = sum(beats.styled(style.rhythm.cold_open))
    wish = min(0.25 * total + cold, 0.42 * total, 16.0 / beats.period)
    best = max(4.0, math.floor(wish / 4.0 + 0.5) * 4.0)
    bars = [4.0 * k for k in range(1, int(total // 8) + 1)]
    return sorted(bars, key=lambda b: (abs(b - best), b))


def _place_music(
    grid: BeatGrid,
    sections: list[MusicSection],
    drops: list[DropPoint],
    blocks: list[GridBlock],
    total: float,
    wishes: list[float],
    period: float,
) -> tuple[float, float, float | None, str]:
    """(hero beat, track time at the start, track time of the drop, note).

    The hero may move by a few bars when that is what it takes to land on the drop.
    """
    fallback: tuple[float, float, float | None, str] | None = None
    refused: BeatPlanRefused | None = None
    for beat in wishes:
        if abs(beat - wishes[0]) > max(8.0, 0.15 * total) or beat * period < 1.5:
            continue
        try:
            start, drop, note = choose_music_start(grid, sections, drops, blocks, beat, total)
        except BeatPlanRefused as why:
            refused = why
            continue
        if drop is not None:
            return beat, start, drop, note
        fallback = fallback or (beat, start, drop, note)
    if fallback is None:
        raise refused or BeatPlanRefused("the hero does not fit on a bar line of this reel")
    return fallback


def _opening(space: float, style: EditStyle, beats: _Beats) -> tuple[list[float], list[float]]:
    """(cold open, lead-out) that leave room for at least one shot of preparation."""
    cold = beats.styled(style.rhythm.cold_open)
    tight = beats.styled(style.rhythm.lead_out)
    need = max(beats.low, min(beats.styled(style.rhythm.lead[0])[0], beats.cover(1.4)))
    while cold and sum(cold) > max(beats.low, 0.45 * space):
        cold.pop()
    while tight and space - sum(cold) - sum(tight) < need:
        tight.pop(0)
    while cold and space - sum(cold) - sum(tight) < need:
        cold.pop()
    return cold, tight


def _layout(
    total: float,
    hero_beat: float,
    slow_hero: bool,
    style: EditStyle,
    beats: _Beats,
    pace: int,
    sections: list[MusicSection],
    music_start: float,
) -> list[_Frame]:
    """Every slot of the reel in order, with its place in the story."""
    run = min(hero_beat, beats.cover(0.8))
    tail = beats.near(1.9 if slow_hero else 1.1, multiple=max(2.0, beats.step))
    tail = max(beats.cover(0.5), min(tail, beats.high - run, total - hero_beat - beats.low))
    if 1e-9 < hero_beat - run < beats.low:
        run = hero_beat
    hero_start, hero_end = hero_beat - run, hero_beat + tail
    cold, tight = _opening(hero_start, style, beats)
    lead_span = hero_start - sum(cold) - sum(tight)
    lead_phrases = [_paced(beats.styled(p), pace, beats) for p in style.rhythm.lead]
    lead = _fill(lead_span, lead_phrases, beats)

    closing = beats.styled([style.rhythm.closing])[0]
    closing = min(closing, max(beats.cover(1.6), beats.near(0.22 * total * beats.period, 2.0)))
    closing = min(closing, total - hero_end)
    if 1e-9 < total - hero_end - closing < beats.low:
        closing = total - hero_end
    drop_at = music_start + hero_beat * beats.period + 0.05  # just inside the drop's section
    body: list[float] = []
    body_span = total - hero_end - closing
    for k in itertools.count():
        left = body_span - sum(body)
        if left <= 1e-9:
            break
        at = music_start + (hero_end + sum(body)) * beats.period
        change = max(-2, min(2, pace + _music_pace(sections, at + 0.05, drop_at)))
        phrase = _paced(beats.styled(style.rhythm.body[k % len(style.rhythm.body)]), change, beats)
        body += _fill(min(left, sum(phrase)), [phrase], beats)
        if 1e-9 < body_span - sum(body) < beats.low:
            body[-1] += body_span - sum(body)

    frames: list[_Frame] = []
    cursor = 0.0
    parts: list[tuple[str, str, list[float]]] = [
        ("cold", "lead", cold), ("lead", "lead", lead), ("tight", "lead", tight),
        ("hero", "hero", [run + tail]), ("body", "body", body), ("last", "last", [closing]),
    ]  # fmt: skip
    for phase, kind, shots in parts:
        for n, shot in enumerate(shots):
            if shot <= 1e-9:
                continue
            name = "open" if phase == "lead" and n == 0 else phase
            frames.append(_Frame(Slot(cursor, shot, kind), name))
            cursor += shot
    return _with_story_places(frames)


def _with_story_places(frames: list[_Frame]) -> list[_Frame]:
    """Where in the shoot each shot is expected: the story walks from the first clip to the last."""
    before = [i for i, f in enumerate(frames) if f.phase in {"open", "lead", "tight"}]
    after = [i for i, f in enumerate(frames) if f.phase == "body"]
    out = list(frames)
    for i in range(len(frames)):
        place = frames[i].story_at
        if i in before:
            place = 0.03 + 0.37 * before.index(i) / max(1, len(before) - 1)
        elif i in after:
            place = 0.42 + 0.50 * after.index(i) / max(1, len(after) - 1)
        elif frames[i].phase == "last":
            place = 1.0
        out[i] = replace(frames[i], story_at=place)
    return out


# --- 3. windows for the slots -------------------------------------------------------------------


def _covered(ranges: Sequence[tuple[float, float]], lo: float, hi: float) -> float:
    """Seconds of [lo, hi] inside the ranges (which do not overlap each other)."""
    return sum(max(0.0, min(hi, b) - max(lo, a)) for a, b in ranges)


def _fits(clip: _Clip, lo: float, hi: float, blocked: Sequence[tuple[float, float]]) -> bool:
    """True when the footage exists, is mostly sharp, and was not used by another reel."""
    if not any(a - 1e-6 <= lo and hi <= b + 1e-6 for a, b in clip.chains):
        return False
    if _covered(clip.good, lo, hi) < GOOD_SHARE * (hi - lo):
        return False
    shared = _covered(blocked, lo, hi)
    return shared <= min(OTHER_REEL_OVERLAP_SEC, 0.2 * (hi - lo))


def _ramp_keys(
    ramp: RampStyle, clip: _Clip, at: float, lead_sec: float, length: float
) -> tuple[VelocityKey, ...]:
    """Rush in, reach the hit speed just before the contact, hang on it, come back.

    Empty when the shot is too short for a ramp to read, or the clip has nothing to ramp.
    """
    tail = length - lead_sec
    if lead_sec < 0.4 or tail < 0.65:
        return ()
    hit = max(clip.min_speed, ramp.hit)
    leave = max(clip.min_speed, min(ramp.leave, MAX_VISIBLE_SPEED))
    approach = max(hit, min(ramp.approach, MAX_VISIBLE_SPEED))
    run_up = clip.sense.window("action", at - approach * lead_sec, at - SEEN_BEFORE_SEC)
    if float(np.mean(run_up)) >= 0.45:
        approach = max(hit, min(approach, BUSY_APPROACH_SPEED))
    if approach - hit < 0.05 and abs(leave - hit) < 0.05:
        return ()
    down = max(0.0, lead_sec - SETTLE_SEC - ramp.ease_in_sec)
    keys = [(down, approach), (max(down + 0.03, lead_sec - SETTLE_SEC), hit)]
    # A long shot was made long for its slow motion: hold it for most of what follows.
    hold = max(ramp.hold_sec, 0.62 * tail if clip.min_speed < 1.0 else 0.0)
    back = lead_sec + hold
    if back + ramp.ease_out_sec <= length - 0.1 and abs(leave - hit) >= 0.05:
        keys += [(back, hit), (back + ramp.ease_out_sec, leave)]
    return tuple(VelocityKey(t=round(t, 5), speed=round(v, 4)) for t, v in keys)


def _lead_options(length: float, beats: _Beats) -> list[float]:
    """Beats of picture before the contact, the best first; the contact is always on a beat."""
    shortest, tail = beats.cover(0.4), beats.cover(0.38)
    wish = beats.cover(0.45) if length * beats.period < 1.6 else beats.cover(0.8)
    if beats.low <= 2.0 and length >= 4.0 and wish < 2.0:
        wish = 2.0
    options = []
    lead = shortest
    while lead <= length - tail + 1e-9:
        options.append(lead)
        lead += beats.step
    return sorted(options, key=lambda b: (abs(b - wish), b))[:2]


def _steady_role(clip: _Clip, size: float, action: float, after_pin: bool) -> str:
    """What an unpinned window is good for, from its size, movement and place in the shoot."""
    if clip.late >= 0.86:
        return "release"
    if clip.prep:
        return "prep" if size >= 0.24 else "establish"
    if size < 0.24:
        return "establish"
    if action >= 0.30 and size >= 0.36:
        return "detail"
    if after_pin:
        return "reaction"
    return "portrait" if size >= 0.36 else "ready"


def _pinned_take(
    clip: _Clip, pin: _Pin, frame: _Frame, lead: float, ramp: RampStyle | None, beats: _Beats,
    blocked: Sequence[tuple[float, float]],
) -> _Take | None:  # fmt: skip
    """The slot cut around a pin that sits ``lead`` beats into it, or None if it does not fit."""
    length, lead_sec = frame.slot.beats * beats.period, lead * beats.period
    keys = _ramp_keys(ramp, clip, pin.at, lead_sec, length) if ramp is not None else ()
    if ramp is not None and not keys:
        return None
    lo = pin.at - velocity_offset(keys, lead_sec)
    hi = lo + velocity_offset(keys, length)
    if lo < 0.0 or not _fits(clip, lo, hi, blocked):
        return None
    s = clip.sense
    dead, wild = s.mean("dead", lo, hi), s.mean("wild", lo, hi)
    if dead > MAX_DEAD_SHARE or wild > MAX_WILD_SHARE:
        return None
    long_shot = length >= 1.5
    bonus = 0.05 if frame.phase in {"open", "lead"} else 0.22  # slow motion belongs to the peaks
    slowed = bool(keys) and clip.min_speed < 1.0 and min(k.speed for k in keys) < 0.8
    value = (
        1.05 * pin.worth + 0.2 * s.mean("interest", lo, hi) - 0.7 * dead - 1.5 * wild
        - 0.6 * s.mean("cut", lo, hi)
        + (bonus if slowed else 0.4 * bonus if keys else -0.10 if long_shot else 0.05)
    )  # fmt: skip
    # Another hit in the same shot falls between the beats; one just before it leaves the
    # shot opening on the end of the last action.
    extra = [p for p in clip.pins if p.heard and p is not pin and lo - 0.35 < p.at < hi - 0.1]
    value -= 0.12 * len(extra)
    near = (max(lo, pin.at - 0.4), min(hi, pin.at + 0.5))
    return _Take(
        clip.index, lo, hi, 1.0, keys, pin, lead, "action", value, clip.late,
        s.mean("size", *near), s.mean("cx", *near), s.mean("cy", *near), s.mean("luma", *near),
        pin.strength,
    )  # fmt: skip


def _steady_takes(
    clip: _Clip, frame: _Frame, beats: _Beats, calm_speed: float, score: float,
    blocked: Sequence[tuple[float, float]], total_clips: int, count: int,
) -> list[_Take]:  # fmt: skip
    """The best unpinned windows of a clip for this slot, best first, clearly apart."""
    length = frame.slot.beats * beats.period
    speed = 1.0 if frame.phase == "last" else max(clip.min_speed, calm_speed)
    need = length * speed
    starts = np.concatenate(
        [np.arange(lo, hi - need + 1e-9, START_STEP_SEC) for lo, hi in clip.chains]
        or [np.zeros(0)]
    )
    if not len(starts):
        return []
    ends = starts + need
    s = clip.sense
    size, action = s.means("size", starts, ends), s.means("action", starts, ends)
    dead, wild = s.means("dead", starts, ends), s.means("wild", starts, ends)
    value = (
        0.32 * _size_fit(size) + 0.30 * s.means("interest", starts, ends)
        + 0.14 * s.means("steady", starts, ends) + 0.08 * s.means("crisp", starts, ends)
        + 0.06 * (min(clip.asset.width, clip.asset.height) >= 1400) + 0.05 * score
        - 0.9 * dead - 1.5 * wild - 0.35 * s.means("cut", starts, ends)
        # Quiet shots carry the eye between hits: a scramble or somebody crossing does not.
        - 1.2 * np.maximum(0.0, action - (0.35 if frame.phase == "last" else 0.6))
        # A subject lost in the last moments leaves a dead end just before the cut.
        - 0.25 * (1.0 - s.means("visible", np.maximum(starts, ends - 0.4), ends))
    )  # fmt: skip
    if frame.phase == "last":  # the reel comes to rest: subject and camera should, too
        value = value - 0.5 * s.means("travel", starts, ends) - 0.3 * action
    for pin in clip.pins:
        if not pin.heard:
            continue
        # A visible hit off the beat looks like a mistake; so does a cut just before one.
        value = value - 0.45 * ((starts + 0.05 < pin.at) & (pin.at < ends + 0.5))
    value = np.where((dead > MAX_DEAD_SHARE) | (wild > MAX_WILD_SHARE), -FAR, value)
    apart = max(0.8, 0.6 * need) if count <= 2 * OFFERS_PER_CLIP else 0.8
    out: list[_Take] = []
    for k in sorted(range(len(starts)), key=lambda i: (-value[i], starts[i])):
        if value[k] <= -FAR or len(out) >= count:
            break
        lo, hi = float(starts[k]), float(ends[k])
        if any(abs(lo - t.source_in) < apart for t in out):
            continue
        if not _fits(clip, lo, hi, blocked):
            continue
        after = any(0.3 <= lo - p.at <= 3.0 and p.worth >= 0.35 for p in clip.pins)
        role = _steady_role(clip, float(size[k]), float(action[k]), after)
        within = (lo / max(1e-6, clip.asset.duration_sec)) / max(1, total_clips)
        take = _Take(
            clip.index, lo, hi, speed, (), None, None, role, float(value[k]),
            min(1.0, clip.late + within), float(size[k]), s.mean("cx", lo, hi),
            s.mean("cy", lo, hi), s.mean("luma", lo, hi), float(action[k]),
        )  # fmt: skip
        out.append(take)
    return out


_WANTS: dict[str, dict[str, float]] = {
    # How much a slot likes each kind of shot, on the same scale as the worth of a shot.
    "cold": {"action": 0.45, "detail": 0.05, "portrait": 0.05},
    "open": {
        "action": -0.3, "prep": 0.35, "detail": 0.3, "portrait": 0.25, "establish": 0.15,
        "ready": 0.1,
    },
    "lead": {
        "action": -0.3, "prep": 0.3, "detail": 0.25, "portrait": 0.25, "ready": 0.15,
        "establish": 0.1,
    },
    "tight": {"action": 0.2, "portrait": 0.25, "ready": 0.25, "detail": 0.2, "prep": 0.15},
    "body": {
        "action": 0.3, "portrait": 0.22, "detail": 0.2, "reaction": 0.2, "release": 0.05,
        "prep": -0.4,
    },
    "last": {"release": 0.6, "portrait": 0.2, "reaction": 0.2, "detail": 0.1, "action": -0.6},
}


def _action_gain(wants: dict[str, float], pin: _Pin, clip: _Clip, frame: _Frame) -> float:
    """How much a slot likes this action: a fidget is not a peak, and getting ready is over."""
    gain = wants.get("action", 0.0)
    if gain > 0.0:
        gain *= min(1.0, pin.worth / 0.5)
    if clip.prep and frame.phase in {"cold", "tight", "body"}:
        gain -= 0.4
    return gain


def _offers(
    clips: list[_Clip], frame: _Frame, style: EditStyle, beats: _Beats,
    blocked: dict[int, list[tuple[float, float]]], scores: dict[int, float], per_clip: int,
) -> list[_Take]:  # fmt: skip
    """Every way worth considering to fill this slot, at most ``per_clip`` calm ones a clip."""
    wants = _WANTS[frame.phase]
    out: list[_Take] = []
    for clip in clips:
        taken = blocked.get(clip.index, [])
        if frame.phase != "last":
            for pin in clip.pins:
                # A speed ramp on a fidget looks like a fault: it belongs to clear action.
                ramped = style.ramp.share > 0.0 and pin.worth >= RAMP_MIN_WORTH
                for n, lead in enumerate(_lead_options(frame.slot.beats, beats)):
                    for ramp in (style.ramp, None) if ramped else (None,):
                        take = _pinned_take(clip, pin, frame, lead, ramp, beats, taken)
                        if take is not None:
                            gain = _action_gain(wants, pin, clip, frame) - 0.08 * n
                            out.append(replace(take, value=take.value + gain))
        for take in _steady_takes(
            clip, frame, beats, style.ramp.calm_speed, scores.get(clip.index, 0.5), taken,
            len(clips), per_clip,
        ):  # fmt: skip
            out.append(replace(take, value=take.value + wants.get(take.role, -0.1)))
    return out


# --- 4. choosing one window per slot ------------------------------------------------------------


class _Pool:
    """The candidate takes of one slot as arrays, so whole pools are compared at once."""

    def __init__(self, takes: list[_Take]) -> None:
        self.takes = takes
        self.clip = np.array([t.clip for t in takes], dtype=np.int64)
        self.lo = np.array([t.source_in for t in takes])
        self.hi = np.array([t.source_out for t in takes])
        self.value = np.array([t.value for t in takes])
        self.place = np.array([t.place for t in takes])
        self.action = np.array([t.action for t in takes])
        self.pinned = np.array([t.pin is not None for t in takes])
        self.size = np.log(np.maximum(0.05, np.array([t.size for t in takes])))
        self.cx = np.array([t.cx for t in takes])
        self.luma = np.array([t.luma for t in takes])


def _alike(a: _Pool, b: _Pool) -> FloatArray:
    """For every pair: 1.0 when two shots look the same, towards 0 the more they differ."""

    def apart(x: FloatArray, y: FloatArray, unit: float) -> FloatArray:
        out: FloatArray = np.abs(x[:, None] - y[None, :]) / unit
        return out

    distance = apart(a.size, b.size, 0.45) + apart(a.cx, b.cx, 0.3) + apart(a.luma, b.luma, 0.2)
    distance += 0.7 * (a.pinned[:, None] != b.pinned[None, :])
    out: FloatArray = np.exp(-distance) + 0.4 * (a.clip[:, None] == b.clip[None, :])
    return out


def _collides(take: _Take, others: Sequence[_Take]) -> bool:
    """True when the footage comes within the planner's gap of a shot already in the reel."""
    lo, hi = take.source_in - SAME_CLIP_GAP_SEC, take.source_out + SAME_CLIP_GAP_SEC
    return any(o.clip == take.clip and o.source_in < hi and lo < o.source_out for o in others)


@dataclass(frozen=True)
class _Path:
    """A partly filled reel in the beam search."""

    cost: float
    picks: tuple[int, ...]  # index into the pool of every slot so far
    clip: FloatArray  # clip, start and end of every shot so far
    lo: FloatArray
    hi: FloatArray
    used: npt.NDArray[np.int64]  # shots so far per clip
    newest: int = -1  # last clip that appeared for the first time
    jumps: int = 0  # how often a clip first appeared after a later one


def _jumps_allowed(clips_shown: int) -> int:
    """Steps back in the order of the shoot that creative_qc accepts in a beat-locked reel."""
    return max(1, clips_shown // 4) + 1


def _own_cost(frame: _Frame, pool: _Pool, order: str, progress: float) -> FloatArray:
    """Cost of a shot by itself: its worth, and how far it is from its place in the story."""
    cost: FloatArray = -pool.value * (1.35 if frame.phase in {"cold", "open"} else 1.0)
    if frame.phase in {"cold", "hero", "last"}:
        return cost
    slack = BODY_SLACK if frame.phase == "body" and order != "as_shot" else STORY_SLACK
    off = np.maximum(0.0, np.abs(pool.place - frame.story_at) - slack)
    if order == "energy":
        return cost + 0.25 * off - 0.3 * progress * pool.action
    return cost + (1.8 if order == "as_shot" else 0.9) * off


def _open_pools(
    frames: list[_Frame], offers: dict[int, list[_Take]], fixed: dict[int, _Take], apart: bool
) -> list[_Pool] | None:
    """Per slot the takes that go together with the shots already fixed; None if one is empty."""
    pools: list[_Pool] = []
    shared: dict[tuple[int, frozenset[int]], _Pool] = {}  # equal slots look at the same pool
    for i in range(len(frames)):
        if i in fixed:
            pools.append(_Pool([fixed[i]]))
            continue
        near = frozenset(t.clip for j, t in fixed.items() if abs(j - i) == 1 and apart)
        key = (id(offers[i]), near)
        if key not in shared:
            others = list(fixed.values())
            takes = [t for t in offers[i] if t.clip not in near and not _collides(t, others)]
            if not takes:
                return None
            shared[key] = _Pool(takes)
        pools.append(shared[key])
    return pools


def _search(
    frames: list[_Frame],
    offers: dict[int, list[_Take]],
    fixed: dict[int, _Take],
    clip_count: int,
    cap: int,
    order: str,
    jump_cuts: bool = False,
) -> tuple[float, list[_Take]] | None:
    """The best whole reel with the fixed shots in place, or None when a slot stays empty.

    ``jump_cuts`` lets a clip follow itself, at a price; only for footage too thin to avoid it.
    """
    pools = _open_pools(frames, offers, fixed, clip_count > 2 and not jump_cuts)
    if pools is None:
        return None
    later = np.zeros(clip_count, dtype=np.int64)  # shots of a clip that are fixed further on
    for take in fixed.values():
        later[take.clip] += 1
    hero_clips = [t.clip for i, t in fixed.items() if frames[i].phase == "hero"]
    none = np.zeros(0)
    beam = [_Path(0.0, (), none, none, none, np.zeros(clip_count, dtype=np.int64))]
    # The same clip twice in a row is a jump cut.
    repeat = 0.0 if clip_count == 1 else 4.0 if clip_count == 2 or jump_cuts else FAR
    width = 2 * BEAM_WIDTH if clip_count <= FEW_CLIPS else BEAM_WIDTH
    leaps = _jumps_allowed(round(0.75 * min(clip_count, len(frames))))
    compared: dict[tuple[int, int], FloatArray] = {}

    def alike(a: _Pool, b: _Pool) -> FloatArray:
        key = (id(a), id(b))
        if key not in compared:
            compared[key] = _alike(a, b)
        return compared[key]

    for i, (frame, pool) in enumerate(zip(frames, pools, strict=True)):
        own = _own_cost(frame, pool, order, i / len(frames))
        if i not in fixed:  # do not give the hero away, and do not wear it out afterwards
            spoils = 0.15 if frame.phase == "body" else 0.45
            own = own + spoils * np.isin(pool.clip, hero_clips)
        if i in fixed:
            later[pool.clip[0]] -= 1
        before = alike(pools[i - 1], pool) * 0.55 if i > 0 else None
        if before is not None:
            before = before + repeat * (pools[i - 1].clip[:, None] == pool.clip[None, :])
        if before is not None and i > 0 and frames[i - 1].phase in {"open", "lead", "body"}:
            # Forward through the shoot: strictly while it gets ready, loosely afterwards.
            weight, slack = (0.3, 0.12) if frame.phase == "body" else (1.5, 0.01)
            back = pools[i - 1].place[:, None] - pool.place[None, :] - slack
            before = before + (weight * np.maximum(0.0, back) if order != "energy" else 0.0)
        earlier = alike(pools[i - 2], pool) * 0.2 if i > 1 else None
        costs = np.stack(
            [
                _step_costs(path, i, frame, pools, own, before, earlier, later, cap, i in fixed)
                for path in beam
            ]
        )
        for row, path in enumerate(beam):
            if path.jumps >= leaps:
                costs[row, _steps_back(path, pool)] = FAR
        order_of = np.argsort(costs, axis=None, kind="stable")[:width]
        step: list[_Path] = []
        for flat in order_of:
            row, col = divmod(int(flat), costs.shape[1])
            if costs[row, col] >= FAR:
                break
            step.append(_extended(beam[row], pool, col, float(costs[row, col])))
        if not step:
            return None
        beam = step
    best = next(
        (p for p in beam if p.jumps <= _jumps_allowed(int(np.count_nonzero(p.used)))), None
    )
    if best is None:
        return None
    return best.cost, [pools[i].takes[k] for i, k in enumerate(best.picks)]


def _steps_back(path: _Path, pool: _Pool) -> npt.NDArray[np.bool_]:
    """Takes whose clip would first appear after a clip that was filmed later."""
    out: npt.NDArray[np.bool_] = (path.used[pool.clip] == 0) & (pool.clip < path.newest)
    return out


def _step_costs(
    path: _Path, i: int, frame: _Frame, pools: list[_Pool], own: FloatArray,
    before: FloatArray | None, earlier: FloatArray | None, later: npt.NDArray[np.int64],
    cap: int, is_fixed: bool,
) -> FloatArray:  # fmt: skip
    """Total cost of the path with each take of the pool added; FAR where it is not allowed."""
    pool = pools[i]
    used = path.used[pool.clip]
    cost = path.cost + own + REUSE_COST * used
    cost = cost + 0.25 * _steps_back(path, pool)
    if before is not None:
        cost = cost + before[path.picks[-1]]
    if earlier is not None:
        cost = cost + earlier[path.picks[-2]]
    if frame.phase == "body" and i > 1:
        last = bool(pools[i - 1].pinned[path.picks[-1]])
        prior = bool(pools[i - 2].pinned[path.picks[-2]])
        if last and prior:  # three hits in a row wear out: let the reel breathe
            cost = cost + 0.35 * pool.pinned
        elif not last:  # two quiet shots in a row lose the energy of the drop
            cost = cost + 0.18 * ~pool.pinned
    if not is_fixed:
        cost = np.where(used + later[pool.clip] >= cap, FAR, cost)
    if len(path.clip):
        gap = SAME_CLIP_GAP_SEC
        hit = (
            (path.clip[:, None] == pool.clip[None, :])
            & (path.lo[:, None] < pool.hi[None, :] + gap)
            & (pool.lo[None, :] - gap < path.hi[:, None])
        ).any(axis=0)
        cost = np.where(hit, FAR, cost)
    out: FloatArray = np.round(np.minimum(cost, FAR), 9)
    return out


def _extended(path: _Path, pool: _Pool, pick: int, cost: float) -> _Path:
    clip = int(pool.clip[pick])
    first = path.used[clip] == 0
    used = path.used.copy()
    used[clip] += 1
    return _Path(
        cost,
        (*path.picks, pick),
        np.append(path.clip, clip),
        np.append(path.lo, pool.lo[pick]),
        np.append(path.hi, pool.hi[pick]),
        used,
        clip if first else path.newest,
        path.jumps + int(first and clip < path.newest),
    )


def _hero_takes(
    clips: list[_Clip], frame: _Frame, hero_lead: float, style: EditStyle, beats: _Beats,
    blocked: dict[int, list[tuple[float, float]]],
) -> list[_Take]:  # fmt: skip
    """The best moments for the drop, one per clip, best first."""
    best: dict[int, _Take] = {}
    for clip in clips:
        for pin in clip.pins:
            for ramp in (style.ramp, None) if style.ramp.share > 0.0 else (None,):
                take = _pinned_take(
                    clip, pin, frame, hero_lead, ramp, beats, blocked.get(clip.index, [])
                )
                if take is None:
                    continue
                gain = 0.25 * pin.heard + 0.5 * pin.worth + 0.12 * (clip.min_speed < 1.0)
                take = replace(take, value=take.value + gain, role="hero")
                if clip.index not in best or take.value > best[clip.index].value:
                    best[clip.index] = take
    return sorted(best.values(), key=lambda t: (-t.value, t.clip))


def _closing_worth(take: _Take) -> float:
    """A closing shot is worth its picture and how near the end of the shoot it was filmed."""
    return take.value - 1.2 * (1.0 - take.place)


def _closing_takes(offers: list[_Take], hero: _Take) -> list[_Take]:
    """Closing shots from the end of the shoot, best first."""
    free = [t for t in offers if not _collides(t, [hero])]
    ranked = sorted(free, key=lambda t: (-_closing_worth(t), t.clip, t.source_in))
    out: list[_Take] = []
    for take in ranked:
        if all(take.clip != o.clip for o in out):
            out.append(take)
    return out[:CLOSER_CHOICES]


# --- 5. the finished timeline -------------------------------------------------------------------


def _share_ramps(
    frames: list[_Frame], takes: list[_Take], clips: list[_Clip], style: EditStyle, beats: _Beats,
    blocked: dict[int, list[tuple[float, float]]],
) -> list[_Take]:  # fmt: skip
    """Keep ramps on the shots that earn them most; the others play the same moment as shot."""
    pinned = [i for i, t in enumerate(takes) if t.pin is not None]
    ramped = [i for i in pinned if takes[i].keys]
    allowed = math.ceil(style.ramp.share * len(pinned) - 1e-9)
    # The hero first, then slow motion over a mere rush-in, then the better moment.
    ramped.sort(
        key=lambda i: (
            frames[i].phase != "hero",
            clips[takes[i].clip].min_speed >= 1.0,
            -takes[i].value,
            i,
        )
    )
    out = list(takes)
    for i in ramped[allowed:]:
        old = takes[i]
        assert old.pin is not None and old.lead_beats is not None
        clip, rest = clips[old.clip], [t for j, t in enumerate(out) if j != i]
        # Real time eats more footage than slow motion; another lead may fit where this does not.
        # The hero has no choice: its contact belongs to the drop.
        others = [] if frames[i].phase == "hero" else _lead_options(frames[i].slot.beats, beats)
        for lead in dict.fromkeys([old.lead_beats, *others]):
            flat = _pinned_take(
                clip, old.pin, frames[i], lead, None, beats, blocked.get(clip.index, [])
            )
            if flat is not None and not _collides(flat, rest):
                out[i] = replace(flat, role=old.role)
                break
    return out


def _speed_words(take: _Take) -> str:
    if take.keys:
        first, low = take.keys[0].speed, round(min(k.speed for k in take.keys), 2)
        if low < 0.8:
            return f"rush in at {first:g}x, then {low:g}x on the contact"
        return f"rush in at {first:g}x, real time on the contact"
    if abs(take.speed - 1.0) > 1e-3:
        return f"played at {take.speed:g}x"
    return "real time"


_WHY = {
    "prep": "getting ready, filmed before the action starts",
    "detail": "a close look with movement in it",
    "portrait": "a calm, close view of the subject",
    "ready": "the subject waiting for the action",
    "establish": "a wide view that shows the place",
    "reaction": "what follows the action, a breath between hits",
    "release": "the end of the shoot, the reel comes to rest",
}


def _rationale(frame: _Frame, take: _Take, clip: _Clip, drop: bool) -> str:
    """Why this moment, in plain English."""
    name = clip.asset.filename.split(".")[0]
    if take.pin is None:
        openers = {"open": "Opens the story: ", "cold": "Flash before the first action: "}
        opener = openers.get(frame.phase, "")
        return f"{opener}{take.role} shot from {name}, {_WHY.get(take.role, 'a clear view')}"
    beat = frame.slot.start_beat + (take.lead_beats or 0.0)
    seen = "heard hit confirmed by the picture" if take.pin.heard else "strongest movement"
    where = f"at {take.pin.at:.2f}s of {name} on beat {beat:g}"
    if frame.phase == "hero":
        on = "the music's drop" if drop else "a bar line"
        return f"Hero: best action of the shoot, {seen} {where}, {on}; {_speed_words(take)}"
    kind = "Opens on action" if frame.phase == "cold" else "Action"
    return f"{kind}: {seen} {where}; {_speed_words(take)}"


def _role_of(frame: _Frame, take: _Take) -> str:
    if frame.phase == "hero":
        return "hero"
    if frame.phase == "cold":
        return "hook"
    return "release" if frame.phase == "last" else take.role


def _segment(
    frame: _Frame, take: _Take, clip: _Clip, beats: _Beats, keep_ambience: bool, drop: bool
) -> TimelineSegmentPlan:
    """The exact cut of one shot."""
    heard = take.pin is not None and take.pin.heard
    source = Source(
        asset=clip.asset, win_in=take.source_in, win_out=take.source_out,
        focus_sec=take.pin.at if take.pin else take.source_in, is_hit=heard, score=0.0,
        crop=(0.5, 0.5), hit_peak_db=take.pin.peak_db if take.pin else -60.0,
    )  # fmt: skip
    gain = camera_gain_db(source, keep_ambience)
    anchor = None
    if heard and take.pin is not None and take.lead_beats is not None:
        anchor = SoundAnchor(t=round(take.lead_beats * beats.period, 5), source_sec=take.pin.at)
    return TimelineSegmentPlan(
        asset_id=clip.asset.asset_id,
        source_in=round(take.source_in, 5),
        source_out=round(take.source_out, 5),
        speed=1.0 if take.keys else round(take.speed, 5),
        velocity=list(take.keys),
        mute_audio=gain is None,
        audio_gain_db=gain if gain is not None else 0.0,
        crop_center_x=round(max(0.0, min(1.0, take.cx)), 4),
        crop_center_y=round(max(0.0, min(1.0, take.cy)), 4),
        role=_role_of(frame, take),
        rationale=_rationale(frame, take, clip, drop),
        sound_anchor=anchor,
    )


def _talk(segment: TimelineSegmentPlan, speech: dict[str, list[tuple[float, float]]]) -> float:
    """Seconds of speech inside a shot."""
    return sum(
        max(0.0, min(b, segment.source_out) - max(a, segment.source_in))
        for a, b in speech.get(segment.asset_id, [])
    )


def _jump_limit_ok(segments: list[TimelineSegmentPlan], assets: dict[str, MediaAsset]) -> bool:
    """The rule of creative_qc.chronology_jumps: how often clips may first appear out of order."""
    seen: dict[str, str] = {}
    for seg in segments:
        when = assets[seg.asset_id].metadata_tags.get("creation_time")
        if when and seg.asset_id not in seen:
            seen[seg.asset_id] = when
    times = list(seen.values())
    jumps = sum(1 for a, b in itertools.pairwise(times) if b < a)
    return jumps <= _jumps_allowed(len(times))


@dataclass
class _Cut:
    """A complete choice of shots for one layout."""

    frames: list[_Frame]
    takes: list[_Take]
    cost: float
    notes: list[str] = field(default_factory=list)


def _cut_for_layout(
    clips: list[_Clip],
    make_frames: dict[bool, list[_Frame]],
    hero_beat: float,
    style: EditStyle,
    beats: _Beats,
    blocked: dict[int, list[tuple[float, float]]],
    scores: dict[int, float],
    jump_cuts: bool,
) -> _Cut | None:
    """Try the best heroes in their own layout and keep the best whole reel."""
    cache: dict[tuple[str, float], list[_Take]] = {}
    longest = max(len(frames) for frames in make_frames.values())
    # Few clips have to be visited often, so each must offer more places to cut from.
    per_clip = max(OFFERS_PER_CLIP, min(18, math.ceil(3.0 * longest / len(clips))))

    def offers_for(frame: _Frame) -> list[_Take]:
        key = (frame.phase, frame.slot.beats)
        if key not in cache:
            cache[key] = _offers(clips, frame, style, beats, blocked, scores, per_clip)
        return cache[key]

    best: _Cut | None = None
    heroes: list[tuple[_Take, bool]] = []
    for slow, frames in make_frames.items():
        at = next(i for i, f in enumerate(frames) if f.phase == "hero")
        lead = hero_beat - frames[at].slot.start_beat
        heroes += [
            (t, slow)
            for t in _hero_takes(clips, frames[at], lead, style, beats, blocked)
            if (clips[t.clip].min_speed < 1.0) == slow
        ]
    heroes.sort(key=lambda h: (-h[0].value, h[0].clip))
    for hero, slow in heroes[:HERO_CHOICES]:
        frames = make_frames[slow]
        at = next(i for i, f in enumerate(frames) if f.phase == "hero")
        offers = {i: offers_for(f) for i, f in enumerate(frames) if i != at}
        cap = style.rhythm.max_per_clip
        if cap * len(clips) < 1.3 * len(frames):  # too few clips to keep to the style's limit
            cap = min(MAX_PER_CLIP_THIN, math.ceil(1.3 * len(frames) / len(clips)) + 1)
        last = len(frames) - 1
        for closer in _closing_takes(offers.get(last, []), hero):
            found = _search(
                frames, offers, {at: hero, last: closer}, len(clips), cap, style.rhythm.order,
                jump_cuts,
            )  # fmt: skip
            if found is None:
                continue
            # The drop and the ending weigh more than an ordinary shot.
            cost = found[0] - 2.0 * hero.value - 5.0 * _closing_worth(closer)
            if best is None or cost < best.cost - 1e-9:
                best = _Cut(frames, found[1], cost)
    return best


def _check_music(grid: BeatGrid, target_duration_sec: float) -> float:
    """Whole beats of the reel, or a refusal when the track cannot carry it."""
    period = grid.beat_period_sec
    if grid.confidence < MIN_GRID_CONFIDENCE or not 60.0 <= grid.bpm <= 200.0 or period <= 0.0:
        raise BeatPlanRefused("the track has no reliable beat grid")
    bar = 4.0 * period
    bars = math.floor(min(target_duration_sec, grid.duration_sec - 0.3) / bar + 1e-6)
    if bars * bar < 0.6 * target_duration_sec:
        raise BeatPlanRefused("the track is too short for this reel")
    if bars < 4:
        raise BeatPlanRefused("the reel is shorter than four bars at this tempo")
    return bars * 4.0


def plan_story_cut(
    assets: list[MediaAsset],
    tracks: dict[str, MotionTrack],
    scenes: list[SceneSegment],
    audio_analyses: list[AudioAnalysis],
    grid: BeatGrid,
    sections: list[MusicSection],
    drops: list[DropPoint],
    blocks: list[GridBlock],
    target_duration_sec: float,
    style: EditStyle,
    export_fps: int = 30,
    speech: dict[str, list[tuple[float, float]]] | None = None,
    blocked: list[Range] | None = None,
    keep_ambience: bool = False,
    pace: int = 0,
    candidate_scores: dict[str, float] | None = None,
) -> BeatTimeline:
    """Cut a reel from the clips on the music's beat grid, choosing moments by picture and sound.

    ``tracks`` may miss some or all clips; those are judged by their scenes and heard hits.
    ``candidate_scores`` are optional 0..1 marks by scene id or asset id, used as a tie-breaker.
    Raises ``BeatPlanRefused`` with a reason when no good cut is possible.
    """
    total = _check_music(grid, target_duration_sec)
    beats = _beats_for(grid, style)
    clips = _read_clips(
        assets, tracks, scenes, {a.asset_id: a for a in audio_analyses}, export_fps
    )
    if not any(c.chains for c in clips):
        raise BeatPlanRefused(NOT_ENOUGH_MOMENTS)
    if not any(c.pins for c in clips):
        raise BeatPlanRefused("no clip shows a clear action moment for the hero slot")
    by_id = {c.asset.asset_id: c.index for c in clips}
    others: dict[int, list[tuple[float, float]]] = {}
    for aid, lo, hi in blocked or []:
        if aid in by_id:
            others.setdefault(by_id[aid], []).append((lo, hi))
    others = {k: _joined(v) for k, v in others.items()}
    hero_beat, music_start, drop_sec, music_note = _place_music(
        grid, sections, drops, blocks, total, _hero_beats(total, style, beats), beats.period
    )
    scores = _clip_scores(clips, scenes, candidate_scores or {})
    cut: _Cut | None = None
    # Thin footage gets the same story with fewer, longer shots, and at last with jump cuts.
    for ease, jump_cuts in ((0, False), (1, False), (2, False), (1, True), (2, True)):
        layouts = {
            slow: _layout(
                total, hero_beat, slow, style, beats, pace - ease, sections, music_start
            )
            for slow in (True, False)
        }
        cut = _cut_for_layout(clips, layouts, hero_beat, style, beats, others, scores, jump_cuts)
        if cut is not None:
            break
    if cut is None:
        if not any(p for c in clips for p in c.pins if p.worth > 0.0):
            raise BeatPlanRefused("no moment fits the hero slot")
        raise BeatPlanRefused(NOT_ENOUGH_MOMENTS)
    cut.takes = _share_ramps(cut.frames, cut.takes, clips, style, beats, others)
    return _finish(
        cut, clips, beats, total, hero_beat, music_start, drop_sec, music_note, grid.bpm,
        speech or {}, keep_ambience,
    )  # fmt: skip


def _clip_scores(
    clips: list[_Clip], scenes: list[SceneSegment], marks: dict[str, float]
) -> dict[int, float]:
    """Best outside mark per clip (scene marks count for their clip)."""
    owner = {s.scene_id: s.asset_id for s in scenes}
    by_asset: dict[str, float] = {}
    for key, mark in marks.items():
        aid = owner.get(key, key)
        by_asset[aid] = max(by_asset.get(aid, 0.0), max(0.0, min(1.0, mark)))
    return {c.index: by_asset.get(c.asset.asset_id, 0.5) for c in clips}


def _finish(
    cut: _Cut,
    clips: list[_Clip],
    beats: _Beats,
    total: float,
    hero_beat: float,
    music_start: float,
    drop_sec: float | None,
    music_note: str,
    bpm: float,
    speech: dict[str, list[tuple[float, float]]],
    keep_ambience: bool,
) -> BeatTimeline:
    """Segments, pinned hits and notes of the chosen shots, with the last refusals."""
    segments: list[TimelineSegmentPlan] = []
    hit_times: list[float] = []
    hit_indices: list[int] = []
    shown = spoken = 0.0
    for i, (frame, take) in enumerate(zip(cut.frames, cut.takes, strict=True)):
        seg = _segment(frame, take, clips[take.clip], beats, keep_ambience, drop_sec is not None)
        talk = _talk(seg, speech)
        shown += seg.source_out - seg.source_in
        spoken += talk
        if talk >= 0.3:  # chopped words under music are worse than no camera sound
            seg = seg.model_copy(update={"mute_audio": True, "sound_anchor": None})
        elif take.pin is not None and take.pin.heard:
            beat = frame.slot.start_beat + (take.lead_beats or 0.0)
            hit_times.append(round(beat * beats.period, 4))
            hit_indices.append(i)
        segments.append(seg)
    if shown > 0.0 and spoken / shown >= MAX_SPEECH_SHARE:
        raise BeatPlanRefused("the reel is carried by speech; beat cuts would chop it")
    if not _jump_limit_ok(segments, {c.asset.asset_id: c.asset for c in clips}):
        raise BeatPlanRefused("the shots cannot be brought into the order of the shoot")
    pinned = sum(1 for t in cut.takes if t.pin is not None)
    ramped = sum(1 for t in cut.takes if t.keys)
    return BeatTimeline(
        segments=segments,
        slots=[f.slot for f in cut.frames],
        period=beats.period,
        total_beats=total,
        music_start_sec=music_start,
        hero_index=next(i for i, f in enumerate(cut.frames) if f.phase == "hero"),
        hero_time_sec=round(hero_beat * beats.period, 4),
        drop_track_sec=drop_sec,
        drop_synced=drop_sec is not None,
        hit_times=hit_times,
        hit_indices=hit_indices,
        notes=[
            music_note,
            f"{len(segments)} shots over {int(total)} beats at {bpm:.2f} BPM",
            f"story cut: {pinned} action moments on beats ({len(hit_times)} heard and seen), "
            f"{ramped} with a speed ramp, {len({t.clip for t in cut.takes})} clips",
        ],
    )
