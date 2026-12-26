"""Frame-by-frame renderer for shots that use motion: retiming, virtual camera, real motion blur.

One FFmpeg process decodes, scales and grades only the source frames the shot needs; this module
warps them, one or many times per output frame; a second FFmpeg process encodes.  The result is
the same kind of intermediate ``engine.rendering.segments.render_segment`` makes, so assembly
can join both kinds.

Four rules keep the picture honest:

* **Real timestamps.**  Phone footage has uneven frame times, so source frames are chosen from the
  file's own timestamps, and picked again by timestamp inside the decoder.
* **Even steps.**  Among the choices that are on time, the one with the most even step wins: slow
  motion at half speed from 60 fps shows every source frame once.
* **No double pictures.**  Slow parts show single, crisp frames.  Fast parts are swept along the
  movement in the picture, from one real frame to the next, instead of laying two of them over
  each other.
* **Light adds up in light.**  Blur averages squared pixel values (close to linear light), so
  bright things streak and dark things do not smear grey.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import math
import os
import queue
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any, Self

import cv2
import numpy as np
import numpy.typing as npt

from app.models.media import MediaAsset
from app.models.motion import velocity_offset, velocity_speed
from app.models.plan import TimelineSegmentPlan
from engine.motion.camera import JOIN_SHUTTER, OUT_H, OUT_W, CameraPath, FloatArray, WorkWindow
from engine.rendering.color import ToneMapSettings, output_color_args
from engine.rendering.segments import (
    AUDIO_RATE,
    SegmentJob,
    _audio_filters,
    _intermediate_codec_args,
    build_speed_pieces,
    segment_cache_key,
)

logger = logging.getLogger("reel_studio.motion")

Frame = npt.NDArray[np.uint8]
IntArray = npt.NDArray[np.int64]
Flow = npt.NDArray[np.float32]
CancelCheck = Callable[[], bool]

MOTION_RENDER_VERSION = 1  # part of the cache key: raise it when the same plan looks different

CV_THREADS = 2  # one heavy job at a time, on a machine that has other work to do
FFMPEG_THREADS = 2
QUEUE_FRAMES = 3
LEGACY_BLUR_SHUTTER = 0.5  # what the older ``motion_blur`` switch means here

# Choosing source frames
MAX_FRAME_ERROR = 0.65  # source frames a picture may be early or late to keep the steps even
STEP_WEIGHT = 20.0

# Motion blur
SAMPLE_PX = 3.0  # one camera sample per this much travel looks continuous
MIN_BLUR_PX = 5.0  # nobody sees a shorter smear, only that the picture got softer
MAX_SAMPLES = 24  # above this, two passes multiply their samples
LONG_STREAK_PX = 28.0  # hides everything finer: source frames, resolution, interpolation

# Sweeping the content of fast playback
SWEEP_FROM = 1.0  # source frames per open shutter up to which the footage's own blur is enough
OWN_BLUR = 0.4  # share of a source frame the footage is already blurred over
SWEEP_KNOTS = 5  # most source frames a sweep passes through
FLOW_WIDTH = 270  # optical flow is measured on a picture this wide (at the size of the output)
FLOW_LIMIT = 0.16  # longest believable movement between two frames, in output widths
FAST_PX = 5.0  # movement per source frame that needs a sweep; twice as much gets it fully
SWEEP_PX = 14.0
MIN_SWEEP, MAX_SWEEP = 4, 10

CLIP_FADE_SEC = 0.008
SOUND_PREROLL_SEC = 0.25


class StageError(RuntimeError):
    """One attempt failed.  ``stage`` says which side has to use its fallback next time."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


class RenderCancelled(RuntimeError):
    """The user stopped the render."""


@dataclass
class _Guard:
    """Deadline and cancel button, looked at whenever the renderer would wait."""

    deadline: float
    cancel_check: CancelCheck | None = None
    limit_sec: float = 0.0

    def check(self, stage: str) -> None:
        if self.cancel_check is not None and self.cancel_check():
            raise RenderCancelled("Render cancelled while rendering a motion shot")
        if time.monotonic() > self.deadline:
            raise StageError(stage, f"timed out after {self.limit_sec:.0f} s")


# --- time ------------------------------------------------------------------------------------


class SourceClock:
    """Which moment of the source is shown at a moment of the shot.

    Shot time 0 is the planned ``source_in``; a job with a transition handle starts a little
    before it (``head_sec``).  After the last moving moment the source time stands still.
    """

    def __init__(self, job: SegmentJob) -> None:
        self._job = job
        seg = job.segment
        self._keys = seg.velocity
        first = velocity_speed(self._keys, 0.0) if self._keys else job.pieces[0].speed
        self.head_sec = max(0.0, seg.source_in - job.source_in) / first
        if self._keys:
            self._moving = seg.moving_duration_sec
            self._last_speed = velocity_speed(self._keys, self._moving)
        else:
            durations = [p.output_duration for p in job.pieces]
            self._knots_t = np.r_[0.0, np.cumsum(durations)] - self.head_sec
            ends = [job.source_in + p.rel_end for p in job.pieces]
            self._knots_s = np.r_[job.source_in, ends]

    def source(self, times: FloatArray) -> FloatArray:
        """Source seconds shown at shot times (negative times play before ``source_in``)."""
        if not self._keys:
            return np.interp(times, self._knots_t, self._knots_s)
        return np.array([self._velocity_source(float(t)) for t in times], dtype=np.float64)

    def _velocity_source(self, t: float) -> float:
        seg = self._job.segment
        if t < 0.0:
            return max(self._job.source_in, seg.source_in + t * velocity_speed(self._keys, 0.0))
        if t >= self._moving:
            beyond = seg.source_out + (t - self._moving) * self._last_speed
            return min(max(seg.source_out, self._job.source_out), beyond)
        return seg.source_in + velocity_offset(self._keys, t)


def pick_frames(
    source_times: FloatArray, stamps: FloatArray, pinned: npt.NDArray[np.bool_] | None = None
) -> IntArray:
    """Index of the source frame to show for every wanted source time.

    Taking the nearest frame each time looks right but is not: 59.9 fps footage at half speed
    sits near the middle between two frames now and then, and a wobble of a millisecond repeats
    one frame and drops the next.  So the whole run is solved at once (dynamic programming over
    the few frames near each time): lateness costs a little, an uneven step costs a lot, and no
    picture is more than ``MAX_FRAME_ERROR`` source frames away.  Pinned moments always get their
    nearest frame, and the rest of the run falls into step with them.
    """
    n = len(source_times)
    if n == 0 or len(stamps) == 0:
        return np.zeros(n, dtype=np.int64)
    if len(stamps) == 1:
        return np.zeros(n, dtype=np.int64)
    ideal = np.interp(source_times, stamps, np.arange(len(stamps), dtype=np.float64))
    near = np.clip(np.rint(ideal).astype(np.int64), 0, len(stamps) - 1)
    options = near[:, None] + np.array([-1, 0, 1])
    error = np.abs(options - ideal[:, None])
    allowed = (options >= 0) & (options < len(stamps)) & (error <= MAX_FRAME_ERROR)
    allowed[:, 1] = True  # the nearest frame is always a choice
    if pinned is not None:
        allowed[pinned] = [False, True, False]
    cost = np.where(allowed, error**2, np.inf)
    total = cost[0].copy()
    came_from = np.zeros((n, 3), dtype=np.int64)
    for i in range(1, n):
        step = options[i][None, :] - options[i - 1][:, None]
        want = ideal[i] - ideal[i - 1]
        move = np.where(step < 0, np.inf, STEP_WEIGHT * (step - want) ** 2)
        paths = total[:, None] + move
        came_from[i] = np.argmin(paths, axis=0)
        total = np.min(paths, axis=0) + cost[i]
    chosen = np.empty(n, dtype=np.int64)
    at = int(np.argmin(total))
    for i in range(n - 1, -1, -1):
        chosen[i] = options[i, at]
        at = int(came_from[i, at])
    return chosen


# --- probing ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceInfo:
    """What the decoder needs to know: frame times (0 = start of the file) and orientation."""

    stamps: FloatArray
    quarter_turns: int  # clockwise turns that make the stored picture upright
    mirrored: bool
    keys: tuple[tuple[float, float], ...] = ()  # (display, decoding) time of every key frame

    def safe_seek(self, seek: float, first: float) -> float:
        """``seek``, or earlier when a decoder starting there could not show the frame ``first``.

        Phones store a few frames behind a key frame that are shown before it and still need the
        pictures before it.  Starting at that key frame would lose them.
        """
        for shown, decoded in self.keys:
            if decoded - 0.002 <= seek < first < shown - 0.001:
                return max(0.0, decoded - 0.05)
        return seek


def _ffprobe_for(ffmpeg_bin: str) -> str:
    """The ffprobe that belongs to this ffmpeg."""
    path = Path(ffmpeg_bin)
    if path.parent != Path("."):
        beside = path.with_name(path.name.replace("ffmpeg", "ffprobe"))
        if beside.exists():
            return str(beside)
    return "ffprobe"


def _orientation(stream: dict[str, Any]) -> tuple[int, bool]:
    for side in stream.get("side_data_list") or []:
        if "rotation" not in side:
            continue
        turns = round(-float(side["rotation"]) / 90.0) % 4
        rows = [line.split(":")[-1].split() for line in side.get("displaymatrix", "").splitlines()]
        cells = [[int(v) for v in row] for row in rows if len(row) == 3]
        mirrored = False
        if len(cells) == 3:
            mirrored = cells[0][0] * cells[1][1] - cells[0][1] * cells[1][0] < 0
        return turns, mirrored
    return 0, False


def _probe_packets(path: str, interval: str, ffprobe_bin: str) -> dict[str, Any]:
    cmd = [
        ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-read_intervals", interval,
        "-show_entries",
        "format=start_time:stream=width:stream_side_data=rotation,displaymatrix"
        ":packet=pts_time,dts_time,flags",
        "-of", "json", path,
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, shell=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffprobe timed out on {Path(path).name}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {Path(path).name}: {proc.stderr.strip()[-300:]}")
    data: dict[str, Any] = json.loads(proc.stdout)
    return data


def probe_source(path: str, start: float, end: float, ffprobe_bin: str) -> SourceInfo:
    """Timestamps of all frames around ``start``..``end``, read from the packets (no decoding)."""
    lo, offset = start - 0.5, 0.0
    for _ in range(3):
        # Seeking to the very start can skip a first key frame that an edit list hides.
        interval = f"{lo + offset:.3f}%{end + 0.8 + offset:.3f}"
        if lo <= 0.0:
            interval = f"%{end + 0.8 + offset:.3f}"
        data = _probe_packets(path, interval, ffprobe_bin)
        begin = float((data.get("format") or {}).get("start_time") or 0.0)
        packets = data.get("packets") or []
        stamps = _shown_stamps(packets, begin, from_start=lo <= 0.0)
        if abs(begin - offset) > 0.05:
            offset = begin  # intervals are absolute: ask again on the file's own clock
        elif lo > 0.0 and (not stamps or stamps[0] > start):
            lo = 0.0  # the seek landed too late: read from the beginning
        else:
            break
    if not stamps:
        raise RuntimeError(f"No picture frames found in {Path(path).name} at {start:.2f} s")
    turns, mirrored = _orientation((data.get("streams") or [{}])[0])
    return SourceInfo(np.array(stamps, dtype=np.float64), turns, mirrored, _keys(packets, begin))


def _keys(packets: list[dict[str, Any]], begin: float) -> tuple[tuple[float, float], ...]:
    return tuple(
        (float(p["pts_time"]) - begin, float(p["dts_time"]) - begin)
        for p in packets
        if "K" in str(p.get("flags") or "") and "pts_time" in p and "dts_time" in p
    )


def _shown_stamps(packets: list[dict[str, Any]], begin: float, *, from_start: bool) -> list[float]:
    """Display times of the frames a decoder can show when it starts at these packets."""
    stamps: set[float] = set()
    first_key: float | None = None
    for packet in packets:
        flags = str(packet.get("flags") or "")
        stamp = packet.get("pts_time") or packet.get("dts_time")
        if stamp is None:
            continue
        moment = round(float(stamp) - begin, 6)
        if first_key is None and "K" in flags:
            first_key = moment
        if "D" not in flags:  # D: cut away by an edit list, never shown
            stamps.add(moment)
    # Frames shown before the first key frame need an earlier one and cannot be decoded.
    floor = -math.inf if from_start or first_key is None else first_key
    return sorted(s for s in stamps if s >= floor)


# --- planning --------------------------------------------------------------------------------


@dataclass(frozen=True)
class FramePlan:
    """How one output frame is made: first the content, then the camera."""

    sources: tuple[int, ...]  # one frame, or the frames a fast moment sweeps through
    matrices: FloatArray  # one output->work matrix per camera sample
    gain: float
    fine: FloatArray | None = None  # work->work steps of the first pass of a two-pass blur
    streak: tuple[int, int] | None = None  # box (w, h) in working pixels of a straight streak
    sweep: tuple[float, float] | None = None  # source position (in frames) as the shutter moves

    @property
    def density(self) -> float:
        """Working-picture pixels per output pixel: above 1 the warp makes the picture smaller."""
        a = self.matrices[0]
        return math.sqrt(abs(float(a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0])))


@dataclass(frozen=True)
class ShotPlan:
    """Everything decided before the first frame is decoded."""

    work: WorkWindow
    stamps: FloatArray
    frames: list[FramePlan]

    @property
    def wanted(self) -> list[int]:
        return sorted({s for f in self.frames for s in f.sources})


def _even(value: float) -> int:
    return max(2, round(value / 2.0) * 2)


def _homogeneous(matrices: FloatArray) -> FloatArray:
    out = np.zeros((*matrices.shape[:-2], 3, 3), dtype=np.float64)
    out[..., :2, :] = matrices
    out[..., 2, 2] = 1.0
    return out


def _corner_points(out_w: int, out_h: int) -> FloatArray:
    w, h = out_w - 1.0, out_h - 1.0
    return np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float64).T


def plan_work_window(
    camera: CameraPath, frame_times: FloatArray, sample_times: FloatArray, out_w: int, out_h: int
) -> WorkWindow:
    """The smallest working picture that shows every output pixel at full detail.

    The source is scaled so that the closest framing maps one source pixel (or less) to one
    output pixel, never enlarged, and cropped to what the camera sees at any time.
    """
    scale = min(1.0, out_w * camera.detail_zoom(frame_times) / camera.window_w)
    sw, sh = camera.source_w, camera.source_h
    scaled_w = sw if scale > 0.995 else min(sw, _even(sw * scale))
    scaled_h = sh if scale > 0.995 else min(sh, _even(sh * scale))
    whole = WorkWindow(
        sw, sh, scaled_w, scaled_h, 0, 0, scaled_w, scaled_h, out_w=out_w, out_h=out_h
    )
    corners = np.asarray(camera.matrices(sample_times, whole) @ _corner_points(out_w, out_h))
    margin = 4.0  # reach of the interpolation filter
    x0 = max(0, math.floor((float(corners[:, 0].min()) - margin) / 2.0) * 2)
    y0 = max(0, math.floor((float(corners[:, 1].min()) - margin) / 2.0) * 2)
    x1 = min(scaled_w, math.ceil((float(corners[:, 0].max()) + margin + 1.0) / 2.0) * 2)
    y1 = min(scaled_h, math.ceil((float(corners[:, 1].max()) + margin + 1.0) / 2.0) * 2)
    # A few saved columns are not worth a crop, and an uncropped picture can be a plain copy.
    if (x1 - x0) * (y1 - y0) > 0.94 * scaled_w * scaled_h:
        return whole
    return WorkWindow(
        sw, sh, scaled_w, scaled_h, x0, y0, x1 - x0, y1 - y0, out_w=out_w, out_h=out_h
    )


@dataclass(frozen=True)
class _Blur:
    """How the camera moves while the shutter is open."""

    matrices: FloatArray
    fine: FloatArray | None = None
    streak: tuple[int, int] | None = None
    long: bool = False  # so long that nothing finer can be seen through it


def _straight_streak(ends: FloatArray, travel: FloatArray) -> _Blur | None:
    """One box filter instead of many samples, when the whole picture slides along one axis.

    ``ends`` are the matrices when the shutter opens and closes, ``travel`` how far (in working
    pixels) each corner moves in between.  Every whip and most follow moves are like that, and
    it is several times faster.
    """
    mean = travel.mean(axis=1)
    along = int(np.argmax(np.abs(mean)))
    length = abs(float(mean[along]))
    slack = max(2.0, 0.06 * length)
    if np.abs(travel - mean[:, None]).max() > slack or abs(float(mean[1 - along])) > slack:
        return None
    size = max(3, 2 * round((length - 1.0) / 2.0) + 1)
    middle = ends.mean(axis=0, keepdims=True)
    return _Blur(middle, streak=(size, 1) if along == 0 else (1, size))


def _camera_blur(camera: CameraPath, work: WorkWindow, centre: float, width: float) -> _Blur:
    """Camera samples spread over the open shutter, as many as the travel needs."""
    middle = camera.matrices(np.array([centre]), work)
    if width <= 0.0:
        return _Blur(middle)
    probes = camera.matrices(np.linspace(centre - width / 2.0, centre + width / 2.0, 5), work)
    points = probes @ _corner_points(work.out_w, work.out_h)
    density = math.sqrt(abs(float(np.linalg.det(middle[0][:, :2]))))
    legs = np.sqrt((np.diff(points, axis=0) ** 2).sum(axis=1)).sum(axis=0) / density
    # Distances are judged at full size, so a small preview is blurred like the real thing.
    travel = float(legs.max()) * (OUT_W / work.out_w)
    if travel < MIN_BLUR_PX:
        return _Blur(middle)
    straight = _straight_streak(probes[[0, -1]], points[-1] - points[0])
    if straight is not None:
        return replace(straight, long=travel > LONG_STREAK_PX)
    samples = max(3, math.ceil(travel / SAMPLE_PX))
    if samples <= MAX_SAMPLES:
        times = centre + width * ((np.arange(samples) + 0.5) / samples - 0.5)
        return _Blur(camera.matrices(times, work), long=travel > LONG_STREAK_PX)
    coarse = min(MAX_SAMPLES, math.ceil(math.sqrt(samples)))
    fine = min(MAX_SAMPLES, math.ceil(samples / coarse))
    step = width / coarse
    starts = np.asarray(centre - width / 2.0 + (np.arange(coarse) + 0.5) * step, np.float64)
    offsets = ((np.arange(fine) + 0.5) / fine - 0.5) * step
    around = _homogeneous(camera.matrices(centre + offsets, work))
    steps = around @ np.linalg.inv(_homogeneous(middle)[0])
    return _Blur(camera.matrices(starts, work), fine=steps[:, :2, :], long=True)


def _shutters(segment: TimelineSegmentPlan) -> tuple[float, float]:
    """Open share of a frame for (the content, the camera inside a join)."""
    own = max(segment.shutter, LEGACY_BLUR_SHUTTER if segment.motion_blur else 0.0)
    return own, max(own, JOIN_SHUTTER)


def _content_sweep(
    clock: SourceClock, stamps: FloatArray, t: float, base: int, width: float
) -> tuple[float, float] | None:
    """Source positions (in frames) between which the content moves while the shutter is open.

    None when that is about one frame or less: the frame carries its own natural blur, and slow
    motion must stay crisp.  Above that the sweep grows quickly but without a jump, so a speed
    ramp does not switch the blur on from one frame to the next.
    """
    if width <= 0.0 or len(stamps) < 2:
        return None
    ends = clock.source(np.array([t - width / 2.0, t + width / 2.0]))
    near = stamps[max(0, base - 2) : base + 3]
    span = float(ends[1] - ends[0]) / float(np.median(np.diff(near)))
    length = min(span - OWN_BLUR, 3.0 * (span - SWEEP_FROM))
    if length < 0.25:
        return None
    last = len(stamps) - 1.0
    start, stop = max(0.0, base - length / 2.0), min(last, base + length / 2.0)
    return (start, stop) if stop - start > 0.2 else None


def _sweep_sources(sweep: tuple[float, float]) -> tuple[int, ...]:
    """The real frames a sweep passes through, thinned out when playback is extremely fast."""
    first, last = math.floor(sweep[0]), math.ceil(sweep[1])
    count = min(SWEEP_KNOTS, last - first + 1)
    return tuple(int(i) for i in np.unique(np.rint(np.linspace(first, last, count))))


def pinned_frames(segment: TimelineSegmentPlan, times: FloatArray, fps: int) -> npt.NDArray[Any]:
    """Output frames that show a moment somebody placed on purpose: a hit or a sound anchor."""
    marks = [p.t for p in segment.punches]
    if segment.sound_anchor is not None:
        marks.append(segment.sound_anchor.t)
    pinned = np.zeros(len(times), dtype=bool)
    for mark in marks:
        pinned |= np.abs(times - mark) <= 0.5 / fps + 1e-9
    return pinned


def _base_frames(
    job: SegmentJob, times: FloatArray, stamps: FloatArray, clock: SourceClock
) -> IntArray:
    """Source frame per wanted time.  A time on the shot's frame grid always gets the frame the
    finished shot has there, also when a preview asks for a few times only."""
    grid = np.arange(job.frame_count, dtype=np.float64) / job.fps - clock.head_sec
    chosen = pick_frames(clock.source(grid), stamps, pinned_frames(job.segment, grid, job.fps))
    shown = clock.source(times)
    ideal = np.interp(shown, stamps, np.arange(len(stamps), dtype=np.float64))
    bases = np.rint(ideal).astype(np.int64)
    slot = np.rint((times + clock.head_sec) * job.fps).astype(np.int64)
    known = (slot >= 0) & (slot < len(grid))
    known &= np.abs(times - grid[np.clip(slot, 0, len(grid) - 1)]) < 1e-6
    bases[known] = chosen[slot[known]]
    return bases


def plan_shot(
    job: SegmentJob,
    times: FloatArray,
    info: SourceInfo,
    clock: SourceClock,
    out_w: int = OUT_W,
    out_h: int = OUT_H,
) -> ShotPlan:
    """Decide source frames, camera samples and the working picture for all output frames."""
    seg, fps = job.segment, job.fps
    duration = job.frame_count / fps - clock.head_sec
    camera = CameraPath(seg, duration, fps, job.asset.width, job.asset.height)
    bases = _base_frames(job, times, info.stamps, clock)
    own, joining = _shutters(seg)
    in_join = camera.in_join(times)
    widths = np.where(in_join, joining, own) / fps
    reach = np.concatenate([times + widths * k for k in (-0.5, -0.25, 0.0, 0.25, 0.5)])
    work = plan_work_window(camera, times, reach, out_w, out_h)
    gains = camera.exposure(times)
    frames: list[FramePlan] = []
    for t, base, width, gain in zip(times, bases, widths, gains, strict=True):
        blur = _camera_blur(camera, work, float(t), float(width))
        # A long camera streak hides everything else, so one source frame is enough there.
        sweep = None
        if not blur.long:
            sweep = _content_sweep(clock, info.stamps, float(t), int(base), own / fps)
        sources = (int(base),) if sweep is None else _sweep_sources(sweep)
        frames.append(FramePlan(sources, blur.matrices, float(gain), blur.fine, blur.streak, sweep))
    rest = camera.rest_matrix(work)
    if rest is not None:
        frames = _snap_rest(frames, rest, work)
    return ShotPlan(work, info.stamps, frames)


def _snap_rest(frames: list[FramePlan], rest: FloatArray, work: WorkWindow) -> list[FramePlan]:
    """Put a resting camera on whole pixels: an exact copy is sharper than any filter.

    Only frames that show exactly the resting frame are changed; the half pixel this can move
    them is far below what the join or punch next to them does.
    """
    if np.abs(rest[:, :2] - np.eye(2)).max() > 1.0 / work.out_h:
        return frames
    x = min(max(0, round(float(rest[0, 2]))), work.width - work.out_w)
    y = min(max(0, round(float(rest[1, 2]))), work.height - work.out_h)
    if x < 0 or y < 0:
        return frames
    locked = np.array([[1.0, 0.0, x], [0.0, 1.0, y]])
    return [
        replace(f, matrices=np.repeat(locked[None], len(f.matrices), axis=0))
        if np.abs(f.matrices - rest).max() < 1e-6
        else f
        for f in frames
    ]


# --- decoding --------------------------------------------------------------------------------


def colour_filters(
    job: SegmentJob, cache_dir: Path, ffmpeg_bin: str, width: int, height: int
) -> list[str]:
    """Filters from a decoded picture to graded full-range BT.709 ``bgr24`` of the given size."""
    from engine.motion.grade import graded_source_filters

    seg = job.segment
    return graded_source_filters(
        job.asset, job.tone, seg.exposure_ev, seg.match, job.look,
        cache_dir, ffmpeg_bin, width, height,
    )  # fmt: skip


def _select_expression(plan: ShotPlan, seek: float) -> str:
    """Pick the wanted frames by time: between the midpoints to their neighbours."""
    stamps, wanted = plan.stamps, plan.wanted
    spans: list[tuple[float, float]] = []
    for _, run in itertools.groupby(enumerate(wanted), key=lambda p: p[1] - p[0]):
        block = [i for _, i in run]
        a, b = block[0], block[-1]
        lo = (stamps[a - 1] + stamps[a]) / 2.0 if a > 0 else stamps[a] - 0.004
        hi = (stamps[b] + stamps[b + 1]) / 2.0 if b + 1 < len(stamps) else stamps[b] + 0.004
        spans.append((float(lo) - seek, float(hi) - seek))
    return "+".join(f"between(t,{lo:.5f},{hi:.5f})" for lo, hi in spans)


def finish_filters(look: str | None) -> list[str]:
    """The part of a look that needs neighbouring pixels; it runs on the finished picture."""
    from engine.motion.grade import look_finish_filters

    return list(look_finish_filters(look))


TURN_FILTERS = {0: [], 1: ["transpose=clock"], 2: ["hflip", "vflip"], 3: ["transpose=cclock"]}


def decode_command(
    job: SegmentJob,
    plan: ShotPlan,
    info: SourceInfo,
    cache_dir: Path,
    ffmpeg_bin: str,
    use_gpu: bool,
    preroll: float = 0.0,
) -> list[str]:
    """FFmpeg command that writes the wanted frames, scaled and graded, as raw bgr24 to stdout.

    On the GPU path the picture is decoded AND scaled on the card before it is copied back,
    which is about three times faster for 4K sources than copying full frames.
    """
    work, stamps, wanted = plan.work, plan.stamps, plan.wanted
    first, last = wanted[0], wanted[-1]
    before = float(stamps[first - 1]) if first > 0 else float(stamps[first]) - 0.008
    seek = max(0.0, (before + float(stamps[first])) / 2.0 - preroll)
    seek = info.safe_seek(seek, float(stamps[first]))
    length = float(stamps[last]) - seek + 0.1
    turns = info.quarter_turns
    chain = [f"select='{_select_expression(plan, seek)}'"]
    crop = f"crop={work.width}:{work.height}:{work.crop_x}:{work.crop_y}"
    cropped = (work.width, work.height) != (work.scaled_w, work.scaled_h)
    pre: list[str] = []
    if use_gpu:
        pre = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-noautorotate"]
        stored = (work.scaled_w, work.scaled_h)
        if turns % 2:
            stored = (work.scaled_h, work.scaled_w)
        # 4:4:4 keeps the colour detail a 4K source still has at the smaller size.
        full = "yuv444p16le" if job.asset.bit_depth > 8 else "yuv444p"
        chain.append(f"scale_cuda={stored[0]}:{stored[1]}:interp_algo=lanczos:format={full}")
        chain += ["hwdownload", f"format={full}", *TURN_FILTERS[turns]]
    elif cropped:
        chain.append(f"scale={work.scaled_w}:{work.scaled_h}:flags=lanczos+accurate_rnd")
    if cropped:
        chain.append(crop)
    chain += colour_filters(job, cache_dir, ffmpeg_bin, work.width, work.height)
    return [
        ffmpeg_bin, "-hide_banner", "-nostdin", "-loglevel", "error",
        "-threads", str(FFMPEG_THREADS), *pre,
        "-ss", f"{seek:.6f}", "-t", f"{length:.6f}", "-i", job.asset.source_path,
        "-map", "0:v:0", "-filter_threads", str(FFMPEG_THREADS), "-vf", ",".join(chain),
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]  # fmt: skip


class _Process:
    """An FFmpeg process whose messages go to a file, so a full pipe can never block it."""

    def __init__(self, cmd: list[str], *, reads_input: bool) -> None:
        self._log: IO[bytes] = tempfile.TemporaryFile()  # noqa: SIM115 - closed in close()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if reads_input else subprocess.DEVNULL,
            stdout=subprocess.DEVNULL if reads_input else subprocess.PIPE,
            stderr=self._log,
            bufsize=0,
            shell=False,
        )

    def message(self) -> str:
        self._log.seek(0)
        return self._log.read().decode("utf-8", "replace").strip()[-600:]

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        for pipe in (self.proc.stdin, self.proc.stdout):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()
        self.proc.wait()
        self._log.close()


class FrameReader:
    """Reads decoded frames on a thread of its own, a few ahead, and hands them out by index."""

    def __init__(self, cmd: list[str], wanted: list[int], width: int, height: int) -> None:
        self._shape = (height, width, 3)
        self._wanted = wanted
        self._queue: queue.Queue[tuple[int, Frame] | None] = queue.Queue(QUEUE_FRAMES)
        self._held: dict[int, Frame] = {}
        self._stop = threading.Event()
        self.busy_sec = 0.0
        self._process = _Process(cmd, reads_input=False)
        self._thread = threading.Thread(target=self._pump, name="motion-decode", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        stream = self._process.proc.stdout
        assert stream is not None
        for index in self._wanted:
            frame = np.empty(self._shape, dtype=np.uint8)
            view = memoryview(frame.reshape(-1))
            filled = 0
            begun = time.perf_counter()
            while filled < len(view):
                try:
                    got = stream.readinto(view[filled:])  # type: ignore[attr-defined]
                except (OSError, ValueError):
                    got = 0
                if not got:
                    self._put(None)
                    return
                filled += got
            self.busy_sec += time.perf_counter() - begun
            if not self._put((index, frame)):
                return
        self._put(None)

    def _put(self, item: tuple[int, Frame] | None) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def get(self, index: int, guard: _Guard) -> Frame:
        """The frame with this index; frames before it stay available until ``release``."""
        while index not in self._held:
            guard.check("decode")
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                raise StageError("decode", f"frame {index} missing. {self._process.message()}")
            self._held[item[0]] = item[1]
        return self._held[index]

    def release(self, before: int) -> None:
        for index in [i for i in self._held if i < before]:
            del self._held[index]

    def close(self) -> None:
        self._stop.set()
        self._process.close()
        self._thread.join(timeout=5.0)
        self._held.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# --- drawing ---------------------------------------------------------------------------------


def exposure_table(gain: float) -> Frame:
    """8-bit table that changes the light by ``gain``.

    More light runs into white softly, like an over-exposed photograph, and drags every colour
    with it; less light is a plain fade of the light itself.
    """
    light = (np.arange(256) / 255.0) ** 2.2
    lit = 1.0 - (1.0 - light) ** gain if gain > 1.0 else light * max(0.0, gain)
    return np.rint(np.clip(lit, 0.0, 1.0) ** (1.0 / 2.2) * 255.0).astype(np.uint8)


class FrameMaker:
    """Warps and blends.  Buffers are kept between frames because allocating them is not free."""

    def __init__(self, out_w: int, out_h: int) -> None:
        self._size = (out_w, out_h)
        self._sweeper = _Sweeper(out_w)
        self._warped: dict[tuple[int, int], Frame] = {}
        self._sums: dict[tuple[int, int], npt.NDArray[np.float32]] = {}
        self._roots: dict[tuple[int, int], npt.NDArray[np.float32]] = {}

    def make(self, plan: FramePlan, frames: Sequence[Frame]) -> Frame:
        """One finished output frame; ``frames`` matches ``plan.sources``."""
        frame = frames[0]
        if plan.sweep is not None and len(frames) > 1:
            frame = self._sweeper.sweep(plan.sources, frames, plan.sweep, plan.density)
        matrices = plan.matrices
        if plan.fine is not None or plan.streak is not None:
            picture = self._streak(plan, frame)
        else:
            frame = self._prefilter(frame, plan.density)
            smooth = cv2.INTER_CUBIC if len(matrices) == 1 else cv2.INTER_LINEAR
            picture = self._blend([frame] * len(matrices), matrices, self._size, smooth)
        if abs(plan.gain - 1.0) > 1e-3:
            picture = np.asarray(cv2.LUT(picture, exposure_table(plan.gain)), dtype=np.uint8)
        return picture

    @staticmethod
    def _prefilter(frame: Frame, density: float) -> Frame:
        """Take out detail that is finer than the output can show, so it cannot shimmer."""
        if density <= 1.05:
            return frame
        sigma = 0.5 * math.sqrt(density * density - 1.0)
        return np.asarray(cv2.GaussianBlur(frame, (0, 0), sigma), dtype=np.uint8)

    def _streak(self, plan: FramePlan, frame: Frame) -> Frame:
        """Camera streaks: blur one step in the source first, then lay the steps end to end.

        Ten steps of ten samples cost twenty warps but look like a hundred.  A straight slide
        needs one box filter and one warp.
        """
        matrices, fine, box, density = plan.matrices, plan.fine, plan.streak, plan.density
        long = fine is not None or (box is not None and max(box) > LONG_STREAK_PX * density)
        if not long:
            frame = self._prefilter(frame, density)
        elif density > 1.25:  # nothing sharp survives: work on a smaller picture
            size = (round(frame.shape[1] / density), round(frame.shape[0] / density))
            shrink = _scaling(size[0] / frame.shape[1], size[1] / frame.shape[0])
            frame = np.asarray(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), np.uint8)
            matrices = (shrink @ _homogeneous(matrices))[:, :2, :]
            if fine is not None:
                fine = (shrink @ _homogeneous(fine) @ np.linalg.inv(shrink))[:, :2, :]
            if box is not None:
                box = (round(box[0] / density) | 1, round(box[1] / density) | 1)
        if box is not None:
            sums = cv2.sqrBoxFilter(frame, cv2.CV_32F, box, borderType=cv2.BORDER_REFLECT)
            blurred = np.asarray(cv2.convertScaleAbs(cv2.sqrt(sums, dst=sums)), dtype=np.uint8)
            smooth = cv2.INTER_LINEAR if long else cv2.INTER_CUBIC
        else:
            assert fine is not None
            size = (frame.shape[1], frame.shape[0])
            blurred = self._blend([frame] * len(fine), fine, size, cv2.INTER_LINEAR)
            smooth = cv2.INTER_LINEAR
        return self._blend([blurred] * len(matrices), matrices, self._size, smooth)

    def _blend(
        self, frames: Sequence[Frame], matrices: FloatArray, size: tuple[int, int], flags: int
    ) -> Frame:
        if len(matrices) == 1:
            return self._warp(frames[0], matrices[0], size, flags, None)
        shape = (size[1], size[0], 3)
        if size not in self._sums:
            self._warped[size] = np.empty(shape, dtype=np.uint8)
            self._sums[size] = np.empty(shape, dtype=np.float32)
            self._roots[size] = np.empty(shape, dtype=np.float32)
        total = self._sums[size]
        total.fill(0.0)
        for frame, matrix in zip(frames, matrices, strict=True):
            cv2.accumulateSquare(self._warp(frame, matrix, size, flags, self._warped[size]), total)
        cv2.sqrt(total, dst=self._roots[size])
        mean = cv2.convertScaleAbs(self._roots[size], alpha=1.0 / math.sqrt(len(matrices)))
        return np.asarray(mean, dtype=np.uint8)

    @staticmethod
    def _warp(
        frame: Frame, matrix: FloatArray, size: tuple[int, int], flags: int, into: Frame | None
    ) -> Frame:
        copied = _whole_pixel_copy(frame, matrix, size)
        if copied is not None:
            return copied
        warped = cv2.warpAffine(
            frame, matrix, size, dst=into,
            flags=flags | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT,
        )  # fmt: skip
        return np.asarray(warped, dtype=np.uint8)


_NO_MAP: Flow = np.empty(0, dtype=np.float32)  # the first map already holds x and y


class _Sweeper:
    """Natural motion blur for fast playback, drawn along the movement in the picture.

    Two crisp frames laid over each other show two bats.  A real shutter would have seen the bat
    travel, so the movement between neighbouring frames is measured (dense optical flow on a
    small copy) and the picture is averaged at several points on the way.  Every end point is a
    real frame, and parts that do not move stay exactly as they were.
    """

    def __init__(self, out_w: int) -> None:
        self._out_w = out_w
        self._reduce = 0.0
        self._greys: dict[int, Frame] = {}
        self._flows: dict[tuple[int, int], tuple[Flow, Flow]] = {}

    def sweep(
        self,
        sources: tuple[int, ...],
        frames: Sequence[Frame],
        span: tuple[float, float],
        density: float,
    ) -> Frame:
        """The picture seen while the content moves through ``span`` (positions in frames)."""
        # The middle of the span is the frame the plan chose; it stays wherever nothing moves.
        base = frames[int(np.argmin(np.abs(np.array(sources) - (span[0] + span[1]) / 2.0)))]
        # One size for the whole shot: neighbouring output frames share the measured movement, and
        # a camera that zooms must not change what it was measured on.
        self._reduce = self._reduce or FLOW_WIDTH / self._out_w / density
        small = (
            max(32, round(base.shape[1] * self._reduce)),
            max(32, round(base.shape[0] * self._reduce)),
        )
        pairs = list(itertools.pairwise(range(len(sources))))
        flows = [
            self._measure((sources[i], sources[j]), frames[i], frames[j], small) for i, j in pairs
        ]
        speed = np.max([np.hypot(f[..., 0], f[..., 1]) for pair in flows for f in pair], axis=0)
        # Pixels of the full-size output, so a small preview is blurred like the real thing.
        full_size = OUT_W / (self._out_w * density * self._reduce)
        per_frame = speed * full_size
        area = _moving_area(per_frame, reach=float(speed.max()))
        if area is None:
            return base
        mask, (r0, r1, c0, c1) = area
        unit_x, unit_y = base.shape[1] / small[0], base.shape[0] / small[1]
        x0, x1 = round(c0 * unit_x), round(c1 * unit_x)
        y0, y1 = round(r0 * unit_y), round(r1 * unit_y)
        size = (x1 - x0, y1 - y0)

        def enlarge(small_map: Flow) -> Flow:
            part = np.ascontiguousarray(small_map[r0:r1, c0:c1])
            return np.asarray(cv2.resize(part, size, interpolation=cv2.INTER_LINEAR), np.float32)

        unit = np.array([unit_x, unit_y], dtype=np.float32)
        large = [(enlarge(ahead * unit), enlarge(back * unit)) for ahead, back in flows]
        share_shown = (span[1] - span[0]) / (sources[-1] - sources[0])
        longest = float(per_frame.max()) * len(pairs) * share_shown
        steps = min(MAX_SWEEP, max(MIN_SWEEP, math.ceil(longest / SWEEP_PX)))
        total = np.zeros((size[1], size[0], 3), dtype=np.float32)
        for k in range(steps):
            at = span[0] + (span[1] - span[0]) * (k + 0.5) / steps
            n = min(len(pairs) - 1, max(0, int(np.searchsorted(sources, at, side="right")) - 1))
            share = (at - sources[n]) / (sources[n + 1] - sources[n])
            ahead, back = large[n]
            leaving = _shifted(frames[n][y0:y1, x0:x1], ahead, -share)
            arriving = _shifted(frames[n + 1][y0:y1, x0:x1], back, share - 1.0)
            cv2.accumulateSquare(cv2.addWeighted(leaving, 1.0 - share, arriving, share, 0.0), total)
        swept = cv2.convertScaleAbs(cv2.sqrt(total, dst=total), alpha=1.0 / math.sqrt(steps))
        out = base.copy()
        weight = enlarge(mask)
        part = np.ascontiguousarray(out[y0:y1, x0:x1])
        out[y0:y1, x0:x1] = cv2.blendLinear(swept, part, weight, 1.0 - weight)
        return out

    def _grey(self, index: int, frame: Frame, small: tuple[int, int]) -> Frame:
        if index not in self._greys:
            tiny = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
            self._greys[index] = np.asarray(cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY), np.uint8)
            _forget_oldest(self._greys, 2 * SWEEP_KNOTS)
        return self._greys[index]

    def _measure(
        self, key: tuple[int, int], a: Frame, b: Frame, small: tuple[int, int]
    ) -> tuple[Flow, Flow]:
        """Movement from ``a`` to ``b`` and back, in pixels of the small picture."""
        if key not in self._flows:
            first, second = self._grey(key[0], a, small), self._grey(key[1], b, small)
            self._flows[key] = (_flow(first, second), _flow(second, first))
            _forget_oldest(self._flows, 2 * SWEEP_KNOTS)
        return self._flows[key]


def _forget_oldest(store: dict[Any, Any], keep: int) -> None:
    while len(store) > keep:
        del store[next(iter(store))]


def _flow(first: Frame, second: Frame) -> Flow:
    """Dense movement between two small grey pictures, smoothed and kept believable."""
    flow = np.zeros((*first.shape, 2), dtype=np.float32)
    cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST).calc(first, second, flow)
    size = np.maximum(1e-6, np.hypot(flow[..., 0], flow[..., 1]))
    flow *= np.minimum(1.0, FLOW_LIMIT * FLOW_WIDTH / size)[..., None]
    return np.asarray(cv2.GaussianBlur(flow, (0, 0), 1.5), dtype=np.float32)


def _moving_area(per_frame: Flow, reach: float) -> tuple[Flow, tuple[int, int, int, int]] | None:
    """How strongly to use the sweep at each pixel, and the rows and columns it needs.

    ``reach`` is the longest movement in pixels of the small picture: what moves covers and
    uncovers that much around it.
    """
    near = max(3, math.ceil(reach)) | 1
    spread = cv2.dilate(per_frame.astype(np.float32), np.ones((near, near), np.uint8))
    fast = np.asarray(cv2.GaussianBlur(spread, (0, 0), 2.0)) - FAST_PX
    u = np.clip(fast / FAST_PX, 0.0, 1.0)
    mask = (u * u * (3.0 - 2.0 * u)).astype(np.float32)
    rows, columns = np.flatnonzero(mask.max(axis=1)), np.flatnonzero(mask.max(axis=0))
    if len(rows) == 0:
        return None
    r0, r1 = max(0, int(rows[0]) - 2), min(mask.shape[0], int(rows[-1]) + 3)
    c0, c1 = max(0, int(columns[0]) - 2), min(mask.shape[1], int(columns[-1]) + 3)
    return mask, (r0, r1, c0, c1)


def _shifted(frame: Frame, flow: Flow, share: float) -> Frame:
    """The picture moved along ``flow`` by a share of it (backward lookup)."""
    moved = cv2.remap(
        frame, flow * np.float32(share), _NO_MAP,
        cv2.INTER_LINEAR | cv2.WARP_RELATIVE_MAP, borderMode=cv2.BORDER_REFLECT,
    )  # fmt: skip
    return np.asarray(moved, dtype=np.uint8)


def _scaling(x: float, y: float) -> FloatArray:
    """Pixel-index matrix of a resize by ``x``, ``y`` (pixel centres stay where they are)."""
    return np.array([[x, 0.0, (x - 1.0) / 2.0], [0.0, y, (y - 1.0) / 2.0], [0.0, 0.0, 1.0]])


def _whole_pixel_copy(frame: Frame, matrix: FloatArray, size: tuple[int, int]) -> Frame | None:
    """The part of ``frame`` a matrix without scale, roll or half pixels points at."""
    x, y = round(float(matrix[0, 2])), round(float(matrix[1, 2]))
    plain = np.array([[1.0, 0.0, x], [0.0, 1.0, y]])
    drift = np.abs(matrix - plain) @ np.array([size[0], size[1], 1.0])
    if drift.max() > 0.02 or x < 0 or y < 0:
        return None
    if y + size[1] > frame.shape[0] or x + size[0] > frame.shape[1]:
        return None
    return np.ascontiguousarray(frame[y : y + size[1], x : x + size[0]])


def _draw(
    plan: ShotPlan, reader: FrameReader, guard: _Guard, spent: dict[str, float]
) -> Iterator[Frame]:
    """All output frames in order.  A frame that repeats the one before is not drawn again."""
    maker = FrameMaker(plan.work.out_w, plan.work.out_h)
    previous: FramePlan | None = None
    picture: Frame | None = None
    for frame in plan.frames:
        guard.check("encode")
        begun = time.perf_counter()
        needed = [reader.get(i, guard) for i in frame.sources]
        spent["wait_decode"] += time.perf_counter() - begun
        begun = time.perf_counter()
        if picture is None or previous is None or not _same(previous, frame):
            picture = maker.make(frame, needed)
        spent["warp"] += time.perf_counter() - begun
        previous = frame
        reader.release(min(frame.sources))
        yield picture


def _same(a: FramePlan, b: FramePlan) -> bool:
    return (
        a.sources == b.sources
        and a.sweep == b.sweep
        and a.gain == b.gain
        and a.streak == b.streak
        and a.fine is None
        and a.matrices.shape == b.matrices.shape
        and np.array_equal(a.matrices, b.matrices)
    )


# --- sound -----------------------------------------------------------------------------------


def _run_audio(cmd: list[str], guard: _Guard) -> npt.NDArray[np.float32]:
    left = max(1.0, guard.deadline - time.monotonic())
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=left, shell=False)
    except subprocess.TimeoutExpired as exc:
        raise StageError("sound", "reading the clip's sound timed out") from exc
    if proc.returncode != 0:
        raise StageError("sound", proc.stderr.decode("utf-8", "replace").strip()[-600:])
    usable = len(proc.stdout) // 8 * 8
    return np.frombuffer(proc.stdout[:usable], dtype="<f4").reshape(-1, 2)


def shot_sound(
    job: SegmentJob, head_sec: float, ffmpeg_bin: str, guard: _Guard
) -> npt.NDArray[np.float32]:
    """Stereo 48 kHz sound of the shot, exactly as many samples as its picture lasts."""
    samples = round(job.frame_count * AUDIO_RATE / job.fps)
    out = np.zeros((samples, 2), dtype=np.float32)
    seg = job.segment
    if not job.asset.has_audio or seg.mute_audio:
        return out
    base = [ffmpeg_bin, "-hide_banner", "-nostdin", "-loglevel", "error"]
    tail = ["-ac", "2", "-ar", str(AUDIO_RATE), "-f", "f32le", "-"]
    if seg.sound_anchor is None:
        span = job.source_out - job.source_in + 0.4
        cmd = [
            *base, "-ss", f"{job.source_in:.4f}", "-t", f"{span:.4f}",
            "-i", job.asset.source_path,
            "-filter_complex", ";".join(_audio_filters(job)), "-map", "[aout]", *tail,
        ]  # fmt: skip
        heard = _run_audio(cmd, guard)[:samples]
        out[: len(heard)] = heard
        return out
    # Natural speed: source second ``begin`` is heard on the shot's first sample.
    anchor = seg.sound_anchor
    begin = anchor.source_sec - anchor.t - head_sec + seg.audio_advance_sec
    seek = max(0.0, begin - SOUND_PREROLL_SEC)
    length = begin + samples / AUDIO_RATE - seek + 0.1
    if length <= 0.0:
        return out
    cmd = [
        *base, "-ss", f"{seek:.6f}", "-t", f"{length:.6f}", "-i", job.asset.source_path,
        "-map", "0:a:0", "-af", f"aresample={AUDIO_RATE}:async=1:first_pts=0", *tail,
    ]  # fmt: skip
    heard = _run_audio(cmd, guard)
    skip = round((begin - seek) * AUDIO_RATE)
    put = max(0, -skip)
    piece = heard[max(0, skip) :][: max(0, samples - put)]
    out[put : put + len(piece)] = piece
    out *= 10.0 ** (seg.audio_gain_db / 20.0)
    fade = min(samples // 2, round(CLIP_FADE_SEC * AUDIO_RATE))
    ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)[:, None]
    out[:fade] *= ramp
    out[samples - fade :] *= ramp[::-1]
    return out


def _write_wav(path: Path, sound: npt.NDArray[np.float32]) -> None:
    pcm = np.rint(np.clip(sound, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(AUDIO_RATE)
        handle.writeframes(pcm.tobytes())


# --- encoding --------------------------------------------------------------------------------


TO_VIDEO = (
    "setparams=range=pc:colorspace=gbr:color_primaries=bt709:color_trc=bt709,"
    "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_inp,"
    "format=yuv420p"
)


def encode_command(
    job: SegmentJob, sound: Path, encoder: str, ffmpeg_bin: str, target: Path
) -> list[str]:
    """FFmpeg command that turns raw frames on stdin plus the sound into the intermediate."""
    return [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", f"{OUT_W}x{OUT_H}",
        "-framerate", str(job.fps), "-i", "pipe:0", "-i", str(sound),
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", ",".join([TO_VIDEO, *finish_filters(job.look), "setsar=1", "format=yuv420p"]),
        "-threads", str(FFMPEG_THREADS),
        *_intermediate_codec_args(encoder), *output_color_args(), str(target),
    ]  # fmt: skip


class FrameWriter:
    """Feeds the encoder on a thread of its own so drawing never waits for it."""

    def __init__(self, cmd: list[str]) -> None:
        self._queue: queue.Queue[Frame | None] = queue.Queue(QUEUE_FRAMES)
        self._failed = threading.Event()
        self.busy_sec = 0.0
        self._process = _Process(cmd, reads_input=True)
        self._thread = threading.Thread(target=self._pump, name="motion-encode", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        stream = self._process.proc.stdin
        assert stream is not None
        try:
            while (frame := self._queue.get()) is not None:
                begun = time.perf_counter()
                view = memoryview(frame.reshape(-1))
                while len(view):
                    view = view[stream.write(view) or 0 :]
                self.busy_sec += time.perf_counter() - begun
            stream.close()
        except (OSError, ValueError):
            self._failed.set()

    def _put(self, item: Frame | None, guard: _Guard) -> None:
        while True:
            guard.check("encode")
            if self._failed.is_set():
                raise StageError("encode", self._process.message() or "the encoder stopped")
            try:
                self._queue.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def write(self, frame: Frame, guard: _Guard) -> None:
        self._put(frame, guard)

    def finish(self, guard: _Guard) -> None:
        """Wait until the file is complete."""
        self._put(None, guard)
        while self._process.proc.poll() is None:
            guard.check("encode")
            time.sleep(0.01)
        if self._failed.is_set() or self._process.proc.returncode != 0:
            raise StageError("encode", self._process.message() or "the encoder failed")

    def close(self) -> None:
        self._process.close()
        self._failed.set()
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(None)
        self._thread.join(timeout=5.0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# --- entry points ----------------------------------------------------------------------------


@contextlib.contextmanager
def _cv_threads(count: int) -> Iterator[None]:
    before = cv2.getNumThreads()
    cv2.setNumThreads(count)
    try:
        yield
    finally:
        cv2.setNumThreads(before)


def _prepare(
    job: SegmentJob, times: FloatArray, ffmpeg_bin: str, out_w: int, out_h: int
) -> tuple[ShotPlan, SourceInfo]:
    clock = SourceClock(job)
    ends = np.array([0.0, job.frame_count / job.fps]) - clock.head_sec
    shown = clock.source(np.concatenate([times, ends]))
    info = probe_source(
        job.asset.source_path, float(shown.min()), float(shown.max()), _ffprobe_for(ffmpeg_bin)
    )
    return plan_shot(job, times, info, clock, out_w, out_h), info


def render_motion_segment(
    job: SegmentJob,
    cache_dir: Path,
    encoder: str,
    ffmpeg_bin: str,
    use_hwaccel: bool = True,
    cancel_check: CancelCheck | None = None,
) -> tuple[Path, bool]:
    """Render one motion shot to a cached near-lossless intermediate: (path, was_cache_hit).

    Raises ``RuntimeError`` when every attempt failed and ``RenderCancelled`` (a RuntimeError)
    when ``cancel_check`` says so.  No partial or temporary file is left behind either way.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"seg_{segment_cache_key(job)}.mkv"
    if out_path.exists() and out_path.stat().st_size > 1024:
        os.utime(out_path)  # mark as recently used so pruning keeps it
        return out_path, True
    begun = time.perf_counter()
    head = SourceClock(job).head_sec
    times = np.arange(job.frame_count, dtype=np.float64) / job.fps - head
    plan, info = _prepare(job, times, ffmpeg_bin, OUT_W, OUT_H)
    limit = max(240.0, 60.0 * job.output_duration + 120.0)
    tmp_video, tmp_sound = out_path.with_suffix(".tmp.mkv"), out_path.with_suffix(".tmp.wav")
    use_gpu = use_hwaccel and not info.mirrored
    preroll, failures = 0.0, []
    try:
        with _cv_threads(CV_THREADS):
            for _ in range(4):
                guard = _Guard(time.monotonic() + limit, cancel_check, limit)
                try:
                    if not tmp_sound.exists():
                        _write_wav(tmp_sound, shot_sound(job, head, ffmpeg_bin, guard))
                    decode = decode_command(
                        job, plan, info, cache_dir, ffmpeg_bin, use_gpu, preroll
                    )
                    encode = encode_command(job, tmp_sound, encoder, ffmpeg_bin, tmp_video)
                    spent = _render_once(plan, decode, encode, guard)
                except StageError as exc:
                    failures.append(f"{exc.stage}: {exc}")
                    logger.warning("Motion shot %d: %s", job.index, failures[-1])
                    if exc.stage == "decode" and use_gpu:
                        use_gpu = False
                    elif exc.stage == "decode" and preroll == 0.0:
                        preroll = 1.5  # some containers seek past frames they cannot decode
                    elif exc.stage == "encode" and encoder != "libx264":
                        encoder = "libx264"
                    else:
                        break
                    continue
                if tmp_video.exists() and tmp_video.stat().st_size > 1024:
                    tmp_video.replace(out_path)
                    spent["total"] = time.perf_counter() - begun
                    logger.info(
                        "Motion shot %d: %d frames in %s", job.index, job.frame_count,
                        ", ".join(f"{k} {v:.2f} s" for k, v in spent.items()),
                    )  # fmt: skip
                    return out_path, False
                failures.append("encode: no file was written")
                break
    finally:
        tmp_video.unlink(missing_ok=True)
        tmp_sound.unlink(missing_ok=True)
    raise RuntimeError(f"Segment {job.index} motion render failed: {' | '.join(failures)[-900:]}")


def _render_once(
    plan: ShotPlan, decode: list[str], encode: list[str], guard: _Guard
) -> dict[str, float]:
    """One attempt.  Returns where the time went; the stages overlap, so it does not add up."""
    spent = {"wait_decode": 0.0, "warp": 0.0, "wait_encode": 0.0}
    work = plan.work
    with (
        FrameReader(decode, plan.wanted, work.width, work.height) as reader,
        FrameWriter(encode) as writer,
    ):
        for picture in _draw(plan, reader, guard, spent):
            begun = time.perf_counter()
            writer.write(picture, guard)
            spent["wait_encode"] += time.perf_counter() - begun
        begun = time.perf_counter()
        writer.finish(guard)
        spent["wait_encode"] += time.perf_counter() - begun
        spent["decode_busy"] = reader.busy_sec
        spent["encode_busy"] = writer.busy_sec
    return spent


def preview_job(
    segment: TimelineSegmentPlan,
    asset: MediaAsset,
    fps: int,
    tone: ToneMapSettings,
    look: str | None = None,
) -> SegmentJob:
    """A job for one shot on its own, without a plan or neighbours."""
    return SegmentJob(
        index=0,
        segment=segment,
        asset=asset,
        source_in=segment.source_in,
        source_out=segment.source_out,
        pieces=build_speed_pieces(segment, segment.source_in, segment.source_out),
        freeze_sec=segment.freeze_at_end_sec,
        fps=fps,
        look=segment.color_grade_preset or look,
        tone=tone,
    )


def _finish_stills(frames: Frame, filters: list[str], ffmpeg_bin: str) -> Frame:
    """Run a look's neighbourhood filters over finished frames (most looks have none)."""
    if not filters:
        return frames
    size = f"{frames.shape[2]}x{frames.shape[1]}"
    back = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd"
    cmd = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-threads", str(FFMPEG_THREADS),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", size, "-framerate", "30",
        "-i", "pipe:0", "-vf", ",".join([TO_VIDEO, *filters, back, "format=bgr24"]),
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]  # fmt: skip
    proc = subprocess.run(cmd, input=frames.tobytes(), capture_output=True, timeout=300)
    if proc.returncode != 0 or len(proc.stdout) != frames.size:
        raise RuntimeError(f"Look filters failed: {proc.stderr.decode('utf-8', 'replace')[-300:]}")
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(frames.shape)


def render_frames(
    segment: TimelineSegmentPlan,
    asset: MediaAsset,
    fps: int,
    tone: ToneMapSettings,
    times: Sequence[float] | None = None,
    cache_dir: Path | None = None,
    ffmpeg_bin: str = "ffmpeg",
    look: str | None = None,
    width: int = OUT_W,
) -> Frame:
    """Finished frames of a shot as ``n x height x width x 3`` BGR, for previews and QC.

    ``times`` are seconds from the start of the shot in any order (``None``: every frame of the
    shot).  ``width`` makes smaller pictures of the same framing.  Nothing is written except the
    colour table the grade may keep in ``cache_dir``.
    """
    job = preview_job(segment, asset, fps, tone, look)
    if times is None:
        moments = np.arange(job.frame_count, dtype=np.float64) / fps
    else:
        moments = np.asarray(list(times), dtype=np.float64)
    height = _even(width * OUT_H / OUT_W)
    width = _even(width)
    out = np.zeros((len(moments), height, width, 3), dtype=np.uint8)
    if len(moments) == 0:
        return out
    order = np.argsort(moments, kind="stable")
    plan, info = _prepare(job, moments[order], ffmpeg_bin, width, height)
    limit = 120.0 + 5.0 * len(moments)
    failure = ""
    with tempfile.TemporaryDirectory() as scratch, _cv_threads(CV_THREADS):
        folder = cache_dir or Path(scratch)
        folder.mkdir(parents=True, exist_ok=True)
        for use_gpu, preroll in ((not info.mirrored, 0.0), (False, 0.0), (False, 1.5)):
            guard = _Guard(time.monotonic() + limit, None, limit)
            cmd = decode_command(job, plan, info, folder, ffmpeg_bin, use_gpu, preroll)
            spent = {"wait_decode": 0.0, "warp": 0.0}
            try:
                with FrameReader(cmd, plan.wanted, plan.work.width, plan.work.height) as reader:
                    for n, picture in enumerate(_draw(plan, reader, guard, spent)):
                        out[order[n]] = picture
                return _finish_stills(out, finish_filters(job.look), ffmpeg_bin)
            except StageError as exc:
                failure = str(exc)
    raise RuntimeError(f"Preview of {asset.filename} failed: {failure}")
