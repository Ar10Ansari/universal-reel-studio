"""Picture QC: judges the finished reel by looking at it, not at what the plan promised.

The file is decoded once.  Every frame leaves small readings behind (block changes, the movement of
the whole picture, a tiny colour picture), and every check works on those.  The plan says what
SHOULD be on screen; the picture says what is.  Where the two are compared (the right moment of the
right clip, the subject's place, the size of a title) the clip's proxy is put through the plan's own
camera and laid next to the finished frame.

Rules: a value that could not be measured fails with the reason and scores 0; a check that has
nothing to look at (no cues, no titles) says so and is left out of the overall score.  Limits were
set on real reels and on copies of them with one fault put in; each one says what it was set on.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import queue
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from app.models.media import MediaAsset
from app.models.motion import MotionTrack, velocity_offset
from app.models.plan import (
    EditDecisionPlan,
    GraphicOverlaySpec,
    TimelineSegmentPlan,
    TransitionType,
    speed_pieces,
)
from engine.creative_director.edit_style import EditStyle, style_for
from engine.motion.camera import CameraPath, WorkWindow

logger = logging.getLogger("reel_studio.picture_qc")

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Frame = NDArray[np.uint8]

# --- the measuring pass ---------------------------------------------------------------------------
THREADS = 2
WORK_W, WORK_H = 216, 384  # picture for motion and change: a fifth of 1080 x 1920
FINE_W, FINE_H = 540, 960  # size of the proxies, for comparing detail
TINY_W, TINY_H = 54, 96  # picture for colour, cuts and flashes
COLS, ROWS = 9, 16  # the blocks in which a picture is judged
PX = 1080.0 / WORK_W  # one working pixel in pixels of a 1080 wide picture
GRID_STEP = 12
SHARP_RATE = 4.0  # sharpness looks per second
QUEUE_FRAMES = 4
_DECODE_TIMEOUT_SEC = 300


class PictureError(RuntimeError):
    """The file could not be read well enough to judge it."""


@dataclass(frozen=True)
class Film:
    """Everything the checks need from the picture, measured in one pass over the file.

    ``n`` frames; block arrays are ``n x 16 x 9``.  Distances are pixels of a 1080 wide picture.
    """

    fps: float
    width: int
    height: int
    tiny: Frame  # n x 96 x 54 x 3, Y U V as stored in the file (video range)
    change: NDArray[np.float32]  # mean absolute change of each block from the frame before
    high: NDArray[np.float32]  # share of each block at white
    low: NDArray[np.float32]  # share of each block at black
    move: NDArray[np.float32]  # n x 4: x, y, log zoom, roll of the whole picture since last frame
    trust: NDArray[np.float32]  # share of the picture that follows that movement
    action: NDArray[np.float32]  # movement of each block beyond it
    sharp_at: NDArray[np.int64]  # frames at which sharpness was read
    sharp: NDArray[np.float32]  # k x 16 x 9
    kept: dict[int, Frame]  # working pictures (luma) of the frames that were asked for
    fine: dict[int, Frame]  # the same frames at proxy size

    @property
    def frames(self) -> int:
        return len(self.tiny)

    @property
    def duration(self) -> float:
        return self.frames / self.fps


def _ffprobe(ffmpeg_bin: str) -> str:
    path = Path(ffmpeg_bin)
    return str(path.with_name(path.name.replace("ffmpeg", "ffprobe")))


def _probe_size(video_path: Path, ffmpeg_bin: str) -> tuple[int, int]:
    cmd = [
        _ffprobe(ffmpeg_bin), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", str(video_path),
    ]  # fmt: skip
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=60, check=True).stdout
        stream = json.loads(out)["streams"][0]
        return int(stream["width"]), int(stream["height"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
        raise PictureError(f"No readable video stream in {video_path.name}: {exc}") from exc


def _decode(
    video_path: Path, size: tuple[int, int], fps: float, ffmpeg_bin: str, hwaccel: bool
) -> Iterator[Frame]:
    """Frames as planar 4:2:0 at an even rate, read ahead by a thread so decoding never waits."""
    width, height = size
    cmd = [
        ffmpeg_bin, "-v", "error", "-nostdin", "-threads", str(THREADS),
        *(["-hwaccel", "auto"] if hwaccel else []), "-i", str(video_path), "-map", "0:v:0",
        "-an", "-fps_mode", "cfr", "-r", f"{fps:g}", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-",
    ]  # fmt: skip
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    rows, length = height * 3 // 2, width * height * 3 // 2
    ready: queue.Queue[Frame | None] = queue.Queue(QUEUE_FRAMES)
    stop = threading.Event()

    def put(item: Frame | None) -> bool:
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def read() -> None:
        assert process.stdout is not None
        while not stop.is_set():
            data = process.stdout.read(length)
            if len(data) < length:
                break
            if not put(np.frombuffer(data, dtype=np.uint8).reshape(rows, width)):
                return
        put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while (frame := ready.get(timeout=_DECODE_TIMEOUT_SEC)) is not None:
            yield frame
    except queue.Empty as exc:
        raise PictureError(f"{video_path.name}: decoding stopped answering") from exc
    finally:
        stop.set()
        process.kill()
        process.wait()
        reader.join(timeout=5)
        if process.stdout is not None:
            process.stdout.close()


def _blocks(plane: NDArray[np.generic]) -> NDArray[np.float32]:
    """Mean of each of the 16 x 9 blocks."""
    small = cv2.resize(plane.astype(np.float32), (COLS, ROWS), interpolation=cv2.INTER_AREA)
    return np.asarray(small, dtype=np.float32)


class _MotionReader:
    """Movement between two working pictures: the whole picture's, and what is left of it."""

    def __init__(self) -> None:
        self._flow = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        ys, xs = np.mgrid[GRID_STEP // 2 : WORK_H : GRID_STEP, GRID_STEP // 2 : WORK_W : GRID_STEP]
        self._ys, self._xs = ys, xs
        x = (xs.ravel() - WORK_W / 2.0).astype(np.float64)
        y = (ys.ravel() - WORK_H / 2.0).astype(np.float64)
        one, zero = np.ones_like(x), np.zeros_like(x)
        # u = tx + s*x - r*y,  v = ty + r*x + s*y
        self._u = np.stack([one, zero, x, -y], axis=1)
        self._v = np.stack([zero, one, y, x], axis=1)

    def read(self, before: Frame, after: Frame) -> tuple[FloatArray, float, NDArray[np.float32]]:
        """(x, y, log zoom, roll), share of the picture that agrees, leftover per block."""
        flow = self._flow.calc(before, after, np.zeros((WORK_H, WORK_W, 2), np.float32))
        picked = flow[self._ys, self._xs].reshape(-1, 2).astype(np.float64)
        u, v = picked[:, 0], picked[:, 1]
        p = np.array([np.median(u), np.median(v), 0.0, 0.0])
        off = np.hypot(u - p[0], v - p[1])
        for _ in range(5):
            scale = max(0.15, 1.5 * float(np.median(off)))
            weight = 1.0 / (1.0 + (off / scale) ** 2) ** 2
            wu, wv = self._u * weight[:, None], self._v * weight[:, None]
            left = wu.T @ self._u + wv.T @ self._v + np.eye(4) * 1e-6
            p = np.linalg.solve(left, wu.T @ u + wv.T @ v)
            off = np.hypot(u - self._u @ p, v - self._v @ p)
        agree = float(np.mean(off < max(0.5, 0.12 * float(np.hypot(p[0], p[1])))))
        leftover = _blocks(off.reshape(self._xs.shape)) * PX
        return np.array([p[0] * PX, p[1] * PX, p[2], p[3]]), agree, leftover


def _shrink(plane: Frame, width: int, height: int) -> Frame:
    small = cv2.resize(plane, (width, height), interpolation=cv2.INTER_AREA)
    return np.asarray(small, dtype=np.uint8)


def _detail(luma: Frame) -> NDArray[np.float32]:
    """Finest detail of each block against the next coarser one, 0..about 1.

    A real edge from a sharp lens has both; an enlarged or defocused picture has only the coarse
    one.  Being a ratio, it does not depend on how much is going on in the shot.
    """
    soft = cv2.blur(luma, (3, 3))
    fine, coarse = cv2.absdiff(luma, soft), cv2.absdiff(soft, cv2.blur(luma, (9, 9)))
    return np.asarray(_blocks(fine) / (_blocks(coarse) + 1.5), dtype=np.float32)


def measure_film(
    video_path: Path,
    fps: float,
    ffmpeg_bin: str = "ffmpeg",
    keep: Iterable[int] = (),
    hwaccel: bool = True,
) -> Film:
    """Read the file once, keeping only small pictures and block readings."""
    wanted = set(keep)
    kept: dict[int, Frame] = {}
    fine: dict[int, Frame] = {}
    size = _probe_size(video_path, ffmpeg_bin)
    width, height = size
    motion = _MotionReader()
    tiny: list[Frame] = []
    change: list[NDArray[np.float32]] = []
    high: list[NDArray[np.float32]] = []
    low: list[NDArray[np.float32]] = []
    move: list[FloatArray] = []
    trust: list[float] = []
    action: list[NDArray[np.float32]] = []
    sharp_at: list[int] = []
    sharp: list[NDArray[np.float32]] = []
    step = max(1, round(fps / SHARP_RATE))
    before: Frame | None = None
    for i, frame in enumerate(_decode(video_path, size, fps, ffmpeg_bin, hwaccel)):
        luma = frame[:height]
        chroma = frame[height:].reshape(2, height // 2, width // 2)
        work = _shrink(luma, WORK_W, WORK_H)
        tiny.append(np.dstack([
            _shrink(plane, TINY_W, TINY_H) for plane in (work, chroma[0], chroma[1])
        ]))  # fmt: skip
        high.append(_blocks(work >= 232))
        low.append(_blocks(work <= 20))
        if before is None:
            change.append(np.zeros((ROWS, COLS), np.float32))
            move.append(np.zeros(4))
            trust.append(1.0)
            action.append(np.zeros((ROWS, COLS), np.float32))
        else:
            change.append(_blocks(cv2.absdiff(work, before)))
            moved, agree, leftover = motion.read(before, work)
            move.append(moved)
            trust.append(agree)
            action.append(leftover)
        if i % step == step // 2:
            sharp_at.append(i)
            sharp.append(_detail(luma))
        if i in wanted:
            kept[i] = work
            fine[i] = _shrink(luma, FINE_W, FINE_H)
        before = work
    if len(tiny) < 2:
        if hwaccel:  # a graphics driver that fails must not fail the reel
            return measure_film(video_path, fps, ffmpeg_bin, wanted, hwaccel=False)
        raise PictureError(f"{video_path.name} holds no decodable pictures")
    f32 = np.float32
    return Film(
        fps=fps, width=width, height=height, tiny=np.stack(tiny),
        change=np.stack(change).astype(f32), high=np.stack(high).astype(f32),
        low=np.stack(low).astype(f32), move=np.stack(move).astype(f32),
        trust=np.array(trust, f32), action=np.stack(action).astype(f32),
        sharp_at=np.array(sharp_at, np.int64),
        sharp=np.stack(sharp).astype(f32) if sharp else np.zeros((0, ROWS, COLS), f32),
        kept=kept, fine=fine,
    )  # fmt: skip


# --- the report -----------------------------------------------------------------------------------

Status = Literal["measured", "unmeasured", "not_applicable"]


class PictureCheck(BaseModel):
    """One question about the finished picture or sound, with its answer and the evidence."""

    name: str
    label: str
    status: Status = "measured"
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    severity: Literal["error", "warning"] = "warning"
    weight: float = Field(default=1.0, ge=0.0)
    measured: dict[str, float | int | str | bool | None] = Field(default_factory=dict)
    detail: str
    shots: list[int] = Field(default_factory=list, description="Offending shots, counted from 0")
    times: list[float] = Field(default_factory=list, description="Offending reel seconds")


class ShotReading(BaseModel):
    """What one shot looks like in the finished file.  None = could not be measured."""

    index: int
    asset_id: str
    role: str = ""
    start_sec: float
    end_sec: float
    join_in: str = ""
    speed_min: float = 1.0
    speed_max: float = 1.0
    lightness: float | None = Field(default=None, description="Mean L* 0..100")
    black_point: float | None = None
    white_point: float | None = None
    warmth: float | None = Field(default=None, description="Mean b*: + yellow, - blue")
    redness: float | None = Field(default=None, description="Mean a*: + red, - green")
    colourfulness: float | None = Field(default=None, description="Mean chroma")
    white_share: float | None = None
    black_share: float | None = None
    render_light: float | None = Field(
        default=None, description="L* the edit added to the clip (finished frame against proxy)"
    )
    tint_green_red: float | None = Field(
        default=None, description="a* the edit added to the clip: + redder, - greener"
    )
    tint_blue_yellow: float | None = Field(
        default=None, description="b* the edit added to the clip: + yellower, - bluer"
    )
    detail: float | None = Field(default=None, description="Finest detail against the reel's 1.0")
    crispness: float | None = Field(
        default=None, description="Fine detail against the clip's own proxy; under 0.9 the edit "
        "has softened it",
    )  # fmt: skip
    enlarged: float | None = Field(default=None, description="Output pixels per source pixel")
    motion: float | None = Field(default=None, description="Movement in the picture, px per frame")
    jitter: float | None = Field(default=None, description="Shaking of the frame, px per frame")
    repeated: float | None = Field(default=None, description="Share of repeated frames")
    subject_known: float | None = Field(default=None, description="Share of time it is tracked")
    subject_height: float | None = Field(default=None, description="Of the frame height")
    subject_inside: float | None = Field(default=None, description="Visible share of the subject")
    head_inside: float | None = None
    match: float | None = Field(default=None, description="Likeness to the planned picture 0..1")


class ReelLook(BaseModel):
    """The reel as a whole in the terms of a reference profile, so the two can be compared.

    Same definitions as the ``reference_style/1`` analyser: hue families are the share of the
    picture with chroma over 12, the change is the mean of the strongest colour channel.
    """

    picture_change: float = Field(description="Usual change from frame to frame, 0..255")
    lightness: list[float] = Field(description="L* percentiles 2, 25, 50, 75, 98")
    chroma: float = Field(description="Median chroma")
    share_by_hue: dict[str, float] = Field(default_factory=dict)


class PictureReport(BaseModel):
    """The finished reel as a viewer meets it: checks, readings per shot and one overall score."""

    video_path: str
    fps: float
    duration_sec: float
    style: str = ""
    passed: bool = Field(description="No check of severity 'error' failed")
    overall_score: float = Field(ge=0.0, le=1.0)
    checks: list[PictureCheck] = Field(default_factory=list)
    shots: list[ShotReading] = Field(default_factory=list)
    look: ReelLook | None = None
    took_sec: float = 0.0

    def check(self, name: str) -> PictureCheck | None:
        return next((c for c in self.checks if c.name == name), None)

    @property
    def failed(self) -> list[PictureCheck]:
        return [c for c in self.checks if not c.passed]

    def lines(self) -> list[str]:
        """The report as plain text, worst first."""
        order = sorted(self.checks, key=lambda c: (c.passed, c.severity != "error", c.score))
        mark = {
            "measured": "", "unmeasured": " (not measured)",
            "not_applicable": " (nothing to check)",
        }  # fmt: skip
        return [
            f"{'ok  ' if c.passed else 'FAIL'} {c.score:4.2f}  "
            f"{c.label}{mark[c.status]}: {c.detail}"
            for c in order
        ]


@dataclass(frozen=True)
class TextBox:
    """Where type is on screen: reel seconds and a box in pixels of the 1080 x 1920 picture."""

    start_sec: float
    end_sec: float
    x: float
    y: float
    width: float
    height: float
    name: str = "text"


# --- the plan on the frames of the file -----------------------------------------------------------

VIEW_RATE = 10.0  # looks per second when the subject is followed
MIN_TRUST = 0.3  # a subject box below this is a guess
HEAD_ROOM, FOOT_ROOM, SIDE_ROOM = 0.08, 0.07, 0.08  # boxes sit tight: hair and shoes stick out
HEAD_SHARE = 0.26  # upper part of the subject that must not be cut or covered
ACTIVE_ROLES = frozenset({"action", "hero", "hook"})
CLOSE_ROLES = frozenset({"detail"})  # hands and gear: a head outside the frame is the idea
SOFT_JOINS = frozenset(TransitionType) - {TransitionType.HARD_CUT}


def source_seconds(segment: TimelineSegmentPlan, t: FloatArray) -> FloatArray:
    """Second of the clip that is shown at each second ``t`` of the shot (a freeze holds)."""
    at = np.clip(t, 0.0, max(0.0, segment.output_duration_sec - segment.freeze_at_end_sec))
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


@dataclass(frozen=True)
class _Shot:
    index: int
    segment: TimelineSegmentPlan
    first: int
    last: int  # one past its last frame
    fps: float
    asset: MediaAsset | None
    track: MotionTrack | None

    @property
    def frames(self) -> int:
        return self.last - self.first

    @property
    def start(self) -> float:
        return self.first / self.fps

    @property
    def end(self) -> float:
        return self.last / self.fps

    @property
    def clock(self) -> FloatArray:
        """Shot time of each of its frames."""
        return np.arange(self.frames) / self.fps

    @property
    def speeds(self) -> FloatArray:
        """Playback speed at each frame."""
        if self.frames < 2:
            return np.ones(self.frames)
        shown = source_seconds(self.segment, self.clock)
        return np.asarray(np.gradient(shown, self.clock), dtype=np.float64)

    def camera(self) -> CameraPath | None:
        a = self.asset
        if a is None or a.width <= 0 or a.height <= 0:
            return None
        sec = self.segment.output_duration_sec
        return CameraPath(self.segment, sec, max(1, round(self.fps)), a.width, a.height)


def _lay_shots(
    plan: EditDecisionPlan, cut_times: Sequence[float], frames: int, fps: float,
    assets: Mapping[str, MediaAsset], tracks: Mapping[str, MotionTrack],
) -> list[_Shot]:  # fmt: skip
    """The shots on the frames of the file.  ``cut_times`` may or may not hold the 0.0 start."""
    segments = plan.timeline_segments
    cuts = sorted(round(t * fps) for t in cut_times if t * fps > 0.5)
    if len(cuts) != len(segments) - 1:
        elapsed = itertools.accumulate(s.output_duration_sec for s in segments[:-1])
        if cuts:
            logger.warning("%d cut times for %d shots: using the plan's", len(cuts), len(segments))
        cuts = [round(t * fps) for t in elapsed]
    planned_end = cuts[-1] if cuts else 0
    planned_end += round(segments[-1].output_duration_sec * fps)
    marks = [0, *cuts, max(frames, planned_end)]
    return [
        _Shot(i, seg, min(a, frames), min(b, frames), fps, assets.get(seg.asset_id),
              tracks.get(seg.asset_id))
        for i, (seg, a, b) in enumerate(zip(segments, marks[:-1], marks[1:], strict=True))
    ]  # fmt: skip


@dataclass(frozen=True)
class _Busy:
    """Frames on which the edit itself does something the checks must allow for."""

    joined: BoolArray  # a move across a cut is running
    lit: BoolArray  # a planned flash or dip changes the light
    hit: BoolArray  # a punch or shake is running
    held: BoolArray  # a planned freeze

    @property
    def any(self) -> BoolArray:
        return np.asarray(self.joined | self.lit | self.hit | self.held)


def _busy(shots: Sequence[_Shot], frames: int) -> _Busy:
    joined, lit, hit, held = (np.zeros(frames, dtype=bool) for _ in range(4))

    def mark(row: BoolArray, a: float, b: float) -> None:
        row[max(0, math.floor(a)) : max(0, math.ceil(b))] = True

    for shot in shots:
        seg, fps, first, last = shot.segment, shot.fps, shot.first, shot.last
        for half, a, b in (
            (seg.join_in, first, first + (seg.join_in.sec * fps if seg.join_in else 0)),
            (seg.join_out, last - (seg.join_out.sec * fps if seg.join_out else 0), last),
        ):
            if half is not None:
                mark(lit if half.kind in ("flash", "dip") else joined, a, b)
        if seg.transition_in in SOFT_JOINS and shot.index > 0:
            half_sec = seg.transition_duration_sec / 2.0 * fps + 1
            mark(joined, first - half_sec, first + half_sec)
            if seg.transition_in in (TransitionType.FLASH_CUT, TransitionType.DIP_TO_BLACK):
                mark(lit, first - half_sec, first + half_sec)
        for punch in seg.punches:
            at = first + punch.t * fps
            settle = max(punch.decay_sec, punch.shake_decay_sec if punch.shake_px else 0.0)
            mark(hit, at - 1, at + settle * fps + 1)
            if punch.flash > 0.0:
                mark(lit, at - 1, at + 0.2 * fps)
        if seg.freeze_at_end_sec > 0.0:
            mark(held, last - seg.freeze_at_end_sec * fps - 1, last)
    return _Busy(joined, lit, hit, held)


# --- the planned picture: the proxy through the plan's own camera ---------------------------------


@dataclass(frozen=True)
class _PlannedPicture:
    """One proxy frame seen through the planned window."""

    proxy: Frame
    window: NDArray[np.float64]  # working-size output pixels -> proxy pixels
    colours: Frame  # the proxy frame in colour, blue green red

    def at(self, width: int, height: int) -> NDArray[np.float32]:
        """The planned picture at this size."""
        step = WORK_W / width
        shift = (step - 1.0) / 2.0  # pixel centres
        matrix = self.window @ np.array([[step, 0.0, shift], [0.0, step, shift], [0.0, 0.0, 1.0]])
        seen = cv2.warpAffine(
            self.proxy, matrix, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )  # fmt: skip
        return np.asarray(seen, dtype=np.float32)

    def small(self) -> NDArray[np.float32]:
        """The planned picture at working size."""
        soft = cv2.GaussianBlur(self.proxy, (0, 0), 1.0)  # against aliasing
        return replace(self, proxy=np.asarray(soft, dtype=np.uint8)).at(WORK_W, WORK_H)

    def lab(self) -> NDArray[np.float32]:
        """The planned picture at the tiny size, as CIE Lab."""
        step = WORK_W / TINY_W
        matrix = self.window @ np.array([[step, 0.0, 1.5], [0.0, step, 1.5], [0.0, 0.0, 1.0]])
        seen = cv2.warpAffine(
            cv2.blur(self.colours, (9, 9)), matrix, (TINY_W, TINY_H),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101,
        )  # fmt: skip
        return np.asarray(
            cv2.cvtColor(seen.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB), dtype=np.float32
        )


class _PlannedPictures:
    """What a frame should show: the clip's proxy at the planned moment in the planned window."""

    def __init__(self) -> None:
        self._open: dict[str, cv2.VideoCapture | None] = {}

    def _capture(self, asset: MediaAsset) -> cv2.VideoCapture | None:
        if asset.asset_id not in self._open:
            path = asset.proxy_path or ""
            capture = cv2.VideoCapture(path) if path and Path(path).is_file() else None
            self._open[asset.asset_id] = capture if capture and capture.isOpened() else None
        return self._open[asset.asset_id]

    def close(self) -> None:
        for capture in self._open.values():
            if capture is not None:
                capture.release()

    def around(self, shot: _Shot, t: float) -> list[_PlannedPicture]:
        """The planned picture at shot time ``t`` and its neighbours one proxy frame away."""
        camera = shot.camera()
        if shot.asset is None or camera is None:
            return []
        capture = self._capture(shot.asset)
        if capture is None:
            return []
        rate = capture.get(cv2.CAP_PROP_FPS) or 30.0
        at = float(source_seconds(shot.segment, np.array([t]))[0])
        _go_to(capture, max(0, round(at * rate) - 1))
        out: list[_PlannedPicture] = []
        for _ in range(3):
            ok, picture = capture.read()
            if not ok or picture is None:
                break
            grey = np.asarray(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
            h, w = grey.shape
            work = WorkWindow(
                shot.asset.width, shot.asset.height, w, h, 0, 0, w, h, WORK_W, WORK_H
            )
            window = np.asarray(camera.matrices(np.array([t]), work)[0], dtype=np.float64)
            out.append(_PlannedPicture(grey, window, np.asarray(picture, dtype=np.uint8)))
        return out


def _go_to(capture: cv2.VideoCapture, frame: int) -> None:
    """Move to a frame.  Short ways forward are read through: proxies have few key frames, so a
    seek decodes from far back every time."""
    ahead = frame - int(capture.get(cv2.CAP_PROP_POS_FRAMES))
    if 0 <= ahead <= 150:
        for _ in range(ahead):
            capture.grab()
    else:
        capture.set(cv2.CAP_PROP_POS_FRAMES, float(frame))


def _likeness(a: NDArray[Any], b: NDArray[Any], use: BoolArray) -> float:
    """Correlation of two pictures after a blur, -1..1; brightness and contrast do not count."""
    x = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 2.5)[use]
    y = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 2.5)[use]
    x, y = x - x.mean(), y - y.mean()
    size = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum()) / size if size > 1e-6 else 0.0


# --- everything the checks share ------------------------------------------------------------------


def _to_lab(tiny: Frame) -> NDArray[np.float32]:
    """The tiny pictures as CIE Lab (BT.709 video levels in)."""
    y = (tiny[..., 0].astype(np.float32) - 16.0) / 219.0
    cb = (tiny[..., 1].astype(np.float32) - 128.0) / 224.0
    cr = (tiny[..., 2].astype(np.float32) - 128.0) / 224.0
    rgb = np.stack([y + 1.5748 * cr, y - 0.1873 * cb - 0.4681 * cr, y + 1.8556 * cb], axis=-1)
    flat = np.clip(rgb, 0.0, 1.0).reshape(-1, TINY_W, 3).astype(np.float32)
    return np.asarray(cv2.cvtColor(flat, cv2.COLOR_RGB2LAB).reshape(rgb.shape), np.float32)


@dataclass(frozen=True)
class _SceneChange:
    """How strongly each frame looks like the first one of another scene."""

    score: FloatArray  # 0..1: share of the picture that changed and stayed changed
    jump: FloatArray  # change against the frames around it


def _scene_change(film: Film, lab: NDArray[np.float32]) -> _SceneChange:
    """A cut replaces the scenery everywhere at once and it stays replaced.

    A subject that moves does not replace the background, and a flash is gone a moment later.
    """
    n = film.frames
    grid = lab.reshape(n, ROWS, TINY_H // ROWS, COLS, TINY_W // COLS, 3).mean(axis=(2, 4))
    level = np.clip((lab - (0.0, -90.0, -110.0)) / (100.0, 180.0, 200.0), 0.0, 0.999)
    code = (level * (6, 8, 8)).astype(np.int32) @ np.array([64, 8, 1])
    offsets = np.arange(n)[:, None] * 384 + code.reshape(n, -1)
    hist = np.bincount(offsets.ravel(), minlength=n * 384).reshape(n, 384) / (TINY_W * TINY_H)

    def replaced(a: NDArray[np.int64], b: NDArray[np.int64]) -> FloatArray:
        share = (np.linalg.norm(grid[a] - grid[b], axis=-1) > 14.0).mean(axis=(1, 2))
        colour = 0.5 * np.abs(hist[a] - hist[b]).sum(axis=1)
        return np.asarray(0.6 * share + 0.4 * colour, dtype=np.float64)

    i = np.arange(n)
    stay = max(3, round(0.25 * film.fps))
    before, two = np.maximum(i - 1, 0), np.maximum(i - 2, 0)
    after, later = np.minimum(i + 2, n - 1), np.minimum(i + stay, n - 1)
    pairs = ((before, i), (two, i), (before, after), (before, later))
    score = np.asarray(np.min([replaced(a, b) for a, b in pairs], axis=0), dtype=np.float64)
    score[0] = 0.0
    changed = np.median(film.change.reshape(n, -1), axis=1).astype(np.float64)
    pad = np.pad(changed, 6, mode="edge")
    around = np.lib.stride_tricks.sliding_window_view(pad, 13)
    rest = np.median(np.delete(around, 6, axis=1), axis=1)
    return _SceneChange(score=score, jump=changed / (rest + 1.0))


@dataclass(frozen=True)
class _SubjectView:
    """Where the subject is in the finished frame, looked up a few times per second."""

    t: FloatArray  # shot seconds
    known: BoolArray
    left: FloatArray  # shares of the output frame; may lie outside 0..1
    top: FloatArray
    right: FloatArray
    bottom: FloatArray
    head_filmed: BoolArray  # the clip itself has the whole head

    @property
    def height(self) -> FloatArray:
        return np.asarray(self.bottom - self.top, dtype=np.float64)

    @property
    def head_line(self) -> FloatArray:
        return np.asarray(self.top + HEAD_SHARE * self.height, dtype=np.float64)

    def inside(self, bottom: FloatArray | None = None) -> FloatArray:
        """Share of the subject (or of its part above ``bottom``) that is in the frame."""
        low = self.bottom if bottom is None else bottom
        seen_w = np.minimum(self.right, 1.0) - np.maximum(self.left, 0.0)
        seen_h = np.minimum(low, 1.0) - np.maximum(self.top, 0.0)
        area = np.maximum(1e-6, (self.right - self.left) * (low - self.top))
        seen = np.maximum(0.0, seen_w) * np.maximum(0.0, seen_h)
        return np.asarray(seen / area, dtype=np.float64)


def _subject_view(shot: _Shot, busy: _Busy) -> _SubjectView | None:
    """The track's box through the clip's timing and the plan's camera, outside of moves."""
    track, camera = shot.track, shot.camera()
    if track is None or track.samples < 3 or camera is None or shot.frames < 2:
        return None
    step = max(1, round(shot.fps / VIEW_RATE))
    picked = np.arange(step // 2, shot.frames, step)
    calm = ~(busy.joined | busy.hit)[shot.first + picked]
    picked = picked[calm] if calm.any() else picked
    t = picked / shot.fps
    source = source_seconds(shot.segment, t)
    clock = np.arange(track.samples) / track.rate

    def read(name: str) -> FloatArray:
        return np.interp(source, clock, np.asarray(getattr(track, name), dtype=np.float64))

    w, h = read("w"), read("h")
    left, right = read("cx") - w * (0.5 + SIDE_ROOM), read("cx") + w * (0.5 + SIDE_ROOM)
    top, bottom = read("cy") - h * (0.5 + HEAD_ROOM), read("cy") + h * (0.5 + FOOT_ROOM)
    sw, sh = camera.source_w, camera.source_h
    matrices = camera.matrices(t, WorkWindow.full(sw, sh, WORK_W, WORK_H))
    corners = np.empty((len(t), 4, 2))
    for i, matrix in enumerate(matrices):
        back = cv2.invertAffineTransform(matrix)
        box = np.array([
            [left[i] * sw, top[i] * sh], [right[i] * sw, top[i] * sh],
            [left[i] * sw, bottom[i] * sh], [right[i] * sw, bottom[i] * sh],
        ])  # fmt: skip
        corners[i] = box @ back[:, :2].T + back[:, 2]
    return _SubjectView(
        t=t, known=np.asarray(read("conf") * (1.0 - read("blocked")) >= MIN_TRUST),
        left=corners[..., 0].min(axis=1) / WORK_W, right=corners[..., 0].max(axis=1) / WORK_W,
        top=corners[..., 1].min(axis=1) / WORK_H, bottom=corners[..., 1].max(axis=1) / WORK_H,
        head_filmed=np.asarray(top >= -0.01),
    )  # fmt: skip


@dataclass
class _Reel:
    """The finished file next to its plan."""

    plan: EditDecisionPlan
    film: Film
    shots: list[_Shot]
    busy: _Busy
    lab: NDArray[np.float32]
    change: _SceneChange
    typed: BoolArray  # n x 16 x 9: blocks that may have type on them
    texts: list[TextBox]
    texts_known: bool  # the boxes were given or found in the picture
    readings: list[ShotReading]
    subjects: list[_SubjectView | None]
    video_path: Path
    ffmpeg_bin: str

    @property
    def fps(self) -> float:
        return self.film.fps

    def calm(self, shot: _Shot, *, hits: bool = False) -> NDArray[np.int64]:
        """Frames of a shot without its moves (and without its punches unless ``hits``)."""
        rows = np.arange(shot.first, shot.last)
        off = self.busy.joined | self.busy.lit
        if not hits:
            off = off | self.busy.hit
        free = rows[~off[rows]]
        return free if len(free) >= 3 else rows


Area = tuple[float, float, float, float, float, float]  # start, end, top, bottom, left, right


def _guess_type_areas(plan: EditDecisionPlan) -> list[Area]:
    """Where the plan puts type, as shares of the frame, generously."""
    areas: list[Area] = [
        (g.start_sec, g.end_sec, g.anchor_y - 0.14, g.anchor_y + 0.16, 0.0, 1.0)
        for g in plan.graphics
    ]
    if plan.captions.enabled:
        base = 1.0 - plan.captions.safe_margin_bottom_px / 1920.0
        high = 3.2 * plan.captions.font_size / 1920.0
        areas += [
            (c.start_sec, c.end_sec, base - high, base + 0.02, 0.0, 1.0)
            for c in plan.captions.lines
        ]
    return areas


def _typed_blocks(plan: EditDecisionPlan, texts: Sequence[TextBox], frames: int,
                  fps: float) -> BoolArray:  # fmt: skip
    """Blocks with type on them, so that letters are not taken for picture."""
    areas: list[Area] = [
        (b.start_sec, b.end_sec, b.y / 1920.0 - 0.02, (b.y + b.height) / 1920.0 + 0.02,
         b.x / 1080.0 - 0.03, (b.x + b.width) / 1080.0 + 0.03)
        for b in texts
    ]  # fmt: skip
    # Type of the plan that no box was given for is still type.
    areas += [
        g for g in _guess_type_areas(plan)
        if not any(b.start_sec < g[1] and b.end_sec > g[0] for b in texts)
    ]  # fmt: skip
    out = np.zeros((frames, ROWS, COLS), dtype=bool)
    for start, end, top, bottom, left, right in areas:
        rows = slice(max(0, math.floor(top * ROWS)), max(0, math.ceil(bottom * ROWS)))
        cols = slice(max(0, math.floor(left * COLS)), max(0, math.ceil(right * COLS)))
        out[max(0, math.floor(start * fps)) : math.ceil(end * fps) + 1, rows, cols] = True
    return out


# --- sound ----------------------------------------------------------------------------------------

AUDIO_RATE = 24000  # everything a cue is recognised by lies under 12 kHz


def _read_sound(path: Path, ffmpeg_bin: str) -> NDArray[np.float32] | None:
    """The finished sound, stereo, sample 0 on reel second 0; None when there is none."""
    cmd = [
        ffmpeg_bin, "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0", "-vn", "-af",
        "aresample=async=1:first_pts=0", "-ac", "2", "-ar", str(AUDIO_RATE), "-f", "f32le", "-",
    ]  # fmt: skip
    try:
        done = subprocess.run(cmd, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    usable = len(done.stdout) // 8 * 8
    if done.returncode != 0 or usable < 8 * AUDIO_RATE // 10:
        return None
    return np.frombuffer(done.stdout[:usable], dtype="<f4").reshape(-1, 2)


@lru_cache(maxsize=48)
def _cue_sound(name: str) -> tuple[FloatArray, float] | None:
    """(stereo sound, second of its event) for a cue name: a designed sound or a pack file."""
    from engine.audio_intelligence.sfx_synth import CATALOGUE, SR, synthesise

    if name in CATALOGUE:
        spec = CATALOGUE[name]
        x, rate, peak = np.asarray(synthesise(spec), dtype=np.float64), SR, spec.peak_sec
    else:
        path = Path(__file__).resolve().parents[2] / "assets" / "sfx" / f"{name}.wav"
        if not path.is_file():
            return None
        rate, raw = wavfile.read(path)
        x = np.asarray(raw, dtype=np.float64)
        if np.issubdtype(np.asarray(raw).dtype, np.integer):
            x = x / 32768.0
        x = np.stack([x, x], axis=1) if x.ndim == 1 else x[:, :2]
        loud = gaussian_filter1d(np.mean(x**2, axis=1), max(1.0, 0.005 * rate))
        peak = float(np.argmax(loud)) / rate
    if rate != AUDIO_RATE:
        common = math.gcd(int(rate), AUDIO_RATE)
        x = np.asarray(resample_poly(x, AUDIO_RATE // common, int(rate) // common, axis=0))
    return x, peak


@dataclass(frozen=True)
class CueReading:
    """One designed sound as it was found in the finished mix."""

    name: str
    at_sec: float  # where its peak belongs
    off_ms: float  # + = late
    clearness: float  # how far it stands out of the mix, in standard deviations
    level_db: float  # its level against the mix around it, in its own strongest band
    gain: float  # times the known sound's own size
    needed: float  # gain at which it would stand out by one standard deviation


LAG_SEC = 0.15  # a cue is looked for this far around its place
_BANDS = (90.0, 180.0, 355.0, 710.0, 1400.0, 2800.0, 5600.0, 11000.0)


def _find_cue(
    mix: NDArray[np.float32], sound: FloatArray, start_sec: float, peak_sec: float, name: str
) -> CueReading | None:
    """Look for a known waveform in the mix with a whitened matched filter.

    The sound is known to the sample, so it can be found under music that hides it from any
    loudness measure.  Whitening (each frequency counts by how little else is there) keeps the
    music's bass from deciding.
    """
    lag = round(LAG_SEC * AUDIO_RATE)
    first = round(start_sec * AUDIO_RATE)
    length = min(len(sound), round(2.0 * AUDIO_RATE), len(mix) - first)
    if first < 0 or length < AUDIO_RATE // 50:
        return None
    from_ = max(0, first - 3 * lag)
    heard = np.asarray(mix[from_ : first + length + 3 * lag], dtype=np.float64)
    known = sound[:length]
    size = 1 << math.ceil(math.log2(len(heard) + len(known)))
    freq = np.fft.rfftfreq(size, 1.0 / AUDIO_RATE)
    y = np.fft.rfft(heard, size, axis=0)
    x = np.fft.rfft(known, size, axis=0)
    power = np.mean(np.abs(y) ** 2, axis=1)
    smooth = gaussian_filter1d(power, max(1.0, 60.0 * size / AUDIO_RATE)) + 1e-9 * power.max()
    use = (freq >= 60.0) & (freq <= 11500.0)
    cross = np.fft.irfft((y * np.conj(x)).sum(axis=1) * use / smooth, size)
    shift = np.arange(-2 * lag, 2 * lag + 1)
    row = cross[(first - from_ + shift) % size]
    near = np.abs(shift) <= lag
    best = int(np.argmax(np.where(near, row, -np.inf)))
    rest = row[np.abs(shift - shift[best]) > 0.02 * AUDIO_RATE]
    noise = float(np.std(rest)) + 1e-12
    clearness = float(row[best] - np.median(rest)) / noise
    own_size = float(np.fft.irfft((np.abs(x) ** 2).sum(axis=1) * use / smooth, size)[0]) + 1e-12
    gain = float(row[best]) / own_size
    # Level around the event, band by band: a cue is audible where it is least covered.
    at = round(peak_sec * AUDIO_RATE)
    half = round(0.06 * AUDIO_RATE)
    piece = slice(max(0, at - half), max(1, min(length, at + 2 * half)))
    base = first - from_ + int(shift[best])
    around = heard[max(0, base + piece.start) : base + piece.stop]
    own = known[piece] * max(gain, 0.0)
    n = 1 << math.ceil(math.log2(max(len(own), len(around), 256)))
    f = np.fft.rfftfreq(n, 1.0 / AUDIO_RATE)
    own_power = (np.abs(np.fft.rfft(own, n, axis=0)) ** 2).sum(axis=1)
    mix_power = (np.abs(np.fft.rfft(around, n, axis=0)) ** 2).sum(axis=1)
    total = own_power.sum()
    level = -60.0
    for lo, hi in itertools.pairwise(_BANDS):
        band = (f >= lo) & (f < hi)
        if own_power[band].sum() > 0.08 * total:
            ratio = own_power[band].sum() / max(1e-12, mix_power[band].sum())
            level = max(level, 10.0 * math.log10(max(1e-6, ratio)))
    return CueReading(
        name=name, at_sec=start_sec + peak_sec,
        off_ms=float(shift[best]) / AUDIO_RATE * 1000.0, clearness=clearness, level_db=level,
        gain=gain, needed=noise / own_size,
    )  # fmt: skip


# --- readings per shot ----------------------------------------------------------------------------

DUPLICATE = 0.15  # block change of a repeated frame; the calmest real frame seen has 0.44
JITTER_SIGMA_SEC = 0.10  # movement faster than this is shaking, slower is camera work


def _median(values: FloatArray | NDArray[np.float32]) -> float | None:
    return float(np.median(values)) if values.size else None


def _frame_change(film: Film, typed: BoolArray) -> FloatArray:
    """Change of the picture from frame to frame, without the blocks that carry type."""
    rows = np.where(typed, np.nan, film.change).reshape(film.frames, -1)
    out = np.full(film.frames, np.nan)
    some = ~np.isnan(rows).all(axis=1)
    out[some] = np.nanmedian(rows[some], axis=1)
    whole = np.median(film.change.reshape(film.frames, -1), axis=1)
    return np.asarray(np.where(np.isnan(out), whole, out), dtype=np.float64)


def _frame_motion(film: Film, typed: BoolArray) -> FloatArray:
    """How much moves on screen in each frame: the camera and the liveliest part of the picture.

    The liveliest tenth counts because a small subject that swings a bat is what the eye follows.
    """
    rows = np.where(typed, 0.0, film.action).reshape(film.frames, -1)
    lively = np.sort(rows, axis=1)[:, -14:].mean(axis=1)
    return np.asarray(np.hypot(film.move[:, 0], film.move[:, 1]) * 0.5 + lively, dtype=np.float64)


def _jitter(film: Film, rows: NDArray[np.int64]) -> float | None:
    """Fast shaking of the whole picture over a run of frames, in pixels per frame (RMS)."""
    use = rows[(film.trust[rows] >= 0.35)]
    if len(use) < 8:
        return None
    whole = np.arange(rows[0], rows[-1] + 1)
    speed = film.move[whole, :2].astype(np.float64)
    weight = np.isin(whole, use).astype(np.float64)[:, None] + 1e-3
    sigma = JITTER_SIGMA_SEC * film.fps
    smooth = gaussian_filter1d(speed * weight, sigma, axis=0, mode="nearest")
    smooth /= gaussian_filter1d(weight, sigma, axis=0, mode="nearest")
    off = (speed - smooth)[np.isin(whole, use)]
    size = np.hypot(off[:, 0], off[:, 1])
    size = np.sort(size)[: max(1, math.ceil(0.95 * len(size)))]  # one bad reading is not shaking
    return float(np.sqrt(np.mean(size**2)))


def _shot_detail(reel: _Reel, shot: _Shot) -> float | None:
    """Fine detail in the sharpest parts of the sharpest moments of a shot."""
    film = reel.film
    calm = set(reel.calm(shot).tolist())
    rows = [i for i, at in enumerate(film.sharp_at) if int(at) in calm]
    if not rows:
        rows = [i for i, at in enumerate(film.sharp_at) if shot.first <= at < shot.last]
    best = []
    for i in rows:
        blocks = film.sharp[i][~reel.typed[film.sharp_at[i]]]
        if blocks.size >= 12:
            best.append(float(np.percentile(blocks, 85)))
    return float(np.percentile(best, 75)) if best else None


def _enlargement(shot: _Shot) -> float | None:
    """How many output pixels one source pixel has to fill at the tightest calm moment."""
    camera = shot.camera()
    if camera is None:
        return None
    t = np.linspace(0.0, max(0.0, shot.frames / shot.fps), 9)
    return float(np.median(camera.framing(t).zoom)) * 1080.0 / camera.window_w


def _read_shot(reel: _Reel, shot: _Shot, motion: FloatArray, change: FloatArray) -> ShotReading:
    film, seg = reel.film, shot.segment
    out = ShotReading(
        index=shot.index, asset_id=seg.asset_id, role=seg.role,
        start_sec=round(shot.start, 3), end_sec=round(shot.end, 3),
        join_in=_join_name(seg, shot.index),
    )  # fmt: skip
    if shot.frames < 2:
        return out
    speeds = shot.speeds
    out.speed_min, out.speed_max = round(float(speeds.min()), 2), round(float(speeds.max()), 2)
    rows = reel.calm(shot)
    clear = ~np.repeat(np.repeat(reel.typed[rows], 6, axis=1), 6, axis=2)
    lab = reel.lab[rows][clear]
    if len(lab) > 100:
        low, high = np.percentile(lab[:, 0], [2, 98])
        out.lightness, out.black_point = float(lab[:, 0].mean()), float(low)
        out.white_point = float(high)
        out.redness, out.warmth = float(lab[:, 1].mean()), float(lab[:, 2].mean())
        out.colourfulness = float(np.hypot(lab[:, 1], lab[:, 2]).mean())
        blocks = ~reel.typed[rows]
        out.white_share = float(film.high[rows][blocks].mean())
        out.black_share = float(film.low[rows][blocks].mean())
    out.detail = _shot_detail(reel, shot)
    out.enlarged = _enlargement(shot)
    inner = rows[rows > shot.first]
    out.motion = _median(motion[inner])
    out.jitter = _jitter(film, inner) if len(inner) >= 8 else None
    held = reel.busy.held[inner]
    out.repeated = float(np.mean(change[inner][~held] < DUPLICATE)) if (~held).any() else None
    view = reel.subjects[shot.index]
    if view is not None:
        out.subject_known = float(view.known.mean())
        if view.known.any():
            out.subject_height = float(np.median(view.height[view.known]))
            out.subject_inside = float(np.median(view.inside()[view.known]))
            out.head_inside = float(np.median(view.inside(view.head_line)[view.known]))
    return out


def _join_name(segment: TimelineSegmentPlan, index: int) -> str:
    """The move that leads into a shot, in words, or an empty string for a clean cut."""
    if segment.join_in is not None:
        way = segment.join_in.direction
        return segment.join_in.kind if way == "none" else f"{segment.join_in.kind} {way}"
    if index > 0 and segment.transition_in in SOFT_JOINS:
        return segment.transition_in.value
    return ""


# --- the finished frame next to the planned one ---------------------------------------------------

LOOKS_PER_SHOT = 3
TITLE_LOOKS = 5


def _shot_looks(shot: _Shot, busy: _Busy) -> list[int]:
    """Frames at which a shot is compared with its plan: calm ones, spread over the shot."""
    rows = np.arange(shot.first + 1, shot.last - 1)
    free = rows[~busy.any[rows]] if len(rows) else rows
    rows = free if len(free) >= LOOKS_PER_SHOT else rows
    if not len(rows):
        return []
    share = (np.arange(LOOKS_PER_SHOT) + 0.5) / LOOKS_PER_SHOT
    return sorted({int(rows[int(s * len(rows))]) for s in share})


def _title_looks(spec: GraphicOverlaySpec, frames: int, fps: float) -> list[int]:
    """Frames on which a title has settled."""
    a, b = spec.start_sec * fps + 0.4 * fps, spec.end_sec * fps - 0.35 * fps
    if b <= a:
        a = b = (spec.start_sec + spec.end_sec) / 2.0 * fps
    return sorted({min(frames - 1, max(0, round(x))) for x in np.linspace(a, b, TITLE_LOOKS)})


@dataclass(frozen=True)
class _Compared:
    """One finished frame against the picture the plan asks for."""

    likeness: float
    light: float  # finished lightness minus the proxy's, in L*-like units
    crispness: float  # fine detail that is left, times what the proxy has
    tint: tuple[float, float]  # finished a*, b* minus the proxy's


def _full_range(luma: Frame) -> NDArray[np.float32]:
    return np.asarray((luma.astype(np.float32) - 16.0) * (255.0 / 219.0), dtype=np.float32)


def _fineness(picture: NDArray[np.float32], use: BoolArray) -> float:
    """Finest detail against the next coarser one, so that contrast does not count."""
    soft = cv2.blur(picture, (3, 3))
    fine = np.abs(picture - soft)[use].mean()
    return float(fine / (np.abs(soft - cv2.blur(picture, (9, 9)))[use].mean() + 0.3))


def _compare(
    actual: Frame, fine: Frame, lab: NDArray[np.float32], planned: Sequence[_PlannedPicture],
    typed: BoolArray,
) -> _Compared:  # fmt: skip
    grey, use = _full_range(actual), _picture_mask(typed)
    small = [p.small() for p in planned]
    scores = [_likeness(grey, s, use) for s in small]
    best = int(np.argmax(scores))
    light = (float(grey[use].mean()) - float(small[best][use].mean())) / 2.55
    wide = np.kron(~typed, np.ones((FINE_H // ROWS, FINE_W // COLS), dtype=bool))
    expected = planned[best].at(FINE_W, FINE_H)
    free = np.kron(~typed, np.ones((TINY_H // ROWS, TINY_W // COLS), dtype=bool))
    tint = (lab[free] - planned[best].lab()[free]).mean(axis=0)
    return _Compared(
        tint=(float(tint[1]), float(tint[2])),
        likeness=scores[best], light=light,
        crispness=_fineness(_full_range(fine), wide) / max(1e-3, _fineness(expected, wide)),
    )  # fmt: skip


def _picture_mask(typed: BoolArray) -> BoolArray:
    """Working-size mask of the blocks of one frame that carry no type."""
    size = (WORK_H // ROWS, WORK_W // COLS)
    return np.asarray(~np.kron(typed, np.ones(size, dtype=bool)), dtype=bool)


def _compare_shots(reel: _Reel, planned: _PlannedPictures) -> list[list[_Compared]]:
    out: list[list[_Compared]] = [[] for _ in reel.shots]
    # In the order of the clips, so that each proxy is read forwards once.
    for shot in sorted(reel.shots, key=lambda s: (s.segment.asset_id, s.segment.source_in)):
        rows: list[_Compared] = []
        for at in _shot_looks(shot, reel.busy):
            actual = reel.film.kept.get(at)
            pictures = planned.around(shot, (at - shot.first) / shot.fps)
            if actual is not None and pictures and (~reel.typed[at]).mean() > 0.1:
                rows.append(_compare(
                    actual, reel.film.fine[at], reel.lab[at], pictures, reel.typed[at]
                ))
        out[shot.index] = rows
    return out


def _find_type(reel: _Reel, planned: _PlannedPictures) -> list[TextBox] | None:
    """Boxes of the titles as they are in the picture: what is there and not in the clip.

    Letters stay in one place while the picture under them moves, so the middle value over
    several frames of |finished - planned| keeps the letters and drops everything else.
    """
    found: list[TextBox] = []
    film = reel.film
    for spec in reel.plan.graphics:
        layers: list[NDArray[np.float32]] = []
        for at in _title_looks(spec, film.frames, film.fps):
            shot = next((s for s in reel.shots if s.first <= at < s.last), None)
            actual = film.kept.get(at)
            if shot is None or actual is None:
                continue
            pictures = planned.around(shot, (at - shot.first) / shot.fps)
            if not pictures:
                continue
            use = _picture_mask(reel.typed[at])
            grey = _full_range(actual)
            base = pictures[min(1, len(pictures) - 1)].small()
            x, y = base[use], grey[use]
            slope = float(np.clip(np.cov(x, y)[0, 1] / max(1.0, float(x.var())), 0.6, 1.6))
            guess = (base - x.mean()) * slope + y.mean()
            layers.append(np.asarray(grey - guess, dtype=np.float32))
        if len(layers) < 3:
            return None
        extra = np.median(np.stack(layers), axis=0)
        spread = np.percentile(np.stack(layers), 80, axis=0) - np.percentile(
            np.stack(layers), 20, axis=0
        )
        ink = (np.abs(extra) > 45.0) & (spread < 0.8 * np.abs(extra))
        top, bottom = round((spec.anchor_y - 0.2) * WORK_H), round((spec.anchor_y + 0.2) * WORK_H)
        ink[: max(0, top)] = False
        ink[min(WORK_H, bottom) :] = False
        box = _ink_box(ink)
        if box is None:
            return None
        x0, y0, x1, y1 = (v * PX for v in box)
        found.append(
            TextBox(spec.start_sec, spec.end_sec, x0, y0, x1 - x0, y1 - y0, spec.overlay_id)
        )
    return found


def _ink_box(ink: BoolArray) -> tuple[int, int, int, int] | None:
    """Box around the lines of letters in a mask; loose specks do not count."""
    joined = cv2.morphologyEx(
        ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 17), dtype=np.uint8)
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    parts = [stats[i] for i in range(1, count) if stats[i, 2] >= 14 and stats[i, 3] >= 3]
    if not parts:
        return None
    largest = max(int(p[4]) for p in parts)
    parts = [p for p in parts if p[4] >= 0.12 * largest]
    x0, y0 = min(int(p[0]) for p in parts), min(int(p[1]) for p in parts)
    x1, y1 = max(int(p[0] + p[2]) for p in parts), max(int(p[1] + p[3]) for p in parts)
    return x0, y0, x1, y1


# --- the checks -----------------------------------------------------------------------------------

CUT_STRENGTH = 0.35  # planned cuts of five real reels: 0.45 to 2.6; any other frame: up to 0.22
STRAY_STRENGTH = 0.45
CUT_SEARCH_SEC = 0.5
FROZEN_FRAMES = 3  # repeated frames in a row that the eye takes for a stall
MAX_REPEATED = 0.01
MAX_SLOW_REPEATED = 0.05
MIN_LIKENESS = 0.80  # real shots reach 0.95 to 1.0
OUTSIDE_SHARE = 0.35  # of the time a fault must last before the shot is blamed
ACTIVE_HEIGHT, CALM_HEIGHT = 0.36, 0.20  # least subject height, in frame heights
LIGHT_STEP = 9.0  # L* between a shot and both neighbours that reads as a mistake ...
LIGHT_EDIT = 7.0  # ... when the edit, not the scene, made at least this much of it
LIGHT_JUMP = 15.0  # and a step nobody misses, whoever made it (clean reels: up to 12)
OWN_TINT = 8.0  # a*b* a shot may differ from the look of the reel; graded reels stay under 5
WHITE_LIMIT, BLACK_LIMIT = 0.05, 0.14
MAX_JITTER = 3.2  # px per frame; hand-held phone clips reach 1.5, wild sport footage 2.6
SOFT_DETAIL = 0.5  # detail against the reel's own middle value; real shots reach down to 0.62
LEAST_CRISP = 0.9  # fine detail against the clip's proxy; real shots have 1.05 to 2.7
FLASH_AREA = 0.25
MAX_FLASHES = 3
CUE_CLEARNESS = 9.0
CUE_LEVEL_DB = -14.0
OPENING_DB = -34.0


def _ramp(value: float, bad: float, good: float) -> float:
    """0 at ``bad``, 1 at ``good``, straight in between (either may be the larger one)."""
    return float(np.clip((value - bad) / (good - bad), 0.0, 1.0))


def _names(shots: Iterable[int]) -> str:
    """Shot numbers as a person counts them, from 1."""
    rows = sorted(set(shots))
    text = ", ".join(str(i + 1) for i in rows[:8])
    more = f" and {len(rows) - 8} more" if len(rows) > 8 else ""
    return f"shot{'s' if len(rows) != 1 else ''} {text}{more}"


def _unmeasured(name: str, label: str, reason: str, severity: str, weight: float) -> PictureCheck:
    return PictureCheck.model_validate({
        "name": name, "label": label, "status": "unmeasured", "passed": False, "score": 0.0,
        "severity": severity, "weight": weight, "detail": f"Could not be measured: {reason}",
    })  # fmt: skip


def _nothing(name: str, label: str, reason: str, weight: float) -> PictureCheck:
    return PictureCheck(
        name=name, label=label, status="not_applicable", passed=True, score=1.0, weight=weight,
        detail=reason,
    )  # fmt: skip


def _runs(flags: BoolArray) -> list[tuple[int, int]]:
    """(first, one past last) of every run of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _find_cut(reel: _Reel, strength: FloatArray, shot: _Shot) -> int | None:
    """Frames between the planned and the visible cut into ``shot``, or None when not seen."""
    n, at = reel.film.frames, shot.first
    if at >= n:
        return None
    before = reel.shots[shot.index - 1]
    reach = round(CUT_SEARCH_SEC * reel.fps)
    low = max(1, at - min(reach, max(2, before.frames // 2)))
    high = min(n, at + min(reach, max(2, shot.frames // 2)) + 1)
    near = np.arange(low, high)
    ranked = np.where(strength[near] >= CUT_STRENGTH, strength[near], 0.0)
    ranked = ranked * (1.0 - 0.02 * np.abs(near - at))
    if ranked.max() > 0.0:
        return int(near[int(np.argmax(ranked))]) - at
    # Two almost equal pictures (one speaker, one camera): the cut is a small step, but it is
    # the largest one around and it is where it belongs.
    jumps = reel.change.jump
    close = np.arange(max(1, at - 1), min(n, at + 2))
    wide = np.arange(max(1, at - 4), min(n, at + 5))
    best = int(close[int(np.argmax(jumps[close]))])
    if jumps[best] >= 2.0 and jumps[best] >= jumps[wide].max():
        return best - at
    return None


def _soft_cut_seen(reel: _Reel, shot: _Shot) -> bool:
    """A dissolve or dip: the scene before it and the scene after it are different ones."""
    seg = shot.segment
    half = seg.transition_duration_sec / 2.0 if seg.transition_in in SOFT_JOINS else 0.25
    pad = round(half * reel.fps) + 2
    a, b = max(0, shot.first - pad), min(reel.film.frames - 1, shot.first + pad)
    difference = np.linalg.norm(reel.lab[a] - reel.lab[b], axis=-1)
    return bool((difference > 12.0).mean() > 0.25)


def _check_cuts(reel: _Reel) -> PictureCheck:
    name, label = "cuts_on_plan", "Cuts where they were planned"
    strength = reel.change.score * np.sqrt(reel.change.jump)
    late: list[tuple[int, int]] = []
    missing: list[int] = []
    explained = np.zeros(reel.film.frames, dtype=bool)
    offsets: list[int] = []
    for shot in reel.shots[1:]:
        lo, hi = max(0, shot.first - 2), shot.first + 3
        explained[lo:hi] = True
        dips = shot.segment.join_in is not None and shot.segment.join_in.kind == "dip"
        if dips or shot.segment.transition_in in SOFT_JOINS:
            if not _soft_cut_seen(reel, shot):
                missing.append(shot.index)
            continue
        off = _find_cut(reel, strength, shot)
        if off is None:
            missing.append(shot.index)
            continue
        offsets.append(off)
        if abs(off) > 1:
            late.append((shot.index, off))
            explained[max(0, shot.first + off - 2) : shot.first + off + 3] = True
    moving = reel.busy.joined | reel.busy.lit
    stray = [
        a + int(np.argmax(strength[a:b]))
        for a, b in _runs((strength >= STRAY_STRENGTH) & ~explained & ~moving)
    ]
    planned = len(reel.shots) - 1
    wrong = len(late) + len(missing) + len(stray)
    parts = []
    if late:
        words = [f"into shot {i + 1} is {abs(o)} frames {'late' if o > 0 else 'early'}"
                 for i, o in late[:5]]  # fmt: skip
        parts.append("the cut " + ", ".join(words))
    if missing:
        parts.append(f"no cut is visible into {_names(missing)}")
    if stray:
        parts.append("unplanned cuts at " + ", ".join(f"{s / reel.fps:.2f} s" for s in stray[:6]))
    if not planned and not stray:
        return _nothing(name, label, "One single shot without cuts, as planned", 1.5)
    good = f"All {planned} cuts are on their planned frame (within one)"
    return PictureCheck(
        name=name, label=label, severity="error", weight=1.5, passed=wrong == 0,
        score=max(0.0, 1.0 - 1.5 * wrong / max(4, planned)),
        measured={
            "planned": planned, "on_time": planned - len(late) - len(missing),
            "moved": len(late), "not_visible": len(missing), "unplanned": len(stray),
            "largest_offset_frames": max((abs(o) for o in offsets), default=0),
        },
        detail="; ".join(parts).capitalize() if parts else good,
        shots=sorted({i for i, _ in late} | set(missing)),
        times=[round(reel.shots[i].start, 3) for i, _ in late]
        + [round(s / reel.fps, 3) for s in stray],
    )  # fmt: skip


def _source_is_still(shot: _Shot, a: int, b: int, planned: _PlannedPictures) -> bool | None:
    """Whether the clip itself does not move between two frames; None when it cannot be asked."""
    first = planned.around(shot, (a - 1 - shot.first) / shot.fps)
    last = planned.around(shot, (b - 1 - shot.first) / shot.fps)
    if not first or not last:
        return None
    a_picture, b_picture = first[len(first) // 2].small(), last[len(last) // 2].small()
    return float(np.median(np.abs(a_picture - b_picture))) < 0.6


def _check_frozen(reel: _Reel, change: FloatArray, planned: _PlannedPictures) -> PictureCheck:
    repeated = change < DUPLICATE
    repeated[0] = False
    firsts = [s.first for s in reel.shots if s.first < reel.film.frames]
    repeated[firsts] = False
    repeated &= ~reel.busy.held
    stalls: list[tuple[int, int, int]] = []
    for shot in reel.shots:
        for a, b in _runs(repeated[shot.first : shot.last]):
            a, b = a + shot.first, b + shot.first
            if b - a < FROZEN_FRAMES:
                continue
            if _source_is_still(shot, a, b, planned):
                repeated[a:b] = False  # a still thing filmed from a tripod is not a stall
                continue
            stalls.append((shot.index, a, b))
    share = float(repeated.mean())
    longest = max((b - a for _, a, b in stalls), default=0) / reel.fps
    ok = not stalls and share <= MAX_REPEATED
    if stalls:
        where = ", ".join(f"{a / reel.fps:.2f} to {b / reel.fps:.2f} s" for _, a, b in stalls[:5])
        detail = f"The picture stands still where nothing was planned: {where}"
    elif not ok:
        detail = f"{share:.1%} of all frames repeat the one before"
    else:
        single = int(repeated.sum())
        detail = f"No stalls; {single} single repeated frame{'s' if single != 1 else ''}"
    return PictureCheck(
        name="no_frozen_frames", label="No frozen or repeated frames", severity="error",
        weight=1.5, passed=ok,
        score=min(_ramp(longest, 0.5, 0.0), _ramp(share, 0.06, 0.0)) if not ok
        else 1.0 - 5.0 * share,
        measured={"repeated_share": round(share, 4), "longest_stall_sec": round(longest, 3),
                  "stalls": len(stalls)},
        detail=detail, shots=sorted({i for i, _, _ in stalls}),
        times=[round(a / reel.fps, 3) for _, a, _ in stalls],
    )  # fmt: skip


def _check_blank(reel: _Reel) -> PictureCheck:
    light = reel.lab[..., 0]
    keep = ~np.repeat(np.repeat(reel.typed, TINY_H // ROWS, axis=1), TINY_W // COLS, axis=2)
    count = np.maximum(1, keep.sum(axis=(1, 2)))
    mean = (light * keep).sum(axis=(1, 2)) / count
    spread = np.sqrt(((light - mean[:, None, None]) ** 2 * keep).sum(axis=(1, 2)) / count)
    planned = reel.busy.lit | reel.busy.joined
    empty = ((spread < 1.6) | (np.percentile(light, 98, axis=(1, 2)) < 5.0)) & ~planned
    runs = _runs(empty)
    lost = float(empty.sum()) / reel.fps
    where = ", ".join(f"{a / reel.fps:.2f} s ({b - a} frames)" for a, b in runs[:5])
    return PictureCheck(
        name="no_blank_frames", label="No black or empty frames", severity="error", weight=1.2,
        passed=not runs, score=_ramp(lost, 0.4, 0.0),
        measured={"blank_frames": int(empty.sum())},
        detail=f"Empty picture outside any planned dip at {where}" if runs
        else "Every frame outside planned dips has a picture",
        shots=sorted({s.index for s in reel.shots for a, _ in runs if s.first <= a < s.last}),
        times=[round(a / reel.fps, 3) for a, _ in runs],
    )  # fmt: skip


def _check_slow_motion(reel: _Reel, change: FloatArray) -> PictureCheck:
    name, label = "real_slow_motion", "Slow motion with real frames"
    bad: list[int] = []
    worst, frames, thin = 0.0, 0, []
    for shot in reel.shots:
        if shot.frames < 6:
            continue
        rows = np.arange(shot.first, shot.last)
        slow = (shot.speeds < 0.95) & ~reel.busy.held[rows] & ~reel.busy.joined[rows]
        slow[0] = False
        if slow.sum() < 5:
            continue
        frames += int(slow.sum())
        repeats = change[rows[slow]] < DUPLICATE
        share = float(repeats.mean())
        worst = max(worst, share)
        if share > MAX_SLOW_REPEATED and repeats.sum() >= 3:
            bad.append(shot.index)
        clip_fps = shot.asset.fps if shot.asset is not None else 0.0
        if clip_fps and float(np.min(shot.speeds[slow])) * clip_fps < 0.93 * reel.fps:
            thin.append(shot.index)
    if not frames:
        return _nothing(name, label, "No slow motion in this reel", 0.8)
    said = f"{worst:.0%} of the slow frames in the worst shot only repeat the one before"
    if thin:
        said += f"; {_names(thin)} asks for more frames than the clip has"
    return PictureCheck(
        name=name, label=label, severity="error", weight=0.8, passed=not bad,
        score=_ramp(worst, 0.4, MAX_SLOW_REPEATED) if bad else 1.0 - worst,
        measured={"slow_sec": round(frames / reel.fps, 2), "worst_repeated_share": round(worst, 3),
                  "shots_short_of_frames": len(thin)},
        detail=said if bad or thin else
        f"{frames / reel.fps:.1f} s of slow motion, every frame a new one",
        shots=sorted(set(bad)),
    )  # fmt: skip


def _check_plan_match(reel: _Reel) -> PictureCheck:
    name, label = "follows_plan", "The planned moment and framing are on screen"
    seen = [(r.index, r.match) for r in reel.readings if r.match is not None]
    if not seen:
        return _unmeasured(name, label, "no proxies to compare with (asset_map)", "error", 1.5)
    bad = [i for i, m in seen if m < MIN_LIKENESS]
    unseen = len(reel.readings) - len(seen)
    middle = float(np.median([m for _, m in seen]))
    detail = f"{len(seen)} shots compared with their clips, usual likeness {middle:.2f}"
    if bad:
        detail = f"The picture is not what the plan asks for in {_names(bad)}"
    if unseen:
        detail += f"; {unseen} without a proxy"
    return PictureCheck(
        name=name, label=label, severity="error", weight=1.5, passed=not bad,
        score=max(0.0, 1.0 - 2.0 * len(bad) / len(seen)),
        measured={"shots_compared": len(seen), "median_likeness": round(middle, 3),
                  "lowest_likeness": round(min(m for _, m in seen), 3)},
        detail=detail, shots=bad,
    )  # fmt: skip


def _is_active(reel: _Reel, shot: _Shot) -> bool:
    """Shots that are about a movement; without roles the beat lock says which."""
    if shot.segment.role:
        return shot.segment.role in ACTIVE_ROLES
    lock = reel.plan.beat_lock
    return lock is not None and (shot.index == lock.hero_index or shot.index in lock.pinned_indices)


def _judged(reel: _Reel) -> list[tuple[_Shot, _SubjectView]]:
    """Shots whose subject was tracked for most of the time."""
    return [
        (s, v) for s, v in zip(reel.shots, reel.subjects, strict=True)
        if v is not None and float(v.known.mean()) >= 0.5
    ]  # fmt: skip


def _check_subject(reel: _Reel) -> PictureCheck:
    name, label = "subject_in_frame", "Subject inside the frame, head not cut"
    shots = _judged(reel)
    if not shots:
        return _unmeasured(name, label, "no motion tracks for these clips", "warning", 1.5)
    lost, cut = [], []
    good_sec = total_sec = 0.0
    for shot, view in shots:
        k = view.known
        out = float(np.mean(view.inside()[k] < 0.5))
        whole = view.head_filmed & k
        headless = float(np.mean(view.inside(view.head_line)[whole] < 0.6)) if whole.any() else 0.0
        close = shot.segment.role in CLOSE_ROLES
        if out > OUTSIDE_SHARE:
            lost.append(shot.index)
        elif headless > OUTSIDE_SHARE and not close:
            cut.append(shot.index)
        bad = max(out, 0.0 if close else headless)
        good_sec += (1.0 - bad) * shot.frames / reel.fps
        total_sec += shot.frames / reel.fps
    parts = []
    if lost:
        parts.append(f"The subject is mostly outside the frame in {_names(lost)}")
    if cut:
        parts.append(f"{'the' if parts else 'The'} head is cut off in {_names(cut)}")
    unknown = len(reel.shots) - len(shots)
    return PictureCheck(
        name=name, label=label, weight=1.5, passed=not lost and not cut,
        score=good_sec / max(1e-6, total_sec),
        measured={"shots_judged": len(shots), "shots_unknown": unknown,
                  "time_well_framed": round(good_sec / max(1e-6, total_sec), 3)},
        detail=("; ".join(parts) if parts
                else f"Subject and head stay in the frame in all {len(shots)} tracked shots")
        + (f"; {unknown} without a trusted track" if unknown else ""),
        shots=sorted(lost + cut),
    )  # fmt: skip


def _check_size(reel: _Reel) -> PictureCheck:
    name, label = "subject_size", "Subject large enough to read on a phone"
    shots = _judged(reel)
    if not shots:
        return _unmeasured(name, label, "no motion tracks for these clips", "warning", 1.0)
    small: list[int] = []
    marks: list[float] = []
    active: list[float] = []
    for shot, view in shots:
        height = float(np.median(np.clip(view.height[view.known], 0.0, 1.5)))
        lively = _is_active(reel, shot)
        need = ACTIVE_HEIGHT if lively else CALM_HEIGHT
        if shot.segment.role == "establish":
            need = 0.0  # it is there to show the place
        marks.append(_ramp(height, 0.4 * need, 1.5 * need) if need else 1.0)
        if lively:
            active.append(height)
        if height < need:
            small.append(shot.index)
    middle = float(np.median(active)) if active else None
    passed = len(small) <= 0.15 * len(shots)
    detail = f"Subject too small in {_names(small)}" if small else "The subject reads in every shot"
    if middle is not None:
        detail += f"; in action shots it fills {middle:.0%} of the height"
    return PictureCheck(
        name=name, label=label, passed=passed, score=float(np.mean(marks)),
        measured={"median_height_in_action": None if middle is None else round(middle, 3),
                  "too_small": len(small), "shots_judged": len(shots)},
        detail=detail, shots=small if not passed else [],
    )  # fmt: skip


def _check_type(reel: _Reel) -> PictureCheck:
    name, label = "type_clear_of_subject", "Type does not cover the face"
    if not reel.plan.graphics and not (reel.plan.captions.enabled and reel.plan.captions.lines):
        return _nothing(name, label, "No type in this reel", 1.0)
    if not reel.texts_known:
        reason = "no text boxes given and none could be read from the picture"
        return _unmeasured(name, label, reason, "warning", 1.0)
    covered: list[tuple[str, float, float]] = []
    marks: list[float] = []
    known_any = False
    worst_head = worst_body = 0.0
    for box in reel.texts:
        head, body = [], []
        x0, x1 = box.x / 1080.0, (box.x + box.width) / 1080.0
        y0, y1 = box.y / 1920.0, (box.y + box.height) / 1920.0
        for shot, view in _judged(reel):
            t = shot.start + view.t
            for i in np.flatnonzero((t >= box.start_sec) & (t <= box.end_sec) & view.known):
                left, right = max(0.0, float(view.left[i])), min(1.0, float(view.right[i]))
                top, low = max(0.0, float(view.top[i])), min(1.0, float(view.bottom[i]))
                line = min(1.0, float(view.head_line[i]))
                # A head is narrower than the shoulders the box is as wide as.
                mid, third = (left + right) / 2.0, (right - left) / 3.0
                wide = max(0.0, min(x1, right) - max(x0, left)) / max(1e-6, right - left)
                near = max(0.0, min(x1, mid + third) - max(x0, mid - third)) / max(1e-6, 2 * third)
                head.append(near * max(0.0, min(y1, line) - max(y0, top)) / max(1e-6, line - top))
                body.append(wide * max(0.0, min(y1, low) - max(y0, top)) / max(1e-6, low - top))
        if not head:
            continue
        known_any = True
        share_head, share_body = float(np.mean(np.array(head) > 0.2)), float(np.median(body))
        worst_head, worst_body = max(worst_head, share_head), max(worst_body, share_body)
        marks.append(min(_ramp(share_head, 0.8, 0.1), _ramp(share_body, 0.8, 0.45)))
        if share_head > OUTSIDE_SHARE:
            covered.append((box.name, box.start_sec, share_head))
    if not known_any:
        return _unmeasured(name, label, "no tracked subject under the type", "warning", 1.0)
    if covered:
        detail = "Type lies over the head: " + ", ".join(
            f"{n} from {t:.1f} s ({s:.0%} of its time)" for n, t, s in covered[:4]
        )
    else:
        detail = f"{len(reel.texts)} pieces of type, none over a head for long"
    return PictureCheck(
        name=name, label=label, passed=not covered, score=min(marks),
        measured={"time_over_head": round(worst_head, 3),
                  "body_under_type": round(worst_body, 3), "pieces": len(reel.texts)},
        detail=detail, times=[round(t, 3) for _, t, _ in covered],
    )  # fmt: skip


def _check_light(reel: _Reel) -> PictureCheck:
    """Neighbouring shots belong together in brightness; scenes may differ, the edit may not.

    A shot in another place is allowed to be darker.  So a step counts early when the finished
    frame against the clip shows that the EDIT made it, and only late when the scene did.
    """
    name, label = "light_between_shots", "Brightness holds from shot to shot"
    rows = [r for r in reel.readings if r.lightness is not None]
    if len(rows) < 2:
        return _nothing(name, label, "Fewer than two shots to compare", 1.2)
    edits = [r.render_light for r in rows if r.render_light is not None]
    usual = float(np.median(edits)) if edits else 0.0
    steps: list[float] = []
    bad: list[tuple[int, float, float | None]] = []
    for i, r in enumerate(rows):
        # The first and the last shot are held against the two next to them, or a dark second shot
        # would make the first one look too bright.
        pair = (1, 2) if i == 0 else (i - 1, i - 2) if i == len(rows) - 1 else (i - 1, i + 1)
        near = [rows[j].lightness or 0.0 for j in pair if 0 <= j < len(rows)]
        level = float(r.lightness or 0.0)
        gaps = [level - n for n in near]
        if i:
            steps.append(abs(gaps[0]))
        if min(gaps) * max(gaps) < 0.0:
            continue  # between its neighbours
        gap = min(gaps, key=abs)
        edit = None if r.render_light is None else r.render_light - usual
        made = edit is not None and abs(edit) >= LIGHT_EDIT and edit * gap > 0.0
        if abs(gap) >= (LIGHT_STEP if made else LIGHT_JUMP):
            bad.append((r.index, gap, edit if made else None))
    typical, worst = float(np.median(steps)), max(steps)
    if bad:
        detail = ", ".join(
            f"shot {i + 1} is {abs(g):.0f} L* {'brighter' if g > 0 else 'darker'} than its "
            f"neighbours{' (made in the edit)' if e is not None else ''}" for i, g, e in bad[:4]
        )
        detail = detail[0].upper() + detail[1:]
    else:
        detail = f"Usual step between neighbours {typical:.0f} L*, largest {worst:.0f}"
    return PictureCheck(
        name=name, label=label, weight=1.2, passed=not bad,
        score=float(np.clip(0.5 * _ramp(typical, 16.0, 4.0) + 0.5 * _ramp(worst, 30.0, 10.0)
                            - 0.25 * len(bad), 0.0, 1.0)),
        measured={"median_step": round(typical, 2), "largest_step": round(worst, 2),
                  "outliers": len(bad)},
        detail=detail, shots=[i for i, _, _ in bad],
    )  # fmt: skip


def _check_colour(reel: _Reel) -> PictureCheck:
    """One look for the whole reel: no shot with a colour cast of its own.

    The colour of a scene is its own business; what counts is what the edit did to each clip.  A
    correction that brings a shot closer to its neighbours is welcome, one that takes it away is
    the fault.
    """
    name, label = "colour_between_shots", "Colour holds from shot to shot"
    rows = [r for r in reel.readings if r.warmth is not None and r.redness is not None]
    if len(rows) < 2:
        return _nothing(name, label, "Fewer than two shots to compare", 1.0)
    colour = np.array([(r.redness or 0.0, r.warmth or 0.0) for r in rows])
    steps = np.linalg.norm(np.diff(colour, axis=0), axis=1)
    known = [i for i, r in enumerate(rows) if r.tint_blue_yellow is not None]
    bad: list[int] = []
    worst = 0.0
    if len(known) >= 2:
        tint = np.array([(r.tint_green_red or 0.0, r.tint_blue_yellow or 0.0) for r in rows])
        usual = np.median(tint[known], axis=0)
        for i in known:
            own = tint[i] - usual
            size = float(np.linalg.norm(own))
            near = colour[[j for j in (i - 1, i + 1) if 0 <= j < len(rows)]].mean(axis=0)
            away = float((colour[i] - near) @ own) / max(1e-6, size)
            if away > 0.0:
                worst = max(worst, size)
            if size > OWN_TINT and away > 0.4 * size:
                bad.append(rows[i].index)
    typical = float(np.median(steps))
    detail = f"Usual step between neighbours {typical:.0f}"
    detail += (
        f", largest cast of a single shot {worst:.0f}" if len(known) >= 2
        else "; without proxies the edit's own share is unknown"
    )  # fmt: skip
    if bad:
        detail = f"A colour cast of its own in {_names(bad)} (up to {worst:.0f} in a*b*)"
    return PictureCheck(
        name=name, label=label, passed=not bad,
        score=float(np.clip(0.7 * _ramp(worst, 16.0, 5.0) + 0.3 * _ramp(typical, 30.0, 8.0),
                            0.0, 1.0)),
        measured={"median_step": round(typical, 2),
                  "largest_own_cast": round(worst, 2) if len(known) >= 2 else None},
        detail=detail, shots=bad,
    )  # fmt: skip


def _check_clipping(reel: _Reel) -> PictureCheck:
    name, label = "clipping", "Whites and blacks keep their detail"
    rows = [r for r in reel.readings if r.white_share is not None and r.black_share is not None]
    if not rows:
        return _unmeasured(name, label, "no usable frames", "warning", 0.8)
    white = max(float(r.white_share or 0.0) for r in rows)
    black = max(float(r.black_share or 0.0) for r in rows)
    burnt = [r.index for r in rows if float(r.white_share or 0.0) > WHITE_LIMIT]
    crushed = [r.index for r in rows if float(r.black_share or 0.0) > BLACK_LIMIT]
    parts = []
    if burnt:
        parts.append(f"Burnt-out whites in {_names(burnt)} (up to {white:.0%} of the picture)")
    if crushed:
        parts.append(f"{'blocked' if parts else 'Blocked'} blacks in {_names(crushed)}")
    return PictureCheck(
        name=name, label=label, weight=0.8, passed=not parts,
        score=min(_ramp(white, 0.20, 0.01), _ramp(black, 0.45, 0.05)),
        measured={"largest_white_share": round(white, 4), "largest_black_share": round(black, 4)},
        detail="; ".join(parts) or f"At most {white:.1%} pure white and {black:.1%} pure black",
        shots=sorted(set(burnt + crushed)),
    )  # fmt: skip


def _check_steady(reel: _Reel) -> PictureCheck:
    name, label = "steady_picture", "No unwanted shaking"
    rows = [r for r in reel.readings if r.jitter is not None]
    if not rows:
        return _unmeasured(name, label, "no shot long enough to judge", "warning", 1.0)
    values = np.array([float(r.jitter or 0.0) for r in rows])
    bad = [r.index for r in rows if float(r.jitter or 0.0) > MAX_JITTER]
    worst = float(values.max())
    detail = (
        f"Shaking of up to {worst:.1f} px per frame in {_names(bad)}" if bad
        else f"Usual shake {float(np.median(values)):.1f} px per frame, worst shot {worst:.1f}"
    )  # fmt: skip
    return PictureCheck(
        name=name, label=label, passed=not bad,
        score=float(np.mean([_ramp(v, 6.0, 1.2) for v in values])) * (0.8 if bad else 1.0),
        measured={"median_jitter_px": round(float(np.median(values)), 2),
                  "worst_jitter_px": round(worst, 2)},
        detail=detail, shots=bad,
    )  # fmt: skip


def _check_sharp(reel: _Reel) -> PictureCheck:
    """A shot is soft when the edit lost detail the clip has, or when the clip never had it.

    The first is seen against the clip's proxy and is a fault of the edit; the second against the
    rest of the reel, with a wide margin, because a wall has less detail than a crowd.
    """
    name, label = "sharpness", "Every shot as sharp as the reel"
    rows = [r for r in reel.readings if r.detail is not None]
    if len(rows) < 2:
        return _unmeasured(name, label, "too few sharp moments to compare", "warning", 1.0)
    crisp = [r.crispness for r in rows if r.crispness is not None]
    usual = float(np.median(crisp)) if crisp else 1.0
    lost = [
        r.index for r in rows
        if r.crispness is not None and (r.crispness < LEAST_CRISP or r.crispness < 0.75 * usual)
    ]  # fmt: skip
    dull = [r.index for r in rows if float(r.detail or 0.0) < SOFT_DETAIL and r.index not in lost]
    enlarged = [r.index for r in rows if r.enlarged is not None and r.enlarged > 1.35]
    lowest = min(rows, key=lambda r: r.detail or 0.0)
    parts = []
    if lost:
        parts.append(f"Softer than the clip itself: {_names(lost)}")
    if dull:
        parts.append(f"{'much' if parts else 'Much'} softer than the rest: {_names(dull)}")
    why = sorted(set(enlarged) & set(lost + dull))
    if why:
        parts.append(f"{_names(why)} enlarged more than the clip allows")
    marks = [
        min(_ramp(float(r.detail or 0.0), 0.25, 0.7),
            1.0 if r.crispness is None else _ramp(r.crispness / usual, 0.5, 0.85)) for r in rows
    ]  # fmt: skip
    return PictureCheck(
        name=name, label=label, passed=not lost and not dull,
        score=float(np.mean(marks)) * (0.8 if parts else 1.0),
        measured={"lowest_detail": round(float(lowest.detail or 0.0), 3),
                  "lowest_against_clip": round(min(crisp), 3) if crisp else None,
                  "enlarged_shots": len(enlarged),
                  "largest_enlargement": max((round(float(r.enlarged), 2) for r in rows
                                              if r.enlarged is not None), default=None)},
        detail="; ".join(parts) or f"Softest shot {lowest.index + 1} has "
        f"{lowest.detail or 0.0:.0%} of the usual detail, none lost against the clips",
        shots=sorted(set(lost + dull)),
    )  # fmt: skip


def _light_turns(light: FloatArray, fps: float) -> list[tuple[float, int]]:
    """(second, +1 or -1) whenever a quarter of the picture turns brighter or darker together.

    The general flash of WCAG 2: relative luminance changes by 0.1 or more and the darker of the
    two states is below 0.8.
    """
    n = len(light)
    low, high = light[0].copy(), light[0].copy()
    last = np.zeros(light.shape[1:], dtype=np.int8)
    ups, downs = np.zeros(n), np.zeros(n)
    recent: list[tuple[BoolArray, BoolArray]] = []
    for i in range(1, n):
        now = light[i]
        low, high = np.minimum(low, now), np.maximum(high, now)
        up = (now - low >= 0.1) & (low < 0.8)
        down = (high - now >= 0.1) & (now < 0.8) & ~up
        turned = up | down
        low, high = np.where(turned, now, low), np.where(turned, now, high)
        recent.append((up & (last != 1), down & (last != -1)))
        last = np.where(up, 1, np.where(down, -1, last)).astype(np.int8)
        recent = recent[-max(1, round(0.1 * fps)) :]
        ups[i] = np.any([r[0] for r in recent], axis=0).mean()
        downs[i] = np.any([r[1] for r in recent], axis=0).mean()
    turns: list[tuple[float, int]] = []
    for row, way in ((ups, 1), (downs, -1)):
        for a, b in _runs(row >= FLASH_AREA):
            turns.append(((a + int(np.argmax(row[a:b]))) / fps, way))
    turns.sort()
    # Two turns the same way without one back between them are one long turn.
    return [t for i, t in enumerate(turns) if i == 0 or turns[i - 1][1] != t[1]]


def _check_flashes(reel: _Reel) -> PictureCheck:
    luma = np.clip((reel.film.tiny[..., 0].astype(np.float64) - 16.0) / 219.0, 0.0, 1.0) ** 2.4
    grid = luma.reshape(len(luma), ROWS, TINY_H // ROWS, COLS, TINY_W // COLS).mean(axis=(2, 4))
    turns = _light_turns(grid, reel.fps)
    times = [t for t, _ in turns]
    most, at = 0, 0.0
    for i, start in enumerate(times):
        inside = sum(1 for t in times[i:] if t - start < 1.0)
        if inside // 2 > most:
            most, at = inside // 2, start
    ok = most <= MAX_FLASHES
    return PictureCheck(
        name="flash_safety", label="Safe for viewers who react to flashing light",
        severity="error", passed=ok, score=_ramp(most, 6.0, 2.0) if ok else 0.0,
        measured={"most_flashes_in_a_second": most, "light_turns": len(turns)},
        detail=f"{most} flashes within one second at {at:.2f} s; more than three is unsafe"
        if not ok else f"At most {most} flash{'es' if most != 1 else ''} in any second",
        times=[] if ok else [round(at, 3)],
    )  # fmt: skip


def _alike(reel: _Reel, a: _Shot, b: _Shot) -> bool:
    """True when two shots next to each other show nearly the same picture at the same size."""
    n = reel.film.frames
    x, y = min(n - 1, max(a.first, b.first - 2)), min(n - 1, b.first + 1)
    if reel.busy.any[x] or reel.busy.any[y]:
        x, y = min(n - 1, (a.first + a.last) // 2), min(n - 1, (b.first + b.last) // 2)
    grid = reel.lab[[x, y]].reshape(2, ROWS, 6, COLS, 6, 3).mean(axis=(2, 4))
    changed = float((np.linalg.norm(grid[0] - grid[1], axis=-1) > 14.0).mean())
    sizes = [reel.readings[s.index].subject_height for s in (a, b)]
    if sizes[0] and sizes[1]:
        ratio = max(sizes[0], sizes[1]) / min(sizes[0], sizes[1])
        same_clip = a.segment.asset_id == b.segment.asset_id
        return ratio < (1.25 if same_clip else 1.18) and changed < (0.5 if same_clip else 0.38)
    return changed < 0.3


def _check_variety(reel: _Reel) -> PictureCheck:
    name, label = "variety", "Neighbouring shots differ"
    if len(reel.shots) < 3:
        return _nothing(name, label, "Too few shots to compare", 1.0)
    pairs = list(itertools.pairwise(reel.shots))
    alike = [b.index for a, b in pairs if _alike(reel, a, b)]
    clips = [b.index for a, b in pairs if a.segment.asset_id == b.segment.asset_id]
    again: list[int] = []
    for i, shot in enumerate(reel.shots):
        for other in reel.shots[:i]:
            if shot.segment.asset_id != other.segment.asset_id:
                continue
            shared = min(shot.segment.source_out, other.segment.source_out) - max(
                shot.segment.source_in, other.segment.source_in
            )
            if shared > 0.3:
                again.append(shot.index)
    lengths = Counter(round((s.last - s.first) / 3) for s in reel.shots)
    commonest = lengths.most_common(1)[0][1] / len(reel.shots)
    faults = len(set(alike) | set(again)) + 0.5 * len(clips)
    parts = []
    if alike:
        parts.append(f"{_names(alike)} looks almost like the shot before it")
    if again:
        parts.append(f"{_names(again)} repeats footage already shown")
    if clips:
        parts.append(f"{_names(clips)} follows a shot of the same clip")
    used = len({s.segment.asset_id for s in reel.shots})
    detail = "; ".join(parts)
    return PictureCheck(
        name=name, label=label, passed=faults <= 0.1 * len(pairs),
        score=float(np.clip(1.0 - 3.0 * faults / len(pairs) - 0.4 * _ramp(commonest, 0.6, 1.0),
                            0.0, 1.0)),
        measured={"alike_pairs": len(alike), "repeated_footage": len(set(again)),
                  "same_clip_neighbours": len(clips), "clips_used": used,
                  "share_of_commonest_length": round(commonest, 3)},
        detail=(detail[0].upper() + detail[1:]) if detail
        else f"{used} clips in {len(reel.shots)} shots, no two neighbours alike",
        shots=sorted(set(alike) | set(again) | set(clips)),
    )  # fmt: skip


def _style_of(plan: EditDecisionPlan) -> EditStyle:
    """The plan's edit style, or the one its genre would get."""
    try:
        return style_for(plan.genre, plan.edit_style or None)
    except (ValueError, OSError):
        return style_for("mixed")


def _check_moves(reel: _Reel, change: FloatArray) -> PictureCheck:
    name, label = "moves_between_shots", "Moves across cuts: few, and seen"
    cuts = reel.shots[1:]
    if not cuts:
        return _nothing(name, label, "No cuts", 1.0)
    style = _style_of(reel.plan)
    budget = style.joins.share
    moved = [s for s in cuts if _join_name(s.segment, s.index)]
    share = len(moved) / len(cuts)
    rows = [b.index for a, b in itertools.pairwise(moved) if b.index - a.index == 1]
    unseen: list[int] = []
    for shot in moved:
        half = shot.segment.join_in
        if half is None or half.kind in ("flash", "dip"):
            continue
        near = np.arange(max(1, shot.first - 2), min(reel.film.frames, shot.first + 3))
        near = near[near != shot.first]
        calm = reel.calm(shot)
        base = float(np.median(change[calm])) if len(calm) else 0.0
        if len(near) and float(np.median(change[near])) < max(3.0, 1.3 * base):
            unseen.append(shot.index)
    kinds = [_join_name(s.segment, s.index) for s in moved]
    same = 1 + max(
        (sum(1 for _ in group) - 1 for _, group in itertools.groupby(kinds)), default=0
    )
    room = max(0.06, 1.0 / len(cuts))
    too_many = share > budget + room
    too_few = not moved and budget * len(cuts) >= 1.5
    parts = []
    if too_many:
        parts.append(f"{share:.0%} of the cuts carry a move, the style allows about {budget:.0%}")
    if too_few:
        parts.append(f"no cut carries a move although the style wants about {budget:.0%}")
    if rows:
        parts.append(f"moves on two cuts in a row at {_names(rows)}")
    if unseen:
        parts.append(f"the planned move into {_names(unseen)} cannot be seen")
    if same >= 4:
        parts.append(f"the same move ({kinds[0]}) {same} times running")
    words = ", ".join(f"{c} {k}" for k, c in Counter(kinds).most_common())
    detail = "; ".join(parts)
    score = 1.0 - 0.45 * (too_many or too_few) - 0.2 * len(rows) - 0.25 * len(unseen)
    return PictureCheck(
        name=name, label=label, passed=not parts,
        score=float(np.clip(score - 0.1 * max(0, same - 3), 0.0, 1.0)),
        measured={"share": round(share, 3), "budget": round(budget, 3), "moves": len(moved),
                  "in_a_row": len(rows), "not_visible": len(unseen), "same_running": same if moved
                  else 0, "style": style.name},
        detail=(detail[0].upper() + detail[1:]) if detail
        else f"{len(moved)} of {len(cuts)} cuts carry a move ({words or 'none'})",
        shots=sorted(set(rows) | set(unseen)),
    )  # fmt: skip


def _hero_shot(reel: _Reel) -> tuple[_Shot, float] | None:
    """The shot of the drop and the second it lands on, when the reel has one."""
    lock = reel.plan.beat_lock
    if lock is not None and lock.hero_index is not None and lock.hero_index < len(reel.shots):
        shot = reel.shots[lock.hero_index]
        return shot, float(lock.hero_time_sec if lock.hero_time_sec is not None else shot.start)
    hero = next((s for s in reel.shots if s.segment.role == "hero"), None)
    return (hero, hero.start) if hero is not None else None


def _level_db(mix: NDArray[np.float32], a: float, b: float) -> float | None:
    """Level between two reel seconds in dBFS, without the bass that a phone does not play."""
    part = np.asarray(mix[round(a * AUDIO_RATE) : round(b * AUDIO_RATE)], dtype=np.float64)
    if len(part) < AUDIO_RATE // 20:
        return None
    thin = part - gaussian_filter1d(part, AUDIO_RATE / (2.0 * math.pi * 150.0), axis=0)
    return 10.0 * math.log10(float(np.mean(thin**2)) + 1e-12)


def _check_energy(
    reel: _Reel, motion: FloatArray, mix: NDArray[np.float32] | None
) -> PictureCheck:
    name, label = "energy_curve", "The drop is livelier than the lead"
    hero = _hero_shot(reel)
    if hero is None:
        return _nothing(name, label, "The reel has no planned drop or hero moment", 1.0)
    shot, at = hero
    opening = [s.last for s in reel.shots[: shot.index] if s.segment.role == "hook"]
    a, b = (max(opening) if opening else 0), shot.first
    end = min(reel.film.frames, round((at + 8.0) * reel.fps))
    if len(reel.shots) > shot.index + 2:
        end = min(end, reel.shots[-1].first)  # the last shot is meant to come to rest
    c = min(round(at * reel.fps), end)
    if b - a < reel.fps or end - c < reel.fps:
        return _nothing(name, label, "Not enough reel before or after the drop to compare", 1.0)
    calm = ~(reel.busy.joined | reel.busy.lit)
    calm[[s.first for s in reel.shots if s.first < len(calm)]] = False

    def moved(lo: int, hi: int) -> float:
        rows = np.arange(lo, hi)[calm[lo:hi]]
        return float(np.mean(np.minimum(motion[rows], 80.0))) if len(rows) else 0.0

    def cuts(lo: int, hi: int) -> float:
        return sum(1 for s in reel.shots[1:] if lo < s.first <= hi) / ((hi - lo) / reel.fps)

    move = math.log2(max(0.5, moved(c, end)) / max(0.5, moved(a, b)))
    pace = math.log2(max(0.1, cuts(c, end)) / max(0.1, cuts(a, b)))
    lively = 0.6 * move + 0.4 * pace
    before = _level_db(mix, a / reel.fps, b / reel.fps) if mix is not None else None
    after = _level_db(mix, c / reel.fps, end / reel.fps) if mix is not None else None
    lift = after - before if before is not None and after is not None else None
    # Music that does not get louder there has no drop to answer; only a slump is a fault then.
    opens = lift is None or lift >= 1.5
    ok = lively >= (0.0 if opens else -0.35)
    detail = (
        f"After the drop: {2.0**move:.1f} times the movement and {2.0**pace:.1f} times the cuts of "
        f"the lead" + (f", sound {lift:+.0f} dB" if lift is not None else "")
    )  # fmt: skip
    return PictureCheck(
        name=name, label=label, passed=ok, score=_ramp(lively, -1.2, 0.35),
        measured={"movement_ratio": round(2.0**move, 2), "cut_ratio": round(2.0**pace, 2),
                  "sound_lift_db": None if lift is None else round(lift, 1),
                  "drop_sec": round(at, 3)},
        detail=detail if ok else detail + ": the picture gets calmer when the music opens up",
    )  # fmt: skip


@dataclass(frozen=True)
class _CueSearch:
    """One cue of the plan next to what was found of it."""

    name: str
    want_sec: float
    planned_gain: float
    read: CueReading | None

    @property
    def off_ms(self) -> float:
        """How late the peak is, in milliseconds."""
        assert self.read is not None
        return (self.read.at_sec - self.want_sec) * 1000.0 + self.read.off_ms


def _search_cues(plan: EditDecisionPlan, mix: NDArray[np.float32]) -> tuple[list[_CueSearch], int]:
    """Every cue looked for in the mix, and how many sounds are not known here."""
    found: list[_CueSearch] = []
    unknown = 0
    for cue in plan.sound_design.sfx_cues:
        name = str(cue.get("cue", ""))
        sound = _cue_sound(name)
        if sound is None:
            unknown += 1
            continue
        start = float(cue.get("time_sec", 0.0))
        found.append(_CueSearch(
            name=name, want_sec=float(cue.get("peak_at_sec", start + sound[1])),
            planned_gain=10.0 ** (float(cue.get("gain_db", 0.0)) / 20.0),
            read=_find_cue(mix, sound[0], start, sound[1], name),
        ))  # fmt: skip
    return found, unknown


def _check_cues(reel: _Reel, mix: NDArray[np.float32] | None) -> PictureCheck:
    """Each designed sound looked for by its own waveform.

    The clear ones tell how much the mastering raised everything.  From that follows how clearly
    each of the others would have to show, so a sound that is missing can be told from one that
    is there but buried under the music.
    """
    name, label = "designed_sounds", "Designed sounds are heard and on time"
    if not reel.plan.sound_design.sfx_cues:
        style = _style_of(reel.plan)
        if style.sound.density < 0.15:
            return _nothing(name, label, "The plan has no designed sounds", 1.0)
        return PictureCheck(
            name=name, label=label, passed=False, score=0.4,
            measured={"cues": 0, "style": style.name},
            detail="Nothing but music: the plan has no designed sounds, the style expects some",
        )  # fmt: skip
    if mix is None:
        return _unmeasured(name, label, "the file has no readable sound", "warning", 1.0)
    cues, unknown = _search_cues(reel.plan, mix)
    if not cues:
        return _unmeasured(name, label, "none of the cue sounds is known", "warning", 1.0)
    frame_ms = 1000.0 / reel.fps + 0.5
    raised = [
        c.read.gain / c.planned_gain for c in cues
        if c.read is not None and c.read.clearness >= 1.6 * CUE_CLEARNESS
        and abs(c.off_ms) <= frame_ms
    ]  # fmt: skip
    master = float(np.median(raised)) if raised else None
    missing: list[_CueSearch] = []
    late: list[_CueSearch] = []
    buried: list[_CueSearch] = []
    heard: list[_CueSearch] = []
    for c in cues:
        if c.read is None:
            missing.append(c)
            continue
        due = CUE_CLEARNESS if master is None else c.planned_gain * master / c.read.needed
        on_time = abs(c.off_ms) <= frame_ms
        if c.read.clearness >= CUE_CLEARNESS and c.read.level_db >= CUE_LEVEL_DB:
            (heard if on_time else late).append(c)
        elif due < 1.2 * CUE_CLEARNESS or (on_time and c.read.clearness >= 0.5 * due):
            buried.append(c)
        else:
            missing.append(c)
    parts = []
    for rows, words in (
        (missing, "not in the mix"), (late, "off its place"), (buried, "buried under the music"),
    ):  # fmt: skip
        if rows:
            parts.append(f"{words}: " + ", ".join(
                f"{c.name} at {c.want_sec:.2f} s"
                + (f" ({c.off_ms:+.0f} ms)" if rows is late else "") for c in rows[:4]
            ))  # fmt: skip
    faults = len(missing) + len(late)
    offsets = [abs(c.off_ms) for c in heard]
    levels = [c.read.level_db for c in heard if c.read is not None]
    detail = "; ".join(parts)
    return PictureCheck(
        name=name, label=label, passed=faults == 0 and len(buried) <= max(1, 0.25 * len(cues)),
        score=max(0.0, 1.0 - (1.5 * faults + 0.5 * len(buried)) / max(3, len(cues))),
        measured={"cues": len(cues) + unknown, "heard_on_time": len(heard),
                  "missing": len(missing), "off_time": len(late), "buried": len(buried),
                  "unknown_sounds": unknown,
                  "largest_offset_ms": round(max(offsets), 1) if offsets else None,
                  "median_level_db": round(float(np.median(levels)), 1) if levels else None},
        detail=(detail[0].upper() + detail[1:]) if detail
        else f"All {len(cues)} designed sounds are in the mix, at most {max(offsets):.0f} ms off",
        times=[round(c.want_sec, 3) for c in missing + late],
    )  # fmt: skip


def _check_opening(reel: _Reel, mix: NDArray[np.float32] | None) -> PictureCheck:
    name, label = "opening_sound", "Something is heard in the first second"
    if mix is None:
        return _unmeasured(name, label, "the file has no readable sound", "warning", 0.8)
    level = _level_db(mix, 0.0, 1.0)
    whole = _level_db(mix, 0.0, len(mix) / AUDIO_RATE)
    if level is None or whole is None:
        return _unmeasured(name, label, "the sound is too short", "warning", 0.8)
    under = whole - level
    ok = level >= OPENING_DB and under <= 18.0
    return PictureCheck(
        name=name, label=label, weight=0.8, passed=ok,
        score=min(_ramp(level, -55.0, OPENING_DB + 6.0), _ramp(under, 30.0, 10.0)),
        measured={"first_second_db": round(level, 1), "below_the_reel_db": round(under, 1)},
        detail=f"The first second is at {level:.0f} dBFS, {under:.0f} dB under the reel"
        + ("" if ok else ": nearly silent, most viewers will not wait"),
        times=[] if ok else [0.0],
    )  # fmt: skip


# --- the whole inspection -------------------------------------------------------------------------


HUE_FAMILIES = {
    "cyan_teal": (180.0, 255.0), "blue": (255.0, 295.0), "violet_purple": (295.0, 335.0),
    "pink_red_orange_skin": (335.0, 440.0), "yellow_green": (80.0, 180.0),
}  # fmt: skip


def _reel_look(film: Film, lab: NDArray[np.float32]) -> ReelLook:
    y = (film.tiny[..., 0].astype(np.float32) - 16.0) * (255.0 / 219.0)
    cb = (film.tiny[..., 1].astype(np.float32) - 128.0) * (255.0 / 224.0)
    cr = (film.tiny[..., 2].astype(np.float32) - 128.0) * (255.0 / 224.0)
    # Differences of R, G and B follow from those of Y, Cb and Cr.
    dy, db, dr = (np.diff(p, axis=0) for p in (y, cb, cr))
    strongest = np.maximum(
        np.maximum(np.abs(dy + 1.5748 * dr), np.abs(dy + 1.8556 * db)),
        np.abs(dy - 0.1873 * db - 0.4681 * dr),
    )
    x = lab[::3, 5:-5, 4:-4].reshape(-1, 3)
    chroma = np.hypot(x[:, 1], x[:, 2])
    hue = np.degrees(np.arctan2(x[:, 2], x[:, 1])) % 360.0
    strong = chroma > 12.0
    shares = {
        name: round(float((strong & ((hue - low) % 360.0 < high - low)).mean()), 3)
        for name, (low, high) in HUE_FAMILIES.items()
    }
    shares["neutral"] = round(float((~strong).mean()), 3)
    return ReelLook(
        # The analyser reads larger pictures, where less movement averages out: 1.26 and 1.21
        # times this value on two reels measured both ways.
        picture_change=round(1.23 * float(np.median(strongest.mean(axis=(1, 2)))), 1),
        lightness=[round(float(v), 1) for v in np.percentile(x[:, 0], [2, 25, 50, 75, 98])],
        chroma=round(float(np.median(chroma)), 1), share_by_hue=shares,
    )  # fmt: skip


def _fill_in(reel: _Reel, compared: list[list[_Compared]]) -> None:
    """Readings that need the whole reel: likeness to the plan, detail against the usual."""
    details = [r.detail for r in reel.readings if r.detail is not None]
    usual = float(np.median(details)) if details else 1.0
    for reading, looks in zip(reel.readings, compared, strict=True):
        if looks:
            reading.match = round(float(np.median([c.likeness for c in looks])), 3)
        # Against another picture than the planned one these would mean nothing.
        if looks and (reading.match or 0.0) >= MIN_LIKENESS:
            reading.render_light = round(float(np.median([c.light for c in looks])), 2)
            reading.tint_green_red = round(float(np.median([c.tint[0] for c in looks])), 2)
            reading.tint_blue_yellow = round(float(np.median([c.tint[1] for c in looks])), 2)
            reading.crispness = round(float(np.median([c.crispness for c in looks])), 3)
        if reading.detail is not None:
            reading.detail = reading.detail / max(1e-6, usual)
    for reading in reel.readings:
        for key, value in reading.model_dump().items():
            if isinstance(value, float):
                setattr(reading, key, round(value, 3))


def _safely(name: str, label: str, run: Callable[[], PictureCheck]) -> PictureCheck:
    """A check that breaks is a check that could not be measured, never a crashed render."""
    try:
        return run()
    except (ArithmeticError, IndexError, KeyError, ValueError, cv2.error, OSError) as exc:
        logger.warning("Picture check %s failed: %s", name, exc, exc_info=True)
        return _unmeasured(name, label, f"{type(exc).__name__}: {exc}", "warning", 1.0)


def inspect_picture(
    video_path: Path,
    plan: EditDecisionPlan,
    cut_times: Sequence[float],
    fps: float,
    tracks: Mapping[str, MotionTrack] | None = None,
    asset_map: Mapping[str, MediaAsset] | None = None,
    ffmpeg_bin: str = "ffmpeg",
    *,
    text_boxes: Sequence[TextBox] | None = None,
) -> PictureReport:
    """Measure the finished file and say what a viewer would notice.

    ``cut_times`` are the renderer's cuts in reel seconds (with or without the 0.0 start; the
    plan's own times are used when their number does not fit).  Without ``tracks`` nothing can be
    said about the subject and without ``asset_map`` (with proxies) nothing about the planned
    picture: those checks then fail as "not measured".  ``text_boxes`` are the settled ink boxes
    of titles and captions; when they are missing, title boxes are read from the picture.
    Raises ``PictureError`` only when the file has no readable video.
    """
    begun = time.monotonic()
    path = Path(video_path)
    before = cv2.getNumThreads()
    cv2.setNumThreads(THREADS)
    planned = _PlannedPictures()
    try:
        return _inspect(
            path, plan, cut_times, float(fps), dict(tracks or {}), dict(asset_map or {}),
            ffmpeg_bin, list(text_boxes or []), planned, begun,
        )  # fmt: skip
    finally:
        planned.close()
        cv2.setNumThreads(before)


def _inspect(
    path: Path, plan: EditDecisionPlan, cut_times: Sequence[float], fps: float,
    tracks: dict[str, MotionTrack], assets: dict[str, MediaAsset], ffmpeg_bin: str,
    texts: list[TextBox], planned: _PlannedPictures, begun: float,
) -> PictureReport:  # fmt: skip
    expected = round(sum(s.output_duration_sec for s in plan.timeline_segments) * fps)
    first = _lay_shots(plan, cut_times, expected, fps, assets, tracks)
    busy = _busy(first, expected)
    keep = {at for shot in first for at in _shot_looks(shot, busy)}
    if not texts:
        keep |= {at for spec in plan.graphics for at in _title_looks(spec, expected, fps)}
    film = measure_film(path, fps, ffmpeg_bin, keep)
    shots = _lay_shots(plan, cut_times, film.frames, fps, assets, tracks)
    busy = _busy(shots, film.frames)
    lab = _to_lab(film.tiny)
    reel = _Reel(
        plan=plan, film=film, shots=shots, busy=busy, lab=lab,
        change=_scene_change(film, lab), typed=_typed_blocks(plan, texts, film.frames, fps),
        texts=texts, texts_known=bool(texts), readings=[],
        subjects=[_subject_view(s, busy) for s in shots], video_path=path, ffmpeg_bin=ffmpeg_bin,
    )  # fmt: skip
    if not texts and plan.graphics:
        found = _find_type(reel, planned)
        if found:
            reel.texts, reel.texts_known = found, True
    change, motion = _frame_change(film, reel.typed), _frame_motion(film, reel.typed)
    reel.readings = [_read_shot(reel, s, motion, change) for s in shots]
    _fill_in(reel, _compare_shots(reel, planned))
    mix = _read_sound(path, ffmpeg_bin)
    runs: list[tuple[str, str, Callable[[], PictureCheck]]] = [
        ("cuts_on_plan", "Cuts where they were planned", lambda: _check_cuts(reel)),
        ("no_frozen_frames", "No frozen or repeated frames",
         lambda: _check_frozen(reel, change, planned)),
        ("no_blank_frames", "No black or empty frames", lambda: _check_blank(reel)),
        ("real_slow_motion", "Slow motion with real frames",
         lambda: _check_slow_motion(reel, change)),
        ("follows_plan", "The planned moment and framing are on screen",
         lambda: _check_plan_match(reel)),
        ("subject_in_frame", "Subject inside the frame, head not cut",
         lambda: _check_subject(reel)),
        ("subject_size", "Subject large enough to read on a phone", lambda: _check_size(reel)),
        ("type_clear_of_subject", "Type does not cover the face", lambda: _check_type(reel)),
        ("light_between_shots", "Brightness holds from shot to shot", lambda: _check_light(reel)),
        ("colour_between_shots", "Colour holds from shot to shot", lambda: _check_colour(reel)),
        ("clipping", "Whites and blacks keep their detail", lambda: _check_clipping(reel)),
        ("steady_picture", "No unwanted shaking", lambda: _check_steady(reel)),
        ("sharpness", "Every shot as sharp as the reel", lambda: _check_sharp(reel)),
        ("flash_safety", "Safe for viewers who react to flashing light",
         lambda: _check_flashes(reel)),
        ("variety", "Neighbouring shots differ", lambda: _check_variety(reel)),
        ("moves_between_shots", "Moves across cuts: few, and seen",
         lambda: _check_moves(reel, change)),
        ("energy_curve", "The drop is livelier than the lead",
         lambda: _check_energy(reel, motion, mix)),
        ("designed_sounds", "Designed sounds are heard and on time",
         lambda: _check_cues(reel, mix)),
        ("opening_sound", "Something is heard in the first second",
         lambda: _check_opening(reel, mix)),
    ]  # fmt: skip
    checks = [_safely(name, label, run) for name, label, run in runs]
    counted = [c for c in checks if c.status != "not_applicable"]
    weight = sum(c.weight for c in counted)
    return PictureReport(
        video_path=str(path), fps=fps, duration_sec=round(film.duration, 3),
        style=plan.edit_style,
        passed=all(c.passed for c in checks if c.severity == "error"),
        overall_score=round(sum(c.weight * c.score for c in counted) / max(1e-6, weight), 3),
        checks=checks, shots=reel.readings, look=_reel_look(film, lab),
        took_sec=round(time.monotonic() - begun, 1),
    )  # fmt: skip


# --- numbers and pictures for people --------------------------------------------------------------


CRAFT_CHECKS = (  # what an editor decides, as against what a machine can get wrong
    "subject_in_frame", "subject_size", "type_clear_of_subject", "variety",
    "moves_between_shots", "energy_curve", "designed_sounds",
)  # fmt: skip


def craft_scorecard(report: PictureReport) -> dict[str, float | None]:
    """The report as flat numbers, for a before/after table of two reels.

    ``craft`` is the mean of the editor's checks, ``technical`` of the others.  ``score.*`` are
    the single checks (None when there was nothing to measure); the rest are plain measurements
    in the unit their name says.
    """
    def group(names: Sequence[str]) -> float | None:
        rows = [c for c in report.checks if c.name in names and c.status == "measured"]
        weight = sum(c.weight for c in rows)
        return round(sum(c.weight * c.score for c in rows) / weight, 3) if weight else None

    card: dict[str, float | None] = {
        "overall": report.overall_score,
        "craft": group(CRAFT_CHECKS),
        "technical": group([c.name for c in report.checks if c.name not in CRAFT_CHECKS]),
        "failed_checks": float(len(report.failed)),
        "duration_sec": report.duration_sec,
        "shots": float(len(report.shots)),
        "picture_change": report.look.picture_change if report.look is not None else None,
        "cuts_per_minute": round(
            60.0 * max(0, len(report.shots) - 1) / max(1e-6, report.duration_sec), 1
        ),
    }
    for check in report.checks:
        card[f"score.{check.name}"] = check.score if check.status == "measured" else None
    for check in report.checks:
        for key, value in check.measured.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                card[f"{check.name}.{key}"] = float(value)
    for field in ("motion", "lightness", "colourfulness", "subject_height", "enlarged"):
        values = [v for v in (getattr(s, field) for s in report.shots) if v is not None]
        card[f"shots.median_{field}"] = round(float(np.median(values)), 3) if values else None
    return card


def scorecard_table(before: Mapping[str, float | None], after: Mapping[str, float | None]) -> str:
    """Two scorecards side by side, one line per number."""
    keys = list(dict.fromkeys([*before, *after]))
    width = max((len(k) for k in keys), default=0)

    def show(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}".rstrip("0").rstrip(".")

    return "\n".join(
        f"{k:<{width}}  {show(before.get(k)):>10}  {show(after.get(k)):>10}" for k in keys
    )


SHEET_THUMB = (132, 235)
SHEET_COLUMNS = 4


def _thumbnails(
    video_path: Path, fps: float, wanted: set[int], ffmpeg_bin: str
) -> dict[int, Frame]:
    """Small RGB pictures of a few frames, from one pass over the file."""
    w, h = SHEET_THUMB
    cmd = [
        ffmpeg_bin, "-v", "error", "-nostdin", "-threads", str(THREADS), "-i", str(video_path),
        "-an", "-vf", f"scale={w}:{h}:flags=area,format=rgb24", "-fps_mode", "cfr",
        "-r", f"{fps:.6f}", "-f", "rawvideo", "-",
    ]  # fmt: skip
    out: dict[int, Frame] = {}
    size = w * h * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout is not None
        for i in itertools.count():
            raw = process.stdout.read(size)
            if len(raw) < size:
                break
            if i in wanted:
                out[i] = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    if not out:
        raise PictureError(f"{video_path.name} holds no decodable pictures")
    return out


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in (("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf") if bold
                 else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")):  # fmt: skip
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _fit(draw: ImageDraw.ImageDraw, text: str, font: Any, width: float) -> str:
    """The text, shortened until it fits."""
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "...", font=font) > width:
        text = text[:-1]
    return text.rstrip() + "..."


def _shot_words(shot: _Shot) -> tuple[str, str]:
    """(number and time, what the plan does with the shot)."""
    seg, speeds = shot.segment, shot.speeds
    low, high = float(speeds.min()), float(speeds.max())
    words = [seg.role or "no role"]
    move = _join_name(seg, shot.index)
    words.append(f"in: {move}" if move else "cut")
    if low < 0.97 or high > 1.03:
        words.append(f"{low:.2g}x" if high - low < 0.03 else f"{low:.2g}-{high:.2g}x")
    if seg.punches:
        words.append(f"{len(seg.punches)} hit" + ("s" if len(seg.punches) > 1 else ""))
    return f"{shot.index + 1}   {shot.start:.2f} - {shot.end:.2f} s", "  |  ".join(words)


def make_review_sheet(
    video_path: Path,
    plan: EditDecisionPlan,
    cut_times: Sequence[float],
    out_path: Path,
    report: PictureReport | None = None,
    *,
    fps: float = 30.0,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """A contact sheet for a person: first, middle and last frame of every shot, with its time,
    role and move.  With a ``report`` the shots it blames are marked and named."""
    expected = round(sum(s.output_duration_sec for s in plan.timeline_segments) * fps)
    shots = _lay_shots(plan, cut_times, expected, fps, {}, {})
    picks = {
        s.index: (s.first, (s.first + s.last) // 2, max(s.first, s.last - 1)) for s in shots
    }
    wanted = {i for p in picks.values() for i in p}
    pictures = _thumbnails(Path(video_path), fps, wanted, ffmpeg_bin)
    blamed: dict[int, list[str]] = {}
    for check in report.checks if report is not None else []:
        for index in check.shots if not check.passed else []:
            blamed.setdefault(index, []).append(check.name.replace("_", " "))
    tw, th = SHEET_THUMB
    cell_w, cell_h, gap, pad = 3 * tw + 4, th + 66, 22, 28
    failed = report.failed if report is not None else []
    top = 78 + 24 * min(len(failed), 10)
    rows = math.ceil(len(shots) / SHEET_COLUMNS)
    sheet = Image.new(
        "RGB",
        (2 * pad + SHEET_COLUMNS * cell_w + (SHEET_COLUMNS - 1) * gap, top + rows * cell_h + pad),
        (22, 23, 26),
    )
    draw = ImageDraw.Draw(sheet)
    title, plain, small = _font(26, True), _font(17), _font(15)
    head = f"{Path(video_path).name}   {len(shots)} shots, {expected / fps:.1f} s"
    if report is not None:
        head += f"   score {report.overall_score:.2f}"
    wide = sheet.width - 2 * pad
    draw.text((pad, 20), _fit(draw, head, title, wide), font=title, fill=(240, 240, 240))
    for i, check in enumerate(failed[:10]):
        line = _fit(draw, f"{check.label}: {check.detail}", plain, wide)
        draw.text((pad, 60 + 24 * i), line, font=plain, fill=(255, 150, 110))
    for shot in shots:
        row, column = divmod(shot.index, SHEET_COLUMNS)
        x, y = pad + column * (cell_w + gap), top + row * cell_h
        name, words = _shot_words(shot)
        faults = blamed.get(shot.index, [])
        draw.text((x, y), name, font=plain, fill=(255, 150, 110) if faults else (235, 235, 235))
        note = ", ".join(faults) if faults else words
        draw.text((x, y + 22), _fit(draw, note, small, cell_w), font=small,
                  fill=(255, 150, 110) if faults else (165, 168, 175))  # fmt: skip
        for j, at in enumerate(picks[shot.index]):
            picture = pictures.get(at)
            box = (x + j * (tw + 2), y + 44)
            if picture is not None:
                sheet.paste(Image.fromarray(picture), box)
            else:  # the file ends before the plan does
                draw.rectangle((*box, box[0] + tw - 1, box[1] + th - 1), outline=(120, 60, 50))
        if faults:
            draw.rectangle((x - 3, y + 41, x + cell_w - 1, y + 45 + th), outline=(255, 120, 80))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90) if out.suffix.lower() in (".jpg", ".jpeg") else sheet.save(out)
    return out
