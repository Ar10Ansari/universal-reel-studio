"""Clip tracker: where the subject is, how it moves, what the camera does, when the view is lost.

No trained model is used: the main subject is the thing that moves on its own once the camera's
motion has been taken out, and that keeps the same colours while it does so.

1. **Look** (one pass over the proxy, streamed): dense optical flow between samples, a robust
   camera model (pan, zoom, roll), what is left of the flow (= things moving by themselves), a
   colour code per pixel, sharpness, brightness, and a few small stills for the face detector.
2. **Colours**: which colours move by themselves in this clip, and in all clips together.
3. **Path**: the cheapest way through the best candidate places of every sample, twice; the second
   time with the colours found along the first path.
4. **Body**: around the path, colours inside the box are weighed against colours outside it, the
   box is fitted to what stands out, and that is repeated so that head, legs and a held object join.
5. **Trust and readings**: how sure we are, action, camera travel, shake, blocked view.

Colour codes and leftover motion are kept as small compressed maps, so long clips stay cheap in
memory.  Everything is deterministic and does not depend on the order of the clips.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import logging
import math
import threading
import zlib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from scipy.ndimage import (
    gaussian_filter1d,
    median_filter,
    percentile_filter,
    uniform_filter1d,
)

from app.models.media import MediaAsset, MediaType
from app.models.motion import MotionTrack
from engine.media_intelligence.visual_analyzer import _load_face_cascade

logger = logging.getLogger(__name__)

# Change this whenever the numbers in a track change: it is part of the cache key.
TRACK_VERSION = "track-1"

Array = npt.NDArray[Any]

SAMPLE_RATE = 15.0  # samples per second we aim for; the real rate divides the clip's own rate
_WORK_AREA = 216 * 384  # pixels of the picture the flow is measured on, any shape
_CELL = 18  # working pixels per side of a cell in the coarse "did this area change" grid
_STILL_EVERY = 12  # samples between two stills kept for the face detector

# Colour code: 8 lightness steps, 20 x 20 steps of colour (CIE Lab, centred on grey).
_L_STEPS, _C_STEPS = 8, 20
_BINS = _L_STEPS * _C_STEPS * _C_STEPS
_MOTION_UNIT = 20.0  # stored motion = working pixels per 1/15 s times this

_SEGMENT = 8  # samples that share one colour model of the body
_CANDIDATES = 6  # places per sample the path can choose from
_COSTS = (6, 1, 1, 1, 1)  # share of the work per stage: look, path, draft, body, readings


# --- 1. look -----------------------------------------------------------------------------------


@dataclass
class _Signals:
    """Everything measured in one pass over a clip.  Lists have one entry per sample."""

    asset_id: str
    rate: float
    map_w: int
    map_h: int
    colours: list[bytes] = field(default_factory=list)  # packed colour codes, map_h x map_w
    motion: list[Array] = field(default_factory=list)  # leftover motion at half the map size
    cam: list[tuple[float, float, float]] = field(default_factory=list)  # x, y, log zoom per sec
    trust: list[float] = field(default_factory=list)  # share of the picture the camera explains
    sharp: list[float] = field(default_factory=list)
    luma: list[float] = field(default_factory=list)
    novel: list[Array] = field(default_factory=list)  # coarse grid: 1 where content is new
    contrast: list[float] = field(default_factory=list)  # spread of brightness across the picture
    stills: dict[int, bytes] = field(default_factory=dict)
    moving_hist: Array = field(default_factory=lambda: np.zeros(_BINS))
    still_hist: Array = field(default_factory=lambda: np.zeros(_BINS))

    @property
    def n(self) -> int:
        return len(self.colours)

    def colour_map(self, k: int) -> Array:
        raw = np.frombuffer(zlib.decompress(self.colours[k]), np.uint8)
        low, high = raw.reshape(2, self.map_h, self.map_w)
        return np.asarray(cv2.merge([low, high]).view(np.uint16)[..., 0])

    def motion_map(self, k: int) -> Array:
        """Motion that the camera does not explain, in working pixels per 1/15 s; half size."""
        return self.motion[k].astype(np.float32) / np.float32(_MOTION_UNIT)


def _colour_codes(bgr: Array) -> Array:
    """One small integer per pixel: which colour cell it falls into."""
    lab = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB), dtype=np.int16)
    a = np.clip((lab[..., 1] - 48) >> 3, 0, _C_STEPS - 1)
    b = np.clip((lab[..., 2] - 48) >> 3, 0, _C_STEPS - 1)
    codes = (lab[..., 0] >> 5) * (_C_STEPS * _C_STEPS) + a * _C_STEPS + b
    return np.asarray(codes, dtype=np.uint16)


def _shrink(image: Array, width: int, height: int) -> Array:
    """Smaller copy.  Halving first is both cleaner and much faster than one big area resize."""
    while image.shape[1] >= 2 * width and image.shape[0] >= 2 * height:
        size = (image.shape[1] // 2, image.shape[0] // 2)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if image.shape[1] == width and image.shape[0] == height:
        return image
    return np.asarray(cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR))


def _samples(path: str) -> Iterator[tuple[float, int, float, Array]]:
    """Frames nearest to an even time grid: (time, grid slots it fills, rate, BGR picture).

    Real frame times are used, so a proxy with a gap or uneven timing stays in step with the
    source: a missing frame does not push everything after it out of place.
    """
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            return
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not 1.0 <= fps <= 240.0:
            fps = 30.0
        rate = fps / max(1, round(fps / SAMPLE_RATE))
        slot, index = 0, -1
        while cap.grab():
            index += 1
            at = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            if at <= 0.0 and index > 0:  # some containers carry no times
                at = index / fps
            last = math.floor((at + 0.5 / fps) * rate + 1e-6)
            if last < slot:
                continue
            ok, image = cap.retrieve()
            if not ok or image is None or image.ndim != 3:
                continue
            yield at, last - slot + 1, rate, image
            slot = last + 1
    finally:
        cap.release()


class _Looker:
    """Measures one clip sample by sample; holds the scratch arrays that do not change."""

    def __init__(self, asset_id: str, rate: float, width: int, height: int) -> None:
        scale = min(1.0, math.sqrt(_WORK_AREA / float(width * height)))
        map_w, map_h = max(24, round(width * scale / 2)), max(24, round(height * scale / 2))
        self.out = _Signals(asset_id, rate, map_w, map_h)
        self.w, self.h = 2 * map_w, 2 * map_h
        ys, xs = np.mgrid[0 : self.h, 0 : self.w].astype(np.float32)
        self.xs, self.ys = xs, ys
        self.points = np.stack([xs[6::12, 6::12], ys[6::12, 6::12]], -1).reshape(-1, 2)
        self.cells = (max(6, round(self.w / _CELL)), max(6, round(self.h / _CELL)))
        # OpenCV's type stubs leave this one out.
        self.flow = cv2.DISOpticalFlow_create(  # type: ignore[attr-defined]
            cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST
        )
        self.prev: Array | None = None
        self.prev_at = 0.0

    def add(self, at: float, slots: int, image: Array) -> None:
        out = self.out
        small = _shrink(image, self.w, self.h)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        size = (out.map_w, out.map_h)
        codes = _colour_codes(cv2.resize(small, size, interpolation=cv2.INTER_AREA))
        motion, cam, trust, novel = self._compare(gray, at)
        rest = cv2.resize(motion, size, interpolation=cv2.INTER_AREA).ravel()
        flat = codes.ravel()
        out.moving_hist += np.bincount(flat, np.clip((rest - 0.8) / 2.0, 0.0, 1.0), _BINS)
        out.still_hist += np.bincount(flat[rest < 0.5], minlength=_BINS)
        # Low and high bytes apart: smaller, and quicker to unpack than the plain numbers.
        code_bytes = zlib.compress(np.stack([codes & 255, codes >> 8]).astype(np.uint8), 1)
        half = cv2.resize(motion, (out.map_w // 2, out.map_h // 2), interpolation=cv2.INTER_AREA)
        stored = np.minimum(half * _MOTION_UNIT, 255.0).astype(np.uint8)
        sharp = float(cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_16S))[1][0, 0]) ** 2
        light = cv2.resize(gray, self.cells, interpolation=cv2.INTER_AREA)
        for _ in range(slots):  # a gap in the footage: the picture stands still for several slots
            if out.n % _STILL_EVERY == 0:
                out.stills[out.n] = self._still(image)
            out.colours.append(code_bytes)
            out.motion.append(stored)
            out.cam.append(cam)
            out.trust.append(trust)
            out.novel.append(novel)
            out.sharp.append(sharp)
            out.luma.append(float(gray.mean()) / 255.0)
            out.contrast.append(float(light.std()) / 255.0)
        self.prev, self.prev_at = gray, at

    def _still(self, image: Array) -> bytes:
        gray = cv2.cvtColor(_shrink(image, self.w * 5 // 4, self.h * 5 // 4), cv2.COLOR_BGR2GRAY)
        ok, data = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return bytes(data.tobytes()) if ok else b""

    def _compare(
        self, gray: Array, at: float
    ) -> tuple[Array, tuple[float, float, float], float, Array]:
        """Flow from the last sample: leftover motion, camera travel, camera trust, new content."""
        if self.prev is None:
            nothing = np.zeros(self.cells[::-1], np.uint8)
            return np.zeros(gray.shape, np.float32), (0.0, 0.0, 0.0), 1.0, nothing
        sec = max(1e-3, at - self.prev_at)
        flow = cv2.blur(self.flow.calc(self.prev, gray, None), (5, 5))
        model, inliers = cv2.estimateAffinePartial2D(
            self.points,
            self.points + flow[6::12, 6::12].reshape(-1, 2),
            ransacReprojThreshold=1.2,
            maxIters=300,
        )
        if model is None:
            model, trust = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 0.0
        else:
            trust = float(np.mean(inliers))
        m = model.astype(np.float32)
        # The model maps the last picture onto this one, so its shift is the way content travels.
        shift_x = (m[0, 0] - 1) * self.xs + m[0, 1] * self.ys + m[0, 2]
        shift_y = m[1, 0] * self.xs + (m[1, 1] - 1) * self.ys + m[1, 2]
        rest = cv2.magnitude(flow[..., 0] - shift_x, flow[..., 1] - shift_y)
        # On a surface without any grain the flow is a guess, so a plain wall must not "move".
        level = gray.astype(np.float32)
        grain = cv2.blur(cv2.absdiff(level, cv2.blur(level, (5, 5))), (11, 11))
        rest = rest * np.clip((grain - 0.5) / 1.5, 0.0, 1.0) / np.float32(sec * SAMPLE_RATE)
        zoom = math.log(max(1e-3, math.hypot(float(m[0, 0]), float(m[1, 0]))))
        cam = (
            float(shift_x.mean()) / self.w / sec,
            float(shift_y.mean()) / self.h / sec,
            zoom / sec,
        )
        # Where the last picture cannot be rebuilt from this one, something new covers the view.
        back = cv2.remap(
            gray, self.xs + flow[..., 0], self.ys + flow[..., 1], cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )  # fmt: skip
        miss = cv2.resize(cv2.absdiff(back, self.prev), self.cells, interpolation=cv2.INTER_AREA)
        return rest, cam, trust, (miss > 30).astype(np.uint8)


def _look(asset: MediaAsset, stop: Callable[[], bool]) -> _Signals | None:
    """Pass over one proxy.  None (with a warning) when there is nothing usable to look at."""
    name = asset.filename or asset.asset_id
    if not asset.proxy_path or not Path(asset.proxy_path).is_file():
        logger.warning("No motion track for %s: its proxy is missing", name)
        return None
    looker: _Looker | None = None
    shape: tuple[int, ...] = ()
    try:
        for at, slots, rate, image in _samples(asset.proxy_path):
            if stop():
                return None
            if looker is None:
                shape = image.shape
                looker = _Looker(asset.asset_id, rate, image.shape[1], image.shape[0])
            if image.shape == shape:
                looker.add(at, slots, image)
    except cv2.error as exc:
        logger.warning("No motion track for %s: OpenCV failed on its proxy (%s)", name, exc)
        return None
    if looker is None or looker.out.n < 3:
        logger.warning("No motion track for %s: its proxy is unreadable or too short", name)
        return None
    return looker.out


# --- 2. colours --------------------------------------------------------------------------------


def _ramp(value: Array | float, low: float, high: float) -> Array:
    """0 below ``low``, 1 above ``high`` (or the other way round when high < low)."""
    return np.asarray(np.clip((np.asarray(value) - low) / (high - low), 0.0, 1.0))


def _share(hist: Array) -> Array:
    """Histogram as shares, with neighbouring colours blended a little."""
    cube = hist.reshape(_L_STEPS, _C_STEPS, _C_STEPS).astype(np.float32)
    cube = np.stack([cv2.GaussianBlur(layer, (0, 0), 0.8) for layer in cube])
    pad = np.pad(cube, ((1, 1), (0, 0), (0, 0)), "edge")
    flat = (0.6 * cube + 0.2 * pad[:-2] + 0.2 * pad[2:]).ravel().astype(np.float64)
    return np.asarray(flat / max(1e-9, float(flat.sum())))


def _odds(inside: Array, outside: Array, floor: float) -> Array:
    """Log odds per colour: above 0 the colour belongs to ``inside``."""
    return np.asarray(np.log((_share(inside) + floor) / (_share(outside) + floor)))


def _unit(hist: Array) -> Array:
    return np.asarray(hist / max(1e-9, float(hist.sum())))


def _path_colours(sig: _Signals, path: Array, every: int) -> tuple[Array, Array, float]:
    """Colours in a small upright patch on the path, colours elsewhere, and the path's worth."""
    inside, outside = np.zeros(_BINS), np.zeros(_BINS)
    half_w, half_h = round(0.12 * sig.map_w), round(0.14 * sig.map_h)
    for i, (x, y, value) in enumerate(path):
        codes = sig.colour_map(i * every)
        rows = slice(max(0, int(y) - half_h), int(y) + half_h)
        cols = slice(max(0, int(x) - half_w), int(x) + half_w)
        patch = np.bincount(codes[rows, cols].ravel(), minlength=_BINS)
        rest = np.bincount(codes.ravel(), minlength=_BINS) - patch
        inside += value * patch / max(1, patch.sum())
        outside += value * rest / max(1, rest.sum())
    return _unit(inside), _unit(outside), float(np.median(path[:, 2]))


@dataclass
class _Palette:
    """What the subject looks like: a 0..1 weight and the log odds for every colour."""

    weight: Array
    odds: Array


def _palettes(seen: Sequence[tuple[Array, Array, float]]) -> list[_Palette]:
    """One palette per clip: colours shared by all clips, mixed with the clip's own.

    When the clips show the same person, the shared colours are far more reliable than any single
    clip; when every clip has another subject, the clip's own colours count more.
    """
    worth = np.array([max(0.0, value - 0.12) ** 2 + 1e-6 for _, _, value in seen])
    inside = np.sum([w * i for w, (i, _, _) in zip(worth, seen, strict=True)], axis=0)
    outside = np.sum([o for _, o, _ in seen], axis=0)
    shared = _odds(inside, outside, 3e-5)
    likeness = []
    for w, (own_in, _, _) in zip(worth, seen, strict=True):
        others = _share(inside - w * own_in) if len(seen) > 1 else np.zeros(_BINS)
        mark = np.clip(shared, 0.0, 2.0)
        a, b = _share(own_in) * mark, others * mark
        likeness.append(float(a @ b / max(1e-12, math.sqrt(float(a @ a) * float(b @ b)))))
    same = float(np.average(likeness, weights=worth))
    trust_shared = float(np.clip(0.35 + 1.1 * (same - 0.2), 0.35, 0.9))
    out = []
    for own_in, own_out, _ in seen:
        odds = trust_shared * shared + (1.0 - trust_shared) * _odds(own_in, own_out, 3e-5)
        weight = np.clip(odds - 0.3, 0.0, 2.5) / 2.5
        out.append(_Palette(weight.astype(np.float32), odds.astype(np.float32)))
    return out


# --- 3. path -----------------------------------------------------------------------------------


def _own_motion(sig: _Signals) -> Array:
    """Small maps of how much each place has moved by itself in the last and next seconds.

    The memory travels with the camera, so a player who stands still for a moment keeps the credit
    of the last swing, while a parked car or a tarpaulin of the same colour never earns any.
    """
    w, h = max(6, sig.map_w // 4), max(6, sig.map_h // 4)
    now = np.zeros((sig.n, h, w), np.float32)
    for k in range(sig.n):
        rest = cv2.resize(sig.motion_map(k), (w, h), interpolation=cv2.INTER_AREA)
        around = cv2.blur(rest, (w // 2 * 2 + 1, h // 2 * 2 + 1))
        sure = min(1.0, max(0.0, (sig.trust[k] - 0.15) / 0.35))
        now[k] = np.clip(cv2.blur(rest, (3, 3)) - around, 0.0, 3.0) / 3.0 * sure
    keep = math.exp(-1.0 / (2.5 * sig.rate))
    total = -now.copy()
    count = np.full_like(now, -1.0)
    for step in (1, -1):
        memory: Array = np.zeros((h, w), np.float32)
        seen: Array = np.zeros((h, w), np.float32)
        order = range(sig.n) if step > 0 else range(sig.n - 1, -1, -1)
        for k in order:
            j = k if step > 0 else k + 1  # the camera move between this sample and the last one
            if j < sig.n:
                dx, dy, zoom = (step * v / sig.rate for v in sig.cam[j])
                z = math.exp(zoom)
                warp = np.array(
                    [[z, 0.0, (1 - z) * w / 2 + dx * w], [0.0, z, (1 - z) * h / 2 + dy * h]]
                )
                memory = cv2.warpAffine(memory, warp, (w, h))
                seen = cv2.warpAffine(seen, warp, (w, h))
            memory, seen = memory * keep + now[k], seen * keep + 1.0
            total[k] += memory
            count[k] += seen
    return np.asarray(total / np.maximum(count, 1e-3))


def _candidates(sig: _Signals, weight: Array, memory: Array | None, every: int = 1) -> Array:
    """The best places of every ``every``-th sample as (x, y, value), strongest first."""
    ks = range(0, sig.n, every)
    out = np.zeros((len(ks), _CANDIDATES, 3), np.float32)
    first = memory is None
    w, h = sig.map_w // 2, sig.map_h // 2
    unit = math.sqrt(w * h) / 72.0  # 1.0 for the usual 54 x 96
    radius, blur = round((8.5 if first else 6.0) * unit), (3.5 if first else 2.25) * unit
    for i, k in enumerate(ks):
        look = cv2.resize(weight[sig.colour_map(k)], (w, h), interpolation=cv2.INTER_AREA)
        move = cv2.blur(np.clip(sig.motion_map(k) - 0.6, 0.0, 3.0) / 3.0, (5, 5))
        if memory is None:
            score = look * (0.55 + 0.9 * move)
        else:
            earned = np.clip(cv2.resize(memory[k], (w, h)) / 0.07, 0.0, 1.0)
            score = look * (0.25 + 0.75 * earned) * (0.8 + 0.4 * move)
        score = cv2.GaussianBlur(score, (0, 0), blur)
        for j in range(_CANDIDATES):
            _, value, _, (x, y) = cv2.minMaxLoc(score)
            out[i, j] = ((x + 0.5) * sig.map_w / w, (y + 0.5) * sig.map_h / h, max(value, 0.0))
            cv2.circle(score, (x, y), radius, 0.0, -1)
    return out


def _cheapest_path(sig: _Signals, places: Array, every: int = 1) -> Array:
    """One of the places per step: good ones, few jumps (Viterbi).  The camera's move is free."""
    cost_of = -np.log(places[..., 2] + 1e-3) + 0.15 * np.abs(places[..., 0] / sig.map_w - 0.5)
    reach = 20.0 * math.sqrt(every * sig.map_w * sig.map_h) / 144.0
    travel = np.cumsum(np.array(sig.cam)[:, :2] * [sig.map_w, sig.map_h] / sig.rate * 0.7, axis=0)
    cost, back = cost_of[0], []
    for k in range(1, len(places)):
        drift = travel[k * every] - travel[(k - 1) * every]
        gap = places[k, :, None, :2] - places[k - 1, None, :, :2] - drift
        jump = np.minimum(5.0, (gap**2).sum(-1) / reach**2)
        total = cost[None, :] + jump
        back.append(total.argmin(1))
        cost = total.min(1) + cost_of[k]
    pick = [int(cost.argmin())]
    for step in reversed(back):
        pick.append(int(step[pick[-1]]))
    return np.asarray(places[np.arange(len(places)), pick[::-1]])


# --- 4. body -----------------------------------------------------------------------------------


def _steady(values: Array, median: int, sigma: float) -> Array:
    """Drop single wrong samples, then smooth without delay."""
    size = min(median, max(1, len(values) // 2 * 2 - 1))
    clean = median_filter(values, size, mode="nearest") if size > 1 else values
    return np.asarray(gaussian_filter1d(clean.astype(np.float64), sigma, mode="nearest"))


def _core(sig: _Signals, weight: Array, path: Array) -> Array:
    """Per sample x, y, sx, sy, match, below: the subject's strongest colours around the path.

    Centre and spread are in map pixels.  ``match`` (0..1) is how strong the colours are, and
    ``below`` how strong they still are where the thighs would be, compared with the centre.
    """
    unit = math.sqrt(sig.map_w * sig.map_h) / 144.0
    xs, ys = np.arange(sig.map_w, dtype=np.float32), np.arange(sig.map_h, dtype=np.float32)
    out = np.zeros((sig.n, 6))
    for k in range(sig.n):
        look = weight[sig.colour_map(k)] ** 2  # squared: only the strong colours count
        x, y, rx, ry = float(path[k, 0]), float(path[k, 1]), 22.0 * unit, 40.0 * unit
        sx = sy = 0.0
        for _ in range(2):
            near_x = np.exp(-(((xs - x) / rx) ** 2))
            near_y = np.exp(-(((ys - y) / ry) ** 2))
            cols, rows = (near_y @ look) * near_x, (look @ near_x) * near_y
            mass = float(cols.sum()) + 1e-6
            x, y = float(cols @ xs) / mass, float(rows @ ys) / mass
            sx = math.sqrt(max(0.0, float(cols @ (xs - x) ** 2) / mass))
            sy = math.sqrt(max(0.0, float(rows @ (ys - y) ** 2) / mass))
            rx, ry = min(40.0 * unit, max(6.0, 2.2 * sx)), min(70.0 * unit, max(8.0, 2.2 * sy))
        out[k, :4] = (x, y, max(1.5, sx), max(2.0, sy))
        cols_in = slice(max(0, int(x - sx)), int(x + sx) + 1)
        middle = look[max(0, int(y - sy)) : int(y + sy) + 1, cols_in]
        below = look[max(0, int(y + 2.2 * sy)) : int(y + 3.4 * sy) + 1, cols_in]
        out[k, 4] = float(np.sqrt(middle).mean())
        out[k, 5] = float(np.sqrt(below).mean()) / max(0.05, out[k, 4]) if below.size else 0.0
    smoothing = ((5, 1.2), (5, 1.2), (15, 4.0), (15, 4.0), (5, 1.0), (15, 4.0))
    for j, (median, sigma) in enumerate(smoothing):
        out[:, j] = _steady(out[:, j], median, sigma)
    return out


def _sigmoid(values: Array) -> Array:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0))))


def _window(low: float, high: float, size: int, soft: float) -> Array:
    """1 between two edges and 0 outside, with soft shoulders."""
    at = np.arange(size, dtype=np.float32) + 0.5
    return _sigmoid((at - low) / soft) * _sigmoid((high - at) / soft)


def _body_colours(
    sig: _Signals, boxes: Array, cores: Array, stride: int
) -> tuple[Array, tuple[Array, Array]]:
    """Log odds per colour (inside the box against outside) for every short stretch of time.

    Also returns the clip's plain colour shares inside and outside.
    """
    parts = math.ceil(sig.n / _SEGMENT)
    inside, outside = np.zeros((parts, _BINS), np.float32), np.zeros((parts, _BINS), np.float32)
    for k in range(0, sig.n, stride):
        x0, y0, x1, y1 = boxes[k]
        a0, b0, a1, b1 = cores[k]
        in_box = _window(y0, y1, sig.map_h, 1.5)[:, None] * _window(x0, x1, sig.map_w, 1.5)
        in_core = _window(b0, b1, sig.map_h, 3.0)[:, None] * _window(a0, a1, sig.map_w, 3.0)
        codes = sig.colour_map(k).ravel()
        # The core counts more, so the model cannot drift off to something next to the subject.
        own = np.bincount(codes, (in_box * (0.4 + 0.6 * in_core)).ravel(), _BINS)
        rest = np.bincount(codes, (1.0 - in_box).ravel(), _BINS)
        inside[k // _SEGMENT] += own / max(1.0, own.sum())
        outside[k // _SEGMENT] += rest / max(1.0, rest.sum())
    sigma = 1.5 * sig.rate / _SEGMENT
    near_in = gaussian_filter1d(inside, sigma, axis=0, mode="nearest")
    near_out = gaussian_filter1d(outside, sigma, axis=0, mode="nearest")
    whole = _odds(inside.mean(0), outside.mean(0), 1e-4)
    rows = [0.5 * _odds(i, o, 1e-4) + 0.5 * whole for i, o in zip(near_in, near_out, strict=True)]
    return np.asarray(rows, dtype=np.float32), (_unit(inside.mean(0)), _unit(outside.mean(0)))


def _stretch(mass: Array, need: float, start: int, stop: int, gap: float) -> tuple[int, int]:
    """Grow a range outwards while there is enough mass, stepping over short gaps."""
    on = mass >= need
    low, high = start, stop
    miss, i = 0, start
    while i > 0 and miss <= gap:
        i -= 1
        miss = 0 if on[i] else miss + 1
        low = i if on[i] else low
    miss, i = 0, stop - 1
    while i < len(mass) - 1 and miss <= gap:
        i += 1
        miss = 0 if on[i] else miss + 1
        high = i + 1 if on[i] else high
    while low < high - 1 and not on[low]:
        low += 1
    while high > low + 1 and not on[high - 1]:
        high -= 1
    return low, high


def _fit_box(chance: Array, core: Array) -> tuple[int, int, int, int] | None:
    """Box around the parts that belong to the core; loose specks and thin lines do not count."""
    mask = cv2.morphologyEx((chance > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3)))
    height, width = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x0, y0 = min(max(0, round(core[0])), width - 1), min(max(0, round(core[1])), height - 1)
    x1, y1 = max(x0 + 1, min(width, round(core[2]))), max(y0 + 1, min(height, round(core[3])))
    inner = labels[y0:y1, x0:x1].ravel().astype(np.intp)
    shared = np.bincount(inner, minlength=count)
    shared[0] = 0
    main = int(shared.argmax())
    if count < 2 or shared[main] == 0:
        return None
    big = stats[:, 4] >= max(4.0, 0.015 * stats[main][4])
    big[0] = False
    parts = big[labels].astype(np.float32)
    gap = max(2.0, 0.06 * max(stats[main][2], stats[main][3]))
    left, right, top, bottom = x0, x1, y0, y1
    for _ in range(2):  # rows are judged inside the columns found so far, and the other way round
        rows = parts[:, max(0, left - 2) : right + 2].sum(1)
        need = max(1.5, 0.05 * float(np.sort(rows[y0:y1])[int(0.8 * (y1 - y0 - 1))]))
        top, bottom = _stretch(rows, need, y0, y1, gap)
        cols = parts[max(0, top - 1) : bottom + 1].sum(0)
        need = max(1.5, 0.05 * float(np.sort(cols[x0:x1])[int(0.8 * (x1 - x0 - 1))]))
        left, right = _stretch(cols, need, x0, x1, gap)
    return left, top, right, bottom


@dataclass
class _Body:
    """The subject's box per sample in map pixels, and how well it stands out."""

    boxes: Array  # n x 4: left, top, right, bottom
    found: Array  # 0..1: share of the box that looks like the subject
    stray: Array  # 0..1: share of the rest of the picture that looks like the subject too


def _core_boxes(core: Array) -> Array:
    """The heart of the subject as boxes: 1.5 spreads to each side of the centre."""
    x, y, sx, sy = core.T[:4]
    return np.stack([x - 1.5 * sx, y - 1.5 * sy, x + 1.5 * sx, y + 1.5 * sy], 1)


def _start_body(core: Array) -> _Body:
    """First guess of the whole subject from the spread of its strongest colours."""
    x, y, sx, sy = core.T[:4]
    boxes = np.stack([x - 3 * sx, y - 3 * sy, x + 3 * sx, y + 5 * sy], 1)
    return _Body(boxes, np.zeros(len(core)), np.zeros(len(core)))


def _fit_body(
    sig: _Signals, memory: Array, hint: Array, core: Array, body: _Body, strides: Sequence[int]
) -> _Body:
    """Learn the colours inside the box, fit the box to them, and again."""
    cores = _core_boxes(core)
    sure = np.clip((np.array(sig.trust) - 0.3) / 0.4, 0.0, 1.0)
    for stride in strides:
        odds, _ = _body_colours(sig, body.boxes, cores, max(3, stride))
        ks = np.arange(0, sig.n, stride)
        rows = []
        for k in ks.tolist():
            looks, credit = odds[k // _SEGMENT] * 1.3 + hint, _credit(memory[k], cores[k] / 4.0)
            rows.append(_fit_sample(sig, k, looks, credit, sure[k], body.boxes[k], cores[k]))
        fitted = np.array(rows)
        good = ~np.isnan(fitted[:, 0])
        if good.sum() < 2:
            break
        full = np.stack([np.interp(np.arange(sig.n), ks[good], c[good]) for c in fitted.T], 1)
        boxes = _whole_person(full[:, :4], core)
        body = _Body(_steady_boxes(boxes, core), full[:, 4], full[:, 5])
    return body


def _whole_person(boxes: Array, core: Array) -> Array:
    """Add legs that could not be told from the ground, and the top of the head.

    For somebody upright the core is usually the upper body.  Measured on people of all sizes, the
    feet are then at least 5.7 core spreads below its centre and the top of the head at least 2.7
    above.  Not so for somebody dressed in one colour, or for a bottle or a tower: their core
    reaches further down, and what was found is left alone.
    """
    _, y, sx, sy, _, below = core.T
    person = (sx < 0.8 * sy) & (y - boxes[:, 1] > 2.2 * sy) & (boxes[:, 3] - y > 2.8 * sy)
    person &= below < 0.37
    out = boxes.copy()
    out[person, 1] = np.minimum(boxes[:, 1], y - 2.7 * sy)[person]
    out[person, 3] = np.maximum(boxes[:, 3], y + 5.7 * sy)[person]
    return out


def _credit(memory: Array, core: Array) -> Array:
    """What a place's own motion says about it: up to + for places that move like the core."""
    h, w = memory.shape
    x0, y0 = min(max(0, int(core[0])), w - 1), min(max(0, int(core[1])), h - 1)
    part = memory[y0 : max(y0 + 1, math.ceil(core[3])), x0 : max(x0 + 1, math.ceil(core[2]))]
    level = float(part.mean())
    rest = float(np.sort(memory, axis=None)[int(0.95 * (memory.size - 1))])
    clear = min(1.0, max(0.0, level / max(rest, 1e-6) - 0.7) / 0.6) * min(1.0, level / 0.08)
    return np.asarray((np.clip(memory / max(level * 0.6, 1e-6), 0.0, 1.0) - 0.7) * 1.6 * clear)


def _fit_sample(
    sig: _Signals, k: int, odds: Array, credit: Array, sure: float, box: Array, core: Array
) -> tuple[float, ...]:
    """Box of one sample inside a grown copy of the last box; NaN when the core is not seen."""
    w, h = box[2] - box[0], box[3] - box[1]
    x0, y0, x1, y1 = box[0] - 0.3 * w, box[1] - 0.21 * h, box[2] + 0.3 * w, box[3] + 0.45 * h
    # Arms, a bat or a lunge reach about as far sideways as the subject is tall; colours further out
    # belong to something else, however well they match.
    x, reach = 0.5 * (core[0] + core[2]), max(0.55 * h, 1.2 * (core[2] - core[0]))
    x0, x1 = max(x0, x - reach), min(x1, x + reach)
    soft = max(1.0, 0.06 * (y1 - y0))
    left, right = max(0, int(x0 - 2 * soft)), min(sig.map_w, math.ceil(x1 + 2 * soft))
    top, bottom = max(0, int(y0 - 2 * soft)), min(sig.map_h, math.ceil(y1 + 2 * soft))
    if right - left < 3 or bottom - top < 3:
        return (math.nan,) * 6
    codes = sig.colour_map(k)
    # Measured motion spreads beyond the outline; around a small figure it would be mostly halo.
    large = float(_ramp(core[3] - core[1], 8.0, 30.0))
    looks = odds[codes] + large * cv2.resize(credit, (sig.map_w, sig.map_h)).astype(np.float32)
    part = (slice(top, bottom), slice(left, right))
    speed = cv2.resize(sig.motion_map(k), (sig.map_w, sig.map_h))[part]
    move = np.clip((speed - 1.0) / 2.0, 0.0, 1.0)
    chance = cv2.GaussianBlur(_sigmoid(looks[part] + large * sure * move), (0, 0), 0.7)
    chance = chance * _window(y0 - top, y1 - top, bottom - top, soft)[:, None]
    chance = chance * _window(x0 - left, x1 - left, right - left, soft)
    shift = np.array([left, top, left, top])
    fit = _fit_box(chance, core - shift)
    if fit is None:
        return (math.nan,) * 6
    a0, b0, a1, b1 = fit
    alike = looks > 0.0
    inside = float(np.mean(chance[b0:b1, a0:a1] > 0.5))
    own = float(alike[top + b0 : top + b1, left + a0 : left + a1].sum())
    rest = max(1.0, alike.size - (a1 - a0) * (b1 - b0))
    return (a0 + left, b0 + top, a1 + left, b1 + top, inside, (float(alike.sum()) - own) / rest)


def _steady_boxes(boxes: Array, core: Array) -> Array:
    """Smooth the edges relative to the centre: size changes slowly, position may be quick."""
    middle = core[:, [0, 1, 0, 1]]
    reach = boxes - middle
    return np.asarray(middle + np.stack([_steady(c, 9, 2.0) for c in reach.T], 1))


# --- 5. faces, trust, readings -----------------------------------------------------------------


def _face_hits(sig: _Signals, body: _Body) -> dict[int, tuple[float, float, float, float]]:
    """Faces in the upper part of the box, in map pixels.  Empty when no detector is installed.

    Only that part is searched: it is quick, and a pattern in the trees cannot pass for a face.
    """
    finder = _load_face_cascade("haarcascade_frontalface_alt2.xml")  # not thread-safe: one each
    if finder is None:
        return {}
    hits: dict[int, tuple[float, float, float, float]] = {}
    for k, data in sig.stills.items():
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
        if gray is None:
            continue
        unit = gray.shape[1] / sig.map_w
        x0, y0, x1, y1 = body.boxes[k] * unit
        w, h = x1 - x0, y1 - y0
        left, right = max(0, int(x0 - 0.15 * w)), min(gray.shape[1], int(x1 + 0.15 * w))
        top, bottom = max(0, int(y0 - 0.25 * h)), min(gray.shape[0], int(y0 + 0.55 * h))
        least = max(22, int(0.09 * h))
        if right - left < least or bottom - top < least:
            continue
        faces = finder.detectMultiScale(
            gray[top:bottom, left:right], scaleFactor=1.2, minNeighbors=4, minSize=(least, least)
        )
        if len(faces):
            fx, fy, fw, fh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
            hits[k] = ((left + fx) / unit, (top + fy) / unit, fw / unit, fh / unit)
    return hits


def _include_faces(
    boxes: Array, core: Array, faces: dict[int, tuple[float, float, float, float]]
) -> Array:
    """Make sure a face that was seen is inside the box, hair included."""
    out = boxes.copy()
    for k, (x, y, w, h) in faces.items():
        near = slice(max(0, k - _STILL_EVERY // 2), k + _STILL_EVERY // 2 + 1)
        shift = core[near, :2] - core[k, :2]  # the face moves along with the core
        out[near, 0] = np.minimum(out[near, 0], x + shift[:, 0])
        out[near, 1] = np.minimum(out[near, 1], y - 0.45 * h + shift[:, 1])
        out[near, 2] = np.maximum(out[near, 2], x + w + shift[:, 0])
    return _steady_boxes(out, core) if faces else boxes


@dataclass
class _Evidence:
    """Why the boxed thing may be the subject, and how much it moves; one value per sample."""

    moves: Array  # 0..1: it moves by itself, more than the rest of the picture
    face: Array  # 0..1: it has a face
    alone: Array  # 0..1: its colours are not found all over the picture
    speed: Array  # own movement now, as a share of its size (see _speed)


def _speed(motion: Array, inside: Array, box_h: float) -> float:
    """Fast parts of the subject against the rest of the picture, scaled by its size.

    The scale is the geometric mean of subject and picture height: a swing far away and a swing
    close by then read alike, while noise on a tiny figure is not blown up.
    """
    own, rest = motion[inside], motion[~inside]
    if own.size < 4:
        return 0.0
    fast = float(np.partition(own, int(0.85 * (own.size - 1)))[int(0.85 * (own.size - 1))])
    calm = float(np.median(rest)) if rest.size > 8 else 0.0
    return max(0.0, fast - calm - 0.4) / (4.0 * math.sqrt(max(4.0, box_h) * motion.shape[0]))


def _evidence(
    sig: _Signals, memory: Array, body: _Body,
    faces: dict[int, tuple[float, float, float, float]],
) -> _Evidence:  # fmt: skip
    """Collect the evidence for one clip."""
    moves, speed = np.zeros(sig.n), np.zeros(sig.n)
    rows, cols = memory.shape[1:]
    for k in range(sig.n):
        x0, y0, x1, y1 = body.boxes[k]
        left, top = min(max(0, int(x0 / 4)), cols - 1), min(max(0, int(y0 / 4)), rows - 1)
        right, bottom = max(left + 1, math.ceil(x1 / 4)), max(top + 1, math.ceil(y1 / 4))
        inside = np.zeros((rows, cols), bool)
        inside[top:bottom, left:right] = True
        own, rest = np.sort(memory[k][inside]), np.sort(memory[k][~inside])
        level = float(own[int(0.75 * (len(own) - 1))])
        other = float(rest[int(0.95 * (len(rest) - 1))]) if len(rest) else level
        moves[k] = _ramp(level, 0.05, 0.12) * _ramp(level / max(other, 1e-6), 0.85, 1.25)
        motion = sig.motion_map(k)
        box = np.zeros(motion.shape, bool)
        box[max(0, int(y0 / 2)) : int(y1 / 2), max(0, int(x0 / 2)) : int(x1 / 2)] = True
        speed[k] = _speed(motion, box, (y1 - y0) / 2.0)
    # When most of the picture moves in its own way (riding, a crowd), movement proves less.
    clear = 0.5 + 0.5 * _ramp(np.array(sig.trust), 0.35, 0.65)
    seen, looked = np.zeros(sig.n), np.zeros(sig.n)
    seen[list(faces)] = 1.0
    looked[list(sig.stills)] = 1.0
    span = 2.0 * sig.rate
    share = gaussian_filter1d(seen, span, mode="nearest") / np.maximum(
        1e-6, gaussian_filter1d(looked, span, mode="nearest")
    )
    alone = 1.0 / (1.0 + (_steady(body.stray, 5, 3.0) / 0.13) ** 4)
    return _Evidence(_steady(moves * clear, 9, 6.0), _ramp(share, 0.1, 0.4), alone, speed)


def _same_subject(sig: _Signals, path: Array, core: Array) -> Array:
    """0..1: is this still the subject that the clip is mostly about?

    Between two jumps the path stays on one thing, so a stretch is judged as a whole: somebody who
    walks into the dark keeps the trust earned in the light, while a stretch on another person or
    on a box of the same colour gets little.
    """
    drift = np.array(sig.cam)[1:, :2] * [sig.map_w, sig.map_h] / sig.rate
    step = np.diff(path[:, :2], axis=0) - 0.85 * drift
    jumps = np.flatnonzero(np.hypot(*step.T) > 0.3 * math.sqrt(sig.map_w * sig.map_h)) + 1
    usual = max(0.2, float(np.percentile(core[:, 4], 70)))
    local = _ramp(core[:, 4] / usual, 0.35, 0.75)
    out = np.zeros(sig.n)
    for stretch in np.split(np.arange(sig.n), jumps):
        # A short stretch must match throughout, a long one may have its dark moments.
        level = 50.0 + 25.0 * float(_ramp(len(stretch) / sig.n, 0.2, 0.6))
        best = float(np.percentile(core[stretch, 4], level))
        out[stretch] = _ramp(best / usual, 0.7, 0.95) * (0.65 + 0.35 * local[stretch])
    return out


def _confidence(
    sig: _Signals, path: Array, core: Array, body: _Body, evidence: _Evidence, known: float
) -> Array:
    """0..1 trust that the box holds the subject.

    ``known`` says how well the clip's subject matches one that clearly moves in other clips; it
    stands in for movement while somebody poses.
    """
    fits = _same_subject(sig, path, core)
    proof = 1.0 - (1.0 - 0.95 * evidence.moves) * (1.0 - 0.9 * evidence.face)
    proof = 1.0 - (1.0 - proof) * (1.0 - 0.9 * known * fits)
    x0, x1 = np.clip(body.boxes[:, 0], 0, sig.map_w), np.clip(body.boxes[:, 2], 0, sig.map_w)
    y0, y1 = np.clip(body.boxes[:, 1], 0, sig.map_h), np.clip(body.boxes[:, 3], 0, sig.map_h)
    area = (x1 - x0) * (y1 - y0) / (sig.map_w * sig.map_h)
    size = (0.3 + 0.7 * _ramp(area, 0.002, 0.008)) * (1.0 - 0.5 * _ramp(area, 0.8, 0.98))
    there = _ramp(body.found, 0.15, 0.35) * _ramp(core[:, 4], 0.05, 0.2)
    trust = (0.1 + 0.9 * proof) * evidence.alone * size * there * (0.3 + 0.7 * fits)
    # Leaves in the wind can look convincing for a moment; a subject does so for longer.
    span = max(3, int(2.0 * sig.rate) | 1)
    lasting = percentile_filter(trust, 35, size=span, mode="nearest")
    return np.asarray(np.clip(_steady(np.minimum(trust, lasting + 0.1), 5, 2.0), 0.0, 1.0))


def _camera(sig: _Signals) -> tuple[Array, Array]:
    """Content travel per second.  Where no camera move could be read, bridge from both sides."""
    cam, trust = np.array(sig.cam)[:, :2], np.array(sig.trust)
    good = trust >= 0.2
    if good.sum() >= 2:
        at = np.arange(sig.n)
        cam = np.stack([np.interp(at, at[good], c[good]) for c in cam.T], 1)
    cam[0] = cam[min(1, sig.n - 1)]  # the first sample has nothing to be compared with
    x, y = (gaussian_filter1d(c, 0.6, mode="nearest") for c in cam.T)
    return x, y


def _shake(sig: _Signals, cam_x: Array, cam_y: Array) -> Array:
    """0..1 jitter: what is left of the camera's speed after its smooth part is taken out."""
    tall = sig.map_h / sig.map_w
    left = [v - gaussian_filter1d(v, 0.2 * sig.rate, mode="nearest") for v in (cam_x, cam_y * tall)]
    power = gaussian_filter1d(left[0] ** 2 + left[1] ** 2, 0.25 * sig.rate, mode="nearest")
    return np.asarray(np.clip(np.sqrt(np.maximum(power, 0.0)) / 0.25, 0.0, 1.0))


def _passing(sig: _Signals) -> Array:
    """Share of the picture taken by colours that are there now, but neither before nor after.

    That is what a post, a hand or somebody walking past the lens looks like; a pan is not, since
    its new background stays.
    """
    coarse = np.zeros((sig.n, 8, 10, 10), np.float32)
    for k in range(sig.n):
        hist = np.bincount(sig.colour_map(k).ravel(), minlength=_BINS)
        coarse[k] = hist.reshape(8, 10, 2, 10, 2).sum((2, 4)) / float(hist.sum())
    for axis in (1, 2, 3):  # a little exposure drift must not make a colour new
        coarse = gaussian_filter1d(coarse, 0.6, axis=axis, mode="nearest")
    shares = coarse.reshape(sig.n, -1)
    sums = np.concatenate([np.zeros((1, shares.shape[1])), np.cumsum(shares, 0, dtype=np.float64)])
    near, far = round(0.6 * sig.rate), round(2.4 * sig.rate)
    out = np.zeros(sig.n)
    for k in range(near + 3, sig.n - near - 3):
        a, b, c, d = max(0, k - far), k - near, k + near + 1, min(sig.n, k + far + 1)
        usual = np.maximum((sums[b] - sums[a]) / (b - a), (sums[d] - sums[c]) / (d - c))
        out[k] = np.maximum(0.0, shares[k] - 1.5 * usual).sum()
    return out


def _new_content(sig: _Signals, novel: Sequence[Array], boxes: Array) -> Array:
    """Share of the picture that shows something new, over about half a second.

    A quick subject makes some of it itself, so its box counts less.  The square roots favour what
    lasts: one odd sample is a flicker or a swing.
    """
    rows, cols = novel[0].shape
    ys, xs = (np.arange(rows) + 0.5) / rows * sig.map_h, (np.arange(cols) + 0.5) / cols * sig.map_w
    out = np.zeros(sig.n)
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        inside = ((ys > y0) & (ys < y1))[:, None] & ((xs > x0) & (xs < x1))
        out[k] = math.sqrt(float(np.mean(novel[k] * np.where(inside, 0.4, 1.0))))
    size = max(1, round(0.45 * sig.rate))
    return np.asarray(uniform_filter1d(out, size, mode="nearest") ** 2)


def _blocked(
    sig: _Signals, path: Array, core: Array, boxes: Array, conf: Array, sharp: Array, speed: Array
) -> Array:
    """0..1 how far the view is lost: dark, covered, whipped away, or the subject hidden."""
    dark = _ramp(np.array(sig.luma), 0.09, 0.04)
    blank = _ramp(np.array(sig.contrast), 0.035, 0.015) * _ramp(sharp, 0.5, 0.25)
    whip = _ramp(sharp, 0.27, 0.1) * _ramp(speed, 0.5, 1.0)
    # New content over much of the picture, far more than this clip has anyway.  A net close to the
    # lens makes specks of it all the time, so large pieces and specks are judged apart.
    pieces = [cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) for g in sig.novel]
    fine, coarse = _new_content(sig, sig.novel, boxes), _new_content(sig, pieces, boxes)
    cover = np.maximum(
        _ramp(fine, 0.045, 0.085) * _ramp(fine / max(0.01, float(np.median(fine))), 2.5, 4.5),
        _ramp(coarse, 0.025, 0.06) * _ramp(coarse / max(0.005, float(np.median(coarse))), 5.0, 9.0),
    )
    passing = _ramp(_passing(sig), 0.13, 0.28)
    # The subject was there a moment ago and will be back, but its colours are gone just now.
    span = max(3, int(3.0 * sig.rate) | 1)

    def against_usual(values: Array) -> Array:
        return np.asarray(
            values / np.maximum(percentile_filter(values, 75, size=span, mode="nearest"), 1e-6)
        )

    trusted = percentile_filter(conf, 75, size=span, mode="nearest")
    hidden = (
        _ramp(against_usual(path[:, 2]), 0.2, 0.06)
        * _ramp(against_usual(core[:, 4]), 0.4, 0.15)
        * _ramp(trusted, 0.3, 0.5)
    )
    return np.asarray(np.max([dark, blank, whip, cover, passing, hidden], axis=0))


# --- all clips together ------------------------------------------------------------------------


_threads_lock = threading.Lock()
_threads_users = 0
_threads_before = 0


@contextlib.contextmanager
def _single_threaded_opencv() -> Iterator[None]:
    """One OpenCV thread per call while clips run side by side; the old setting comes back.

    The setting is global to the process, so overlapping runs are counted.
    """
    global _threads_users, _threads_before
    with _threads_lock:
        if _threads_users == 0:
            _threads_before = cv2.getNumThreads()
            cv2.setNumThreads(1)
        _threads_users += 1
    try:
        yield
    finally:
        with _threads_lock:
            _threads_users -= 1
            if _threads_users == 0:
                cv2.setNumThreads(_threads_before)


class _Crew:
    """Runs one stage after the other over all clips on a few threads.

    Threads are enough because OpenCV lets go of the interpreter lock while it works.  The
    caller's callbacks run on the calling thread only, so they need not be thread-safe.
    """

    def __init__(
        self,
        pool: ThreadPoolExecutor,
        steps: int,
        progress: Callable[[int, int], None] | None,
        cancel_check: Callable[[], bool] | None,
    ) -> None:
        self.pool, self.steps, self.base = pool, steps, 0
        self.progress, self.cancel_check = progress, cancel_check
        self.halt = threading.Event()

    def ask(self) -> bool:
        """True once the caller wants to stop."""
        if self.cancel_check and not self.halt.is_set() and self.cancel_check():
            self.halt.set()
        return self.halt.is_set()

    def run[T, R](
        self, work: Callable[[T], R | None], items: Sequence[T], lengths: Sequence[float], cost: int
    ) -> list[R]:
        """The results of one stage in the order of ``items``; clips that failed are left out."""

        def guarded(item: T) -> R | None:
            if self.halt.is_set():
                return None
            try:
                return work(item)
            except Exception:  # one odd clip must not take the others down
                logger.exception("Motion tracking failed on a clip; it gets no track")
                return None

        results: dict[int, R] = {}
        try:
            self.ask()
            # Long clips first: they would otherwise be left running alone at the end.
            order = sorted(range(len(items)), key=lambda i: -lengths[i])
            jobs = {self.pool.submit(guarded, items[i]): i for i in order}
            waiting = set(jobs)
            while waiting:
                ready, waiting = wait(waiting, timeout=0.2, return_when=FIRST_COMPLETED)
                for job in ready:
                    found = job.result()
                    if found is not None:
                        results[jobs[job]] = found
                stopped = self.ask()
                if ready and self.progress and not stopped:
                    self.progress(self.base + cost * (len(jobs) - len(waiting)), self.steps)
        except BaseException:
            self.halt.set()  # a callback failed or the user interrupted: let the threads finish
            raise
        return [results[i] for i in sorted(results)]


@dataclass
class _First:
    """After the first path: roughly where the subject is and which colours it has."""

    sig: _Signals
    seen: tuple[Array, Array, float]
    memory: Array


@dataclass
class _Draft:
    """After the second path: the subject's core and a first whole-body box."""

    sig: _Signals
    memory: Array
    palette: _Palette
    path: Array
    core: Array
    body: _Body
    shares: tuple[Array, Array]  # colours inside and outside the box


@dataclass
class _Done:
    """Everything known about one clip."""

    draft: _Draft
    kin: float  # see _kinship
    body: _Body
    evidence: _Evidence


def _first_path(sig: _Signals, everywhere: Array) -> _First:
    """Follow whatever has the colours that move by themselves here and in the other clips."""
    odds = 0.6 * everywhere + 0.4 * _odds(sig.moving_hist, sig.still_hist, 2e-5)
    weight = (np.clip(odds, 0.0, 3.0) / 3.0).astype(np.float32)
    every = 3  # enough to learn the colours from
    path = _cheapest_path(sig, _candidates(sig, weight, None, every), every)
    return _First(sig, _path_colours(sig, path, every), _own_motion(sig))


def _draft(first: _First, palette: _Palette) -> _Draft:
    """Follow the subject by its learned colours and draw a first box around it."""
    sig, memory = first.sig, first.memory
    path = _cheapest_path(sig, _candidates(sig, palette.weight, memory))
    core = _core(sig, palette.weight, path)
    hint = (np.clip(palette.odds, -1.5, 1.5) * 0.3).astype(np.float32)
    body = _fit_body(sig, memory, hint, core, _start_body(core), (4, 4))
    shares = _body_colours(sig, body.boxes, _core_boxes(core), 4)[1]
    return _Draft(sig, memory, palette, path, core, body, shares)


def _kinship(drafts: Sequence[_Draft]) -> list[float]:
    """0..1 per clip: how clearly its subject is the one that the other clips show."""
    inside = np.sum([d.shares[0] for d in drafts], axis=0)
    outside = np.sum([d.shares[1] for d in drafts], axis=0)
    out = []
    for own_in, own_out in (d.shares for d in drafts):
        if len(drafts) < 2:
            return [0.0]
        others = inside - own_in
        mark = np.clip(_odds(others, outside - own_out, 1e-4), 0.0, 2.0)  # what marks theirs
        mine, theirs = _share(own_in), _share(others) * mark
        gain = float((mine - _share(own_out)) @ mark)
        alike = float((mine * mark) @ theirs) / math.sqrt(
            max(1e-18, float(((mine * mark) ** 2).sum() * (theirs**2).sum()))
        )
        out.append(float(_ramp(gain, 0.15, 0.3) * _ramp(alike, 0.35, 0.6)))
    return out


def _outfit_hints(drafts: Sequence[_Draft], kin: Sequence[float]) -> list[Array]:
    """What the whole body looks like, per clip: legs may only show clearly in some clips."""
    inside = np.sum([d.shares[0] for d in drafts], axis=0)
    outside = np.sum([d.shares[1] for d in drafts], axis=0)
    shared = np.clip(_odds(inside, outside, 1e-4), -1.5, 1.5)
    hints = []
    for d, k in zip(drafts, kin, strict=True):
        own = np.clip(_odds(*d.shares, 1e-4), -1.5, 1.5)
        alone = 0.3 * np.clip(d.palette.odds, -1.5, 1.5) + 0.6 * own
        hints.append((1.2 * k * shared + (1.0 - k) * alone).astype(np.float32))
    return hints


def _finish_body(draft: _Draft, kin: float, hint: Array) -> _Done:
    """Fit the box again with the outfit known, look for faces, and weigh the evidence."""
    sig, core = draft.sig, draft.core
    body = _fit_body(sig, draft.memory, hint, core, draft.body, (4, 3))
    faces = _face_hits(sig, body)
    body.boxes = _include_faces(body.boxes, core, faces)
    return _Done(draft, kin, body, _evidence(sig, draft.memory, body, faces))


def _glide(values: Array, rate: float) -> Array:
    """Smooth enough to steer a camera with: calm while little happens, quick when it moves.

    Both filters are centred, so neither lags; where they disagree the subject is on the move and
    the quick one wins.
    """
    slow = gaussian_filter1d(values, 0.35 * rate, mode="nearest")
    quick = gaussian_filter1d(values, 0.1 * rate, mode="nearest")
    moving = gaussian_filter1d(_ramp(np.abs(quick - slow), 0.01, 0.05), 0.15 * rate, mode="nearest")
    return np.asarray(slow + (quick - slow) * moving)


def _bridge(edges: Array, conf: Array, longest: float) -> Array:
    """While the view is lost for a moment, go straight from the last good box to the next one."""
    good = np.flatnonzero(conf >= 0.2)
    out = edges.copy()
    for a, b in itertools.pairwise(good):
        if 1 < b - a <= longest:
            along = np.linspace(0.0, 1.0, b - a + 1)[:, None]
            out[a : b + 1] = edges[a] + (edges[b] - edges[a]) * along
    return out


def _readings(done: _Done, known: float, scale: float) -> MotionTrack:
    """Turn the findings of one clip into its track."""
    draft, body, sig = done.draft, done.body, done.draft.sig
    cam_x, cam_y = _camera(sig)
    sharp = np.array(sig.sharp) / max(1e-6, float(np.median(sig.sharp)))
    speed = np.hypot(cam_x, cam_y * sig.map_h / sig.map_w)
    conf = _confidence(sig, draft.path, draft.core, body, done.evidence, known)
    blocked = _blocked(sig, draft.path, draft.core, body.boxes, conf, sharp, speed)
    # Without a subject there is no subject action, however busy the picture is.
    sure = _ramp(gaussian_filter1d(conf, 0.7 * sig.rate, mode="nearest"), 0.15, 0.45)
    action = gaussian_filter1d(done.evidence.speed / scale, 0.8, mode="nearest") * sure

    conf = conf * (1.0 - 0.8 * _ramp(blocked, 0.4, 0.9))
    edges = np.clip(body.boxes / np.array([sig.map_w, sig.map_h] * 2), 0.0, 1.0)
    left, top, right, bottom = _bridge(edges, conf, 2.0 * sig.rate).T

    def plain(values: Array) -> list[float]:
        return [round(float(v), 4) for v in values]

    def share(values: Array) -> list[float]:
        return plain(np.clip(values, 0.0, 1.0))

    return MotionTrack(
        asset_id=sig.asset_id,
        rate=sig.rate,
        cx=share(_glide((left + right) / 2.0, sig.rate)),
        cy=share(_glide((top + bottom) / 2.0, sig.rate)),
        w=share(gaussian_filter1d(np.maximum(0.0, right - left), 0.2 * sig.rate, mode="nearest")),
        h=share(gaussian_filter1d(np.maximum(0.0, bottom - top), 0.2 * sig.rate, mode="nearest")),
        conf=share(conf),
        action=share(action),
        cam_x=plain(cam_x),
        cam_y=plain(cam_y),
        shake=share(_shake(sig, cam_x, cam_y)),
        sharp=plain(sharp),
        luma=share(np.array(sig.luma)),
        blocked=share(blocked),
    )


def _all_readings(crew: _Crew, found: list[_Done]) -> list[MotionTrack]:
    """Readings that need a look across all clips: a common action scale and the shared subject."""
    # One scale for all clips, so that the biggest swing of the shoot reads as 1.  It is bounded:
    # in calm footage the largest of the small movements must stay small.
    speeds = np.concatenate([d.evidence.speed for d in found])
    scale = float(np.clip(np.percentile(speeds, 97), 0.02, 0.05))
    lively = np.array([float(np.mean(d.evidence.moves)) for d in found]) > 0.4
    jobs = []
    for i, done in enumerate(found):
        others = float(np.delete(lively, i).mean()) if len(found) > 1 else 0.0
        known = done.kin * float(_ramp(others, 0.1, 0.35))
        jobs.append((done, known, scale))
    lengths = [d.draft.sig.n for d in found]
    return crew.run(lambda job: _readings(*job), jobs, lengths, _COSTS[4])


# --- public ------------------------------------------------------------------------------------


def track_signature(assets: Sequence[MediaAsset]) -> str:
    """Key for storing the tracks of these clips; the order of the clips does not matter.

    It covers the whole set because the clips are read together: what the subject looks like in
    one clip helps to find it in the others.
    """
    videos = [a for a in assets if a.media_type == MediaType.VIDEO]
    marks = sorted({a.sha256_prefix or a.asset_id for a in videos})
    return hashlib.sha256("|".join([TRACK_VERSION, *marks]).encode()).hexdigest()[:24]


def track_clips(
    assets: Sequence[MediaAsset],
    workers: int = 3,
    progress: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, MotionTrack]:
    """Motion tracks of all video clips, by asset id, measured on their proxies.

    Pass all clips of a project at once: they are read together (see ``track_signature``).  Clips
    without a usable proxy are missing from the result and leave a warning in the log.  ``progress``
    is called as (steps done, steps in all); a step is a tenth of a clip.  When ``cancel_check``
    turns true the work stops within a second or so and the result is empty.
    """
    unique = {a.asset_id: a for a in assets if a.media_type == MediaType.VIDEO}
    # A fixed order makes the shared sums, and with them every number, independent of the caller's.
    clips = sorted(unique.values(), key=lambda a: (a.sha256_prefix, a.asset_id))
    if not clips:
        return {}
    threads = max(1, min(workers, len(clips)))
    with (
        _single_threaded_opencv(),
        ThreadPoolExecutor(threads, thread_name_prefix="track") as pool,
    ):
        crew = _Crew(pool, len(clips) * sum(_COSTS), progress, cancel_check)
        tracks = _track_all(crew, clips)
        if crew.ask():
            return {}
    return {track.asset_id: track for track in tracks}


def _track_all(crew: _Crew, clips: list[MediaAsset]) -> list[MotionTrack]:
    """The stages one after the other; between them the clips learn from each other."""
    seconds = [a.duration_sec for a in clips]
    sigs = crew.run(lambda a: _look(a, crew.halt.is_set), clips, seconds, _COSTS[0])
    crew.base += len(clips) * _COSTS[0]
    if not sigs:
        return []
    moving = np.sum([_unit(s.moving_hist) for s in sigs], axis=0)
    still = np.sum([_unit(s.still_hist) for s in sigs], axis=0)
    everywhere = _odds(moving, still, 2e-5)
    firsts = crew.run(lambda s: _first_path(s, everywhere), sigs, [s.n for s in sigs], _COSTS[1])
    crew.base += len(clips) * _COSTS[1]
    if not firsts:
        return []
    pairs = list(zip(firsts, _palettes([f.seen for f in firsts]), strict=True))
    drafts = crew.run(lambda p: _draft(*p), pairs, [f.sig.n for f in firsts], _COSTS[2])
    crew.base += len(clips) * _COSTS[2]
    if not drafts:
        return []
    kin = _kinship(drafts)
    fits = list(zip(drafts, kin, _outfit_hints(drafts, kin), strict=True))
    found = crew.run(lambda p: _finish_body(*p), fits, [d.sig.n for d in drafts], _COSTS[3])
    crew.base += len(clips) * _COSTS[3]
    return _all_readings(crew, found) if found else []


def _span(track: MotionTrack, start: float, end: float) -> slice:
    """Samples between two source times, at least one."""
    first = track.index(min(start, end))
    return slice(first, max(first, track.index(max(start, end))) + 1)


def framing_quality(track: MotionTrack, start: float, end: float) -> float:
    """0..1 how well a stretch of a clip shows its subject.

    About 0.4 is a clear view without a known subject (a landscape); 1.0 is a sharp, unblocked
    subject of good size, well inside the picture; 0 is a lost view.  An empty track gives 0.4.
    """
    if track.samples == 0:
        return 0.4
    part = _span(track, start, end)
    conf, cx = np.array(track.conf[part]), np.array(track.cx[part])
    height, width = np.array(track.h[part]), np.array(track.w[part])
    size = 0.4 + 0.6 * _ramp(np.maximum(height, width), 0.1, 0.3)
    inside = 0.3 + 0.7 * _ramp(np.minimum(cx, 1.0 - cx), 0.05, 0.2)
    clear = (1.0 - np.array(track.blocked[part])) * _ramp(np.array(track.sharp[part]), 0.1, 0.45)
    value = clear * (0.4 + 0.6 * conf * size * inside)
    # The weakest moments of a shot are the ones a viewer notices.
    return float(np.clip(0.6 * value.mean() + 0.4 * np.percentile(value, 15), 0.0, 1.0))


def dead_share(track: MotionTrack, start: float, end: float) -> float:
    """0..1 share of a stretch in which there is nothing to see: blocked, black or a smear.

    Calm footage is not dead.  An empty track gives 0.0, since nothing speaks against the clip.
    """
    if track.samples == 0:
        return 0.0
    part = _span(track, start, end)
    lost = np.array(track.blocked[part]) > 0.5
    smear = np.array(track.sharp[part]) < 0.12
    return float(np.mean(lost | smear | (np.array(track.luma[part]) < 0.05)))


def best_moments(track: MotionTrack, count: int, min_gap_sec: float) -> list[float]:
    """Source times of the strongest subject actions in clear view, the best one first.

    Moments are at least ``min_gap_sec`` apart.  Fewer than ``count``, or none, come back when
    not enough happens; a clip without a subject has none.
    """
    if track.samples == 0 or count <= 0:
        return []
    clear = (1.0 - np.array(track.blocked)) * _ramp(np.array(track.sharp), 0.1, 0.4)
    value = np.array(track.action) * np.array(track.conf) * clear
    value = gaussian_filter1d(value, 0.1 * track.rate, mode="nearest")
    pad = np.pad(value, 1)
    peaks = np.flatnonzero((value >= pad[:-2]) & (value > pad[2:]) & (value >= 0.08))
    found: list[int] = []
    for k in peaks[np.argsort(-value[peaks], kind="stable")].tolist():
        if all(abs(k - other) >= min_gap_sec * track.rate for other in found):
            found.append(k)
        if len(found) == count:
            break
    return [round(k / track.rate, 3) for k in found]
