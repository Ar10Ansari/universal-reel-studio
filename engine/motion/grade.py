"""Colour for the motion renderer: one baked 3D LUT per shot, shot matching, finish effects.

The old path converts, tone maps and grades every frame with a chain of filters.  Here the whole
chain is applied once, to a picture that contains every colour of a fine grid; what comes out is
a 3D LUT that does all of it in one step.  The frames themselves stay in 16-bit steps from the
decoder to the very last conversion, so a grade cannot band where the old 8-bit stages could.

Order inside the LUT (the same as in ``engine.rendering.segments``):
tone map and exposure (``build_sdr_filters``) -> ``ColorMatch`` -> creative look.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from app.models.media import MediaAsset
from app.models.motion import ColorMatch, MotionTrack
from app.models.plan import EditDecisionPlan, TimelineSegmentPlan
from engine.rendering.color import (
    ToneMapSettings,
    build_sdr_filters,
    is_hdr_transfer,
    split_look,
)

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]

LUT_VERSION = 1
LUT_SIZE = 49  # 65 is no better to the eye and costs FFmpeg 0.5 s more on every start
_DITHER_COPIES = 32
_BAKE_TIMEOUT_SEC = 120
_UNKNOWN = {"", "unknown", "unspecified", "reserved"}


# --- source description ----------------------------------------------------------------------


def _tag(value: str | None, default: str) -> str:
    text = (value or "").strip().lower()
    return default if text in _UNKNOWN else text


def _source_matrix(asset: MediaAsset) -> str:
    """YUV matrix of the decoded frames; untagged files are read as their usual standard."""
    if (asset.pix_fmt or "").lower().startswith(("gbr", "rgb", "bgr", "0rgb", "argb", "abgr")):
        return "gbr"
    return _tag(asset.color_space, "bt2020nc" if asset.is_hdr else "bt709")


@lru_cache(maxsize=256)
def _pq_peak(source_path: str, ffmpeg_bin: str) -> float | None:
    """Signal peak (in units of 100 nits) that ``tonemap`` reads from a PQ frame's metadata.

    The identity picture carries no such metadata, so the value has to be handed over.
    """
    cmd = [
        ffmpeg_bin, "-hide_banner", "-nostats", "-i", source_path,
        "-frames:v", "1", "-an", "-vf", "showinfo", "-f", "null", "-",
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for pattern in (r"MaxCLL=(\d+(?:\.\d+)?)", r"max_luminance=(\d+(?:\.\d+)?)"):
        found = re.search(pattern, proc.stderr)
        if found and float(found[1]) > 0.0:
            return float(found[1]) / 100.0
    return None


# --- pushing pictures through FFmpeg ----------------------------------------------------------


def _run_raw(
    ffmpeg_bin: str, payload: bytes, pix_in: str, width: int, height: int, chain: str, pix_out: str
) -> bytes:
    """Send raw frames through a filter chain and return the raw result."""
    cmd = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-threads", "2",
        "-f", "rawvideo", "-pix_fmt", pix_in, "-video_size", f"{width}x{height}",
        "-framerate", "25", "-i", "pipe:0", "-filter_threads", "2",
        "-vf", chain, "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", pix_out, "pipe:1",
    ]  # fmt: skip
    try:
        proc = subprocess.run(
            cmd, input=payload, capture_output=True, timeout=_BAKE_TIMEOUT_SEC, shell=False
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        raise RuntimeError(f"Colour LUT bake failed: {err}") from err
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()[-400:]
        raise RuntimeError(f"Colour LUT bake failed: {detail}")
    return proc.stdout


def _identity(size: int) -> FloatArray:
    """Every grid colour as rows of R, G, B with red running fastest (the .cube order)."""
    axis = np.linspace(0.0, 1.0, size)
    blue, green, red = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([red, green, blue], axis=-1).reshape(-1, 3)


# BT.709 luma weights and the limited-range coding used between the engine's own filters.
_KR, _KG, _KB = 0.2126, 0.7152, 0.0722


def _rgb_to_codes(rgb: FloatArray) -> FloatArray:
    """Gamma RGB 0..1 to limited-range Y, Cb, Cr on the 8-bit scale, without rounding."""
    luma = rgb @ np.array([_KR, _KG, _KB])
    cb = (rgb[:, 2] - luma) / (2.0 * (1.0 - _KB))
    cr = (rgb[:, 0] - luma) / (2.0 * (1.0 - _KR))
    return np.stack([16.0 + 219.0 * luma, 128.0 + 224.0 * cb, 128.0 + 224.0 * cr], axis=-1)


def _codes_to_rgb(codes: FloatArray) -> FloatArray:
    """Limited-range Y, Cb, Cr on the 8-bit scale to gamma RGB, clipped to 0..1."""
    luma = (codes[:, 0] - 16.0) / 219.0
    red = luma + (codes[:, 2] - 128.0) / 224.0 * 2.0 * (1.0 - _KR)
    blue = luma + (codes[:, 1] - 128.0) / 224.0 * 2.0 * (1.0 - _KB)
    green = (luma - _KR * red - _KB * blue) / _KG
    out: FloatArray = np.clip(np.stack([red, green, blue], axis=-1), 0.0, 1.0)
    return out


@lru_cache(maxsize=16)
def _tone_mapped(
    transfer: str,
    primaries: str,
    tone: ToneMapSettings,
    exposure_ev: float,
    peak: float | None,
    size: int,
    ffmpeg_bin: str,
) -> bytes:
    """The identity grid after the engine's HDR chain: 16-bit limited-range BT.709 4:4:4."""
    asset = MediaAsset.model_construct(color_transfer=transfer)
    chain = build_sdr_filters(asset, tone, exposure_ev)
    if chain[-1] != "format=yuv420p":
        raise RuntimeError("build_sdr_filters no longer ends in yuv420p; the LUT bake must follow")
    chain[-1] = "format=yuv444p16le"  # the same chain, without its 8-bit 4:2:0 rounding
    if peak is not None:
        chain = [f"{f}:peak={peak:.4f}" if f.startswith("tonemap=") else f for f in chain]
    tags = f"setparams=color_primaries={primaries}:color_trc={transfer}:colorspace=gbr:range=pc"
    rgb = _identity(size).astype("<f4")
    planes = rgb[:, [1, 2, 0]].T.tobytes()  # gbrp stores G, B, R
    return _run_raw(
        ffmpeg_bin, planes, "gbrpf32le", size * size, size, ",".join([tags, *chain]), "yuv444p16le"
    )


def _dither_offsets(copies: int) -> FloatArray:
    """Well spread offsets in (-0.5, 0.5) for three channels (an additive recurrence)."""
    root = 1.2207440846057596  # generalised golden ratio for three dimensions
    steps = np.array([1.0 / root, 1.0 / root**2, 1.0 / root**3])
    index = np.arange(1, copies + 1)[:, None]
    out: FloatArray = np.mod(0.5 + index * steps, 1.0) - 0.5
    return out - out.mean(axis=0)


def _through_filters(
    rgb: FloatArray, chain: str, size: int, ffmpeg_bin: str, copies: int = _DITHER_COPIES
) -> FloatArray:
    """Apply per-pixel FFmpeg filters to grid colours without keeping their 8-bit rounding.

    Several of the engine's filters (``eq`` above all) only work in 8 bits.  The grid is sent
    many times, each time shifted by another fraction of one step, and the results are averaged:
    the rounding errors cancel and the curve underneath remains.
    """
    codes = _rgb_to_codes(rgb)
    frames = [
        np.clip(np.floor(codes + shift + 0.5), 0, 255).astype(np.uint8).T.tobytes()
        for shift in _dither_offsets(copies)
    ]
    # Conversions between the filters are left to FFmpeg's defaults on purpose: shots that take the
    # old path get those too, and both kinds of shot have to sit next to each other in a reel.
    tags = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
    raw = _run_raw(
        ffmpeg_bin, b"".join(frames), "yuv444p", size * size, size,
        f"{tags},{chain},format=yuv444p", "yuv444p",
    )  # fmt: skip
    planes = np.frombuffer(raw, dtype=np.uint8).reshape(copies, 3, -1)
    return _codes_to_rgb(planes.mean(axis=0, dtype=np.float64).T)


# --- per-shot correction ----------------------------------------------------------------------

_LUMA = np.array([_KR, _KG, _KB])
_PIVOT = 0.42  # contrast turns around mid-grey (18 % reflectance in BT.709 gamma)


def _smoothstep(low: float, high: float, value: FloatArray) -> FloatArray:
    u = np.clip((value - low) / (high - low), 0.0, 1.0)
    out: FloatArray = u * u * (3.0 - 2.0 * u)
    return out


def is_neutral_match(match: ColorMatch | None) -> bool:
    """True when a correction would not change the picture."""
    if match is None:
        return True
    return all(abs(value - 1.0) < 1e-4 for value in match.model_dump().values())


def apply_color_match(rgb: FloatArray, match: ColorMatch | None) -> FloatArray:
    """Correct gamma-coded BT.709 RGB (0..1, last axis = channels).

    Every step keeps black at 0 and white at 1, so a correction never lifts the blacks into fog
    and never turns a lamp into a tinted or clipped patch:

    * the channel gains fade out towards white;
    * ``gamma`` works like an exposure change with a soft shoulder (at mid-grey it equals a
      classic gamma, but near black it is a plain gain and does not blow up noise);
    * ``contrast`` is an S-curve around mid-grey; ``saturation`` mixes with luma.
    """
    out = np.asarray(rgb, dtype=np.float64)
    if match is None or is_neutral_match(match):
        return out
    gains = np.array([match.gain_r, match.gain_g, match.gain_b])
    fade = 1.0 - _smoothstep(0.55, 1.0, out.max(axis=-1, keepdims=True))
    out = np.clip(out * (1.0 + (gains - 1.0) * fade), 0.0, 1.0)
    if abs(match.gamma - 1.0) > 1e-4:
        mid = 0.5 ** (1.0 / match.gamma)
        slope = mid / (1.0 - mid)
        out = slope * out / (1.0 + (slope - 1.0) * out)
    if abs(match.contrast - 1.0) > 1e-4:
        low = _PIVOT * (out / _PIVOT) ** match.contrast
        high = 1.0 - (1.0 - _PIVOT) * ((1.0 - out) / (1.0 - _PIVOT)) ** match.contrast
        out = np.where(out < _PIVOT, low, high)
    if abs(match.saturation - 1.0) > 1e-4:
        luma = (out @ _LUMA)[..., None]
        out = np.clip(luma + (out - luma) * match.saturation, 0.0, 1.0)
    return out


# --- the LUT ----------------------------------------------------------------------------------


def _lut_key(
    asset: MediaAsset,
    tone: ToneMapSettings,
    exposure_ev: float,
    match: ColorMatch | None,
    pixel_look: str | None,
    peak: float | None,
) -> str:
    """Hash of everything that changes the LUT.  The look counts by content, not by name."""
    hdr = is_hdr_transfer(asset.color_transfer)
    payload = {
        "v": LUT_VERSION,
        "size": LUT_SIZE,
        "source": [_tag(asset.color_transfer, "bt709"), _tag(asset.color_primaries, "bt2020")]
        if hdr
        else ["sdr"],
        "chain": build_sdr_filters(asset, tone, exposure_ev),
        "peak": peak,
        "match": None
        if match is None or is_neutral_match(match)
        else [round(value, 5) for value in match.model_dump().values()],
        "look": pixel_look,
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob, usedforsecurity=False).hexdigest()[:16]


def _grid_colours(
    asset: MediaAsset,
    tone: ToneMapSettings,
    exposure_ev: float,
    match: ColorMatch | None,
    pixel_look: str | None,
    peak: float | None,
    ffmpeg_bin: str,
) -> FloatArray:
    """Final colour of every grid point."""
    if is_hdr_transfer(asset.color_transfer):
        raw = _tone_mapped(
            _tag(asset.color_transfer, "arib-std-b67"),
            _tag(asset.color_primaries, "bt2020"),
            tone, exposure_ev, peak, LUT_SIZE, ffmpeg_bin,
        )  # fmt: skip
        planes = np.frombuffer(raw, dtype="<u2").reshape(3, -1)
        rgb = _codes_to_rgb(planes.T.astype(np.float64) / 256.0)
    else:
        rgb = _identity(LUT_SIZE)
        trims = [f for f in build_sdr_filters(asset, tone, exposure_ev) if f != "format=yuv420p"]
        if trims:
            rgb = _through_filters(rgb, ",".join(trims), LUT_SIZE, ffmpeg_bin)
    rgb = apply_color_match(rgb, match)
    if pixel_look:
        rgb = _through_filters(rgb, pixel_look, LUT_SIZE, ffmpeg_bin)
    return rgb


def _write_cube(path: Path, rgb: FloatArray) -> None:
    """Write a .cube file so that another process never sees half of it."""
    head = f'TITLE "reel grade"\nLUT_3D_SIZE {LUT_SIZE}\n'
    body = ("%.5f %.5f %.5f\n" * len(rgb)) % tuple(rgb.ravel().tolist())
    tmp = path.with_name(f"{path.stem}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(head + body, encoding="ascii", newline="\n")
        tmp.replace(path)
    except PermissionError:
        # Windows refuses to replace a file FFmpeg has open; that file has the same content.
        if not path.is_file():
            raise
    finally:
        tmp.unlink(missing_ok=True)


def bake_lut(
    asset: MediaAsset,
    tone: ToneMapSettings,
    exposure_ev: float,
    match: ColorMatch | None,
    look: str | None,
    cache_dir: Path,
    ffmpeg_bin: str,
) -> Path:
    """The shot's complete colour treatment as a cached .cube file.

    Input: RGB in the source's own transfer and primaries, full range.  Output: gamma-coded
    BT.709 RGB, full range.  Raises ``RuntimeError`` when FFmpeg refuses the chain.
    """
    tone = tone.validated()
    pixel_look, _ = split_look(look)
    peak = None
    if _tag(asset.color_transfer, "") == "smpte2084":
        peak = _pq_peak(asset.source_path, ffmpeg_bin)
    key = _lut_key(asset, tone, exposure_ev, match, pixel_look, peak)
    path = cache_dir / f"grade_{key}.cube"
    if path.is_file() and path.stat().st_size > 1024:
        with contextlib.suppress(OSError):
            os.utime(path)  # mark as recently used
        return path
    cache_dir.mkdir(parents=True, exist_ok=True)
    rgb = _grid_colours(asset, tone, exposure_ev, match, pixel_look, peak, ffmpeg_bin)
    _write_cube(path, rgb)
    return path


def prune_luts(cache_dir: Path, max_age_days: float = 14.0) -> int:
    """Delete LUT files (about 3 MB each) that nothing has used for a while."""
    cutoff = time.time() - max_age_days * 86400.0
    removed = 0
    for path in cache_dir.glob("grade_*.cube"):
        with contextlib.suppress(OSError):
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
    return removed


def _filter_path(path: Path) -> str:
    """A path as a filter option value: escaped for the option and again for the graph.

    Escaping instead of quoting also survives folders with an apostrophe in their name.
    """
    option = re.sub(r"([\\':])", r"\\\1", path.resolve().as_posix())
    return re.sub(r"([\\'\[\],;])", r"\\\1", option)


def graded_source_filters(
    asset: MediaAsset,
    tone: ToneMapSettings,
    exposure_ev: float,
    match: ColorMatch | None,
    look: str | None,
    cache_dir: Path,
    ffmpeg_bin: str,
    width: int,
    height: int,
) -> list[str]:
    """Every filter between a decoded frame and the renderer: scale, convert, grade, 8-bit BGR.

    Give it the whole upright frame (downloaded from the GPU if needed); it delivers
    ``width`` x ``height`` full-range BT.709 ``bgr24``.  Scaling and the conversion to RGB happen
    in one step with 16-bit output, so 4K colour detail is kept; the LUT is applied in 16 bits;
    only the last step goes to 8 bits, with ordered dither against banding.

    Looks may also contain filters that look at neighbouring pixels (``unsharp``, ``vignette``,
    grain).  A LUT cannot hold those and they belong on the finished frame, after the camera
    move: they are NOT in this list, get them from ``look_finish_filters``.
    """
    full = ":rangein=full" if (asset.pix_fmt or "").lower().startswith("yuvj") else ""
    chain = [
        f"zscale=w={width}:h={height}:filter=bicubic:matrixin={_source_matrix(asset)}{full}"
        ":matrix=gbr:range=full",
        "format=gbrp16le",
    ]
    pixel_look, _ = split_look(look)
    plain = not is_hdr_transfer(asset.color_transfer) and abs(exposure_ev) <= 1e-3
    if not (plain and is_neutral_match(match) and pixel_look is None):
        lut = bake_lut(asset, tone, exposure_ev, match, look, cache_dir, ffmpeg_bin)
        chain.append(f"lut3d=file={_filter_path(lut)}:interp=tetrahedral")
    # The frames still carry the source's tags; from here on they are BT.709.
    chain.append("setparams=color_primaries=bt709:color_trc=bt709:colorspace=gbr:range=pc")
    chain.extend(["zscale=dither=ordered", "format=gbrp", "format=bgr24"])
    return chain


def look_finish_filters(look: str | None) -> list[str]:
    """The part of a look that needs neighbouring pixels: run it once, on the output frames.

    Empty for most looks.  The filters expect ordinary limited-range YUV frames at the size of
    the finished picture, so they belong in the encoder's filter chain.
    """
    return split_look(look)[1]


# --- shot statistics --------------------------------------------------------------------------

_SAMPLES = 6
_HDR_EV_SLOPE = 0.68  # fitted on real HLG frames through the engine's tone mapper
_SMALL_W, _SMALL_H = 108, 192
_CLIPPED, _BLACK = 0.97, 0.035
_SUBJECT_SHARE = 0.5  # weight of the subject against everything around it
_MIN_TRUST = 0.3  # a subject box below this confidence is ignored
_CAST_REACH = 0.8  # share of a known warm/cool cast that the estimate finds (measured)


@dataclass(frozen=True)
class ShotStats:
    """What a shot looks like, measured on the frames it shows (gamma-coded, 0..1).

    ``temp`` and ``tint`` describe the colour of surfaces that are close to grey: +0.10 in
    ``temp`` means red is 10 % stronger than blue (warm), +0.05 in ``tint`` means green is 5 %
    stronger than red and blue together.
    """

    asset_id: str
    level: float = 0.5
    contrast: float = 0.5
    saturation: float = 0.2
    temp: float = 0.0
    tint: float = 0.0
    neutral_share: float = 0.0
    frames: int = 0

    @property
    def measured(self) -> bool:
        return self.frames > 0

    @property
    def stops(self) -> float:
        """Brightness in photographic stops (0 = white)."""
        return 2.4 * math.log2(max(0.01, self.level))


def _shown_window(
    segment: TimelineSegmentPlan, source_sec: float, width: int, height: int
) -> tuple[int, int, int, int]:
    """Pixels (x0, y0, x1, y1) of the picture that the shot shows at a source moment."""
    full_h = min(float(height), width * 16.0 / 9.0)
    full_w = full_h * 9.0 / 16.0
    if segment.camera:
        t = segment.source_to_output(source_sec)
        times = [key.t for key in segment.camera]
        zoom = float(np.interp(t, times, [key.zoom for key in segment.camera]))
        centre_x = float(np.interp(t, times, [key.x for key in segment.camera])) * width
        centre_y = float(np.interp(t, times, [key.y for key in segment.camera])) * height
    else:  # the classic path: a pan fraction inside the picture
        zoom = 1.0
        centre_x = full_w / 2.0 + (width - full_w) * segment.crop_center_x
        centre_y = full_h / 2.0 + (height - full_h) * segment.crop_center_y
    win_w, win_h = max(8.0, full_w / zoom), max(8.0, full_h / zoom)
    x0 = min(max(0.0, centre_x - win_w / 2.0), max(0.0, width - win_w))
    y0 = min(max(0.0, centre_y - win_h / 2.0), max(0.0, height - win_h))
    return round(x0), round(y0), min(width, round(x0 + win_w)), min(height, round(y0 + win_h))


def _read_frames(path: str, times: Sequence[float]) -> list[tuple[float, NDArray[np.uint8]]]:
    """Frames of a proxy at rising times: one seek, then straight decoding."""
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not capture.isOpened():
            return []
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, times[0]) * 1000.0)
        frames: list[tuple[float, NDArray[np.uint8]]] = []
        for time_sec in times:
            for _ in range(int(fps * 60)):
                if not capture.grab():
                    return frames
                if capture.get(cv2.CAP_PROP_POS_MSEC) >= time_sec * 1000.0 - 500.0 / fps:
                    break
            ok, frame = capture.retrieve()
            if ok and frame is not None:
                frames.append((time_sec, np.asarray(frame, dtype=np.uint8)))
        return frames
    finally:
        capture.release()


def _subject_mask(
    track: MotionTrack | None, source_sec: float, window: tuple[int, int, int, int],
    width: int, height: int,
) -> tuple[NDArray[np.bool_], float]:  # fmt: skip
    """Pixels of the small picture that lie in the subject's box, and how far to trust them."""
    empty = np.zeros((_SMALL_H, _SMALL_W), dtype=bool)
    if track is None or not track.samples:
        return empty, 0.0
    i = track.index(source_sec)
    if track.conf[i] < _MIN_TRUST or track.blocked[i] > 0.5:
        return empty, 0.0
    x0, y0, x1, y1 = window
    grid_x = (x0 + (np.arange(_SMALL_W) + 0.5) * (x1 - x0) / _SMALL_W) / width
    grid_y = (y0 + (np.arange(_SMALL_H) + 0.5) * (y1 - y0) / _SMALL_H) / height
    inside_x = np.abs(grid_x - track.cx[i]) <= track.w[i] / 2.0
    inside_y = np.abs(grid_y - track.cy[i]) <= track.h[i] / 2.0
    mask = inside_y[:, None] & inside_x[None, :]
    return mask, float(track.conf[i])


def _pixel_weights(rgb: FloatArray, subject: NDArray[np.bool_], trust: float) -> FloatArray:
    """Weight of every pixel: no lamps (with their glow), no black, the subject counts more."""
    luma = rgb @ _LUMA
    # A strongly coloured object may touch the limit in one channel; a lamp is bright in all.
    lamps = ((rgb.max(axis=-1) >= _CLIPPED) & (luma >= 0.8)).astype(np.uint8)
    glow = cv2.dilate(lamps, np.ones((5, 5), np.uint8)) > 0
    usable = ~glow & (luma > _BLACK)
    weight: FloatArray = usable.astype(np.float64)
    inside, outside = weight[subject].sum(), weight[~subject].sum()
    if trust > 0.0 and inside >= 40 and outside > 0.0:
        share = max(_SUBJECT_SHARE * trust, inside / (inside + outside))
        weight[subject] *= share / inside
        weight[~subject] *= (1.0 - share) / outside
    elif inside + outside > 0.0:
        weight /= inside + outside
    return weight


def _neutral_cast(rgb: FloatArray, weight: FloatArray) -> tuple[float, float, float]:
    """Colour cast (temp, tint) of near-grey surfaces and the share of the picture they fill.

    Light sources differ mostly between amber and blue, so a surface may be fairly far from grey
    in that direction and still count, but only a little towards green or magenta; grass or a
    blue shirt must not pass for a cast.  The search starts at true grey and moves with what it
    finds, still leaning towards grey.
    """
    usable = (weight > 0.0) & (rgb @ _LUMA > 0.12)
    total = float(weight.sum())
    if not usable.any() or total <= 0.0:
        return 0.0, 0.0, 0.0
    logs = np.log(np.maximum(rgb[usable], 0.02))
    temps = logs[:, 0] - logs[:, 2]
    tints = logs[:, 1] - (logs[:, 0] + logs[:, 2]) / 2.0
    base = weight[usable] * (rgb[usable] @ _LUMA)  # bright surfaces show a cast best
    temp = tint = 0.0
    near = base
    for _ in range(6):
        near = np.exp(
            -((temps - 0.6 * temp) ** 2) / (2.0 * 0.18**2)
            - (tints - 0.6 * tint) ** 2 / (2.0 * 0.05**2)
        )
        votes = base * near
        mass = float(votes.sum())
        if mass <= 1e-9:
            return 0.0, 0.0, 0.0
        temp, tint = float((temps * votes).sum() / mass), float((tints * votes).sum() / mass)
    return temp / _CAST_REACH, tint, float((weight[usable] * near).sum()) / total


def _weighted_percentiles(
    values: FloatArray, weight: FloatArray, points: Sequence[float]
) -> list[float]:
    order = np.argsort(values)
    running = np.cumsum(weight[order])
    if running[-1] <= 0.0:
        return [0.0 for _ in points]
    spots = np.searchsorted(running / running[-1], points)
    return [float(values[order[min(int(spot), len(order) - 1)]]) for spot in spots]


def picture_stats(
    asset_id: str, frames: Sequence[tuple[FloatArray, NDArray[np.bool_], float]]
) -> ShotStats:
    """Statistics of small RGB pictures (0..1), each with its subject mask and trust."""
    if not frames:
        return ShotStats(asset_id=asset_id)
    weights = [_pixel_weights(rgb, subject, trust) for rgb, subject, trust in frames]
    pixels = np.concatenate([rgb.reshape(-1, 3) for rgb, _, _ in frames])
    weight = np.concatenate([w.ravel() for w in weights])
    if weight.sum() <= 0.0:
        return ShotStats(asset_id=asset_id)
    luma = pixels @ _LUMA
    low, high = _weighted_percentiles(luma, weight, (0.08, 0.92))
    middle = weight * ((luma >= low) & (luma <= high))
    temp, tint, share = _neutral_cast(pixels, weight)
    chroma = pixels.max(axis=1) - pixels.min(axis=1)
    return ShotStats(
        asset_id=asset_id,
        level=float((luma * middle).sum() / max(1e-9, middle.sum())),
        contrast=high - low,
        saturation=float((chroma * weight).sum() / weight.sum()),
        temp=temp,
        tint=tint,
        neutral_share=share,
        frames=len(frames),
    )


def _exposed(rgb: FloatArray, asset: MediaAsset, exposure_ev: float) -> FloatArray:
    """The shot's exposure trim on a proxy frame, close to what ``build_sdr_filters`` does."""
    if abs(exposure_ev) <= 1e-3:
        return rgb
    if not is_hdr_transfer(asset.color_transfer):
        out: FloatArray = rgb ** (1.0 / 2.0 ** (exposure_ev * 0.6))
        return out
    # The tone mapper rolls the lifted highlights off, so mid-grey moves less than in theory.
    slope = 2.0 ** (exposure_ev * _HDR_EV_SLOPE)
    out = slope * rgb / (1.0 + (slope - 1.0) * rgb)
    return out


def _segment_stats(
    segment: TimelineSegmentPlan, asset: MediaAsset | None, track: MotionTrack | None
) -> ShotStats:
    if asset is None or not asset.proxy_path or not Path(asset.proxy_path).is_file():
        return ShotStats(asset_id=segment.asset_id)
    steps = (np.arange(_SAMPLES) + 0.5) / _SAMPLES
    times = [segment.source_in + (segment.source_out - segment.source_in) * s for s in steps]
    small: list[tuple[FloatArray, NDArray[np.bool_], float]] = []
    for time_sec, frame in _read_frames(asset.proxy_path, times):
        height, width = frame.shape[:2]
        window = _shown_window(segment, time_sec, width, height)
        x0, y0, x1, y1 = window
        view = cv2.resize(frame[y0:y1, x0:x1], (_SMALL_W, _SMALL_H), interpolation=cv2.INTER_AREA)
        subject, trust = _subject_mask(track, time_sec, window, width, height)
        rgb = _exposed(view[..., ::-1].astype(np.float64) / 255.0, asset, segment.exposure_ev)
        small.append((rgb, subject, trust))
    return picture_stats(segment.asset_id, small)


def shot_stats(
    plan: EditDecisionPlan,
    asset_map: Mapping[str, MediaAsset],
    tracks: Mapping[str, MotionTrack] | None = None,
) -> list[ShotStats]:
    """One ``ShotStats`` per timeline segment, measured on the SDR proxies.

    Only the source range and the picture window that the shot really shows are looked at.  A
    shot whose proxy is missing or unreadable comes back with ``measured == False``; it is never
    given made-up numbers, and ``match_shots`` leaves it alone.
    """
    tracks = tracks or {}
    stats = [
        _segment_stats(seg, asset_map.get(seg.asset_id), tracks.get(seg.asset_id))
        for seg in plan.timeline_segments
    ]
    missing = sum(not s.measured for s in stats)
    if missing:
        logger.warning("Colour match: %d of %d shots could not be measured", missing, len(stats))
    return stats


# --- shot matching ----------------------------------------------------------------------------

_MAX_GAIN = 0.12  # per channel
_MAX_TINT = 0.03  # green/magenta moves stay below what shows on skin
_MAX_GAMMA = math.log(0.5) / math.log(0.5 * 2.0 ** (0.5 / 2.4))  # half a stop at mid-grey
_MAX_CONTRAST, _MAX_COLOUR = 0.10, 0.08
_LEVEL_PULL, _CONTRAST_PULL, _SATURATION_PULL = 0.55, 0.4, 0.45  # casts are pulled fully
_SCENE_STOPS, _SCENE_TEMP = 1.9, 0.32  # this far apart is another scene


def _scene_distance(a: ShotStats, b: ShotStats) -> float:
    """1.0 and more: too different to be the same light."""
    return math.hypot((a.stops - b.stops) / _SCENE_STOPS, (a.temp - b.temp) / _SCENE_TEMP)


def _scene_groups(stats: Sequence[ShotStats], indices: Sequence[int]) -> list[list[int]]:
    """Shots grouped by light, by joining the closest groups while their means stay close.

    Day and night, or a sunset and a lamp-lit room, end up apart and are matched within
    themselves only.
    """
    groups = [[i] for i in indices]

    def centre(group: list[int]) -> ShotStats:
        return _pooled([stats[i] for i in group])

    while len(groups) > 1:
        centres = [centre(g) for g in groups]
        gap, a, b = min(
            (_scene_distance(centres[a], centres[b]), a, b)
            for a in range(len(groups))
            for b in range(a + 1, len(groups))
        )
        if gap >= 1.0:
            break
        groups[a] = groups[a] + groups.pop(b)
    return groups


def _pooled(stats: Sequence[ShotStats]) -> ShotStats:
    """Mean statistics of several shots."""
    n = len(stats)
    return ShotStats(
        asset_id=stats[0].asset_id,
        level=sum(s.level for s in stats) / n,
        contrast=sum(s.contrast for s in stats) / n,
        saturation=sum(s.saturation for s in stats) / n,
        temp=sum(s.temp for s in stats) / n,
        tint=sum(s.tint for s in stats) / n,
        neutral_share=sum(s.neutral_share for s in stats) / n,
        frames=sum(s.frames for s in stats),
    )


def _pool_clips(stats: Sequence[ShotStats], group: Sequence[int]) -> dict[int, ShotStats]:
    """Shots of one clip in the same light share one measurement, hence one correction."""
    by_clip: dict[str, list[int]] = {}
    for i in group:
        by_clip.setdefault(stats[i].asset_id, []).append(i)
    return {
        i: _pooled([stats[j] for j in members]) for members in by_clip.values() for i in members
    }


def _target(stats: Sequence[ShotStats]) -> ShotStats:
    """The middle of a group, untouched by a few odd shots; its tint leans to neutral."""

    def median(name: str) -> float:
        return float(np.median([getattr(s, name) for s in stats]))

    return ShotStats(
        asset_id="target", level=median("level"), contrast=median("contrast"),
        saturation=median("saturation"), temp=median("temp"), tint=0.5 * median("tint"),
        neutral_share=1.0, frames=1,
    )  # fmt: skip


def _limit(value: float, reach: float) -> float:
    return max(-reach, min(reach, value))


# Skin in light, medium and deep tones, as it sits in these BT.709 pictures.
_SKIN = np.array([[0.88, 0.70, 0.60], [0.80, 0.60, 0.48], [0.60, 0.42, 0.33]])
_SKIN_HUE_DEG, _SKIN_GREEN_MAGENTA = 3.0, 3.0


def _skin_shift(gains: FloatArray) -> tuple[float, float]:
    """Largest change of skin under channel gains: hue in degrees, green-magenta in Lab a*."""
    plain = np.asarray(_SKIN, dtype=np.float32)[None]
    moved = np.clip(_SKIN * gains, 0.0, 1.0).astype(np.float32)[None]
    a = np.asarray(cv2.cvtColor(plain, cv2.COLOR_RGB2LAB), dtype=np.float64)[0]
    b = np.asarray(cv2.cvtColor(moved, cv2.COLOR_RGB2LAB), dtype=np.float64)[0]
    turn = np.degrees(np.arctan2(b[:, 2], b[:, 1]) - np.arctan2(a[:, 2], a[:, 1]))
    return float(np.abs(turn).max()), float(np.abs(b[:, 1] - a[:, 1]).max())


def _balance(warm: float, tint: float) -> FloatArray:
    """Channel gains for a log red/blue and a log green step, at unchanged brightness.

    A shot through a tinted net or window can look like a cast.  The step is therefore cut back
    until faces keep their colour.
    """
    gains = np.ones(3)
    for share in (1.0, 0.85, 0.7, 0.55, 0.4, 0.25):
        w, g = warm * share, tint * share
        gains = np.exp(np.array([w / 2.0 - g / 3.0, g * 2.0 / 3.0, -w / 2.0 - g / 3.0]))
        gains /= float(gains @ _LUMA)
        turn, magenta = _skin_shift(gains)
        if turn <= _SKIN_HUE_DEG and magenta <= _SKIN_GREEN_MAGENTA:
            break
    out: FloatArray = np.clip(gains, 1.0 - _MAX_GAIN, 1.0 + _MAX_GAIN)
    return out


def _correction(shot: ShotStats, target: ShotStats, strength: float) -> ColorMatch:
    """The bounded step that brings one shot towards the target."""
    trust = min(1.0, shot.neutral_share / 0.06) * strength
    warm = _limit(trust * (target.temp - shot.temp), 2.0 * math.log(1.0 + _MAX_GAIN * 0.75))
    tint = _limit(trust * (target.tint - shot.tint), _MAX_TINT)
    if abs(shot.tint + tint) > abs(shot.tint):
        tint = 0.0  # never push a clean shot into green or magenta
    gains = _balance(warm, tint)

    def odds(level: float) -> float:
        level = min(0.95, max(0.05, level))
        return level / (1.0 - level)

    wanted = shot.level + (target.level - shot.level) * strength * _LEVEL_PULL
    slope = odds(wanted) / odds(shot.level)
    gamma = math.log(0.5) / math.log(slope / (1.0 + slope))
    contrast = (target.contrast / max(0.05, shot.contrast)) ** (strength * _CONTRAST_PULL)
    colour = (target.saturation / max(0.02, shot.saturation)) ** (strength * _SATURATION_PULL)
    return ColorMatch(
        gain_r=round(float(gains[0]), 4),
        gain_g=round(float(gains[1]), 4),
        gain_b=round(float(gains[2]), 4),
        gamma=round(min(_MAX_GAMMA, max(1.0 / _MAX_GAMMA, gamma)), 4),
        contrast=round(1.0 + _limit(contrast - 1.0, _MAX_CONTRAST), 4),
        saturation=round(1.0 + _limit(colour - 1.0, _MAX_COLOUR), 4),
    )


def match_shots(
    stats: Sequence[ShotStats], strength: float, anchor: int | None = None
) -> list[ColorMatch]:
    """Small corrections, one per shot, that make the shots look like one shoot.

    Casts are corrected most, brightness about half as much, contrast and colour strength least.
    Shots are only matched with shots in similar light; two shots of the same clip in the same
    light always get the same correction.  ``anchor`` is the index of a shot that sets the
    target for its group and stays as it is.  A shot that could not be measured stays neutral.
    """
    strength = max(0.0, min(1.0, strength))
    out = [ColorMatch() for _ in stats]
    usable = [i for i, s in enumerate(stats) if s.measured]
    if strength <= 0.0 or len(usable) < 2:
        return out
    for group in _scene_groups(stats, usable):
        shots = _pool_clips(stats, group)
        target = _target(list({s.asset_id: s for s in shots.values()}.values()))
        if anchor is not None and anchor in shots:
            target = replace(shots[anchor], asset_id="target")
        for i, shot in shots.items():
            out[i] = _correction(shot, target, strength)
    return out
