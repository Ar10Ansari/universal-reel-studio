"""Measurements taken from the rendered file itself (never from plan metadata).

Every function returns ``None`` when the measurement could not be taken, so callers
can report "unmeasured" instead of a fabricated default.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from engine.music_intelligence import tempo

FloatArray = NDArray[np.float64]

_TIMEOUT_SEC = 180
_I_RE = re.compile(r"\bI:\s*(-?[0-9.]+|-?inf|nan)\s*LUFS")
_LRA_RE = re.compile(r"\bLRA:\s*(-?[0-9.]+|-?inf|nan)\s*LU\b")
_PEAK_RE = re.compile(r"\bPeak:\s*(-?[0-9.]+|-?inf|nan)\s*dBFS")
_PTS_RE = re.compile(r"pts_time:\s*([0-9.]+)")


@dataclass(frozen=True)
class LoudnessStats:
    integrated_lufs: float
    true_peak_dbtp: float
    loudness_range_lu: float


@dataclass(frozen=True)
class PictureStats:
    mean_luma: float
    clipped_high_pct: float
    crushed_low_pct: float
    mean_saturation: float
    frames_sampled: int


@dataclass(frozen=True)
class ColorTags:
    pix_fmt: str
    color_space: str
    color_transfer: str
    color_primaries: str
    color_range: str


@dataclass(frozen=True)
class MusicPhaseStats:
    """Audible beat phase per window; offsets are measured minus expected (ms, + = late)."""

    offsets_ms: tuple[float, ...]
    coherences: tuple[float, ...]
    worst_abs_ms: float
    spread_ms: float


@dataclass(frozen=True)
class CutMatch:
    """Planned cuts found among detected scene changes (mean_offset_ms is absolute)."""

    planned: int
    matched: int
    unmatched_detections: int
    mean_offset_ms: float


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TIMEOUT_SEC,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _to_float(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


_SILENCE_LUFS_FLOOR = -70.0
_SILENCE_PEAK_FLOOR_DBTP = -120.0


def _to_float_floor(text: str, floor: float) -> float | None:
    """Like ``_to_float`` but maps ``-inf`` to ``floor`` (nan / +inf stay unmeasured)."""
    if text.strip().lower() == "-inf":
        return floor
    value = _to_float(text)
    return None if value is None else max(floor, value)


def measure_loudness(video_path: Path, ffmpeg_path: str | None = None) -> LoudnessStats | None:
    """EBU R128 integrated loudness, true peak and loudness range of the first audio stream."""
    ffmpeg = ffmpeg_path or shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None
    proc = _run(
        [
            ffmpeg, "-hide_banner", "-nostats", "-i", str(video_path),
            "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-",
        ]
    )
    if proc is None or proc.returncode != 0:
        return None
    idx = proc.stderr.rfind("Summary:")
    if idx < 0:
        return None
    block = proc.stderr[idx:]
    m_i, m_lra, m_peak = _I_RE.search(block), _LRA_RE.search(block), _PEAK_RE.search(block)
    if m_i is None or m_lra is None or m_peak is None:
        return None
    # Digital silence reports "-inf": that is a measured (too quiet) result, not a failure.
    integrated = _to_float_floor(m_i.group(1), _SILENCE_LUFS_FLOOR)
    lra = _to_float(m_lra.group(1))
    peak = _to_float_floor(m_peak.group(1), _SILENCE_PEAK_FLOOR_DBTP)
    if integrated is None or lra is None or peak is None:
        return None
    return LoudnessStats(integrated_lufs=integrated, true_peak_dbtp=peak, loudness_range_lu=lra)


def measure_picture(video_path: Path, samples: int = 24) -> PictureStats | None:
    """Luma / clipping / saturation statistics from evenly spaced decoded frames."""
    if samples <= 0 or not video_path.is_file():
        return None
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return None
        count = min(samples, total)
        indices = sorted({int((i + 0.5) * total / count) for i in range(count)})
        lumas: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        sats: list[float] = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(min(index, total - 1)))
            ok, frame = cap.read()
            if not ok or frame is None or frame.ndim != 3:
                continue
            bgr = frame.astype(np.float32)
            luma = 0.0722 * bgr[..., 0] + 0.7152 * bgr[..., 1] + 0.2126 * bgr[..., 2]
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lumas.append(float(luma.mean()))
            highs.append(float((luma >= 250.0).mean()) * 100.0)
            lows.append(float((luma <= 5.0).mean()) * 100.0)
            sats.append(float(hsv[..., 1].mean()) / 255.0)
    finally:
        cap.release()
    if not lumas:
        return None
    n = float(len(lumas))
    return PictureStats(
        mean_luma=sum(lumas) / n,
        clipped_high_pct=sum(highs) / n,
        crushed_low_pct=sum(lows) / n,
        mean_saturation=sum(sats) / n,
        frames_sampled=len(lumas),
    )


def read_color_tags(video_path: Path, ffprobe_path: str | None = None) -> ColorTags | None:
    """Pixel format and colour tags of the first video stream ("" for an absent tag)."""
    ffprobe = ffprobe_path or shutil.which("ffprobe")
    if not ffprobe or not video_path.is_file():
        return None
    proc = _run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=pix_fmt,color_space,color_transfer,color_primaries,color_range",
            "-of", "json", str(video_path),
        ]
    )
    if proc is None or proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return None
    streams = data.get("streams") if isinstance(data, dict) else None
    if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
        return None
    stream = streams[0]

    def tag(key: str) -> str:
        value = str(stream.get(key) or "")
        return "" if value in {"unknown", "unspecified"} else value

    if not tag("pix_fmt"):
        return None
    return ColorTags(
        pix_fmt=tag("pix_fmt"),
        color_space=tag("color_space"),
        color_transfer=tag("color_transfer"),
        color_primaries=tag("color_primaries"),
        color_range=tag("color_range"),
    )


def detect_cut_times(
    video_path: Path, threshold: float = 0.30, ffmpeg_path: str | None = None
) -> list[float] | None:
    """Timestamps (sec) of scene changes found in the rendered picture.

    Frames are scored as RGB.  Left to FFmpeg, the score is taken on whatever pixel format the
    file decodes to, and on YUV a cut between shots that differ mainly in colour can fall under
    the threshold.
    """
    ffmpeg = ffmpeg_path or shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None
    proc = _run(
        [
            ffmpeg, "-hide_banner", "-nostats", "-i", str(video_path),
            "-vf", f"format=rgb24,select='gt(scene,{threshold:.4f})',showinfo",
            "-an", "-f", "null", "-",
        ]
    )
    if proc is None or proc.returncode != 0:
        return None
    return sorted(float(m) for m in _PTS_RE.findall(proc.stderr))


def beat_alignment(
    cut_times: list[float], bpm: float, first_beat_sec: float, tolerance_sec: float = 0.06
) -> tuple[float, float]:
    """Return (fraction of cuts within tolerance of a beat, mean absolute offset in sec)."""
    if not cut_times:
        return (1.0, 0.0)
    if bpm <= 0.0:
        return (0.0, 0.0)
    period = 60.0 / bpm
    offsets = [
        abs((t - first_beat_sec) - round((t - first_beat_sec) / period) * period)
        for t in cut_times
    ]
    on_beat = sum(1 for o in offsets if o <= tolerance_sec + 1e-9)
    return (on_beat / len(offsets), sum(offsets) / len(offsets))


_PHASE_SR = 22050
_MIN_WINDOW_BEATS = 4.0


def _decode_mono(video_path: Path, ffmpeg: str) -> FloatArray | None:
    """First audio stream as mono float samples at 22050 Hz; sample 0 is timeline time 0."""
    cmd = [
        ffmpeg, "-hide_banner", "-nostats", "-loglevel", "error", "-i", str(video_path),
        "-map", "0:a:0", "-vn", "-af", "aresample=async=1:first_pts=0",
        "-ac", "1", "-ar", str(_PHASE_SR), "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=_TIMEOUT_SEC, shell=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    usable = len(proc.stdout) - len(proc.stdout) % 4
    samples = np.frombuffer(proc.stdout[:usable], dtype="<f4").astype(np.float64)
    if len(samples) == 0 or not bool(np.isfinite(samples).all()):
        return None
    return samples


def _window_phase(samples: FloatArray, bpm: float) -> tuple[float, float]:
    """(time of a beat within the window in sec, coherence 0..1) at a fixed tempo."""
    public = getattr(tempo, "beat_phase", None)
    if callable(public):
        phase, coherence = public(samples, _PHASE_SR, bpm)
        return float(phase), float(coherence)
    # A tempo module without the public probe: same measurement from its building blocks.
    env, times, _mag = tempo._onset_envelope(tempo._to_mono_22k(samples, _PHASE_SR))
    total = float(env.sum()) if len(env) else 0.0
    if total <= 1e-9:
        return (0.0, 0.0)
    z = tempo._phasor(env, times, bpm)
    period = 60.0 / bpm
    return ((float(np.angle(z)) / (2.0 * math.pi) * period) % period, abs(z) / total)


def _circular_spread(values: list[float], period: float) -> float:
    """Length of the smallest arc holding every value on a circle of the given period."""
    if len(values) < 2:
        return 0.0
    points = sorted(v % period for v in values)
    gaps = [b - a for a, b in itertools.pairwise(points)]
    gaps.append(points[0] + period - points[-1])
    return max(0.0, period - max(gaps))


def measure_music_phase(
    video_path: Path,
    bpm: float,
    expected_phase_sec: float,
    windows: int = 3,
    min_coherence: float = 0.25,
    ffmpeg_path: str | None = None,
) -> MusicPhaseStats | None:
    """Where the beat is HEARD in the rendered audio, against the planned grid.

    ``expected_phase_sec`` is the timeline time of any planned beat.  The audio is cut into
    equal windows and each is measured on its own, because a wrong tempo can still look
    coherent over the whole reel while its phase drifts from window to window.  Only windows
    with ``coherence >= min_coherence`` are reported; ``spread_ms`` is how far those disagree.
    """
    return find_music_phase(
        video_path, bpm, expected_phase_sec, windows, min_coherence, ffmpeg_path
    )[0]


def find_music_phase(
    video_path: Path,
    bpm: float,
    expected_phase_sec: float,
    windows: int = 3,
    min_coherence: float = 0.25,
    ffmpeg_path: str | None = None,
) -> tuple[MusicPhaseStats | None, bool]:
    """``measure_music_phase`` plus whether the audio could be examined at all.

    (None, True) means the sound was read and no window of it carries a beat at this tempo:
    the music is missing, inaudible or another tempo. (None, False) means nothing could be
    measured (no FFmpeg, no file, too short), which says nothing about the reel.
    """
    ffmpeg = ffmpeg_path or shutil.which("ffmpeg")
    if not ffmpeg or windows <= 0 or not video_path.is_file():
        return None, False
    if not (math.isfinite(bpm) and bpm > 0.0 and math.isfinite(expected_phase_sec)):
        return None, False
    samples = _decode_mono(video_path, ffmpeg)
    if samples is None:
        return None, False
    period = 60.0 / bpm
    size = len(samples) // windows
    if size < _MIN_WINDOW_BEATS * period * _PHASE_SR:
        return None, False  # a window shorter than a bar cannot tell a grid from one hit
    offsets: list[float] = []
    coherences: list[float] = []
    for index in range(windows):
        lo = index * size
        phase, coherence = _window_phase(samples[lo : lo + size], bpm)
        if not (math.isfinite(phase) and math.isfinite(coherence)) or coherence < min_coherence:
            continue
        # The phase is counted from the window's own first sample; lo / sr puts it back on the
        # timeline before it is compared with the plan.
        heard = lo / _PHASE_SR + phase
        offset = (heard - expected_phase_sec + period / 2.0) % period - period / 2.0
        offsets.append(offset * 1000.0)
        coherences.append(min(1.0, coherence))
    if not offsets:
        return None, True
    stats = MusicPhaseStats(
        offsets_ms=tuple(offsets),
        coherences=tuple(coherences),
        worst_abs_ms=max(abs(o) for o in offsets),
        spread_ms=_circular_spread(offsets, period * 1000.0),
    )
    return stats, True


def match_planned_cuts(
    detected: list[float], planned: list[float], tolerance_sec: float
) -> CutMatch:
    """Pair planned cuts with detected scene changes: nearest first, one detection each.

    Detections left over are only counted.  They are not cuts of the plan (a flash, a whip
    pan), so they must never be scored against the reel.
    """
    pairs = sorted(
        (abs(d - p), pi, di)
        for pi, p in enumerate(planned)
        for di, d in enumerate(detected)
        if abs(d - p) <= tolerance_sec + 1e-9
    )
    used_planned: set[int] = set()
    used_detected: set[int] = set()
    total = 0.0
    for distance, pi, di in pairs:
        if pi in used_planned or di in used_detected:
            continue
        used_planned.add(pi)
        used_detected.add(di)
        total += distance
    matched = len(used_planned)
    return CutMatch(
        planned=len(planned),
        matched=matched,
        unmatched_detections=len(detected) - len(used_detected),
        mean_offset_ms=total / matched * 1000.0 if matched else 0.0,
    )
