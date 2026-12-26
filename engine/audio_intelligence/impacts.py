"""Sharp transient ("impact") detector: bat-on-ball, stumps, claps.

Works on mono camera audio at any sample rate (16 k .. 48 k). Events are timestamped at the
onset of the attack so cuts, slow-motion and SFX can be aligned to the real hit.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import maximum_filter1d, median_filter

_HOP = 64
_WIN = 512
_EPS = 1e-12
_CHUNK_FRAMES = 4096
_MIN_SHARPNESS = 0.35
_DECODE_SR = 22050
MAX_IMPACTS = 40  # strongest impacts kept of a short clip; a list this long may be cut off


@dataclass(frozen=True)
class ImpactEvent:
    """One detected transient."""

    time_sec: float  # onset time of the transient (start of the attack)
    strength: float  # 0..1 relative to the strongest impact in this clip
    peak_db: float  # dBFS of the sample peak within 30 ms after the onset
    sharpness: float  # 0..1, high for short broadband cracks, low for speech/rumble


def _high_band_flux(x: np.ndarray, sr: int) -> np.ndarray:
    """Positive spectral flux of log-magnitude in the 2 kHz .. 9 kHz band, one value per hop."""
    if len(x) < _WIN:
        x = np.pad(x, (0, _WIN - len(x)))
    frames = sliding_window_view(x, _WIN)[::_HOP]
    freqs = np.fft.rfftfreq(_WIN, d=1.0 / sr)
    hi = min(9000.0, 0.5 * sr * 0.95)
    lo = min(2000.0, hi * 0.5)
    band = (freqs >= lo) & (freqs <= hi)
    window = np.hanning(_WIN).astype(np.float32)
    flux = np.zeros(len(frames), dtype=np.float64)
    prev: np.ndarray | None = None
    for start in range(0, len(frames), _CHUNK_FRAMES):
        chunk = frames[start : start + _CHUNK_FRAMES] * window
        logmag = np.log1p(10.0 * np.abs(np.fft.rfft(chunk, axis=1)[:, band]))
        head = logmag[:1] if prev is None else prev
        diff = np.diff(np.concatenate([head, logmag], axis=0), axis=0)
        flux[start : start + len(logmag)] = np.maximum(diff, 0.0).sum(axis=1)
        prev = logmag[-1:]
    return flux


def _refine_onset(x: np.ndarray, first_frame: int, peak_frame: int) -> int:
    """Sample index where the attack starts, searched inside the frames that saw the rise."""
    start = first_frame * _HOP
    end = min(len(x), peak_frame * _HOP + _WIN)
    if end - start < 2:
        return start
    edge = np.abs(np.diff(x[start:end]))
    top = float(edge.max())
    if top <= _EPS:
        return start
    return start + int(np.argmax(edge >= 0.3 * top))


def _energy(x: np.ndarray, start: int, length: int) -> float:
    seg = x[start : start + length].astype(np.float64)
    return float(np.sum(seg * seg))


def impact_limit(duration_sec: float) -> int:
    """How many impacts to keep of a clip: one a second, so a whole session is not cut short."""
    return max(MAX_IMPACTS, int(duration_sec))


def detect_impacts(
    samples: np.ndarray,
    sr: int,
    max_events: int = MAX_IMPACTS,
    min_gap_sec: float = 0.25,
    sensitivity: float = 1.0,
) -> list[ImpactEvent]:
    """Return timestamped sharp transients, sorted by time (at most ``max_events``)."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr <= 0 or len(x) < _HOP * 4 or max_events <= 0:
        return []
    if float(np.max(np.abs(x))) < 1e-5:
        return []

    flux = _high_band_flux(x, sr)
    top_flux = float(flux.max())
    if top_flux <= _EPS:
        return []
    med_size = max(3, int(0.6 * sr / _HOP)) | 1
    med = median_filter(flux, size=med_size, mode="nearest")
    mad = median_filter(np.abs(flux - med), size=med_size, mode="nearest")
    k = 6.0 / max(sensitivity, 1e-3)
    threshold = med + k * np.maximum(mad, 1e-6)
    half_gap = max(1, round(0.5 * min_gap_sec * sr / _HOP))
    is_peak = flux >= maximum_filter1d(flux, size=2 * half_gap + 1, mode="nearest")
    candidates = np.flatnonzero(is_peak & (flux > threshold) & (flux >= 0.05 * top_flux))

    found: list[tuple[float, int, float, float]] = []  # level, onset sample, peak_db, sharpness
    for peak_frame in candidates[np.argsort(-flux[candidates])]:
        peak_val = float(flux[peak_frame])
        first = int(peak_frame)
        while first > 0 and flux[first - 1] > 0.2 * peak_val:
            first -= 1
        onset = _refine_onset(x, first, int(peak_frame))
        if any(abs(onset - other[1]) < min_gap_sec * sr for other in found):
            continue
        attack_len = int(0.040 * sr)
        window_len = int(0.250 * sr)
        available = len(x) - onset
        if available < attack_len:
            continue  # too close to the clip end to judge the decay
        attack = _energy(x, onset, attack_len)
        sharp = attack / (_energy(x, onset, window_len) + _EPS)
        if available < window_len:
            # Truncated window: assume the unseen tail is as loud as what we saw.
            sharp *= available / window_len
        if sharp < _MIN_SHARPNESS:
            continue
        peak_amp = float(np.max(np.abs(x[onset : onset + max(1, int(0.030 * sr))])))
        found.append((attack**0.5, onset, 20.0 * float(np.log10(peak_amp + _EPS)), min(1.0, sharp)))

    if not found:
        return []
    found = sorted(found, key=lambda item: -item[0])[:max_events]
    strongest = found[0][0] + _EPS
    events = [
        ImpactEvent(
            time_sec=round(onset / sr, 4),
            strength=round(min(1.0, value / strongest), 4),
            peak_db=round(peak_db, 2),
            sharpness=round(sharp, 4),
        )
        for value, onset, peak_db, sharp in found
    ]
    return sorted(events, key=lambda e: e.time_sec)


def detect_impacts_in_file(
    path: Path, ffmpeg_path: str | None = None, **kw: Any
) -> list[ImpactEvent]:
    """Decode ``path`` to mono 22.05 kHz float PCM with ffmpeg and detect impacts.

    Returns ``[]`` when the file has no audio or cannot be decoded.
    """
    exe = ffmpeg_path or shutil.which("ffmpeg") or "ffmpeg"
    argv = [
        exe, "-v", "error", "-nostdin", "-i", str(path), "-vn", "-map", "0:a:0?",
        "-ac", "1", "-ar", str(_DECODE_SR), "-f", "f32le", "-",
    ]  # fmt: skip
    try:
        proc = subprocess.run(argv, capture_output=True, shell=False, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    raw = proc.stdout
    usable = len(raw) - (len(raw) % 4)
    if usable < 4:
        return []
    samples = np.frombuffer(raw[:usable], dtype="<f4")
    return detect_impacts(samples, _DECODE_SR, **kw)
