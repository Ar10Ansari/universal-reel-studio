"""Precise tempo estimation, uniform beat grid, and bar-aligned music sections."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

FloatArray = NDArray[np.float64]

_SR = 22050
_HOP = 128
_WIN = 1024
_LOW_HZ = 200.0
_EPS = 1e-9
_BEATS_PER_BAR = 4
_OFFBEAT_MIN = 0.3  # off-beat/on-beat onset energy needed before doubling a slow tempo
# The audible beat of one reel may wander this much; the planner and quality control share it.
GRID_SPREAD_LIMIT_MS = 30.0


@dataclass(frozen=True)
class BeatGrid:
    """Uniform beat grid described by tempo and phase."""

    bpm: float
    beat_period_sec: float
    first_beat_sec: float
    first_downbeat_sec: float
    confidence: float
    duration_sec: float

    def _grid(self, origin: float, step: float, start: float, end: float | None) -> list[float]:
        stop = self.duration_sec if end is None else end
        if step <= 0.0 or stop < start:
            return []
        k = max(0, math.ceil((start - origin) / step - 1e-9))
        out: list[float] = []
        while True:
            t = origin + k * step
            if t > stop + 1e-9:
                break
            out.append(round(t, 4))
            k += 1
        return out

    def beat_times(self, start: float = 0.0, end: float | None = None) -> list[float]:
        """Beat times within [start, end] (end defaults to the track duration)."""
        return self._grid(self.first_beat_sec, self.beat_period_sec, start, end)

    def downbeat_times(self, start: float = 0.0, end: float | None = None) -> list[float]:
        """Bar start times within [start, end]."""
        bar = self.beat_period_sec * _BEATS_PER_BAR
        return self._grid(self.first_downbeat_sec, bar, start, end)

    def nearest_beat(self, t: float) -> float:
        """Snap a time to the closest grid beat (never before the first beat)."""
        if self.beat_period_sec <= 0.0:
            return t
        k = max(0, round((t - self.first_beat_sec) / self.beat_period_sec))
        return round(self.first_beat_sec + k * self.beat_period_sec, 4)


@dataclass(frozen=True)
class MusicSection:
    """Bar-aligned section of a track with coarse energy descriptors."""

    start_sec: float
    end_sec: float
    energy_db: float
    low_band_ratio: float
    label: str  # intro, main, breakdown, buildup, drop, outro
    lift_db: float = 0.0  # level change versus the previous section (drops: bigger = harder hit)


def _to_mono_22k(samples: np.ndarray, sr: int) -> FloatArray:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != _SR and sr > 0 and len(x) > 0:
        g = math.gcd(int(sr), _SR)
        x = np.asarray(resample_poly(x, _SR // g, int(sr) // g), dtype=np.float64)
    return x


def _low_band_frames(x: FloatArray) -> FloatArray:
    """Low-band (<200 Hz) STFT magnitude per frame, computed in chunks."""
    n_frames = (len(x) - _WIN) // _HOP + 1 if len(x) >= _WIN else 0
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float64)
    window = np.hanning(_WIN)
    n_bins = max(2, int(_LOW_HZ * _WIN / _SR) + 1)
    out = np.zeros(n_frames, dtype=np.float64)
    chunk = 2048
    offsets = np.arange(_WIN)
    for lo in range(0, n_frames, chunk):
        hi = min(n_frames, lo + chunk)
        idx = (np.arange(lo, hi) * _HOP)[:, None] + offsets[None, :]
        spec = np.fft.rfft(x[idx] * window, axis=1)[:, :n_bins]
        out[lo:hi] = np.abs(spec).sum(axis=1)
    return out


def _onset_envelope(x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return (flux envelope, onset-aligned frame times, low-band magnitude)."""
    mag = _low_band_frames(x)
    if len(mag) < 2:
        zero = np.zeros(0, dtype=np.float64)
        return zero, zero, zero
    # Scale to the track's own loud level first: log1p then stays near-linear, so an onset's
    # flux is symmetric about the window centre whatever the absolute level or bass bed.
    ref = float(np.percentile(mag, 95.0))
    comp = np.log1p(mag / ref) if ref > _EPS else np.zeros_like(mag)
    env = np.maximum(0.0, np.diff(comp, prepend=comp[0]))
    times = (np.arange(len(mag)) * _HOP + _WIN / 2.0) / _SR
    return env, times, mag


def _coarse_bpm(env: FloatArray, bpm_min: float, bpm_max: float) -> float | None:
    frame_sec = _HOP / _SR
    centred = env - env.mean()
    n = len(centred)
    lag_lo = max(1, round(60.0 / bpm_max / frame_sec))
    lag_hi = min(n - 1, round(60.0 / bpm_min / frame_sec))
    if lag_hi <= lag_lo:
        return None
    size = 1 << math.ceil(math.log2(2 * n))
    spec = np.fft.rfft(centred, size)
    acf = np.fft.irfft(spec * np.conj(spec), size)[: lag_hi + 1]
    if acf[0] <= _EPS:
        return None
    best = lag_lo + int(np.argmax(acf[lag_lo : lag_hi + 1]))
    return 60.0 / (best * frame_sec)


def _phasor(env: FloatArray, times: FloatArray, bpm: float) -> complex:
    return complex(np.sum(env * np.exp(2j * np.pi * times * (bpm / 60.0))))


def _fine_bpm(env: FloatArray, times: FloatArray, coarse: float) -> float:
    cands = np.arange(max(20.0, coarse - 3.0), coarse + 3.0 + 1e-9, 0.01)
    scores = [abs(_phasor(env, times, float(b))) for b in cands]
    return float(cands[int(np.argmax(scores))])


def _harmonic_bpm(env: FloatArray, times: FloatArray, coarse: float, bpm_max: float) -> float:
    """The slowest of ``coarse`` and its 2x / 3x multiples that the onsets really follow.

    The autocorrelation of a steady beat peaks equally at every multiple of the beat period,
    so the coarse estimate may be half or a third of the tempo.  There the phasor of evenly
    accented beats cancels to nothing, which is how the right multiple is told apart.
    """
    multiples = [coarse * m for m in (1.0, 2.0, 3.0) if coarse * m <= bpm_max + 3.0]
    tried = [_fine_bpm(env, times, bpm) for bpm in multiples]
    found = [(abs(_phasor(env, times, bpm)), bpm) for bpm in tried]
    best = max(score for score, _bpm in found)
    return next(bpm for score, bpm in found if score >= 0.8 * best)


def _beat_energy(
    env: FloatArray, times: FloatArray, first_beat: float, period: float, n_beats: int
) -> FloatArray:
    """Onset energy within an eighth of a beat of each of the first ``n_beats`` grid beats."""
    if n_beats <= 0 or period <= 0.0:
        return np.zeros(0, dtype=np.float64)
    pos = (times - first_beat) / period
    k = np.round(pos).astype(np.int64)
    near = (np.abs(pos - k) < 0.125) & (k >= 0) & (k < n_beats)
    return np.bincount(k[near], weights=env[near], minlength=n_beats).astype(np.float64)


def _beat_share(energy: FloatArray) -> float:
    """Share of grid beats that carry an onset (a tenth of the strongest beat's, or more).

    Phase concentration alone cannot tell a beat from a few stray hits: three thuds a minute
    are perfectly "in phase" with some tempo.  A real beat is there on most of its grid.
    The strongest beat is the yardstick on purpose: the envelope is already compressed, so
    one loud crash does not hide the kicks, while a softer yardstick (a percentile) lets the
    noise floor of a beatless track count as beats (37 of 280 such tracks passed with it).
    """
    top = float(energy.max()) if len(energy) else 0.0
    return float(np.mean(energy >= 0.1 * top)) if top > _EPS else 0.0


def _phase_of(env: FloatArray, times: FloatArray, bpm: float) -> float:
    """Time of a beat within the first period, from the onsets."""
    period = 60.0 / bpm
    first = (float(np.angle(_phasor(env, times, bpm))) / (2.0 * math.pi) * period) % period
    return 0.0 if period - first < 0.015 else first  # a beat at t=0 must not wrap a period


def _resolve_third(env: FloatArray, times: FloatArray, bpm: float, duration: float) -> float:
    """A third of ``bpm`` when only every third grid beat carries an onset.

    A pulse slower than the search range is otherwise read at three times its tempo, and
    two cuts out of three would land where nothing is heard.
    """
    period = 60.0 / bpm
    first = _phase_of(env, times, bpm)
    energy = _beat_energy(env, times, first, period, int((duration - first) / period))
    total = float(energy.sum())
    if len(energy) < 12 or total <= _EPS:
        return bpm
    by_third = [float(energy[r::3].sum()) for r in range(3)]
    return bpm / 3.0 if max(by_third) >= 0.9 * total else bpm


def _offbeat_ratio(env: FloatArray, times: FloatArray, bpm: float) -> float:
    """Onset energy half-way between beats, relative to the energy on the beats."""
    z = _phasor(env, times, bpm)
    pos = (times * (bpm / 60.0) - float(np.angle(z)) / (2.0 * math.pi)) % 1.0
    on = float(env[(pos < 0.125) | (pos > 0.875)].sum())
    off = float(env[np.abs(pos - 0.5) < 0.125].sum())
    return off / on if on > _EPS else 0.0


def _resolve_octave(env: FloatArray, times: FloatArray, bpm: float) -> float:
    """Prefer a tempo in 90..180, but only when the octave-related tempo has its own evidence.

    Beats alone score identically at twice their tempo, so doubling additionally needs real
    onsets on the off-beats; otherwise a clean 75 BPM track would be reported as 150.
    """
    score = abs(_phasor(env, times, bpm))
    if bpm < 90.0 and bpm * 2.0 <= 180.0:
        alt = bpm * 2.0
        if abs(_phasor(env, times, alt)) >= 0.8 * score and (
            _offbeat_ratio(env, times, bpm) >= _OFFBEAT_MIN
        ):
            return _fine_bpm(env, times, alt)
    elif bpm > 180.0 and bpm / 2.0 >= 90.0:
        alt = bpm / 2.0
        if abs(_phasor(env, times, alt)) >= 0.8 * score:
            return alt
    return bpm


def _snap_bpm(bpm: float) -> float:
    snapped = round(bpm / 0.05) * 0.05
    return round(snapped, 2) if abs(snapped - bpm) <= 0.02 else round(bpm, 2)


def _structural_phase(x: FloatArray, first_beat: float, period: float) -> int | None:
    """Bar phase (0..3) from where the track's energy jumps: sections change on bar lines.

    Per-beat level steps are squared so the few big structural jumps (bass entering, a drop)
    outvote the small beat-to-beat wobble.  Returns None when no phase clearly wins.
    """
    n_beats = int((len(x) / float(_SR) - first_beat) / period)
    if n_beats < _BEATS_PER_BAR * 8:
        return None
    level = np.zeros(n_beats, dtype=np.float64)
    for k in range(n_beats):
        lo = int((first_beat + k * period) * _SR)
        seg = x[lo : int((first_beat + (k + 1) * period) * _SR)]
        level[k] = 10.0 * math.log10(float(np.mean(seg * seg)) + 1e-10) if len(seg) else -100.0
    step = np.abs(np.diff(level, prepend=level[0]))
    excess = np.maximum(0.0, step - float(np.median(step))) ** 2
    scores = [float(excess[p::_BEATS_PER_BAR].sum()) for p in range(_BEATS_PER_BAR)]
    order = np.argsort(scores)[::-1]
    best, second = scores[int(order[0])], scores[int(order[1])]
    if best <= _EPS or best < 1.6 * second:
        return None
    return int(order[0])


def _pick_downbeat(
    mag: FloatArray,
    times: FloatArray,
    first_beat: float,
    period: float,
    duration: float,
    x: FloatArray | None = None,
) -> float:
    if x is not None:
        phase = _structural_phase(x, first_beat, period)
        if phase is not None:
            return first_beat + phase * period
    n_beats = int(max(0.0, duration - first_beat) / period) + 1
    beat_t = first_beat + np.arange(n_beats) * period
    half = max(1, round(0.03 * _SR / _HOP))
    centre = np.searchsorted(times, beat_t)
    strength = np.zeros(n_beats, dtype=np.float64)
    for i, c in enumerate(centre):
        lo, hi = max(0, int(c) - half), min(len(mag), int(c) + 3 * half + 1)
        if hi > lo:
            strength[i] = float(mag[lo:hi].max())
    sums = [float(strength[p::_BEATS_PER_BAR].mean()) if n_beats > p else 0.0
            for p in range(_BEATS_PER_BAR)]
    return first_beat + int(np.argmax(sums)) * period


def estimate_beat_grid(
    samples: np.ndarray, sr: int, bpm_min: float = 50.0, bpm_max: float = 180.0
) -> BeatGrid:
    """Estimate a uniform beat grid (refined BPM, beat phase, downbeat phase)."""
    duration = len(samples) / float(sr) if sr > 0 else 0.0
    fallback_bpm = 120.0
    empty = BeatGrid(fallback_bpm, 60.0 / fallback_bpm, 0.0, 0.0, 0.0, duration)
    if sr <= 0 or len(samples) == 0:
        return empty
    mono = _to_mono_22k(samples, sr)
    env, times, mag = _onset_envelope(mono)
    total = float(env.sum()) if len(env) else 0.0
    if total <= _EPS:
        return empty
    coarse = _coarse_bpm(env, bpm_min, bpm_max)
    if coarse is None:
        return empty
    bpm = _resolve_octave(env, times, _harmonic_bpm(env, times, coarse, bpm_max))
    bpm = _snap_bpm(_resolve_third(env, times, bpm, duration))
    if bpm < bpm_min - 1.0:
        return empty  # a pulse this slow is no beat to cut on; callers fall back to no grid
    period = 60.0 / bpm
    z = _phasor(env, times, bpm)
    first_beat = _phase_of(env, times, bpm)
    downbeat = _pick_downbeat(mag, times, first_beat, period, duration, mono)
    n_beats = int((duration - first_beat) / period)
    share = _beat_share(_beat_energy(env, times, first_beat, period, n_beats))
    return BeatGrid(
        bpm=bpm,
        beat_period_sec=period,
        first_beat_sec=round(first_beat, 4),
        first_downbeat_sec=round(downbeat, 4),
        confidence=float(max(0.0, min(1.0, abs(z) / total * share))),
        duration_sec=round(duration, 3),
    )


def _block_stats(x: FloatArray, lo: int, hi: int) -> tuple[float, float]:
    """Return (RMS dBFS, low-band RMS) for samples[lo:hi]."""
    seg = x[lo:hi]
    if len(seg) == 0:
        return -120.0, 0.0
    rms = float(np.sqrt(np.mean(seg * seg)))
    spec = np.abs(np.fft.rfft(seg))
    cut = max(1, int(_LOW_HZ * len(seg) / _SR))
    low = float(np.sqrt(np.sum(spec[:cut] ** 2))) / len(seg)
    return 20.0 * math.log10(max(rms, 1e-6)), low


def _label_sections(raw: list[tuple[float, float, float, float]]) -> list[MusicSection]:
    """Label merged blocks relative to the track's full level (its loudest sustained section)."""
    sustained = [r for r in raw if r[1] - r[0] >= 8.0] or raw
    full_db = max(r[2] for r in sustained)
    out: list[MusicSection] = []
    last = len(raw) - 1
    for i, (start, end, db, low) in enumerate(raw):
        prev = out[-1] if out else None
        rel = db - full_db
        lift = db - prev.energy_db if prev is not None else 0.0
        label = "main"
        if i == 0 and last > 0 and rel <= -3.0:
            label = "intro"
        elif i == last and i > 0 and rel <= -3.0:
            label = "outro"  # a quiet tail is the ending, not a breakdown
        elif rel <= -5.0 and low < 0.4:
            # Quiet and bass-light: a breakdown, or the build-up climbing back out of one.
            climbing = prev is not None and prev.label in {"breakdown", "buildup"} and lift >= 2.5
            label = "buildup" if climbing else "breakdown"
        elif prev is not None and lift >= 5.0 and low >= 0.6 and rel > -3.0:
            label = "drop"  # energy and bass arrive together
        out.append(
            MusicSection(
                round(start, 3), round(end, 3), round(db, 2), round(low, 3), label, round(lift, 2)
            )
        )
    return out


def detect_sections(
    samples: np.ndarray, sr: int, grid: BeatGrid, bars_per_block: int = 4
) -> list[MusicSection]:
    """Split a track into bar-aligned sections and label them by energy and bass content."""
    x = _to_mono_22k(samples, sr)
    duration = len(x) / float(_SR)
    block = grid.beat_period_sec * _BEATS_PER_BAR * max(1, bars_per_block)
    if duration <= 0.0 or block <= 0.0:
        return []
    edges: list[float] = []
    t = grid.first_downbeat_sec
    while t < duration - 0.25 * block:
        edges.append(t)
        t += block
    if not edges:
        edges = [0.0]
    elif edges[0] > 0.25 * block:
        edges.insert(0, 0.0)
    else:
        edges[0] = 0.0
    edges.append(duration)
    stats = [
        (a, b, *_block_stats(x, int(a * _SR), int(b * _SR)))
        for a, b in itertools.pairwise(edges)
    ]
    max_low = max(s[3] for s in stats) or 1.0
    merged: list[tuple[float, float, float, float]] = []
    for a, b, db, low in stats:
        ratio = min(1.0, low / max(max_low, _EPS))
        if merged and abs(merged[-1][2] - db) < 3.0 and abs(merged[-1][3] - ratio) < 0.25:
            p = merged[-1]
            w0, w1 = p[1] - p[0], b - a
            merged[-1] = (p[0], b, (p[2] * w0 + db * w1) / (w0 + w1),
                          (p[3] * w0 + ratio * w1) / (w0 + w1))
        else:
            merged.append((a, b, db, ratio))
    return _label_sections(merged)


def find_drops(sections: list[MusicSection]) -> list[float]:
    """Start times of sections labelled as drops, hardest-hitting first."""
    drops = sorted((s for s in sections if s.label == "drop"), key=lambda s: -s.lift_db)
    return [s.start_sec for s in drops]


@dataclass(frozen=True)
class DropPoint:
    """A drop located to the beat: where the music's level steps up hardest."""

    time_sec: float
    beat_index: int  # beats after grid.first_beat_sec
    lift_db: float


@dataclass(frozen=True)
class GridBlock:
    """How well the audible beat inside one stretch of the track sits on the global grid."""

    start_sec: float
    end_sec: float
    phase_err_ms: float  # local beat phase minus the grid's, wrapped to half a beat
    coherence: float  # 0 = no audible beat here, 1 = every onset on one phase


def beat_phase(samples: np.ndarray, sr: int, bpm: float) -> tuple[float, float]:
    """(time of a beat within the first period, coherence 0..1) measured from the audio."""
    if sr <= 0 or len(samples) == 0 or bpm <= 0.0:
        return 0.0, 0.0
    env, times, _mag = _onset_envelope(_to_mono_22k(samples, sr))
    total = float(env.sum()) if len(env) else 0.0
    if total <= _EPS:
        return 0.0, 0.0
    period = 60.0 / bpm
    z = _phasor(env, times, bpm)
    phase = (float(np.angle(z)) / (2.0 * math.pi) * period) % period
    return phase, float(max(0.0, min(1.0, abs(z) / total)))


def grid_blocks(
    samples: np.ndarray, sr: int, grid: BeatGrid, bars_per_block: int = 4
) -> list[GridBlock]:
    """Local beat phase and coherence per block of bars, measured against the global grid."""
    period = grid.beat_period_sec
    if sr <= 0 or len(samples) == 0 or period <= 0.0:
        return []
    env, times, _mag = _onset_envelope(_to_mono_22k(samples, sr))
    if len(env) == 0:
        return []
    step = period * _BEATS_PER_BAR * max(1, bars_per_block)
    start = grid.first_downbeat_sec % step
    edges = [0.0] if start > period else []
    t = start
    while t < grid.duration_sec - period:
        edges.append(t)
        t += step
    out: list[GridBlock] = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else grid.duration_sec
        mask = (times >= lo) & (times < hi)
        total = float(env[mask].sum())
        if hi - lo < 4.0 * period or total <= _EPS:
            out.append(GridBlock(round(lo, 4), round(hi, 4), 0.0, 0.0))
            continue
        z = _phasor(env[mask], times[mask], grid.bpm)
        local = float(np.angle(z)) / (2.0 * math.pi) * period
        err = (local - grid.first_beat_sec + period / 2.0) % period - period / 2.0
        # Count the beats of this block on its own best phase, so a block that sits a little
        # off the global grid is still judged by whether its beat is there at all.
        origin = grid.first_beat_sec + err
        k_lo = math.ceil((lo - origin) / period - 1e-9)
        n_here = math.ceil((hi - origin) / period - 1e-9) - k_lo
        share = _beat_share(
            _beat_energy(env[mask], times[mask], origin + k_lo * period, period, n_here)
        )
        coherence = abs(z) / total * share
        out.append(
            GridBlock(round(lo, 4), round(hi, 4), round(err * 1000.0, 2), round(coherence, 4))
        )
    return out


def _level_db(x: FloatArray, lo_sec: float, hi_sec: float) -> tuple[float, float]:
    """(broadband dB, low-band dB) of the audio between two times."""
    lo = max(0, round(lo_sec * _SR))
    hi = min(len(x), round(hi_sec * _SR))
    if hi - lo < 64:
        return -120.0, -120.0
    rms_db, low = _block_stats(x, lo, hi)
    return rms_db, 20.0 * math.log10(max(low, 1e-6))


def refine_drops(
    samples: np.ndarray,
    sr: int,
    grid: BeatGrid,
    drops: list[float],
    search_beats: int = 16,
    min_lift_db: float = 6.0,
) -> list[DropPoint]:
    """Move each coarse drop to the beat where the level steps up hardest; hardest first."""
    period = grid.beat_period_sec
    if sr <= 0 or len(samples) == 0 or period <= 0.0:
        return []
    x = _to_mono_22k(samples, sr)
    last_beat = int((grid.duration_sec - grid.first_beat_sec) / period) - 2
    found: list[DropPoint] = []
    for coarse in drops:
        centre = round((coarse - grid.first_beat_sec) / period)
        best: DropPoint | None = None
        for k in range(max(2, centre - search_beats), min(last_beat, centre + search_beats) + 1):
            t = grid.first_beat_sec + k * period
            # A kick's attack starts a little before the grid's beat. The windows meet just
            # ahead of the beat, so that attack counts as "after" and not as "before";
            # otherwise the first loud beat reads quieter than the beat before it.
            edge = t - min(0.06, 0.15 * period)
            before = _level_db(x, edge - 2.0 * period, edge)
            after = _level_db(x, edge, edge + 2.0 * period)
            lift = max(after[0] - before[0], after[1] - before[1])
            if best is None or lift > best.lift_db:
                best = DropPoint(round(t, 4), k, round(lift, 2))
        if best is not None and best.lift_db >= min_lift_db:
            found.append(best)
    found.sort(key=lambda d: -d.lift_db)
    kept: list[DropPoint] = []
    for drop in found:
        if all(abs(drop.beat_index - other.beat_index) > 4 for other in kept):
            kept.append(drop)
    return kept
