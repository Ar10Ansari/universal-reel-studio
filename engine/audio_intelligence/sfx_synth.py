"""Designed sound effects, synthesised from nothing: whooshes, impacts, sub drops, risers, ticks.

No samples exist and none are downloaded.  Every sound is built the way a sound designer layers
one: a transient, a body, air on top, a little saturation, and a short stereo room.  Moving sounds
are noise shaped in time and frequency (resonances that travel, a comb that closes and opens like
a real pass-by, pitch that falls as the source goes past, level that crosses the stereo picture).

Three facts hold for every sound and the cue sheet relies on them:

* ``peak_sec`` is where the sound must sit on the picture event: the top of a swell, the attack of
  a hit, the last full-level moment of a riser before it stops.  The catalogue states it and the
  file is aligned to it, so a cue sheet can be written without opening a single WAV.
* Every file has the same true peak (``FILE_PEAK_DB``), so a cue's gain follows from the wanted
  level alone.
* Only sounds marked ``low_end`` hold energy below about 200 Hz.  Quality control finds the music's
  beat down there, so those may be used on grid beats only and all others anywhere.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt, sosfiltfilt

FloatArray = NDArray[np.float64]
Mask = Callable[[FloatArray, FloatArray], FloatArray]

SFX_VERSION = 1  # raise it whenever a sound changes: the pack is then written again
SR = 48000
FILE_PEAK_DB = -3.0  # true peak of every file in the pack
RISER_LENGTHS = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0)
RISER_STOP_SEC = 0.025  # a riser is silent this long after its peak

_WIN = 1024
_HOP = 256
_EPS = 1e-12
_CLEAR_HZ = 235.0  # high-pass of every sound that must stay out of the bass


@dataclass(frozen=True)
class SoundSpec:
    """What a sound in the pack is, known before the file exists."""

    name: str
    kind: str  # the family: whoosh_short, impact, riser, ...
    length_sec: float
    peak_sec: float
    movement: str = "centre"  # lr, rl, centre, cw, ccw
    low_end: bool = False  # holds bass: only for moments that sit on a beat
    percussive: bool = False  # the event is the attack, not the top of a swell


@dataclass(frozen=True)
class DesignedSound:
    """One WAV of the pack (stereo, 48 kHz) and what the mixer needs to know about it."""

    name: str
    path: Path
    kind: str
    peak_sec: float
    length_sec: float
    movement: str
    low_end: bool
    peak_db: float  # true peak, dBTP
    rms_db: float  # loudest 50 ms, both channels
    phone_db: float  # the same above 300 Hz, about what a phone speaker plays


def _catalogue() -> dict[str, SoundSpec]:
    specs: list[SoundSpec] = []

    def add(kind: str, variants: str, length: float, peak: float, move: str = "centre",
            low_end: bool = False, percussive: bool = False) -> None:  # fmt: skip
        side = "" if move == "centre" else f"_{move}"
        for v in variants:
            name = f"{kind}{side}_{v}"
            specs.append(SoundSpec(name, kind, length, peak, move, low_end, percussive))

    for move in ("lr", "rl", "centre"):
        add("whoosh_short", "abc", 0.62, 0.24, move)
        add("whoosh_long", "abc", 1.20, 0.52, move)
    add("whoosh_push", "abc", 0.62, 0.36)
    add("whoosh_pull", "abc", 0.68, 0.12)
    for move in ("cw", "ccw"):
        add("whoosh_spin", "ab", 0.80, 0.38, move)
    add("flash", "ab", 0.55, 0.05)
    add("shake", "ab", 0.50, 0.03, percussive=True)
    add("impact", "abc", 1.50, 0.012, low_end=True, percussive=True)
    add("hit", "abcd", 0.45, 0.010, percussive=True)
    add("sub_drop", "ab", 1.45, 0.012, low_end=True, percussive=True)
    for sec in RISER_LENGTHS:
        for v in "ab":
            name = f"riser_{round(sec * 1000)}_{v}"
            specs.append(SoundSpec(name, "riser", sec, sec - RISER_STOP_SEC))
    add("reverse_swell_short", "ab", 0.80, 0.72)
    add("reverse_swell_long", "ab", 1.50, 1.40)
    add("tick", "abcd", 0.16, 0.006, percussive=True)
    add("text_hit", "abc", 0.55, 0.080, percussive=True)
    add("camera_shutter", "ab", 0.32, 0.008, percussive=True)
    add("air", "ab", 6.0, 0.5)
    return {s.name: s for s in specs}


# --- building blocks -------------------------------------------------------------------------


def _db(value: float) -> float:
    return float(10.0 ** (value / 20.0))


def _times(n: int) -> FloatArray:
    return np.arange(n, dtype=np.float64) / SR


def _filter(
    x: FloatArray, kind: str, hz: float | tuple[float, float], order: int = 4
) -> FloatArray:
    sos = butter(order, hz, btype=kind, fs=SR, output="sos")
    return np.asarray(sosfilt(sos, x, axis=0), dtype=np.float64)


def _bump(f: FloatArray, centre: FloatArray | float, octaves: float) -> FloatArray:
    """A smooth band around ``centre`` that is ``octaves`` wide (one sigma), in log frequency."""
    return np.exp(-0.5 * (np.log2(np.maximum(f, 20.0) / centre) / octaves) ** 2)


def _frames(n: int) -> int:
    return n // _HOP + 5


def _gains(n: int, mask: Mask) -> FloatArray:
    """``mask`` worked out on the time-frequency grid of ``_noise``."""
    # Frame 2 is centred on sample 0, so the first samples are already fully overlapped.
    centre = ((np.arange(_frames(n)) - 2) * _HOP / SR)[:, None]
    return mask(centre, np.fft.rfftfreq(_WIN, 1.0 / SR)[None, :])


def _noise(rng: np.random.Generator, n: int, gains: FloatArray) -> FloatArray:
    """White noise whose spectrum follows ``gains`` through time (overlap-add)."""
    frames = _frames(n)
    window = np.sqrt(np.hanning(_WIN + 1)[:-1])
    white = rng.standard_normal(frames * _HOP + _WIN)
    index = np.arange(frames)[:, None] * _HOP + np.arange(_WIN)[None, :]
    spec = np.fft.rfft(white[index] * window, axis=1) * gains
    grains = np.fft.irfft(spec, _WIN, axis=1) * window
    out = np.zeros(frames * _HOP + _WIN)
    for k in range(frames):
        out[k * _HOP : k * _HOP + _WIN] += grains[k]
    start = 2 * _HOP + _WIN // 2
    return np.asarray(out[start : start + n] / 2.0)


def _shaped_noise(rng: np.random.Generator, n: int, mask: Mask) -> FloatArray:
    """Mono noise that follows ``mask(t, f)``."""
    return _noise(rng, n, _gains(n, mask))


def _widen(rng: np.random.Generator, n: int, gains: FloatArray, width: float) -> FloatArray:
    """Stereo noise: a common middle plus ``width`` (0..1) of independent sides."""
    middle = _noise(rng, n, gains) * np.sqrt(1.0 - 0.5 * width)
    sides = [_noise(rng, n, gains) * np.sqrt(0.5 * width) for _ in range(2)]
    return np.stack([middle + sides[0], middle + sides[1]], axis=1)


def _wide_noise(rng: np.random.Generator, n: int, mask: Mask, width: float) -> FloatArray:
    """Stereo noise that follows ``mask(t, f)``."""
    return _widen(rng, n, _gains(n, mask), width)


def _smooth(x: FloatArray, sec: float) -> FloatArray:
    """Gaussian-like smoothing with a spread of ``sec``, at a cost that does not grow with it."""
    size = max(1, round(2.0 * sec * SR))  # three boxes this wide have about that spread
    for _ in range(3):
        x = uniform_filter1d(x, size, mode="nearest")
    return x


def _drift(rng: np.random.Generator, n: int, sec: float) -> FloatArray:
    """Slow random movement around 0 with a spread of 1."""
    knots = rng.standard_normal(int(n / SR / sec) + 4)
    raw = np.interp(np.arange(n) / SR / sec, np.arange(len(knots)), knots)
    return _smooth(np.asarray(raw), sec * 0.4)


def _drive(x: FloatArray, amount: float) -> FloatArray:
    """Soft saturation that thickens the sound; ``amount`` 1 is gentle, 4 is dirty."""
    top = float(np.max(np.abs(x))) + _EPS
    y = np.tanh(amount * (x / top) + 0.08 * amount) - np.tanh(0.08 * amount)
    return np.asarray(y / (np.max(np.abs(y)) + _EPS), dtype=np.float64)


def _unit(x: FloatArray) -> FloatArray:
    return x / (float(np.max(np.abs(x))) + _EPS)


def _pan(x: FloatArray, where: FloatArray) -> FloatArray:
    """Move a stereo sound along ``where`` (-1 left .. +1 right), as two ears hear it.

    Constant power, plus the far ear hearing it up to 0.35 ms later and a little duller.
    """
    n = len(x)
    angle = (np.clip(where, -1.0, 1.0) + 1.0) * np.pi / 4.0
    dull = np.asarray(
        sosfiltfilt(butter(1, 2500.0, btype="low", fs=SR, output="sos"), x, axis=0),
        dtype=np.float64,
    )
    out = np.empty_like(x)
    for ch, (gain, away) in enumerate(((np.cos(angle), where), (np.sin(angle), -where))):
        far = np.clip(away, 0.0, 1.0)
        tone = x[:, ch] * (1.0 - 0.45 * far) + dull[:, ch] * 0.45 * far
        late = np.arange(n) - far * 0.00035 * SR
        out[:, ch] = np.interp(late, np.arange(n), tone) * gain * np.sqrt(2.0)
    return out


def _room(rng: np.random.Generator, x: FloatArray, decay_sec: float, wet: float) -> FloatArray:
    """A short synthetic stereo room: a few early reflections, then a tail that darkens."""
    n = int(decay_sec * 1.1 * SR)

    def mask(t: FloatArray, f: FloatArray) -> FloatArray:
        life = decay_sec / (1.0 + f / 5200.0)  # the top dies first, as air and walls make it
        return np.asarray(
            np.exp(-6.9 * np.maximum(t, 0.0) / life) * (f > 180.0) / (1.0 + (f / 9000.0) ** 2),
            dtype=np.float64,
        )

    tail = _wide_noise(rng, n, mask, 1.0)
    ramp = np.clip((_times(n) - 0.006) / 0.012, 0.0, 1.0)[:, None]
    tail = tail * ramp
    tail /= np.sqrt(np.sum(tail**2) / 2.0) + _EPS
    for _ in range(7):
        at = int(rng.uniform(0.004, 0.036) * SR)
        if at < n:
            tail[at, int(rng.integers(0, 2))] += rng.choice((-1.0, 1.0)) * rng.uniform(0.12, 0.3)
    padded = np.concatenate([x, np.zeros((n, 2))])
    wet_part = np.stack([fftconvolve(padded[:, c], tail[:, c])[: len(x)] for c in (0, 1)], axis=1)
    return x + wet * wet_part


def _ride(x: FloatArray, level: FloatArray, sigma_sec: float = 0.010) -> FloatArray:
    """Make the sound's loudness follow ``level`` exactly, keeping its fast random detail."""
    power = _smooth(np.mean(x**2, axis=1), sigma_sec)
    return np.asarray(x * (level / np.sqrt(power + 1e-10))[:, None], dtype=np.float64)


def _pass_by(t: FloatArray, before: float, after: float, steep: float = 1.1) -> FloatArray:
    """Loudness of something that goes past at t = 0 (inverse distance, two different sides)."""
    width = np.where(t < 0.0, before, after)
    return np.asarray((1.0 + (t / width) ** 2) ** (-steep), dtype=np.float64)


def _burst(t: FloatArray, attack: float, decay: float) -> FloatArray:
    """Percussive envelope that starts at t = 0."""
    rise = np.clip(t / attack, 0.0, 1.0)
    return np.asarray(np.where(t < 0.0, 0.0, rise * np.exp(-np.maximum(t, 0.0) / decay)))


def _falling_tone(t: FloatArray, start: float, end: float, fall: float) -> tuple[FloatArray, ...]:
    """(phase, frequency) of a tone that drops from ``start`` to ``end`` Hz from t = 0."""
    freq = end + (start - end) * np.exp(-np.maximum(t, 0.0) / fall)
    phase = 2.0 * np.pi * np.cumsum(np.where(t < 0.0, 0.0, freq)) / SR
    return phase, freq


# --- the sounds ------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Air:
    """How one kind of whoosh is shaped around its peak (times in seconds)."""

    before: float
    after: float
    body_hz: float
    air_hz: float
    glide_in: float  # octaves the resonances travel up to the peak (+ = rising)
    glide_out: float  # octaves they travel after it (- = falling, as after a pass-by)
    glide_sec: float
    comb: float = 0.5
    width: float = 0.5
    wet: float = 0.16
    decay_sec: float = 0.35


_WHOOSHES: dict[str, _Air] = {
    "whoosh_short": _Air(0.050, 0.060, 430.0, 3600.0, 0.55, -0.75, 0.070),
    "whoosh_long": _Air(0.115, 0.125, 340.0, 2900.0, 0.65, -0.85, 0.150, decay_sec=0.5),
    "whoosh_push": _Air(0.110, 0.036, 380.0, 3900.0, 1.50, -0.25, 0.150, 0.35, 0.8),
    "whoosh_pull": _Air(0.032, 0.105, 520.0, 3300.0, 0.20, -1.40, 0.140, 0.35, 0.8),
    "whoosh_spin": _Air(0.110, 0.090, 400.0, 3000.0, 0.60, -0.70, 0.110, 0.7),
    "flash": _Air(0.011, 0.055, 900.0, 6500.0, 0.10, -0.35, 0.120, 0.2, 1.0, 0.24, 0.5),
}


def _whoosh(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """Air rushing past: a body and an air layer, moving resonances and a closing comb."""
    kind = _WHOOSHES[spec.kind]
    n = round(spec.length_sec * SR)
    t = _times(n) - spec.peak_sec
    tune = 2.0 ** rng.uniform(-0.16, 0.16)
    ratios = np.array([1.0, 1.9, 3.1, 4.9]) * 2.0 ** rng.uniform(-0.12, 0.12, 4)
    heights = np.array([1.0, 0.8, 0.6, 0.42]) * rng.uniform(0.75, 1.25, 4)
    ground = rng.uniform(0.00045, 0.00065)  # shortest path difference of the reflection, seconds
    waver = _drift(rng, n, 0.03) * 0.05

    def travel(at: FloatArray) -> FloatArray:
        """Octaves the pitch sits away from its value at the peak."""
        s = np.tanh(at / kind.glide_sec)
        return np.where(at < 0.0, kind.glide_in * s, kind.glide_out * s)

    def mask(tt: FloatArray, f: FloatArray) -> FloatArray:
        at = tt - spec.peak_sec
        shift = 2.0 ** (travel(at) + np.interp(tt, _times(n), waver))
        near = _pass_by(at, kind.before * 1.5, kind.after * 1.5, 1.0)
        body = _bump(f, kind.body_hz * tune * shift, 0.75)
        air = _bump(f, kind.air_hz * tune * shift, 0.95) * 0.34 * near
        top = _bump(f, 9500.0, 0.55) * 0.12 * near**1.6
        tones = sum(
            h * _bump(f, kind.body_hz * 1.35 * tune * r * shift, 0.085)
            for r, h in zip(ratios, heights, strict=True)
        )
        delay = ground * (1.0 + 2.6 * (1.0 - near))
        comb = 1.0 + kind.comb * np.cos(2.0 * np.pi * f * delay)
        return np.asarray((body + air + top + 1.25 * tones) * comb, dtype=np.float64)

    x = _wide_noise(rng, n, mask, kind.width)
    x = _drive(_ride(x, _pass_by(t, kind.before * 1.2, kind.after * 1.2)), 1.3)
    level = _pass_by(t, kind.before, kind.after)
    if spec.movement in ("cw", "ccw"):  # a turn: the air beats as the picture goes round
        turn = np.sin(2.0 * np.pi * t / 0.23) * (1.0 if spec.movement == "cw" else -1.0)
        level = level * (1.0 - 0.35 * (1.0 - np.cos(2.0 * np.pi * t / 0.115)) / 2.0)
        x = _pan(_ride(x, level), 0.8 * turn)
    else:
        side = {"lr": 1.0, "rl": -1.0}.get(spec.movement, 0.0)
        x = _pan(_ride(x, level), side * 0.9 * np.tanh(t / (0.42 * (kind.before + kind.after))))
    return _room(rng, _unit(x), kind.decay_sec, kind.wet)


def _impact(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """The big one: click, crack, a body that drops, dust in the air and a room."""
    n = round(spec.length_sec * SR)
    t = _times(n) - spec.peak_sec
    flams = (0.0, rng.uniform(0.003, 0.005), rng.uniform(0.008, 0.012))
    clicks = sum(g * _burst(t - at, 0.0002, 0.0014) for at, g in zip(flams, (1, 0.5, 0.35),
                                                                     strict=True))  # fmt: skip
    click = _unit(_filter(rng.standard_normal((n, 2)) * 0.3 + rng.standard_normal((n, 1)),
                          "high", 2400.0, 2) * np.asarray(clicks)[:, None])  # fmt: skip
    crack_hz = rng.uniform(1300.0, 1800.0)
    crack = _wide_noise(rng, n, lambda _t, f: _bump(f, crack_hz, 0.9), 0.35)
    crack = _unit(crack * (_burst(t, 0.0006, 0.016) + 0.22 * _burst(t, 0.001, 0.085))[:, None])
    phase, _ = _falling_tone(t, rng.uniform(165.0, 190.0), rng.uniform(50.0, 57.0), 0.030)
    body = _drive(np.sin(phase) * _burst(t, 0.0025, 0.070), 2.2)[:, None]
    # What a phone plays of the body: its upper harmonics, and a knock of air around them.
    chest = _filter(np.tanh(6.0 * np.sin(phase)), "band", (230.0, 1100.0), 2)
    chest = _unit(chest * _burst(t, 0.0015, 0.070))[:, None]
    knock = _shaped_noise(rng, n, lambda _t, f: _bump(f, 380.0, 0.7))
    knock = _unit(knock * _burst(t, 0.0015, 0.055))[:, None]
    dust_hz = rng.uniform(4200.0, 5600.0)
    dust = _wide_noise(
        rng, n,
        lambda tt, f: _bump(f, dust_hz * 2.0 ** (-0.9 * np.maximum(tt, 0.0)), 0.85), 1.0,
    )  # fmt: skip
    dust = _unit(dust * _burst(t, 0.004, 0.32)[:, None])
    # Saturated apart from the bass: driven together, the bass would swallow everything else.
    upper = _drive(0.7 * click + 1.0 * crack + 0.55 * chest + 0.75 * knock + 0.30 * dust, 1.7)
    return _room(rng, 0.62 * body + 0.78 * upper, 0.85, 0.24)


def _hit(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """Weight for a real hit in the picture: body and room, hardly any click of its own."""
    n = round(spec.length_sec * SR)
    t = _times(n) - spec.peak_sec
    tone = rng.uniform(235.0, 285.0)
    phase, _ = _falling_tone(t, tone * 1.8, tone, 0.012)
    body = _drive(np.sin(phase) * _burst(t, 0.0012, 0.024), 1.6)[:, None]
    wood_hz = rng.uniform(620.0, 860.0)
    wood = _wide_noise(rng, n, lambda _t, f: _bump(f, wood_hz, 0.55), 0.2)
    wood = _unit(wood * _burst(t, 0.0008, 0.018)[:, None])
    snap = _wide_noise(rng, n, lambda _t, f: _bump(f, 3600.0, 0.7), 0.4)
    snap = _unit(snap * _burst(t, 0.0004, 0.007)[:, None])
    return _room(rng, _drive(0.55 * body + 0.8 * wood + 0.6 * snap, 1.2), 0.40, 0.24)


def _shake(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """A jolt: a few uneven knocks with a loose rattle on top."""
    n = round(spec.length_sec * SR)
    t = _times(n) - spec.peak_sec
    out = np.zeros((n, 2))
    at, gain, side = 0.0, 1.0, float(rng.choice((-1.0, 1.0)))
    for _ in range(5):
        hz = rng.uniform(260.0, 420.0)
        knock = _wide_noise(rng, n, lambda _t, f, c=hz: _bump(f, c, 0.45), 0.3)  # type: ignore[misc]
        knock = _unit(knock * _burst(t - at, 0.0015, 0.026)[:, None])
        rattle = _wide_noise(rng, n, lambda _t, f, c=hz: _bump(f, c * 9.0, 0.6), 0.5)  # type: ignore[misc]
        rattle = _unit(rattle * _burst(t - at, 0.0008, 0.012)[:, None])
        out += gain * _pan(knock + 0.5 * rattle, np.full(n, 0.45 * side))
        at += rng.uniform(0.034, 0.056)
        gain *= rng.uniform(0.58, 0.72)
        side = -side
    return _room(rng, _drive(out, 1.5), 0.30, 0.16)


def _sub_drop(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """A sub that falls, with a growl of its harmonics so that a phone speaker plays it too."""
    n = round(spec.length_sec * SR)
    t = _times(n) - spec.peak_sec
    phase, _ = _falling_tone(t, rng.uniform(92.0, 104.0), rng.uniform(35.0, 39.0), 0.21)
    sub = np.sin(phase) * _burst(t, 0.008, 0.28)  # clear before the next beat's kick
    shape = np.tanh(5.0 * (np.sin(phase) + 0.45 * np.sin(2.0 * phase + 0.6)))
    growl = _filter(shape, "band", (270.0, 2400.0), 2) * _burst(t, 0.003, 0.24)
    late = round(rng.uniform(0.0006, 0.0010) * SR)  # tiny offset between the ears: width
    growl_lr = np.stack([growl, np.concatenate([np.zeros(late), growl[:-late]])], axis=1)
    whump = _wide_noise(rng, n, lambda tt, f: _bump(f, 620.0 * 2.0 ** (-3.0 * np.maximum(tt, 0.0)),
                                                    0.8), 0.5)  # fmt: skip
    whump = _unit(whump * _burst(t, 0.002, 0.075)[:, None])
    upper = _drive(0.8 * _unit(growl_lr) + 0.6 * whump, 1.4)
    return _room(rng, 0.70 * _drive(sub[:, None], 1.3) + 0.62 * upper, 0.55, 0.12)


def _riser(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """Tension for any length: noise and a stack of tones that climb, widen and stop dead."""
    n = round(spec.length_sec * SR)
    t = _times(n)
    peak = spec.peak_sec
    low = rng.uniform(420.0, 520.0)
    ratios = np.array([1.0, 1.55, 2.4]) * 2.0 ** rng.uniform(-0.1, 0.1, 3)

    def climb(tt: FloatArray) -> FloatArray:
        return np.clip(tt / peak, 0.0, 1.0) ** 1.5

    def mask(tt: FloatArray, f: FloatArray) -> FloatArray:
        up = climb(tt)
        centre = low * 2.0 ** (2.7 * up)
        tones = sum(_bump(f, centre * r, 0.07) for r in ratios)
        comb = 1.0 + 0.45 * np.cos(2.0 * np.pi * f * 0.0021 * 2.0 ** (-2.6 * up))
        hiss = _bump(f, 8200.0, 0.6) * 0.14 * up
        return np.asarray((_bump(f, centre, 0.8) + tones + hiss) * comb, dtype=np.float64)

    gains = _gains(n, mask)
    narrow, wide = _widen(rng, n, gains, 0.15), _widen(rng, n, gains, 1.0)
    up = climb(t)[:, None]
    noise = narrow * np.sqrt(1.0 - up) + wide * np.sqrt(up)

    tone = np.zeros((n, 2))
    base = rng.uniform(205.0, 235.0)
    freq = base * 2.0 ** (1.6 * climb(t))
    for voice, cents in enumerate((-9.0, -3.0, 4.0, 10.0)):
        phase = 2.0 * np.pi * np.cumsum(freq * 2.0 ** (cents / 1200.0)) / SR
        bright = 900.0 * 2.0 ** (2.2 * climb(t))
        wave = sum(
            np.sin(k * phase + rng.uniform(0.0, 6.28)) / k * np.exp(-((k * freq / bright) ** 2))
            for k in range(1, 9)
        )
        tone[:, voice % 2] += wave
        tone[:, (voice + 1) % 2] += 0.35 * np.asarray(wave)
    speed = 4.0 + 10.0 * climb(t)
    beat = 1.0 - 0.38 * climb(t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * np.cumsum(speed) / SR))
    x = _unit(_ride(noise, np.ones(n), 0.03)) + 0.13 * _unit(tone) * beat[:, None]
    # About -30 dB at the start and an ever steeper climb; then a stop, not a fade.
    level = 10.0 ** (-30.0 * (1.0 - np.clip(t / peak, 0.0, 1.0)) ** 1.15 / 20.0)
    level *= np.clip(t / (0.12 * peak), 0.0, 1.0)
    x = _drive(_ride(x, level, 0.02), 1.5)
    stop = np.clip(1.0 - (t - peak) / (RISER_STOP_SEC * 0.7), 0.0, 1.0)
    return x * (stop**2 * (3.0 - 2.0 * stop))[:, None]


def _reverse_swell(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """A struck cloud of air and metal in a long room, played backwards."""
    n = round(spec.length_sec * SR)
    grow = round(spec.peak_sec * SR)
    decay = spec.peak_sec * 1.15
    tilt = rng.uniform(1700.0, 2300.0)
    cloud = _wide_noise(
        rng, grow,
        lambda tt, f: (_bump(f, tilt, 1.0) + 0.35 * _bump(f, 6800.0, 0.6))
        * np.exp(-5.2 * np.maximum(tt, 0.0) / decay * (1.0 + f / 9000.0)), 0.9,
    )  # fmt: skip
    ring = np.zeros((grow, 2))
    t = _times(grow)
    for _ in range(18):
        hz = rng.uniform(480.0, 3400.0)
        one = np.sin(2.0 * np.pi * hz * t + rng.uniform(0, 6.28)) * np.exp(-5.6 * t / decay)
        ring += one[:, None] * np.array([rng.uniform(0.2, 1.0), rng.uniform(0.2, 1.0)])
    x = (_unit(cloud) + 0.22 * _unit(ring))[::-1]
    level = _db(-26.0) ** (1.0 - np.linspace(0.0, 1.0, grow)) ** 1.05
    x = _ride(x, level * np.clip(np.linspace(0.0, 8.0, grow), 0.0, 1.0), 0.015)
    fall = np.linspace(1.0, 0.0, n - grow) ** 1.6
    last = _wide_noise(rng, n - grow, lambda _t, f: _bump(f, tilt, 1.1), 0.9)
    last = _ride(last, np.ones(n - grow), 0.015) * fall[:, None]
    return _drive(np.concatenate([x, last]), 1.2)


def _tick(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """A soft, dry tick: a fingertip on wood, not a beep."""
    n = round(spec.length_sec * SR)
    t = _times(n) - spec.peak_sec
    x = np.zeros(n)
    for hz, gain, ring in ((520.0, 0.6, 0.011), (1750.0, 1.0, 0.0065), (3300.0, 0.6, 0.004),
                           (5600.0, 0.32, 0.0025)):  # fmt: skip
        tuned = hz * 2.0 ** rng.uniform(-0.14, 0.14)
        x += gain * np.sin(2.0 * np.pi * tuned * t) * _burst(t, 0.0005, ring)
    skin = _shaped_noise(rng, n, lambda _t, f: _bump(f, 2600.0, 0.9)) * _burst(t, 0.0004, 0.0035)
    x = _unit(x) + 0.55 * _unit(skin)
    return _room(rng, np.stack([x, x], axis=1), 0.12, 0.14)


def _text_hit(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """Type landing: a breath of air in, a soft low-mid thump, a small tail."""
    n = round(spec.length_sec * SR)
    t = _times(n) - spec.peak_sec
    rush = _wide_noise(rng, n, lambda tt, f: _bump(f, 2100.0 * 2.0 ** (9.0 * np.minimum(
        tt - spec.peak_sec, 0.0)), 0.8), 0.7)  # fmt: skip
    rush = _unit(_ride(rush, np.where(t < 0.0, np.exp(t / 0.026), np.exp(-t / 0.020)), 0.006))
    tone = rng.uniform(250.0, 290.0)
    phase, _ = _falling_tone(t, tone * 1.7, tone, 0.016)
    thump = _drive(np.sin(phase) * _burst(t, 0.0015, 0.034), 1.6)[:, None]
    felt = _wide_noise(rng, n, lambda _t, f: _bump(f, 900.0, 0.8), 0.4)
    felt = _unit(felt * _burst(t, 0.0008, 0.018)[:, None])
    return _room(rng, 0.40 * rush + 0.58 * thump + 0.70 * felt, 0.42, 0.20)


def _camera_shutter(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """Mirror up, curtain, mirror down: two clusters of small metal clicks and a whirr."""
    n = round(spec.length_sec * SR)
    t = _times(n) - spec.peak_sec
    out = np.zeros((n, 2))
    gap = rng.uniform(0.062, 0.078)
    for at0, loud in ((0.0, 1.0), (gap, 0.72)):
        for k in range(4):
            at = at0 + (0.0 if k == 0 else rng.uniform(0.002, 0.020))
            gain = loud * (1.0 if k == 0 else rng.uniform(0.25, 0.55))
            ring = sum(
                np.sin(2.0 * np.pi * rng.uniform(1100.0, 6800.0) * (t - at)) for _ in range(5)
            )
            grit = rng.standard_normal(n)
            click = (0.22 * np.asarray(ring) + 0.5 * grit) * _burst(t - at, 0.0002, 0.0032)
            out += gain * click[:, None] * np.array([1.0, rng.uniform(0.7, 1.0)])
        thud = _shaped_noise(rng, n, lambda _t, f: _bump(f, 480.0, 0.5))
        out += loud * 0.55 * _unit(thud * _burst(t - at0, 0.001, 0.014))[:, None]
    whirr = _wide_noise(rng, n, lambda _t, f: _bump(f, 3100.0, 0.35), 0.4)
    out += 0.07 * _unit(whirr * _burst(t, 0.01, 0.06)[:, None])
    return _room(rng, _drive(out, 1.3), 0.22, 0.14)


def _air(spec: SoundSpec, rng: np.random.Generator) -> FloatArray:
    """Quiet moving air to put under a gap."""
    n = round(spec.length_sec * SR)
    sway = _drift(rng, n, 0.5)

    def mask(tt: FloatArray, f: FloatArray) -> FloatArray:
        slow = np.interp(tt, _times(n), sway)
        warm = _bump(f, 480.0 * 2.0 ** (0.22 * slow), 1.2)
        return np.asarray(warm + 0.16 * _bump(f, 3800.0 * 2.0 ** (-0.3 * slow), 1.0))

    return _wide_noise(rng, n, mask, 0.9) * (1.0 + 0.10 * sway)[:, None]


_BUILDERS: dict[str, Callable[[SoundSpec, np.random.Generator], FloatArray]] = {
    **dict.fromkeys(_WHOOSHES, _whoosh),
    "impact": _impact,
    "hit": _hit,
    "shake": _shake,
    "sub_drop": _sub_drop,
    "riser": _riser,
    "reverse_swell_short": _reverse_swell,
    "reverse_swell_long": _reverse_swell,
    "tick": _tick,
    "text_hit": _text_hit,
    "camera_shutter": _camera_shutter,
    "air": _air,
}


# --- finishing and measuring -------------------------------------------------------------------


def true_peak_db(x: FloatArray) -> float:
    """Peak between the samples (4x oversampled), in dBTP."""
    up = resample_poly(x, 4, 1, axis=0)
    return 20.0 * float(np.log10(max(float(np.max(np.abs(up))), float(np.max(np.abs(x))), _EPS)))


def _loudest(x: FloatArray, window_sec: float = 0.05) -> float:
    """RMS of the loudest window, mean of both channels, in dBFS."""
    size = max(1, min(len(x), round(window_sec * SR)))
    power = np.convolve(np.mean(x**2, axis=1), np.ones(size) / size, mode="valid")
    return 10.0 * float(np.log10(float(power.max()) + _EPS))


def event_time(x: FloatArray, percussive: bool) -> float:
    """Seconds into the sound at which it is heard to happen.

    A swell happens at the top of its loudness (measured over 20 ms); a percussive sound happens
    at its attack: the first rise that is at least half as steep as the steepest one.
    """
    power = np.mean(x**2, axis=1)
    if percussive:
        rise = np.gradient(np.sqrt(np.maximum(0.0, _smooth(power, 0.0005))))
        return float(np.argmax(rise >= 0.5 * rise.max())) / SR
    return float(np.argmax(_smooth(power, 0.010))) / SR


def _finish(x: FloatArray, spec: SoundSpec) -> FloatArray:
    """Clean the bottom, put the event on its place, close both ends, set the level."""
    n = round(spec.length_sec * SR)
    x = _filter(x, "high", 26.0, 2) if spec.low_end else _filter(x, "high", _CLEAR_HZ, 6)
    t = _times(n)
    if spec.kind == "air":
        edge = np.clip(np.minimum(t, t[-1] - t) / 0.4, 0.0, 1.0)
        x = x * (np.sin(edge * np.pi / 2.0) ** 2)[:, None]
    elif spec.kind != "riser":  # a riser is built up to its stop: nothing to look for
        move = round((spec.peak_sec - event_time(x, spec.percussive)) * SR)
        if move > 0:
            x = np.concatenate([np.zeros((move, 2)), x])[:n]
        elif move < 0:
            x = np.concatenate([x[-move:], np.zeros((-move, 2))])
    if spec.kind != "air":
        x = x - x.mean(axis=0)
        fade_in = 0.001 if spec.percussive else min(0.02, spec.peak_sec * 0.3)
        room_left = spec.length_sec - spec.peak_sec
        fade_out = min(0.12, room_left * (0.35 if room_left > 0.05 else 0.5))
        edge = np.clip(t / fade_in, 0.0, 1.0) * np.clip((t[-1] - t) / fade_out, 0.0, 1.0)
        x = x * (np.sin(edge * np.pi / 2.0) ** 2)[:, None]
    return x * _db(FILE_PEAK_DB - true_peak_db(x))


def synthesise(spec: SoundSpec) -> FloatArray:
    """The finished sound of a catalogue entry: stereo, 48 kHz, the same on every run."""
    rng = np.random.default_rng([SFX_VERSION, zlib.crc32(spec.name.encode())])
    return _finish(_BUILDERS[spec.kind](spec, rng), spec)


CATALOGUE: dict[str, SoundSpec] = _catalogue()


# --- the pack on disk --------------------------------------------------------------------------


def _describe(spec: SoundSpec, path: Path, x: FloatArray) -> DesignedSound:
    clear = np.asarray(
        sosfiltfilt(butter(4, 300.0, btype="high", fs=SR, output="sos"), x, axis=0),
        dtype=np.float64,
    )
    return DesignedSound(
        name=spec.name, path=path, kind=spec.kind, peak_sec=spec.peak_sec,
        length_sec=spec.length_sec, movement=spec.movement, low_end=spec.low_end,
        peak_db=round(true_peak_db(x), 2), rms_db=round(_loudest(x), 2),
        phone_db=round(_loudest(clear), 2),
    )  # fmt: skip


def _load_pack(folder: Path) -> dict[str, DesignedSound] | None:
    """The pack in ``folder``, or None when it is missing, of another version or incomplete."""
    try:
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        if index["version"] != SFX_VERSION or set(index["sounds"]) != set(CATALOGUE):
            return None
        out: dict[str, DesignedSound] = {}
        for name, row in index["sounds"].items():
            path = folder / row.pop("file")
            size = row.pop("bytes")
            if not path.is_file() or path.stat().st_size != size:
                return None
            out[name] = DesignedSound(path=path, **row)
        return out
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _write_pack(folder: Path) -> None:
    def write(spec: SoundSpec) -> dict[str, object]:
        x = synthesise(spec)
        path = folder / f"{spec.name}.wav"
        wavfile.write(path, SR, np.round(x * 32767.0).astype(np.int16))
        row = asdict(_describe(spec, path, x))
        del row["path"]
        return {**row, "file": path.name, "bytes": path.stat().st_size}

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = dict(zip(CATALOGUE, pool.map(write, CATALOGUE.values()), strict=True))
    text = json.dumps({"version": SFX_VERSION, "sample_rate": SR, "sounds": rows}, indent=1)
    (folder / "index.json").write_text(text, encoding="utf-8")


def ensure_designed_sfx(sfx_dir: Path) -> dict[str, DesignedSound]:
    """Every designed sound by name, written on first use and after a version change.

    The pack lives in ``sfx_dir/designed_v<version>``.  It is built in a folder of its own and
    moved into place when complete, so a stopped run never leaves half a pack behind.
    """
    folder = Path(sfx_dir) / f"designed_v{SFX_VERSION}"
    ready = _load_pack(folder)
    if ready is not None:
        return ready
    Path(sfx_dir).mkdir(parents=True, exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix=".designed_", dir=sfx_dir))
    try:
        _write_pack(build)
        ready = _load_pack(folder)  # another process may have finished it meanwhile
        if ready is None:
            shutil.rmtree(folder, ignore_errors=True)
            with contextlib.suppress(OSError):  # it lost the race: the other pack is as good
                os.replace(build, folder)
            ready = _load_pack(folder)
    finally:
        shutil.rmtree(build, ignore_errors=True)
    if ready is None:
        raise RuntimeError(f"The designed sound pack could not be written to {folder}")
    return ready
