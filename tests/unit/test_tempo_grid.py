"""Tests for precise tempo, uniform beat grid, and bar-aligned sections."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from engine.music_intelligence.analyzer import analyze_music_file
from engine.music_intelligence.tempo import (
    BeatGrid,
    detect_sections,
    estimate_beat_grid,
    find_drops,
    refine_drops,
)

SR = 22050


def _kicks(duration: float, bpm: float, offset: float, amp: float = 0.8) -> np.ndarray:
    out = np.zeros(int(duration * SR), dtype=np.float64)
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    kick = np.sin(2 * np.pi * 60.0 * t) * np.exp(-t * 30.0)
    period = 60.0 / bpm
    k = 0
    while offset + k * period < duration:
        i = round((offset + k * period) * SR)
        m = min(n, len(out) - i)
        if m > 0:
            out[i : i + m] += amp * (1.0 if k % 4 == 0 else 0.7) * kick[:m]
        k += 1
    return out


def _phase_err(t: float, offset: float, period: float) -> float:
    d = (t - offset) % period
    return min(d, period - d)


@pytest.mark.parametrize(("bpm", "offset"), [(128.0, 0.137), (97.5, 0.21)])
def test_beat_grid_is_precise(bpm: float, offset: float) -> None:
    grid = estimate_beat_grid(_kicks(60.0, bpm, offset), SR)
    period = 60.0 / bpm
    assert abs(grid.bpm - bpm) <= 0.05
    assert _phase_err(grid.first_beat_sec, offset, period) <= 0.012
    assert 0.0 <= grid.first_beat_sec < grid.beat_period_sec
    late = grid.nearest_beat(55.0)
    assert _phase_err(late, offset, period) <= 0.015
    assert grid.confidence > 0.3
    assert grid.duration_sec == pytest.approx(60.0, abs=0.01)
    assert _phase_err(grid.first_downbeat_sec, offset, period * 4) <= 0.015


def test_grid_helpers() -> None:
    grid = BeatGrid(120.0, 0.5, 0.25, 0.75, 1.0, 10.0)
    beats = grid.beat_times(1.0, 3.0)
    assert beats[0] == pytest.approx(1.25) and beats[-1] == pytest.approx(2.75)
    assert grid.downbeat_times()[:2] == pytest.approx([0.75, 2.75])
    assert grid.nearest_beat(1.3) == pytest.approx(1.25)
    assert grid.nearest_beat(-5.0) == pytest.approx(0.25)


def test_silence_returns_zero_confidence() -> None:
    grid = estimate_beat_grid(np.zeros(SR * 3), SR)
    assert grid.confidence == 0.0
    assert grid.beat_period_sec > 0.0


def test_breakdown_then_drop() -> None:
    bpm, offset = 128.0, 0.0
    rng = np.random.default_rng(7)
    loud = _kicks(60.0, bpm, offset)
    t = np.arange(len(loud)) / SR
    loud += 0.1 * np.sin(2 * np.pi * 880.0 * t)
    quiet = 0.02 * np.sin(2 * np.pi * 1500.0 * t) + 0.002 * rng.standard_normal(len(t))
    mix = np.where((t >= 30.0) & (t < 45.0), quiet, loud)
    grid = estimate_beat_grid(mix, SR)
    sections = detect_sections(mix, SR, grid)
    labels = [s.label for s in sections]
    assert "breakdown" in labels and "drop" in labels
    assert labels.index("breakdown") < labels.index("drop")
    bar = 4 * 60.0 / bpm
    breakdown = sections[labels.index("breakdown")]
    assert abs(breakdown.start_sec - 30.0) <= bar
    drops = find_drops(sections)
    assert len(drops) == 1 and abs(drops[0] - 45.0) <= bar


def _with_bed(x: np.ndarray, sr: int, bass: float, noise: float) -> np.ndarray:
    t = np.arange(len(x)) / sr
    rng = np.random.default_rng(3)
    return x + bass * np.sin(2 * np.pi * 50.0 * t) + noise * rng.standard_normal(len(x))


@pytest.mark.parametrize(("bass", "noise"), [(0.05, 0.005), (0.2, 0.02)])
def test_phase_survives_sustained_bass(bass: float, noise: float) -> None:
    bpm, offset = 128.0, 0.137
    grid = estimate_beat_grid(_with_bed(_kicks(40.0, bpm, offset), SR, bass, noise), SR)
    assert abs(grid.bpm - bpm) <= 0.05
    assert _phase_err(grid.first_beat_sec, offset, 60.0 / bpm) <= 0.012


def test_slow_tempo_is_not_doubled() -> None:
    bpm, offset = 75.0, 0.3
    grid = estimate_beat_grid(_kicks(40.0, bpm, offset), SR)
    assert abs(grid.bpm - bpm) <= 0.05
    assert _phase_err(grid.first_downbeat_sec, offset, 4 * 60.0 / bpm) <= 0.015


def test_half_time_feel_with_offbeats_is_doubled() -> None:
    mix = _kicks(40.0, 75.0, 0.3) + _kicks(40.0, 75.0, 0.3 + 0.4, amp=0.5)
    assert abs(estimate_beat_grid(mix, SR).bpm - 150.0) <= 0.05


def test_resample_path_at_44100() -> None:
    bpm, offset, sr = 128.0, 0.137, 44100
    x = np.repeat(_kicks(30.0, bpm, offset), 2)  # crude 2x upsample of the 22050 Hz signal
    grid = estimate_beat_grid(_with_bed(x, sr, 0.05, 0.005), sr)
    assert abs(grid.bpm - bpm) <= 0.05
    assert _phase_err(grid.first_beat_sec, offset, 60.0 / bpm) <= 0.012
    assert grid.duration_sec == pytest.approx(30.0, abs=0.01)


def test_last_section_is_outro() -> None:
    x = _kicks(60.0, 128.0, 0.0)
    t = np.arange(len(x)) / SR
    mix = np.where(t < 30.0, x + 0.3 * np.sin(2 * np.pi * 880.0 * t), 0.02 * x)
    grid = estimate_beat_grid(mix, SR)
    sections = detect_sections(mix, SR, grid)
    assert len(sections) > 1 and sections[-1].label == "outro"


def _write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_analyze_music_file_uses_uniform_grid(tmp_path: Path) -> None:
    bpm, offset, sr = 128.0, 0.137, 44100
    x = np.repeat(_kicks(30.0, bpm, offset), 2)
    wav = tmp_path / "kicks.wav"
    _write_wav(wav, _with_bed(x, sr, 0.05, 0.005), sr)
    result = analyze_music_file(wav, tmp_root=tmp_path)
    period = 60.0 / bpm
    assert abs(result.bpm_estimate - bpm) <= 0.05
    beats = np.asarray(result.beat_timestamps)
    assert len(beats) > 50
    assert np.allclose(np.diff(beats), period, atol=0.002)
    assert all(_phase_err(float(b), offset, period) <= 0.015 for b in beats)
    downs = np.asarray(result.downbeat_timestamps)
    assert np.allclose(np.diff(downs), 4 * period, atol=0.003)
    assert all(_phase_err(float(d), offset, 4 * period) <= 0.02 for d in downs)


def test_analyze_music_file_falls_back_without_a_grid(tmp_path: Path) -> None:
    wav = tmp_path / "silence.wav"
    _write_wav(wav, np.zeros(SR * 5), SR)
    assert estimate_beat_grid(np.zeros(SR * 5), SR).confidence < 0.08
    result = analyze_music_file(wav, tmp_root=tmp_path)
    assert result.duration_sec == pytest.approx(5.0, abs=0.05)
    # The legacy estimator is kept: the grid's 120 BPM placeholder must not leak through.
    assert result.bpm_estimate != pytest.approx(120.0)
    assert all(0.0 <= t <= 5.05 for t in result.beat_timestamps)


def test_downbeat_follows_where_the_arrangement_changes() -> None:
    # Flat four-on-the-floor kicks carry no bar information; the bass entering on beat 33
    # does, so bar lines must sit on beats 1, 5, 9 ... (phase 1), not on beat 0.
    period = 60.0 / 128.0
    x = np.zeros(int(60.0 * SR), dtype=np.float64)
    n = int(0.12 * SR)
    t_k = np.arange(n) / SR
    kick = 0.6 * np.sin(2 * np.pi * 60.0 * t_k) * np.exp(-t_k * 30.0)
    k = 0
    while k * period + 0.2 < 60.0:
        i = round(k * period * SR)
        x[i : i + n] += kick[: len(x[i : i + n])]
        k += 1
    t = np.arange(len(x)) / SR
    x += np.where(t >= 33 * period, 0.5 * np.sin(2 * np.pi * 220.0 * t), 0.0)
    grid = estimate_beat_grid(x, SR)
    assert abs(grid.bpm - 128.0) <= 0.05
    assert abs(grid.first_downbeat_sec - (grid.first_beat_sec + period)) <= 0.02


def test_drop_after_a_buildup_is_found_and_ranked_first() -> None:
    period = 60.0 / 128.0
    bar = 4 * period
    t = np.arange(int(32 * bar * SR)) / SR
    loud = _kicks(32 * bar, 128.0, 0.0) + 0.35 * np.sin(2 * np.pi * 55.0 * t)
    pad = 0.02 * np.sin(2 * np.pi * 1200.0 * t)
    x = np.where(t < 8 * bar, 0.45 * loud, 0.0)
    x = np.where((t >= 8 * bar) & (t < 16 * bar), loud, x)  # bass in: a first, smaller lift
    x = np.where((t >= 16 * bar) & (t < 20 * bar), pad, x)  # breakdown
    x = np.where((t >= 20 * bar) & (t < 24 * bar), 2.2 * pad, x)  # build-up
    x = np.where(t >= 24 * bar, loud, x)  # the drop
    grid = estimate_beat_grid(x, SR)
    sections = detect_sections(x, SR, grid)
    labels = [s.label for s in sections]
    assert "breakdown" in labels and "buildup" in labels
    drops = find_drops(sections)
    assert drops and abs(drops[0] - 24 * bar) <= 0.6


@pytest.mark.parametrize(("bpm", "quiet", "decay", "attack_ms"), [
    (120.0, 0.25, 22.0, 0.1), (120.0, 0.1, 9.0, 5.0), (128.0, 0.25, 9.0, 5.0),
    (128.0, 0.45, 9.0, 5.0),
])  # fmt: skip
def test_drop_is_put_on_the_first_loud_beat_not_the_beat_before(
    bpm: float, quiet: float, decay: float, attack_ms: float
) -> None:
    # Quiet kicks, then loud kicks and a bass from beat 48. The grid's beat sits a little
    # after each kick's first sample, so the attack must not count as "before the drop".
    period, offset, beats, drop_beat = 60.0 / bpm, 0.13, 220, 48
    n = int((beats * period + offset) * SR)
    t = np.arange(n) / SR
    x = 0.02 * np.sin(2 * np.pi * 220.0 * t)
    kt = np.arange(int(0.4 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 90 * np.exp(-kt * 30)) * kt) * np.exp(-kt * decay)
    kick *= np.minimum(1.0, kt / (attack_ms / 1000.0))
    for k in range(beats):
        i = round((k * period + offset) * SR)
        j = min(n, i + len(kick))
        x[i:j] += (quiet if k < drop_beat else 0.9) * kick[: j - i]
    i0 = int((drop_beat * period + offset) * SR)
    x[i0:] += 0.3 * np.sin(2 * np.pi * 55.0 * t[i0:])
    x = x / max(1.0, float(np.abs(x).max()))
    grid = estimate_beat_grid(x, SR)
    drops = refine_drops(x, SR, grid, find_drops(detect_sections(x, SR, grid)))
    assert drops
    true_drop = drop_beat * period + offset
    assert abs(drops[0].time_sec - true_drop) <= 0.25 * period


def _hits(
    duration: float, times: list[float], amp: float = 0.8, accent: bool = False
) -> np.ndarray:
    """Kicks at the given times over a faint tone; evenly loud unless ``accent`` is set."""
    out = 0.1 * np.sin(2 * np.pi * 880.0 * np.arange(int(duration * SR)) / SR)
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    kick = np.sin(2 * np.pi * 60.0 * t) * np.exp(-t * 30.0)
    for k, at in enumerate(times):
        i = round(at * SR)
        m = min(n, len(out) - i)
        if m > 0:
            out[i : i + m] += amp * (1.0 if not accent or k % 4 == 0 else 0.7) * kick[:m]
    return out


def _beat_times(bpm: float, duration: float, first: float = 0.1) -> list[float]:
    period = 60.0 / bpm
    return [first + k * period for k in range(int((duration - first) / period))]


@pytest.mark.parametrize("bpm", [55.0, 60.0, 61.0, 67.5, 142.5, 160.0, 165.0, 174.0, 180.0])
@pytest.mark.parametrize("accent", [False, True])
def test_tempo_is_found_from_slow_to_fast_and_without_bar_accents(bpm: float, accent: bool) -> None:
    # Evenly loud beats cancel at half their tempo, and a 60 BPM pulse used to be read as 180.
    grid = estimate_beat_grid(_hits(60.0, _beat_times(bpm, 60.0), accent=accent), SR)
    assert grid.bpm == pytest.approx(bpm, abs=0.06)
    assert grid.confidence >= 0.9
    assert _phase_err(grid.first_beat_sec, 0.1, 60.0 / bpm) <= 0.015


def test_a_pulse_on_every_third_grid_beat_is_not_given_a_grid_three_times_too_fast() -> None:
    bar_starts = _beat_times(120.0, 60.0)[::4]  # one low hit every two seconds
    grid = estimate_beat_grid(_hits(60.0, bar_starts), SR)
    assert grid.confidence == 0.0  # nothing to cut on: the caller falls back to no grid
    halves = _beat_times(120.0, 60.0)[::2]  # a steady 60 BPM pulse is a beat, at its own tempo
    assert estimate_beat_grid(_hits(60.0, halves), SR).bpm == pytest.approx(60.0, abs=0.06)


def test_stray_hits_are_not_a_beat() -> None:
    kept = []
    for hits in (3, 12, 30, 45):
        for seed in range(6):
            rng = np.random.default_rng(1000 + seed)
            times = sorted(rng.uniform(1.0, 59.0, hits).tolist())
            grid = estimate_beat_grid(_hits(60.0, times, amp=0.6), SR)
            if grid.confidence >= 0.15:  # what the beat planner asks for
                kept.append((hits, seed, grid.bpm, round(grid.confidence, 2)))
    assert kept == []


def test_confidence_and_blocks_follow_how_much_of_the_track_has_a_beat() -> None:
    from engine.music_intelligence.tempo import grid_blocks

    beats = _beat_times(120.0, 64.0, first=0.0)
    steady = estimate_beat_grid(_hits(64.0, beats), SR)
    assert steady.confidence >= 0.95
    gap = _hits(64.0, [t for t in beats if not 16.0 <= t < 32.0])  # a quarter has no kick
    grid = estimate_beat_grid(gap, SR)
    assert grid.bpm == pytest.approx(120.0, abs=0.06)
    assert grid.confidence == pytest.approx(0.75, abs=0.04)
    blocks = grid_blocks(gap, SR, grid)
    with_beat = [b for b in blocks if b.end_sec <= 16.0 or b.start_sec >= 32.0]
    without = [b for b in blocks if b.start_sec >= 16.0 and b.end_sec <= 32.0]
    assert with_beat and without
    assert all(b.coherence >= 0.9 for b in with_beat)
    assert all(b.coherence < 0.3 for b in without)
    # One stray thud in an otherwise empty block is "in phase" with itself; it is not a beat.
    lone = _hits(64.0, [t for t in beats if not 16.0 <= t < 32.0] + [20.37])
    stray = [b for b in grid_blocks(lone, SR, grid) if b.start_sec <= 20.37 < b.end_sec]
    assert len(stray) == 1 and stray[0].coherence < 0.3


def _write_float_wav(path: Path, x: np.ndarray, sr: int) -> None:
    """A 32-bit IEEE-float WAV (format tag 3), which Python's wave module refuses to open."""
    import struct

    data = x.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"fact" + struct.pack("<II", 4, len(x)) + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def test_float_wav_is_decoded_instead_of_crashing_the_analysis(tmp_path: Path) -> None:
    from tests.fixtures.media_factory import ensure_ffmpeg_available

    wav = tmp_path / "float32.wav"
    _write_float_wav(wav, _kicks(20.0, 120.0, 0.1), SR)
    with pytest.raises(wave.Error), wave.open(str(wav), "rb"):
        pass  # the reason FFmpeg has to take over
    result = analyze_music_file(wav, ffmpeg_path=ensure_ffmpeg_available(), tmp_root=tmp_path)
    assert result.duration_sec == pytest.approx(20.0, abs=0.05)
    assert result.bpm_estimate == pytest.approx(120.0, abs=0.1)


def test_a_cut_off_wav_is_reported_not_crashed_on(tmp_path: Path) -> None:
    from tests.fixtures.media_factory import ensure_ffmpeg_available

    wav = tmp_path / "cut_off.wav"
    wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00")  # 22 bytes
    # A RuntimeError from the decoder, which the upload path turns into "could not be read".
    with pytest.raises(RuntimeError):
        analyze_music_file(wav, ffmpeg_path=ensure_ffmpeg_available(), tmp_root=tmp_path)
