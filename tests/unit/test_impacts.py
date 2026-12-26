"""Tests for the sharp-transient (bat-on-ball) impact detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.audio_intelligence.impacts import (
    ImpactEvent,
    detect_impacts,
    detect_impacts_in_file,
)

_TRUTH = (2.000, 5.500, 8.250)
_GAINS = (0.45, 0.8, 0.6)


def _scene(sr: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    n = sr * 10
    t = np.arange(n) / sr
    white = rng.standard_normal(n)
    pinkish = np.convolve(white, np.ones(8) / 8.0, mode="same") + 0.3 * white
    x = 0.004 * pinkish + 0.02 * np.sin(2 * np.pi * 200.0 * t)
    burst_len = int(0.030 * sr)
    decay = np.exp(-np.arange(burst_len) / (0.004 * sr))
    for when, gain in zip(_TRUTH, _GAINS, strict=True):
        start = int(when * sr)
        x[start : start + burst_len] += gain * rng.uniform(-1.0, 1.0, burst_len) * decay
    # Slow 400 ms swell of broadband noise: loud but not an impact.
    swell_len = int(0.4 * sr)
    swell_start = int(6.8 * sr)
    x[swell_start : swell_start + swell_len] += (
        0.2 * np.hanning(swell_len) * rng.standard_normal(swell_len)
    )
    return np.clip(x, -1.0, 1.0).astype(np.float32)


@pytest.mark.parametrize("sr", [16000, 22050, 48000])
def test_detects_three_bursts_and_ignores_swell(sr: int) -> None:
    events = detect_impacts(_scene(sr), sr)
    assert len(events) == 3
    for event, truth in zip(events, _TRUTH, strict=True):
        assert isinstance(event, ImpactEvent)
        assert abs(event.time_sec - truth) <= 0.015
        assert 0.0 < event.strength <= 1.0
        assert event.sharpness >= 0.35
    assert max(e.strength for e in events) == 1.0
    assert events[1].strength == 1.0
    assert events[1].peak_db > events[0].peak_db


def test_silence_and_empty_return_nothing() -> None:
    assert detect_impacts(np.zeros(16000 * 3, dtype=np.float32), 16000) == []
    assert detect_impacts(np.zeros(0, dtype=np.float32), 16000) == []


def test_max_events_keeps_strongest() -> None:
    events = detect_impacts(_scene(22050), 22050, max_events=1)
    assert len(events) == 1
    assert abs(events[0].time_sec - 5.5) <= 0.015


def test_file_without_audio_returns_empty(tmp_path: Path) -> None:
    bogus = tmp_path / "not_media.bin"
    bogus.write_bytes(b"\x00" * 64)
    assert detect_impacts_in_file(bogus) == []


def _tone_with_tail(sr: int, tail: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(11)
    n = sr * 4
    x = 0.004 * rng.standard_normal(n) + 0.02 * np.sin(2 * np.pi * 200.0 * np.arange(n) / sr)
    x[n - len(tail) :] += tail
    return np.clip(x, -1.0, 1.0).astype(np.float32)


@pytest.mark.parametrize("tail_sec", [0.02, 0.06, 0.12, 0.2])
def test_sustained_noise_starting_near_clip_end_is_not_an_impact(tail_sec: float) -> None:
    sr = 22050
    rng = np.random.default_rng(3)
    tail = 0.3 * rng.standard_normal(int(tail_sec * sr))
    events = detect_impacts(_tone_with_tail(sr, tail), sr)
    assert events == []


def test_real_burst_near_clip_end_is_still_detected() -> None:
    sr = 22050
    rng = np.random.default_rng(5)
    tail_len = int(0.15 * sr)
    tail = np.zeros(tail_len)
    burst_len = int(0.030 * sr)
    decay = np.exp(-np.arange(burst_len) / (0.004 * sr))
    tail[:burst_len] = 0.7 * rng.uniform(-1.0, 1.0, burst_len) * decay
    events = detect_impacts(_tone_with_tail(sr, tail), sr)
    assert len(events) == 1
    assert abs(events[0].time_sec - (4.0 - 0.15)) <= 0.015
    assert events[0].sharpness <= 1.0


def test_audio_analysis_carries_impact_events(tmp_path: Path) -> None:
    import wave

    from engine.audio_intelligence.acoustics import analyze_wav_acoustics

    sr = 22050
    pcm = (_scene(sr) * 32767.0).astype("<i2")
    wav_path = tmp_path / "scene.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    analysis = analyze_wav_acoustics("asset-1", wav_path)
    assert len(analysis.impact_events) == 3
    for moment, truth in zip(analysis.impact_events, _TRUTH, strict=True):
        assert abs(moment.time_sec - truth) <= 0.015
        assert 0.0 < moment.strength <= 1.0
        assert moment.sharpness >= 0.35
