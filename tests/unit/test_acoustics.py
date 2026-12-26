"""Unit tests for audio DSP acoustics, clipping/silence detection, and BPM estimation."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from engine.audio_intelligence.acoustics import analyze_wav_acoustics


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def test_acoustics_detects_silence_clipping_and_beats(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 4.0, sr * 4, endpoint=False)

    # Rhythmic pulses at 120 BPM (2 Hz -> every 0.5s)
    envelope = np.zeros_like(t)
    for beat_t in np.arange(0.0, 4.0, 0.5):
        idx = (t >= beat_t) & (t < beat_t + 0.08)
        envelope[idx] = 0.6
    rhythm_wave = envelope * np.sin(2 * np.pi * 440.0 * t)
    wav_rhythm = _write_wav(tmp_path / "rhythm.wav", rhythm_wave, sr)

    res = analyze_wav_acoustics("asset-r", wav_rhythm)
    assert res.clipping_events == 0
    assert res.bpm_estimate is not None
    assert 105.0 <= res.bpm_estimate <= 135.0
    assert len(res.beat_timestamps) >= 4
    assert res.audio_quality_score > 0.3

    # Clipped signal
    clipped_wave = np.clip(2.0 * np.sin(2 * np.pi * 300.0 * t), -1.0, 1.0)
    wav_clipped = _write_wav(tmp_path / "clipped.wav", clipped_wave, sr)
    res_clip = analyze_wav_acoustics("asset-c", wav_clipped)
    assert res_clip.clipping_events > 100
    assert res_clip.audio_quality_score < res.audio_quality_score

    # Pure silence
    silent_wave = np.zeros_like(t)
    wav_silent = _write_wav(tmp_path / "silent.wav", silent_wave, sr)
    res_silent = analyze_wav_acoustics("asset-s", wav_silent)
    assert res_silent.silence_ratio >= 0.95
    assert any(e.event_type == "silence" for e in res_silent.acoustic_events)


def test_a_long_clip_keeps_more_impacts_than_a_short_one(tmp_path: Path) -> None:
    """A whole net session in one file: the list of hits must not stop at a short clip's limit."""
    sr = 16000
    samples = 0.002 * np.random.default_rng(1).standard_normal(sr * 100)
    crack = np.exp(-np.arange(int(0.05 * sr)) / (0.006 * sr))
    hits = np.arange(1.0, 99.0, 1.7)
    for t in hits:
        i = int(t * sr)
        samples[i : i + len(crack)] += 0.8 * crack * np.where(np.arange(len(crack)) % 2, 1.0, -1.0)
    found = analyze_wav_acoustics("long", _write_wav(tmp_path / "long.wav", samples)).impact_events
    assert len(found) == len(hits) > 40
