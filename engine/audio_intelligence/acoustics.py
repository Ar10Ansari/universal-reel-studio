"""Local DSP acoustic analyzer: VAD, loudness, clipping, event classification, BPM."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from app.models.media import AcousticEvent, AudioAnalysis, ImpactMoment
from engine.audio_intelligence.impacts import detect_impacts, impact_limit

_EPS = 1e-9


def _load_wav_mono_float(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples, sr


def _estimate_bpm_and_beats(
    energies: np.ndarray,
    frame_hop_sec: float,
) -> tuple[float | None, list[float]]:
    if len(energies) < 20:
        return None, []

    flux = np.maximum(0.0, np.diff(energies, prepend=energies[0]))
    if float(np.max(flux)) < 0.01:
        return None, []

    min_distance = max(1, int(0.30 / frame_hop_sec))  # <= 200 BPM
    threshold = float(np.mean(flux) + 0.75 * np.std(flux))
    peaks, _ = find_peaks(flux, height=max(0.015, threshold), distance=min_distance)
    beat_times = [round(float(p) * frame_hop_sec, 3) for p in peaks]

    if len(beat_times) < 3:
        return None, beat_times

    intervals = np.diff(beat_times)
    valid = intervals[(intervals >= 0.30) & (intervals <= 1.20)]
    if len(valid) == 0:
        return None, beat_times

    median_ioi = float(np.median(valid))
    bpm = 60.0 / median_ioi
    while bpm < 70.0:
        bpm *= 2.0
    while bpm > 190.0:
        bpm /= 2.0
    return round(bpm, 1), beat_times


def _classify_window(
    window: np.ndarray,
    sr: int,
    rms_db: float,
) -> tuple[str, float]:
    if rms_db < -42.0:
        return "silence", 0.95

    fft_mag = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    freqs = np.fft.rfftfreq(len(window), d=1.0 / sr)
    mag_sum = float(np.sum(fft_mag)) + _EPS

    low_ratio = float(np.sum(fft_mag[(freqs >= 50) & (freqs < 300)])) / mag_sum
    speech_ratio = float(np.sum(fft_mag[(freqs >= 300) & (freqs <= 3400)])) / mag_sum
    high_ratio = float(np.sum(fft_mag[freqs > 3400])) / mag_sum

    crest = float(np.max(np.abs(window))) / (float(np.sqrt(np.mean(window**2))) + _EPS)

    if low_ratio > 0.45 and rms_db > -22.0:
        return "engine_sound", min(0.95, 0.5 + low_ratio * 0.5)
    if high_ratio > 0.22 and crest > 4.0 and rms_db > -22.0:
        return "laughter", 0.65
    if speech_ratio >= 0.52 and crest >= 2.2:
        return "speech", min(0.95, 0.45 + speech_ratio * 0.5)
    if rms_db > -25.0 and crest < 3.2:
        return "music", 0.72
    if rms_db > -18.0:
        return "high_energy", 0.7
    return "ambient", 0.6


def analyze_wav_acoustics(asset_id: str, wav_path: Path) -> AudioAnalysis:
    """Extract loudness, clipping, SNR, silence ratio, acoustic events, and BPM."""
    samples, sr = _load_wav_mono_float(wav_path)
    if len(samples) == 0:
        return AudioAnalysis(asset_id=asset_id)

    rms = float(np.sqrt(np.mean(samples**2)) + _EPS)
    peak = float(np.max(np.abs(samples)) + _EPS)
    rms_db = round(20.0 * float(np.log10(rms)), 2)
    peak_db = round(20.0 * float(np.log10(peak)), 2)
    clipping_events = int(np.sum(np.abs(samples) >= 0.99))

    # 50 ms short-time frames for onset/BPM, 0.5 s blocks for event labeling
    hop_samples = max(1, int(sr * 0.05))
    n_frames = max(1, len(samples) // hop_samples)
    trimmed = samples[: n_frames * hop_samples].reshape(n_frames, hop_samples)
    frame_rms = np.sqrt(np.mean(trimmed**2, axis=1) + _EPS)
    frame_db = 20.0 * np.log10(frame_rms)

    noise_floor_db = float(np.percentile(frame_db, 10))
    snr_db = round(max(0.0, rms_db - noise_floor_db), 2)
    silence_ratio = round(float(np.mean(frame_db < -42.0)), 3)

    bpm_estimate, beat_times = _estimate_bpm_and_beats(frame_rms, 0.05)

    block_sec = 0.5
    block_samples = max(1, int(sr * block_sec))
    events: list[AcousticEvent] = []
    total_blocks = max(1, len(samples) // block_samples)

    for b_idx in range(total_blocks):
        start_i = b_idx * block_samples
        end_i = min(len(samples), start_i + block_samples)
        block = samples[start_i:end_i]
        if len(block) < 128:
            continue
        b_rms = float(np.sqrt(np.mean(block**2)) + _EPS)
        b_db = round(20.0 * float(np.log10(b_rms)), 2)
        evt_type, conf = _classify_window(block, sr, b_db)
        start_t = round(b_idx * block_sec, 3)
        end_t = round(end_i / float(sr), 3)
        if (
            events
            and events[-1].event_type == evt_type
            and abs(events[-1].end_sec - start_t) < 0.05
        ):
            events[-1] = events[-1].model_copy(
                update={
                    "end_sec": end_t,
                    "confidence": round(max(events[-1].confidence, conf), 3),
                }
            )
        else:
            events.append(
                AcousticEvent(
                    event_type=evt_type,
                    start_sec=start_t,
                    end_sec=end_t,
                    confidence=round(conf, 3),
                    energy_db=b_db,
                )
            )

    # Quality heuristic: penalize severe clipping, extreme silence, or noisy floor
    clip_penalty = min(0.5, clipping_events / 500.0)
    silence_penalty = max(0.0, (silence_ratio - 0.5) * 0.6)
    snr_score = min(1.0, snr_db / 28.0)
    loudness_score = max(0.0, 1.0 - abs(rms_db - (-18.0)) / 30.0)
    quality = max(
        0.0,
        min(1.0, 0.55 * snr_score + 0.45 * loudness_score - clip_penalty - silence_penalty),
    )

    return AudioAnalysis(
        asset_id=asset_id,
        acoustic_events=events,
        bpm_estimate=bpm_estimate,
        beat_timestamps=beat_times,
        rms_db=rms_db,
        peak_db=peak_db,
        clipping_events=clipping_events,
        snr_db=snr_db,
        silence_ratio=silence_ratio,
        audio_quality_score=round(quality, 3),
        impact_events=[
            ImpactMoment(
                time_sec=max(0.0, imp.time_sec),
                strength=imp.strength,
                peak_db=imp.peak_db,
                sharpness=imp.sharpness,
            )
            for imp in detect_impacts(samples, sr, max_events=impact_limit(len(samples) / sr))
        ],
    )
