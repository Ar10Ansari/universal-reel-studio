"""Lightweight local DSP analyzer for music mood, BPM, beats, and song structure."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from app.security.paths import validate_contained_path
from engine.audio_intelligence.acoustics import _load_wav_mono_float
from engine.music_intelligence.models import (
    AudioSegmentInfo,
    AudioSegmentKind,
    MusicMood,
    MusicTrackAnalysis,
)
from engine.music_intelligence.tempo import (
    BeatGrid,
    DropPoint,
    GridBlock,
    MusicSection,
    detect_sections,
    estimate_beat_grid,
    find_drops,
    grid_blocks,
    refine_drops,
)

_EPS = 1e-9
_TARGET_SR = 22050
_MIN_GRID_CONFIDENCE = 0.08
# 2: beat grid, sections, beat-accurate drops and block checks stored
# 3: drops on the first loud beat; confidence and block coherence count the beats that
#    carry an onset; tempo found from 50 BPM.  Older stored analyses are redone.
ANALYSIS_VERSION = 3


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _decode_audio_mono(
    audio_path: Path,
    ffmpeg_path: str | None = None,
    tmp_root: Path | None = None,
) -> tuple[np.ndarray, int]:
    """Load PCM audio safely without touching source files; convert compressed audio via FFmpeg."""
    resolved = audio_path.resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Music file not found: {audio_path}")

    if resolved.suffix.lower() == ".wav":
        try:
            samples, sr = _load_wav_mono_float(resolved)
            if sr >= 8000:
                return samples, sr
        except (ValueError, OSError, wave.Error, EOFError):
            # 32-bit float, ADPCM and other WAV flavours the wave module cannot read
            # (it raises wave.Error or EOFError, neither a ValueError): let FFmpeg decode.
            pass

    binary = ffmpeg_path or shutil.which("ffmpeg")
    if not binary:
        raise RuntimeError(
            "ffmpeg executable not found on PATH; cannot decode compressed music file."
        )

    base_tmp = str(tmp_root) if tmp_root is not None else None
    with tempfile.TemporaryDirectory(dir=base_tmp, prefix="reel_music_") as td:
        tmp_dir = Path(td)
        wav_out = validate_contained_path("decoded_music.wav", tmp_dir)
        cmd = [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(resolved),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(_TARGET_SR),
            "-acodec",
            "pcm_s16le",
            str(wav_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, shell=False)
        if proc.returncode != 0 or not wav_out.exists():
            raise RuntimeError(f"Failed to decode music {resolved.name}: {proc.stderr}")
        return _load_wav_mono_float(wav_out)


def _estimate_music_tempo_and_beats(
    samples: np.ndarray,
    sr: int,
) -> tuple[float | None, list[float], list[float], float]:
    """Estimate BPM, beat grid, downbeats, and percussive transient ratio."""
    hop_sec = 0.025
    hop = max(1, int(sr * hop_sec))
    win = max(hop, int(sr * 0.05))
    if len(samples) < win * 4:
        return None, [], [], 0.0

    n_frames = 1 + (len(samples) - win) // hop
    energies = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = samples[i * hop : i * hop + win]
        energies[i] = float(np.sqrt(np.mean(seg**2) + _EPS))

    flux = np.maximum(0.0, np.diff(energies, prepend=energies[0]))
    max_flux = float(np.max(flux))
    mean_energy = float(np.mean(energies)) + _EPS
    percussive_ratio = _clamp01(float(np.mean(flux)) / (mean_energy * 0.18))

    if max_flux < 0.012:
        return None, [], [], percussive_ratio

    min_dist = max(1, int(0.28 / hop_sec))
    threshold = max(0.015, float(np.mean(flux) + 0.65 * np.std(flux)))
    peaks, _ = find_peaks(flux, height=threshold, distance=min_dist)
    beat_times = [round(float(p) * hop_sec, 3) for p in peaks]

    bpm: float | None = None
    if len(beat_times) >= 4:
        intervals = np.diff(beat_times)
        valid = intervals[(intervals >= 0.30) & (intervals <= 1.10)]
        if len(valid) >= 3:
            cv = float(np.std(valid)) / (float(np.mean(valid)) + _EPS)
            if cv < 0.45:
                bpm = 60.0 / float(np.median(valid))

    if bpm is None and len(flux) >= int(2.0 / hop_sec):
        centered = flux - float(np.mean(flux))
        denom = float(np.sum(centered**2))
        if denom > _EPS:
            corr = np.correlate(centered, centered, mode="full")[len(centered) - 1 :] / denom
            lag_min = max(1, int((60.0 / 190.0) / hop_sec))
            lag_max = min(len(corr) - 1, int((60.0 / 65.0) / hop_sec))
            if lag_max > lag_min:
                sub = corr[lag_min : lag_max + 1]
                best_lag = lag_min + int(np.argmax(sub))
                if float(corr[best_lag]) > 0.15:
                    bpm = 60.0 / (best_lag * hop_sec)

    if bpm is not None:
        while bpm < 70.0:
            bpm *= 2.0
        while bpm > 190.0:
            bpm /= 2.0
        bpm = round(float(bpm), 1)

    downbeats = [beat_times[i] for i in range(0, len(beat_times), 4)]
    return bpm, beat_times, downbeats, round(percussive_ratio, 3)


def _extract_spectral_profile(samples: np.ndarray, sr: int) -> dict[str, float]:
    """Compute centroid, low/mid/high band ratios, avg energy, and dynamic range."""
    if len(samples) == 0:
        return {
            "avg_energy": 0.0,
            "dynamic_range_db": 0.0,
            "spectral_centroid_hz": 0.0,
            "low_band_ratio": 0.0,
            "mid_band_ratio": 0.0,
            "high_band_ratio": 0.0,
        }

    frame_size = max(512, min(4096, 1 << int(np.floor(np.log2(max(512, int(sr * 0.09)))))))
    hop = max(256, frame_size // 2)
    n_frames = max(1, 1 + max(0, len(samples) - frame_size) // hop)

    hann = np.hanning(frame_size).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_size, d=1.0 / sr)
    low_mask = (freqs >= 40.0) & (freqs <= 200.0)
    mid_mask = (freqs >= 300.0) & (freqs <= 3000.0)
    high_mask = freqs > 3000.0

    frame_rms_db: list[float] = []
    centroids: list[float] = []
    lows: list[float] = []
    mids: list[float] = []
    highs: list[float] = []

    for i in range(n_frames):
        start = i * hop
        chunk = samples[start : start + frame_size]
        if len(chunk) < frame_size:
            chunk = np.pad(chunk, (0, frame_size - len(chunk)))
        rms = float(np.sqrt(np.mean(chunk**2) + _EPS))
        rms_db = 20.0 * float(np.log10(rms))
        frame_rms_db.append(rms_db)
        if rms_db < -48.0:
            continue

        mag = np.abs(np.fft.rfft(chunk * hann))
        mag_sum = float(np.sum(mag)) + _EPS
        centroids.append(float(np.sum(freqs * mag)) / mag_sum)
        lows.append(float(np.sum(mag[low_mask])) / mag_sum)
        mids.append(float(np.sum(mag[mid_mask])) / mag_sum)
        highs.append(float(np.sum(mag[high_mask])) / mag_sum)

    global_rms = float(np.sqrt(np.mean(samples**2) + _EPS))
    global_db = 20.0 * float(np.log10(global_rms))
    avg_energy = _clamp01((global_db + 36.0) / 30.0)

    db_arr = np.array(frame_rms_db, dtype=np.float32)
    p95 = float(np.percentile(db_arr, 95))
    p15 = float(np.percentile(db_arr, 15))
    dynamic_range = max(0.0, p95 - p15)

    return {
        "avg_energy": round(avg_energy, 3),
        "dynamic_range_db": round(dynamic_range, 2),
        "spectral_centroid_hz": round(float(np.mean(centroids)) if centroids else 0.0, 1),
        "low_band_ratio": round(float(np.mean(lows)) if lows else 0.0, 3),
        "mid_band_ratio": round(float(np.mean(mids)) if mids else 0.0, 3),
        "high_band_ratio": round(float(np.mean(highs)) if highs else 0.0, 3),
    }


def detect_audio_segments(
    samples: np.ndarray,
    sr: int,
    duration_sec: float,
) -> tuple[
    list[AudioSegmentInfo],
    list[float],
    tuple[float, float] | None,
    list[tuple[float, float]],
]:
    """Segment track into intro, build_up, drop, climax, breakdown, groove, and outro."""
    bin_sec = 0.25
    bin_samples = max(1, int(sr * bin_sec))
    n_bins = max(1, len(samples) // bin_samples)

    rms_db_list: list[float] = []
    energy_curve: list[tuple[float, float]] = []
    for idx in range(n_bins):
        seg = samples[idx * bin_samples : (idx + 1) * bin_samples]
        rms = float(np.sqrt(np.mean(seg**2) + _EPS))
        db = 20.0 * float(np.log10(rms))
        rms_db_list.append(db)
        energy_curve.append((round(idx * bin_sec, 2), round(_clamp01((db + 36.0) / 30.0), 3)))

    if n_bins < 4:
        return [], [], None, energy_curve

    db_arr = np.array(rms_db_list, dtype=np.float32)
    peak_db = float(np.percentile(db_arr, 92))
    median_db = float(np.median(db_arr))

    # 1. Drop detection: sharp transient impact comparing 0.75s before vs after + local step jump
    drops: list[float] = []
    win_bins = 3
    for i in range(win_bins, n_bins - win_bins):
        before = float(np.mean(db_arr[i - win_bins : i]))
        after = float(np.mean(db_arr[i : i + win_bins]))
        local_step = float(db_arr[i] - db_arr[i - 1])
        if (
            after - before >= 4.0
            and local_step >= 2.8
            and after >= peak_db - 9.5
            and after > -26.0
        ):
            ts = round(i * bin_sec, 2)
            if not drops or ts - drops[-1] >= 1.5:
                drops.append(ts)

    segments: list[AudioSegmentInfo] = []

    # 2. Climax window: highest contiguous >= 1.5s plateau
    climax_len = min(n_bins, max(6, round(2.0 / bin_sec)))
    best_start = 0
    best_mean = -999.0
    for i in range(0, max(1, n_bins - climax_len + 1)):
        m = float(np.mean(db_arr[i : i + climax_len]))
        if m > best_mean:
            best_mean = m
            best_start = i

    climax_end = best_start + climax_len
    # Expand climax forward/backward while within 3.0 dB of plateau
    while best_start > 0 and db_arr[best_start - 1] >= best_mean - 3.0:
        best_start -= 1
    while climax_end < n_bins and db_arr[climax_end] >= best_mean - 3.0:
        climax_end += 1

    climax_s = round(best_start * bin_sec, 2)
    climax_e = round(min(duration_sec, climax_end * bin_sec), 2)
    climax_window = (climax_s, climax_e) if climax_e > climax_s and best_mean > -30.0 else None

    # 3. Build-up detection: rising slope >= 1.2 dB/s over >= 1.5s span
    idx = 0
    while idx < n_bins - 6:
        best_run = 0
        best_slope = 0.0
        for end_j in range(idx + 6, min(n_bins + 1, idx + 24)):
            span_db = db_arr[idx:end_j]
            x = np.arange(len(span_db), dtype=np.float32) * bin_sec
            slope = float(np.polyfit(x, span_db, 1)[0])
            net_gain = float(np.mean(span_db[-2:]) - np.mean(span_db[:2]))
            if slope >= 1.2 and net_gain >= 2.5:
                best_run = end_j
                best_slope = slope
        if best_run > idx + 5:
            s_t = round(idx * bin_sec, 2)
            e_t = round(min(duration_sec, best_run * bin_sec), 2)
            if e_t > s_t:
                segments.append(
                    AudioSegmentInfo(
                        segment_type=AudioSegmentKind.BUILD_UP,
                        start_sec=s_t,
                        end_sec=e_t,
                        avg_energy_db=round(float(np.mean(db_arr[idx:best_run])), 2),
                        energy_slope_db_per_sec=round(best_slope, 2),
                        confidence=0.82,
                        notes="Rising energy slope ahead of peak or drop",
                    )
                )
            idx = best_run
        else:
            idx += 1

    for d_ts in drops:
        d_end = round(min(duration_sec, d_ts + 0.75), 2)
        if d_end > d_ts:
            segments.append(
                AudioSegmentInfo(
                    segment_type=AudioSegmentKind.DROP,
                    start_sec=d_ts,
                    end_sec=d_end,
                    avg_energy_db=round(peak_db, 2),
                    energy_slope_db_per_sec=6.0,
                    confidence=0.86,
                    notes="High-impact energy jump suitable for hero transition or beat cut",
                )
            )

    if climax_window is not None:
        segments.append(
            AudioSegmentInfo(
                segment_type=AudioSegmentKind.CLIMAX,
                start_sec=climax_window[0],
                end_sec=climax_window[1],
                avg_energy_db=round(best_mean, 2),
                energy_slope_db_per_sec=0.0,
                confidence=0.88,
                notes="Sustained peak energy plateau",
            )
        )

    # Intro & Breakdown/Outro heuristics
    intro_bins = min(n_bins // 3, round(2.5 / bin_sec))
    if intro_bins >= 3 and float(np.mean(db_arr[:intro_bins])) < median_db - 1.5:
        e_intro = round(intro_bins * bin_sec, 2)
        if e_intro > 0.2:
            segments.append(
                AudioSegmentInfo(
                    segment_type=AudioSegmentKind.INTRO,
                    start_sec=0.0,
                    end_sec=e_intro,
                    avg_energy_db=round(float(np.mean(db_arr[:intro_bins])), 2),
                    confidence=0.78,
                    notes="Quiet opening section",
                )
            )

    if climax_window is not None and climax_window[1] < duration_sec - 1.0:
        tail_idx = round(climax_window[1] / bin_sec)
        if tail_idx < n_bins - 2 and float(np.mean(db_arr[tail_idx:])) < best_mean - 4.0:
            kind = (
                AudioSegmentKind.BREAKDOWN
                if climax_window[1] < duration_sec * 0.75
                else AudioSegmentKind.OUTRO
            )
            segments.append(
                AudioSegmentInfo(
                    segment_type=kind,
                    start_sec=climax_window[1],
                    end_sec=round(duration_sec, 2),
                    avg_energy_db=round(float(np.mean(db_arr[tail_idx:])), 2),
                    confidence=0.78,
                    notes="Dynamic release after peak energy",
                )
            )

    segments.sort(key=lambda s: (s.start_sec, s.segment_type.value))
    return segments, drops, climax_window, energy_curve


def classify_music_moods(
    bpm: float | None,
    percussive_ratio: float,
    spectral: dict[str, float],
    segments: list[AudioSegmentInfo],
) -> dict[MusicMood, float]:
    """Score all 12 MusicMood categories deterministically from acoustic DSP features."""
    energy = spectral["avg_energy"]
    dyn = _clamp01(spectral["dynamic_range_db"] / 18.0)
    centroid = spectral["spectral_centroid_hz"]
    bright = _clamp01((centroid - 350.0) / 1800.0)
    warm_dark = 1.0 - _clamp01((centroid - 250.0) / 1400.0)
    low_bass = _clamp01(spectral["low_band_ratio"] * 1.45)
    high_air = _clamp01(spectral["high_band_ratio"] * 2.2)
    smooth = 1.0 - percussive_ratio

    tempo_norm = _clamp01(((bpm or 85.0) - 65.0) / 95.0)
    has_buildup = any(s.segment_type == AudioSegmentKind.BUILD_UP for s in segments)
    has_drop = any(s.segment_type == AudioSegmentKind.DROP for s in segments)
    dramatic_arc = 0.14 if (has_buildup and has_drop) else 0.0
    quiet_calm_penalty = 0.30 * percussive_ratio * tempo_norm
    drive_boost = 0.14 * percussive_ratio if percussive_ratio > 0.45 else 0.0

    raw: dict[MusicMood, float] = {
        MusicMood.ENERGETIC: (
            0.28 * energy
            + 0.36 * percussive_ratio
            + 0.26 * tempo_norm
            + 0.10 * bright
            + drive_boost
        ),
        MusicMood.AGGRESSIVE: (
            0.26 * energy
            + 0.28 * low_bass
            + 0.32 * percussive_ratio
            + 0.14 * tempo_norm
            + drive_boost
        ),
        MusicMood.MOTIVATIONAL: (
            0.26 * energy
            + 0.24 * tempo_norm
            + 0.24 * percussive_ratio
            + 0.14 * bright
            + dramatic_arc
        ),
        MusicMood.INSPIRATIONAL: (
            0.28 * smooth
            + 0.24 * dyn
            + 0.18 * (1.0 - low_bass * 0.5)
            + 0.14 * energy
            + dramatic_arc
            - quiet_calm_penalty * 0.5
        ),
        MusicMood.CINEMATIC: (
            0.34 * dyn
            + 0.18 * low_bass
            + 0.30 * smooth
            + 0.10 * energy
            + dramatic_arc
            - quiet_calm_penalty * 0.6
        ),
        MusicMood.EMOTIONAL: (
            0.38 * smooth
            + 0.26 * dyn
            + 0.20 * warm_dark
            + 0.16 * (1.0 - percussive_ratio)
            - quiet_calm_penalty
        ),
        MusicMood.ATMOSPHERIC: (
            0.46 * smooth
            + 0.24 * (1.0 - energy * 0.55)
            + 0.16 * (1.0 - high_air * 0.5)
            + 0.14 * dyn
            - quiet_calm_penalty
        ),
        MusicMood.RELAXED: (
            0.42 * smooth
            + 0.32 * (1.0 - tempo_norm)
            + 0.16 * (1.0 - energy * 0.65)
            + 0.10 * warm_dark
            - quiet_calm_penalty
        ),
        MusicMood.ROMANTIC: (
            0.40 * smooth
            + 0.24 * warm_dark
            + 0.22 * (1.0 - tempo_norm * 0.7)
            + 0.14 * (1.0 - low_bass)
            - quiet_calm_penalty
        ),
        MusicMood.DARK: (
            0.32 * warm_dark
            + 0.30 * low_bass
            + 0.22 * smooth
            + 0.16 * dyn
            - quiet_calm_penalty * 1.1
        ),
        MusicMood.SUSPENSEFUL: (
            0.26 * dyn
            + 0.24 * warm_dark
            + 0.28 * low_bass
            + 0.22 * smooth
            + dramatic_arc
            - quiet_calm_penalty
        ),
        MusicMood.PLAYFUL: (
            0.42 * bright
            + 0.28 * percussive_ratio
            + 0.18 * (1.0 - low_bass)
            + 0.12 * high_air
        ),
    }
    return {mood: round(_clamp01(score), 3) for mood, score in raw.items()}


def analyze_music_file(
    audio_path: Path,
    track_id: str | None = None,
    title: str | None = None,
    artist: str | None = None,
    ffmpeg_path: str | None = None,
    tmp_root: Path | None = None,
) -> MusicTrackAnalysis:
    """Run full local DSP mood, tempo, beat, drop, and structure analysis on a music file."""
    samples, sr = _decode_audio_mono(audio_path, ffmpeg_path=ffmpeg_path, tmp_root=tmp_root)
    duration_sec = round(len(samples) / float(max(1, sr)), 3)

    bpm, beats, downbeats, percussive_ratio = _estimate_music_tempo_and_beats(samples, sr)
    grid = estimate_beat_grid(samples, sr)
    if grid.confidence >= _MIN_GRID_CONFIDENCE:
        # Uniform, phase-locked grid: no cumulative drift, unlike raw onset peaks.
        bpm = round(grid.bpm, 2)
        beats = [round(t, 3) for t in grid.beat_times()]
        downbeats = [round(t, 3) for t in grid.downbeat_times()]
    kept_grid: BeatGrid | None = None
    sections: list[MusicSection] = []
    grid_drops: list[DropPoint] = []
    blocks: list[GridBlock] = []
    if grid.confidence >= _MIN_GRID_CONFIDENCE:
        kept_grid = grid
        sections = detect_sections(samples, sr, grid)
        grid_drops = refine_drops(samples, sr, grid, find_drops(sections))
        blocks = grid_blocks(samples, sr, grid)
    spectral = _extract_spectral_profile(samples, sr)
    segments, drops, climax_win, energy_curve = detect_audio_segments(samples, sr, duration_sec)
    mood_scores = classify_music_moods(bpm, percussive_ratio, spectral, segments)

    ranked_moods = sorted(mood_scores.items(), key=lambda kv: kv[1], reverse=True)
    primary_mood = ranked_moods[0][0]
    secondary_mood = ranked_moods[1][0] if len(ranked_moods) > 1 else None

    # Sparse mid-band clash + lower percussive aggression -> more room for spoken dialogue
    mid_clash = spectral["mid_band_ratio"] * spectral["avg_energy"]
    speech_friendliness = _clamp01(1.0 - 0.55 * mid_clash - 0.35 * percussive_ratio)

    resolved_id = track_id or audio_path.stem
    return MusicTrackAnalysis(
        track_id=resolved_id,
        title=title or audio_path.stem.replace("_", " ").title(),
        artist=artist,
        source_path=str(audio_path),
        duration_sec=duration_sec,
        bpm_estimate=bpm,
        beat_timestamps=beats,
        downbeat_timestamps=downbeats,
        energy_curve=energy_curve,
        avg_energy=spectral["avg_energy"],
        dynamic_range_db=spectral["dynamic_range_db"],
        spectral_centroid_hz=spectral["spectral_centroid_hz"],
        low_band_ratio=spectral["low_band_ratio"],
        high_band_ratio=spectral["high_band_ratio"],
        percussive_ratio=percussive_ratio,
        mood_scores=mood_scores,
        primary_mood=primary_mood,
        secondary_mood=secondary_mood,
        segments=segments,
        drop_timestamps=drops,
        climax_window=climax_win,
        speech_friendliness=round(speech_friendliness, 3),
        beat_grid=kept_grid,
        sections=sections,
        grid_drops=grid_drops,
        grid_blocks=blocks,
        analysis_version=ANALYSIS_VERSION,
    )
