"""Unit tests for V2 AI Music Intelligence Engine (TDD, real synthesized PCM signals)."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pytest

from app.models.analysis import CandidateMoment, ClipSpanRef, NarrativeUnit, ScoreBreakdown
from app.models.common import CameraMotionType, StoryRole
from app.models.media import AcousticEvent, AudioAnalysis, SceneSegment, TranscriptSegment
from engine.music_intelligence import (
    AudioSegmentKind,
    MusicCandidate,
    MusicMood,
    analyze_footage_musical_profile,
    analyze_music_file,
    build_user_track_candidate,
    get_default_music_directions,
    score_music_compatibility,
    select_best_music,
)


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 22050) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_kick_pulse_track(
    path: Path,
    duration_sec: float = 8.0,
    bpm: float = 128.0,
    sr: int = 22050,
    bright: bool = False,
) -> Path:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    signal = np.zeros(n, dtype=np.float32)
    beat_period = 60.0 / bpm
    beat_idx = 0
    while beat_idx * beat_period < duration_sec:
        onset = beat_idx * beat_period
        start = int(onset * sr)
        pulse_len = min(int(0.18 * sr), n - start)
        if pulse_len > 10:
            tau = np.arange(pulse_len, dtype=np.float32) / sr
            env = np.exp(-tau * (18.0 if bright else 14.0))
            if bright:
                tone = 0.65 * np.sin(2.0 * math.pi * 1650.0 * tau) + 0.35 * np.sin(
                    2.0 * math.pi * 3200.0 * tau
                )
            else:
                freq = 140.0 * np.exp(-tau * 12.0) + 55.0
                tone = 0.85 * np.sin(2.0 * math.pi * freq * tau) + 0.25 * np.sin(
                    2.0 * math.pi * 240.0 * tau
                )
            amp = 0.82 if beat_idx % 4 == 0 else 0.62
            signal[start : start + pulse_len] += amp * env * tone
        beat_idx += 1
    # Slight harmonic shimmer if bright, subtle sub hum if dark/aggressive
    signal += 0.06 * np.sin(2.0 * math.pi * (880.0 if bright else 95.0) * t)
    return _write_pcm16_wav(path, signal, sr=sr)


def _make_ambient_pad(path: Path, duration_sec: float = 8.0, sr: int = 22050) -> Path:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    swell = 0.5 + 0.4 * np.sin(2.0 * math.pi * (t / max(4.0, duration_sec)) - math.pi / 2.0)
    pad = (
        0.22 * np.sin(2.0 * math.pi * 220.0 * t)
        + 0.14 * np.sin(2.0 * math.pi * 330.0 * t)
        + 0.08 * np.sin(2.0 * math.pi * 440.0 * t)
    )
    return _write_pcm16_wav(path, swell * pad, sr=sr)


def _make_buildup_drop_track(path: Path, sr: int = 22050) -> Path:
    """10 s track: 0-2 intro, 2-5 rising build-up, 5-8 loud 125 BPM drop, 8-10 quiet outro/dip."""
    duration = 10.0
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.zeros(n, dtype=np.float32)

    # Intro (0-2 s): soft tone
    intro_mask = t < 2.0
    sig[intro_mask] = 0.07 * np.sin(2.0 * math.pi * 180.0 * t[intro_mask])

    # Build-up (2-5 s): steady rising sweep
    build_mask = (t >= 2.0) & (t < 5.0)
    bt = t[build_mask] - 2.0
    ramp = 0.08 + 0.25 * (bt / 3.0)
    sig[build_mask] = ramp * np.sin(2.0 * math.pi * (220.0 + 180.0 * bt) * bt)

    # Drop + Climax (5-8 s): punchy 125 BPM bass hits
    for step in range(7):
        onset = 5.0 + step * (60.0 / 125.0)
        if onset >= 8.0:
            break
        start = int(onset * sr)
        plen = min(int(0.22 * sr), n - start)
        tau = np.arange(plen, dtype=np.float32) / sr
        env = np.exp(-tau * 10.0)
        sig[start : start + plen] += 0.90 * env * np.sin(2.0 * math.pi * 80.0 * tau)
    drop_mask = (t >= 5.0) & (t < 8.0)
    sig[drop_mask] += 0.35 * np.sin(2.0 * math.pi * 110.0 * t[drop_mask])

    # Breakdown / Outro (8-10 s): soft tail
    out_mask = t >= 8.0
    ot = t[out_mask] - 8.0
    sig[out_mask] = 0.08 * np.exp(-ot * 0.9) * np.sin(2.0 * math.pi * 220.0 * ot)

    return _write_pcm16_wav(path, sig, sr=sr)


def _sample_candidate(
    cid: str = "cand_1",
    asset_id: str = "a1",
    start_sec: float = 0.0,
    end_sec: float = 6.0,
    role: StoryRole = StoryRole.CLIMAX,
) -> CandidateMoment:
    return CandidateMoment(
        candidate_id=cid,
        narrative_unit=NarrativeUnit(
            unit_id=f"u_{cid}",
            title="Peak Sequence",
            story_role=role,
            chronology_group="g1",
            chronology_order=0,
            clip_spans=[
                ClipSpanRef(
                    asset_id=asset_id,
                    scene_id="s1",
                    start_sec=start_sec,
                    end_sec=end_sec,
                )
            ],
            emotional_peaks=[start_sec + (end_sec - start_sec) * 0.6],
        ),
        score=ScoreBreakdown(
            storytelling_potential=0.8,
            visual_interest=0.85,
            audio_quality=0.8,
            emotional_impact=0.85,
            hook_potential=0.8,
            editing_suitability=0.82,
            composite_score=0.82,
        ),
        estimated_duration_sec=end_sec - start_sec,
    )


def test_music_analyzer_12_moods_and_bpm(tmp_path: Path) -> None:
    wav_path = _make_kick_pulse_track(tmp_path / "kick_128.wav", duration_sec=8.0, bpm=128.0)
    analysis = analyze_music_file(wav_path, track_id="trk_128", title="Turbo Pulse")

    assert len(MusicMood) == 12
    assert set(analysis.mood_scores.keys()) == set(MusicMood)
    assert all(0.0 <= val <= 1.0 for val in analysis.mood_scores.values())
    assert analysis.bpm_estimate is not None
    assert 115.0 <= analysis.bpm_estimate <= 140.0
    assert len(analysis.beat_timestamps) >= 6
    assert len(analysis.downbeat_timestamps) >= 1
    assert analysis.primary_mood in {
        MusicMood.ENERGETIC,
        MusicMood.AGGRESSIVE,
        MusicMood.MOTIVATIONAL,
    }
    assert analysis.percussive_ratio > 0.25


def test_music_analyzer_distinguishes_ambient_and_playful(tmp_path: Path) -> None:
    ambient_wav = _make_ambient_pad(tmp_path / "ambient.wav")
    playful_wav = _make_kick_pulse_track(tmp_path / "playful.wav", bpm=116.0, bright=True)

    amb = analyze_music_file(ambient_wav, track_id="amb")
    ply = analyze_music_file(playful_wav, track_id="ply")

    assert amb.primary_mood in {
        MusicMood.ATMOSPHERIC,
        MusicMood.RELAXED,
        MusicMood.CINEMATIC,
        MusicMood.EMOTIONAL,
        MusicMood.ROMANTIC,
    }
    assert amb.speech_friendliness > ply.speech_friendliness * 0.85
    assert ply.mood_scores[MusicMood.PLAYFUL] > amb.mood_scores[MusicMood.PLAYFUL]
    assert ply.spectral_centroid_hz > amb.spectral_centroid_hz


def test_music_analyzer_detects_buildup_drop_climax_breakdown(tmp_path: Path) -> None:
    drop_wav = _make_buildup_drop_track(tmp_path / "buildup_drop.wav")
    analysis = analyze_music_file(drop_wav, track_id="drop_trk")

    kinds = {seg.segment_type for seg in analysis.segments}
    assert AudioSegmentKind.BUILD_UP in kinds
    assert AudioSegmentKind.DROP in kinds or len(analysis.drop_timestamps) >= 1
    assert AudioSegmentKind.CLIMAX in kinds
    assert any(4.3 <= ts <= 6.0 for ts in analysis.drop_timestamps)


def test_footage_musical_profile_adapts_by_genre_and_preserves_audio() -> None:
    scenes = [
        SceneSegment(
            scene_id="s1",
            asset_id="a1",
            start_sec=0.0,
            end_sec=6.0,
            sharpness_score=0.8,
            exposure_score=0.75,
            motion_score=0.82,
            camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
            has_face=False,
        )
    ]
    moto_audio = {
        "a1": AudioAnalysis(
            asset_id="a1",
            acoustic_events=[
                AcousticEvent(
                    event_type="engine_sound",
                    start_sec=0.0,
                    end_sec=5.5,
                    confidence=0.9,
                    energy_db=-14.0,
                )
            ],
            rms_db=-15.0,
            snr_db=18.0,
            silence_ratio=0.05,
            audio_quality_score=0.85,
        )
    }
    moto_profile = analyze_footage_musical_profile(
        reel_id="reel_moto",
        effective_genre="motovlogging",
        scenes=scenes,
        audio_analyses=moto_audio,
        candidates=[_sample_candidate()],
        target_duration_sec=15.0,
    )
    assert moto_profile.preserve_engine_audio is True
    assert moto_profile.primary_mood in {MusicMood.ENERGETIC, MusicMood.AGGRESSIVE, MusicMood.DARK}
    assert moto_profile.target_bpm_range[1] >= 130
    assert moto_profile.emotional_tone.arc_summary

    podcast_audio = {
        "a1": AudioAnalysis(
            asset_id="a1",
            transcript_segments=[
                TranscriptSegment(
                    start_sec=0.2,
                    end_sec=5.5,
                    text="Here is why system architecture matters.",
                )
            ],
            acoustic_events=[
                AcousticEvent(
                    event_type="speech",
                    start_sec=0.2,
                    end_sec=5.5,
                    confidence=0.95,
                    energy_db=-18.0,
                )
            ],
            rms_db=-18.0,
            snr_db=22.0,
            silence_ratio=0.05,
            audio_quality_score=0.9,
        )
    }
    pod_profile = analyze_footage_musical_profile(
        reel_id="reel_pod",
        effective_genre="podcast_interview",
        scenes=[
            scenes[0].model_copy(
                update={
                    "motion_score": 0.15,
                    "camera_motion_type": CameraMotionType.STATIC,
                    "has_face": True,
                }
            )
        ],
        audio_analyses=podcast_audio,
        candidates=[_sample_candidate()],
        target_duration_sec=18.0,
    )
    assert pod_profile.dialogue_heavy is True
    assert pod_profile.energy_target < moto_profile.energy_target


def test_music_compatibility_7_factors_and_licensing_gate(tmp_path: Path) -> None:
    fast_wav = _make_kick_pulse_track(tmp_path / "fast_action.wav", bpm=136.0)
    calm_wav = _make_ambient_pad(tmp_path / "calm_pad.wav")

    fast_analysis = analyze_music_file(fast_wav, track_id="fast")
    calm_analysis = analyze_music_file(calm_wav, track_id="calm")

    # Unverified user track must NOT allow embedding!
    with pytest.raises(ValueError, match="license_verified"):
        build_user_track_candidate(
            track_path=fast_wav,
            analysis=fast_analysis,
            license_verified=False,
            license_terms="Unknown",
        )

    fast_cand = build_user_track_candidate(
        track_path=fast_wav,
        analysis=fast_analysis,
        license_verified=True,
        license_terms="Creator owns stem",
        genre_tags=["sports", "motovlogging"],
    )
    calm_cand = build_user_track_candidate(
        track_path=calm_wav,
        analysis=calm_analysis,
        license_verified=True,
        license_terms="Creator owns pad",
        genre_tags=["cinematic", "podcast_interview"],
    )

    sports_profile = analyze_footage_musical_profile(
        reel_id="reel_sports",
        effective_genre="sports",
        scenes=[
            SceneSegment(
                scene_id="s1",
                asset_id="a1",
                start_sec=0.0,
                end_sec=6.0,
                motion_score=0.88,
                camera_motion_type=CameraMotionType.DYNAMIC_ACTION,
            )
        ],
        audio_analyses={
            "a1": AudioAnalysis(
                asset_id="a1",
                acoustic_events=[
                    AcousticEvent(
                        event_type="high_energy",
                        start_sec=1.0,
                        end_sec=5.0,
                        confidence=0.9,
                    )
                ],
            )
        },
        candidates=[_sample_candidate()],
        target_duration_sec=12.0,
    )

    bd_fast = score_music_compatibility(sports_profile, fast_cand)
    bd_calm = score_music_compatibility(sports_profile, calm_cand)
    assert pytest.approx(sum(bd_fast.weights_used.values()), abs=1e-6) == 1.0
    assert len(bd_fast.weights_used) == 7
    assert bd_fast.composite_score > bd_calm.composite_score

    result = select_best_music(sports_profile, [calm_cand, fast_cand])
    assert result.candidate.candidate_id == fast_cand.candidate_id
    assert result.recommended_output_mode == "licensed_music_mix"
    assert "BPM" in result.selection_reasoning or "mood" in result.selection_reasoning.lower()

    # Clean direction defaults (never embed commercial music)
    directions = get_default_music_directions()
    assert len(directions) >= 10
    clean_result = select_best_music(sports_profile, directions)
    assert clean_result.recommended_output_mode == "clean_export"
    assert isinstance(clean_result.candidate, MusicCandidate)


def test_a_song_the_user_supplied_beats_a_direction_without_sound(tmp_path: Path) -> None:
    """Built-in directions hold no audio: preferring one would leave the reel silent."""
    wav = _make_kick_pulse_track(tmp_path / "song.wav", bpm=100.0)
    song = build_user_track_candidate(
        track_path=wav,
        analysis=analyze_music_file(wav),
        license_verified=True,
        license_terms="Creator owns song",
        genre_tags=["mixed"],
    )
    for genre in ("sports", "cinematic", "travel", "mixed"):
        profile = analyze_footage_musical_profile(
            reel_id="r",
            effective_genre=genre,
            scenes=[],
            audio_analyses={},
            candidates=[_sample_candidate()],
            target_duration_sec=30.0,
        )
        result = select_best_music(profile, [*get_default_music_directions(), song])
        assert result.candidate.candidate_id == song.candidate_id, genre
        assert result.recommended_output_mode == "licensed_music_mix"
        # Without the right to use it, the song may not be mixed in.
        unlicensed = song.model_copy(update={"license_verified": False, "embed_allowed": False})
        clean = select_best_music(profile, [*get_default_music_directions(), unlicensed])
        assert clean.recommended_output_mode == "clean_export"
        # In a reel made without music it stays the pick, but is not said to be mixed in: the
        # editor offers the pick again next time, and a direction there would mean silence.
        silent = select_best_music(profile, [*get_default_music_directions(), song], embed=False)
        assert silent.candidate.candidate_id == song.candidate_id
        assert silent.recommended_output_mode == "clean_export"
        assert "Mixed directly" not in silent.selection_reasoning
