"""Analyze planned Reel footage to infer emotional arc, target BPM, and 12-mood needs."""

from __future__ import annotations

from typing import Literal

from app.models.analysis import CandidateMoment
from app.models.common import CameraMotionType, StoryRole
from app.models.media import AudioAnalysis, SceneSegment
from engine.genre_detection.registry import EditingPreset
from engine.music_intelligence.models import (
    EmotionalToneProfile,
    FootageMusicProfile,
    MusicMood,
)

# Genre-specific base affinities across the 12 moods (data-driven table avoids rigid if/elif)
_GENRE_MOOD_PRIORS: dict[str, dict[MusicMood, float]] = {
    "cinematic": {
        MusicMood.CINEMATIC: 0.90,
        MusicMood.EMOTIONAL: 0.78,
        MusicMood.ATMOSPHERIC: 0.75,
        MusicMood.INSPIRATIONAL: 0.65,
        MusicMood.SUSPENSEFUL: 0.48,
    },
    "motovlogging": {
        MusicMood.ENERGETIC: 0.88,
        MusicMood.AGGRESSIVE: 0.82,
        MusicMood.DARK: 0.68,
        MusicMood.MOTIVATIONAL: 0.62,
        MusicMood.SUSPENSEFUL: 0.45,
    },
    "travel": {
        MusicMood.INSPIRATIONAL: 0.86,
        MusicMood.ATMOSPHERIC: 0.78,
        MusicMood.ENERGETIC: 0.70,
        MusicMood.CINEMATIC: 0.68,
        MusicMood.RELAXED: 0.55,
    },
    "sports": {
        MusicMood.ENERGETIC: 0.92,
        MusicMood.MOTIVATIONAL: 0.86,
        MusicMood.AGGRESSIVE: 0.78,
        MusicMood.INSPIRATIONAL: 0.65,
        MusicMood.DARK: 0.50,
    },
    "vlog": {
        MusicMood.RELAXED: 0.78,
        MusicMood.PLAYFUL: 0.74,
        MusicMood.INSPIRATIONAL: 0.58,
        MusicMood.ATMOSPHERIC: 0.52,
        MusicMood.ROMANTIC: 0.44,
    },
    "educational": {
        MusicMood.MOTIVATIONAL: 0.72,
        MusicMood.RELAXED: 0.70,
        MusicMood.INSPIRATIONAL: 0.66,
        MusicMood.ATMOSPHERIC: 0.60,
        MusicMood.PLAYFUL: 0.42,
    },
    "comedy": {
        MusicMood.PLAYFUL: 0.92,
        MusicMood.ENERGETIC: 0.74,
        MusicMood.RELAXED: 0.48,
    },
    "product_beauty": {
        MusicMood.ATMOSPHERIC: 0.78,
        MusicMood.ROMANTIC: 0.72,
        MusicMood.PLAYFUL: 0.68,
        MusicMood.ENERGETIC: 0.62,
        MusicMood.CINEMATIC: 0.55,
    },
    "podcast_interview": {
        MusicMood.RELAXED: 0.76,
        MusicMood.ATMOSPHERIC: 0.72,
        MusicMood.MOTIVATIONAL: 0.62,
        MusicMood.EMOTIONAL: 0.58,
        MusicMood.INSPIRATIONAL: 0.56,
    },
    "mixed": {
        MusicMood.ENERGETIC: 0.68,
        MusicMood.INSPIRATIONAL: 0.65,
        MusicMood.CINEMATIC: 0.60,
        MusicMood.RELAXED: 0.55,
        MusicMood.PLAYFUL: 0.52,
    },
}

_GENRE_BPM_DEFAULTS: dict[str, tuple[int, int]] = {
    "cinematic": (74, 106),
    "motovlogging": (120, 148),
    "travel": (104, 128),
    "sports": (126, 156),
    "vlog": (86, 114),
    "educational": (88, 114),
    "comedy": (104, 130),
    "product_beauty": (106, 126),
    "podcast_interview": (78, 102),
    "mixed": (96, 126),
}


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _span_overlaps(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) - max(a0, b0) > 0.05


def analyze_footage_musical_profile(
    reel_id: str,
    effective_genre: str,
    scenes: list[SceneSegment],
    audio_analyses: dict[str, AudioAnalysis],
    candidates: list[CandidateMoment],
    target_duration_sec: float,
    genre_preset: EditingPreset | None = None,
) -> FootageMusicProfile:
    """Compute mood vector, emotional trajectory, BPM target, and preservation rules."""
    cand_spans = [sp for cand in candidates for sp in cand.narrative_unit.clip_spans]
    relevant_scene_ids = {sp.scene_id for sp in cand_spans}
    relevant_scenes = [
        sc for sc in scenes if not relevant_scene_ids or sc.scene_id in relevant_scene_ids
    ]
    if not relevant_scenes:
        relevant_scenes = scenes

    avg_motion = (
        sum(sc.motion_score for sc in relevant_scenes) / len(relevant_scenes)
        if relevant_scenes
        else 0.45
    )
    avg_exposure = (
        sum(sc.exposure_score for sc in relevant_scenes) / len(relevant_scenes)
        if relevant_scenes
        else 0.65
    )
    dynamic_camera = (
        sum(
            1
            for sc in relevant_scenes
            if sc.camera_motion_type
            in {CameraMotionType.DYNAMIC_ACTION, CameraMotionType.SHAKY_HANDHELD}
        )
        / max(1, len(relevant_scenes))
    )

    total_span_dur = sum(max(0.1, sp.end_sec - sp.start_sec) for sp in cand_spans) or 1.0
    speech_dur = 0.0
    engine_hits = 0
    ambient_hits = 0
    high_energy_hits = 0
    laughter_hits = 0
    beat_windows: list[float] = []

    timeline_cursor = 0.0
    climax_cursor = target_duration_sec * 0.65
    best_peak_score = -1.0

    for cand in candidates:
        cand_dur = sum(max(0.1, sp.end_sec - sp.start_sec) for sp in cand.narrative_unit.clip_spans)
        if (
            cand.narrative_unit.story_role == StoryRole.CLIMAX
            or cand.score.emotional_impact > best_peak_score
        ):
            best_peak_score = cand.score.emotional_impact
            climax_cursor = timeline_cursor + cand_dur * 0.55

        for sp in cand.narrative_unit.clip_spans:
            aa = audio_analyses.get(sp.asset_id)
            if aa is not None:
                for ts in aa.transcript_segments:
                    overlap = min(ts.end_sec, sp.end_sec) - max(ts.start_sec, sp.start_sec)
                    if overlap > 0.05:
                        speech_dur += overlap
                for evt in aa.acoustic_events:
                    if not _span_overlaps(evt.start_sec, evt.end_sec, sp.start_sec, sp.end_sec):
                        continue
                    if evt.event_type == "speech" and evt.confidence >= 0.5:
                        overlap = min(evt.end_sec, sp.end_sec) - max(evt.start_sec, sp.start_sec)
                        speech_dur = max(speech_dur, overlap)
                    elif evt.event_type == "engine_sound" and evt.confidence >= 0.45:
                        engine_hits += 1
                    elif evt.event_type == "high_energy":
                        high_energy_hits += 1
                    elif evt.event_type == "laughter":
                        laughter_hits += 1
                    elif evt.event_type in {"ambient", "music"}:
                        ambient_hits += 1
            if timeline_cursor > 0.2:
                beat_windows.append(round(timeline_cursor, 2))
            timeline_cursor += max(0.1, sp.end_sec - sp.start_sec)

    speech_ratio = _clamp01(speech_dur / total_span_dur)
    dialogue_heavy = speech_ratio >= 0.42 or (
        effective_genre in {"podcast_interview", "educational"} and speech_ratio >= 0.20
    )
    preserve_engine = effective_genre == "motovlogging" or engine_hits > 0
    preserve_ambient = (
        preserve_engine
        or ambient_hits > 0
        or effective_genre in {"travel", "vlog", "sports"}
    )

    # Combine genre priors with acoustic/visual signals across all 12 moods
    scores: dict[MusicMood, float] = {m: 0.22 for m in MusicMood}
    for m, prior in _GENRE_MOOD_PRIORS.get(effective_genre, _GENRE_MOOD_PRIORS["mixed"]).items():
        scores[m] = prior

    if avg_motion > 0.65 or dynamic_camera > 0.5 or high_energy_hits > 0:
        scores[MusicMood.ENERGETIC] += 0.16
        agg_boost = 0.12 if effective_genre in {"motovlogging", "sports"} else 0.05
        scores[MusicMood.AGGRESSIVE] += agg_boost
        scores[MusicMood.MOTIVATIONAL] += 0.08
    if avg_motion < 0.35 and speech_ratio > 0.35:
        scores[MusicMood.RELAXED] += 0.14
        scores[MusicMood.ATMOSPHERIC] += 0.10
        scores[MusicMood.AGGRESSIVE] -= 0.12
    if avg_exposure < 0.45:
        scores[MusicMood.DARK] += 0.14
        scores[MusicMood.CINEMATIC] += 0.08
        scores[MusicMood.SUSPENSEFUL] += 0.10
    if laughter_hits > 0:
        scores[MusicMood.PLAYFUL] += 0.18
    if preserve_engine:
        scores[MusicMood.AGGRESSIVE] += 0.12
        scores[MusicMood.ENERGETIC] += 0.10
        scores[MusicMood.RELAXED] -= 0.15

    normalized = {m: round(_clamp01(val), 3) for m, val in scores.items()}
    ranked = sorted(normalized.items(), key=lambda kv: kv[1], reverse=True)
    primary_mood = ranked[0][0]
    secondary_mood = ranked[1][0] if len(ranked) > 1 else None

    bpm_min, bpm_max = (
        genre_preset.bpm_range
        if genre_preset is not None
        else _GENRE_BPM_DEFAULTS.get(effective_genre, (95, 128))
    )
    if avg_motion > 0.72:
        bpm_min = min(160, bpm_min + 6)
        bpm_max = min(175, bpm_max + 8)
    ideal_bpm = round((bpm_min + bpm_max) / 2.0, 1)

    energy_target = _clamp01(0.35 + 0.45 * avg_motion + (0.12 if high_energy_hits > 0 else 0.0))
    if dialogue_heavy:
        energy_target = min(energy_target, 0.42)

    cut_density = round((len(cand_spans) / max(3.0, target_duration_sec)) * 60.0, 1)
    climax_ratio = round(_clamp01(climax_cursor / max(1.0, target_duration_sec)), 3)

    # Emotional arc trajectory matching emotional-arc-designer
    has_hook = any(c.narrative_unit.story_role == StoryRole.HOOK for c in candidates)
    has_payoff = any(
        c.narrative_unit.story_role in {StoryRole.PAYOFF, StoryRole.CLIMAX}
        for c in candidates
    )
    trajectory: Literal[
        "rising_climax",
        "sustained_high",
        "reflective_wave",
        "punchy_hook_payoff",
    ]
    if avg_motion >= 0.72 and not dialogue_heavy:
        trajectory = "sustained_high"
    elif has_hook and has_payoff:
        trajectory = "punchy_hook_payoff"
    elif climax_ratio >= 0.55:
        trajectory = "rising_climax"
    else:
        trajectory = "reflective_wave"

    entry_mood = (
        MusicMood.SUSPENSEFUL
        if has_hook and primary_mood in {MusicMood.CINEMATIC, MusicMood.DARK}
        else (secondary_mood or primary_mood)
    )
    peak_mood = primary_mood
    exit_mood = (
        MusicMood.INSPIRATIONAL
        if effective_genre in {"travel", "educational", "motivational"}
        else (MusicMood.RELAXED if dialogue_heavy else primary_mood)
    )
    arc_summary = (
        f"Enter {entry_mood.value}, build momentum through {effective_genre} beats to "
        f"{peak_mood.value} climax (~{int(climax_ratio * 100)}%), "
        f"and resolve cleanly ({exit_mood.value})."
    )

    sec_label = secondary_mood.value if secondary_mood else primary_mood.value
    reasons: list[str] = [
        f"Genre '{effective_genre}' favors {primary_mood.value}/{sec_label} "
        f"mood ({bpm_min}-{bpm_max} BPM)."
    ]
    if dialogue_heavy:
        reasons.append(
            f"Speech ratio {speech_ratio:.2f} requires dialogue-friendly underscore "
            "capped at moderate energy."
        )
    if preserve_engine:
        reasons.append(
            "Engine audio detected/expected; music complements throttle peaks cleanly."
        )

    return FootageMusicProfile(
        reel_id=reel_id,
        effective_genre=effective_genre,
        mood_scores=normalized,
        primary_mood=primary_mood,
        secondary_mood=secondary_mood,
        emotional_tone=EmotionalToneProfile(
            entry_mood=entry_mood,
            peak_mood=peak_mood,
            exit_mood=exit_mood,
            intensity_trajectory=trajectory,
            arc_summary=arc_summary,
        ),
        target_bpm_range=(bpm_min, bpm_max),
        ideal_bpm=ideal_bpm,
        energy_target=round(energy_target, 3),
        visual_cut_density_per_min=cut_density,
        speech_ratio=round(speech_ratio, 3),
        dialogue_heavy=dialogue_heavy,
        preserve_engine_audio=preserve_engine,
        preserve_ambient_audio=preserve_ambient,
        climax_time_ratio=climax_ratio,
        beat_windows_sec=beat_windows,
        reasoning=" ".join(reasons),
    )
