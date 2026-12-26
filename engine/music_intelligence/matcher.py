"""Seven-factor footage-to-music compatibility scorer and explainable selector."""

from __future__ import annotations

import math
from typing import Literal

from engine.music_intelligence.catalog import get_default_music_directions
from engine.music_intelligence.models import (
    AudioSegmentKind,
    FootageMusicProfile,
    MusicCandidate,
    MusicCompatibilityBreakdown,
    MusicMatchResult,
    MusicMood,
)

COMPATIBILITY_WEIGHTS: dict[str, float] = {
    "mood_compatibility": 0.22,
    "genre_compatibility": 0.16,
    "bpm_suitability": 0.16,
    "emotional_impact": 0.14,
    "story_compatibility": 0.12,
    "beat_alignment_opportunities": 0.10,
    "speech_and_ambient_compatibility": 0.10,
}


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _mood_similarity(profile: FootageMusicProfile, cand: MusicCandidate) -> float:
    if cand.analysis and cand.analysis.mood_scores:
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for mood in MusicMood:
            a = profile.mood_scores.get(mood, 0.0)
            b = cand.analysis.mood_scores.get(mood, 0.0)
            dot += a * b
            norm_a += a * a
            norm_b += b * b
        if norm_a > 0.0 and norm_b > 0.0:
            cosine = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
            primary_bonus = 0.12 if cand.target_mood == profile.primary_mood else 0.0
            return _clamp01(0.88 * cosine + primary_bonus)

    primary_score = profile.mood_scores.get(cand.target_mood, 0.25)
    sec_score = (
        profile.mood_scores.get(cand.secondary_mood, 0.25)
        if cand.secondary_mood is not None
        else primary_score
    )
    direct_bonus = 0.15 if cand.target_mood == profile.primary_mood else 0.0
    return _clamp01(0.62 * primary_score + 0.25 * sec_score + direct_bonus)


def _bpm_similarity(profile: FootageMusicProfile, cand: MusicCandidate) -> float:
    bpm = cand.bpm or (cand.analysis.bpm_estimate if cand.analysis else None)
    if bpm is None:
        return 0.80 if profile.dialogue_heavy else 0.55

    lo, hi = profile.target_bpm_range
    if lo <= bpm <= hi:
        dist_from_ideal = abs(bpm - profile.ideal_bpm) / max(8.0, (hi - lo) * 0.5)
        return _clamp01(1.0 - 0.18 * dist_from_ideal)

    edge_dist = min(abs(bpm - lo), abs(bpm - hi))
    # Consider half/double tempo partial affinity cleanly
    half_double = min(abs(bpm * 2.0 - profile.ideal_bpm), abs(bpm * 0.5 - profile.ideal_bpm))
    effective_dist = min(edge_dist, half_double * 1.35)
    return _clamp01(math.exp(-((effective_dist / 24.0) ** 2)))


def score_music_compatibility(
    profile: FootageMusicProfile,
    candidate: MusicCandidate,
) -> MusicCompatibilityBreakdown:
    """Evaluate a music candidate against Reel footage across all 7 criteria."""
    mood_score = _mood_similarity(profile, candidate)

    if profile.effective_genre in candidate.genre_tags:
        genre_score = 0.96
    elif "mixed" in candidate.genre_tags:
        genre_score = 0.65
    else:
        genre_score = 0.32

    bpm_score = _bpm_similarity(profile, candidate)

    # Emotional impact: align music energy target + climax presence with footage needs
    cand_energy = candidate.analysis.avg_energy if candidate.analysis else candidate.energy_level
    energy_diff = abs(cand_energy - profile.energy_target)
    climax_bonus = 0.12 if (candidate.analysis and candidate.analysis.climax_window) else 0.0
    emotional_score = _clamp01((1.0 - energy_diff * 1.15) * 0.88 + climax_bonus)

    # Story compatibility: does the track arc / segment profile serve build->payoff or calm flow?
    if candidate.analysis and candidate.analysis.segments:
        seg_kinds = {s.segment_type for s in candidate.analysis.segments}
        if profile.emotional_tone.intensity_trajectory in {"rising_climax", "punchy_hook_payoff"}:
            drop_hit = (
                AudioSegmentKind.DROP in seg_kinds or AudioSegmentKind.CLIMAX in seg_kinds
            )
            arc_fit = (
                0.65
                + (0.20 if AudioSegmentKind.BUILD_UP in seg_kinds else 0.0)
                + (0.15 if drop_hit else 0.0)
            )
        else:
            arc_fit = 0.85 if candidate.speech_friendliness >= 0.65 else 0.60
        story_score = _clamp01(arc_fit)
    else:
        story_score = _clamp01(0.55 + 0.45 * mood_score)

    # Beat alignment opportunities near candidate cut points
    if candidate.analysis and candidate.analysis.beat_timestamps and profile.beat_windows_sec:
        beats = candidate.analysis.beat_timestamps
        matched_windows = sum(
            1
            for w in profile.beat_windows_sec
            if any(abs((b % max(4.0, w + 1.0)) - w) <= 0.35 or abs(b - w) <= 0.35 for b in beats)
        )
        beat_align_score = _clamp01(0.45 + 0.55 * (matched_windows / len(profile.beat_windows_sec)))
    else:
        beat_align_score = _clamp01(0.40 + 0.50 * bpm_score)

    # Speech and original engine/ambient preservation compatibility
    sf = (
        candidate.analysis.speech_friendliness
        if candidate.analysis
        else candidate.speech_friendliness
    )
    if profile.dialogue_heavy:
        # Penalize aggressive low speech_friendliness tracks heavily when dialogue drives the Reel
        speech_amb_score = _clamp01(sf * (1.0 - max(0.0, cand_energy - 0.60) * 0.8))
    elif profile.preserve_engine_audio:
        # Engine audio sits rich in low-mids; moderate mid space + dynamic room works best
        speech_amb_score = _clamp01(0.50 + 0.45 * sf)
    else:
        speech_amb_score = _clamp01(0.60 + 0.35 * sf)

    composite = (
        COMPATIBILITY_WEIGHTS["mood_compatibility"] * mood_score
        + COMPATIBILITY_WEIGHTS["genre_compatibility"] * genre_score
        + COMPATIBILITY_WEIGHTS["bpm_suitability"] * bpm_score
        + COMPATIBILITY_WEIGHTS["emotional_impact"] * emotional_score
        + COMPATIBILITY_WEIGHTS["story_compatibility"] * story_score
        + COMPATIBILITY_WEIGHTS["beat_alignment_opportunities"] * beat_align_score
        + COMPATIBILITY_WEIGHTS["speech_and_ambient_compatibility"] * speech_amb_score
    )

    return MusicCompatibilityBreakdown(
        mood_compatibility=round(mood_score, 3),
        genre_compatibility=round(genre_score, 3),
        bpm_suitability=round(bpm_score, 3),
        emotional_impact=round(emotional_score, 3),
        story_compatibility=round(story_score, 3),
        beat_alignment_opportunities=round(beat_align_score, 3),
        speech_and_ambient_compatibility=round(speech_amb_score, 3),
        composite_score=round(_clamp01(composite), 3),
        weights_used=dict(COMPATIBILITY_WEIGHTS),
    )


def _can_embed(candidate: MusicCandidate) -> bool:
    """True for a track with sound that may be mixed into the exported reel."""
    return bool(candidate.embed_allowed and candidate.license_verified and candidate.track_path)


def select_best_music(
    profile: FootageMusicProfile,
    candidates: list[MusicCandidate] | None = None,
    embed: bool = True,
) -> MusicMatchResult:
    """Rank candidates against Reel footage and choose the best licensing-compliant option.

    A licensed track with sound always ranks above the built-in directions: those are advice
    without audio, so choosing one over the user's own song would export a silent reel.
    With ``embed`` off no music will be heard.  The pick stays the same, because the editor offers
    it again for the next cut; only the mode and the explanation say that nothing is mixed in.
    """
    pool = list(candidates) if candidates else get_default_music_directions()
    if not pool:
        pool = get_default_music_directions()

    scored: list[tuple[MusicCandidate, MusicCompatibilityBreakdown, bool]] = []
    for cand in pool:
        bd = score_music_compatibility(profile, cand)
        scored.append((cand, bd, _can_embed(cand)))

    scored.sort(key=lambda item: (item[2], item[1].composite_score), reverse=True)
    best_cand, best_bd, has_sound = scored[0]
    runner_ups = [(c.title, round(bd.composite_score, 3)) for c, bd, _ in scored[1:4]]

    mode: Literal["clean_export", "licensed_music_mix"] = (
        "licensed_music_mix" if embed and has_sound else "clean_export"
    )
    bpm_label = (
        f"{best_cand.bpm:.0f} BPM"
        if best_cand.bpm
        else f"{best_cand.bpm_range[0]}-{best_cand.bpm_range[1]} BPM"
    )
    preservation = (
        "Preserves engine audio highlights."
        if profile.preserve_engine_audio
        else (
            "Applies dialogue-first ducking ceiling."
            if profile.dialogue_heavy
            else "Balances ambient atmosphere and rhythmic accents."
        )
    )
    license_note = (
        "Mixed directly using verified licensed audio."
        if mode == "licensed_music_mix"
        else "Clean export mode (no commercial music embedded; direction guidance only)."
    )
    reasoning = (
        f"Selected '{best_cand.title}' ({best_cand.target_mood.value}, {bpm_label}) "
        f"with compatibility {best_bd.composite_score:.2f} "
        f"[mood={best_bd.mood_compatibility:.2f}, bpm={best_bd.bpm_suitability:.2f}, "
        f"speech/ambient={best_bd.speech_and_ambient_compatibility:.2f}]. "
        f"Emotional arc: {profile.emotional_tone.arc_summary} {preservation} {license_note}"
    )

    return MusicMatchResult(
        candidate=best_cand,
        compatibility=best_bd,
        recommended_output_mode=mode,
        selection_reasoning=reasoning,
        runner_ups=runner_ups,
    )
