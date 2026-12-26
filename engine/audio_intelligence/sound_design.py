"""Context-aware genre sound design planner preserving speech and original highlights."""

from __future__ import annotations

from dataclasses import dataclass

from app.models.common import GraphicsIntensity
from app.models.media import AudioAnalysis
from app.models.plan import (
    BeatSyncDecision,
    GraphicOverlaySpec,
    GraphicType,
    TimelineSegmentPlan,
    TransitionType,
)
from engine.music_intelligence.models import FootageMusicProfile


@dataclass(frozen=True)
class GenreSoundRule:
    """Data-driven sound design strategy per genre."""

    profile_name: str
    transition_sfx: str
    accent_sfx: str
    sfx_gain_db: float
    min_gap_sec: float
    preserve_original_default: bool
    notes: str


_GENRE_SOUND_RULES: dict[str, GenreSoundRule] = {
    "motovlogging": GenreSoundRule(
        profile_name="motovlogging_v2",
        transition_sfx="whoosh",
        accent_sfx="impact",
        sfx_gain_db=-9.5,
        min_gap_sec=1.2,
        preserve_original_default=True,
        notes="Preserves engine & exhaust audio; pairs subtle whoosh/impacts around transitions.",
    ),
    "travel": GenreSoundRule(
        profile_name="travel_v2",
        transition_sfx="whoosh",
        accent_sfx="chime_cue",
        sfx_gain_db=-10.0,
        min_gap_sec=1.5,
        preserve_original_default=True,
        notes=(
            "Blends natural ambient atmosphere with location transitions and atmospheric chimes."
        ),
    ),
    "sports": GenreSoundRule(
        profile_name="sports_v2",
        transition_sfx="impact",
        accent_sfx="bass_drop",
        sfx_gain_db=-8.0,
        min_gap_sec=0.9,
        preserve_original_default=True,
        notes=(
            "Adds crisp action impacts and drop accents on beats while preserving crowd/voice cues."
        ),
    ),
    "educational": GenreSoundRule(
        profile_name="educational_v2",
        transition_sfx="pop",
        accent_sfx="chime_cue",
        sfx_gain_db=-12.0,
        min_gap_sec=1.8,
        preserve_original_default=True,
        notes="Prioritizes crisp voice intelligibility; adds restrained chimes on data takeaways.",
    ),
    "product_beauty": GenreSoundRule(
        profile_name="product_beauty_v2",
        transition_sfx="shutter_click",
        accent_sfx="whoosh",
        sfx_gain_db=-10.5,
        min_gap_sec=1.1,
        preserve_original_default=True,
        notes="Uses refined shutter/whoosh accents matched to product feature reveals.",
    ),
    "comedy": GenreSoundRule(
        profile_name="comedy_v2",
        transition_sfx="pop",
        accent_sfx="shutter_click",
        sfx_gain_db=-9.0,
        min_gap_sec=1.0,
        preserve_original_default=True,
        notes="Timing-led comedy pops and snap accents without cutting natural laughter.",
    ),
    "podcast_interview": GenreSoundRule(
        profile_name="podcast_interview_v2",
        transition_sfx="pop",
        accent_sfx="pop",
        sfx_gain_db=-13.5,
        min_gap_sec=2.5,
        preserve_original_default=True,
        notes="Dialogue-first clarity: minimal underscore/SFX, preserves conversational pacing.",
    ),
    "cinematic": GenreSoundRule(
        profile_name="cinematic_v2",
        transition_sfx="riser",
        accent_sfx="bass_drop",
        sfx_gain_db=-10.0,
        min_gap_sec=1.6,
        preserve_original_default=True,
        notes="Dramatic risers and atmospheric spacing tailored to visual storytelling.",
    ),
    "vlog": GenreSoundRule(
        profile_name="vlog_v2",
        transition_sfx="pop",
        accent_sfx="whoosh",
        sfx_gain_db=-11.5,
        min_gap_sec=1.6,
        preserve_original_default=True,
        notes="Natural lifestyle mix with light conversational pops.",
    ),
}

_DEFAULT_RULE = GenreSoundRule(
    profile_name="universal_v2",
    transition_sfx="whoosh",
    accent_sfx="pop",
    sfx_gain_db=-10.5,
    min_gap_sec=1.4,
    preserve_original_default=True,
    notes="Balanced universal mix prioritizing spoken audio and clear transitions.",
)


def _compute_dialogue_duck_windows(
    segments: list[TimelineSegmentPlan],
    audio_map: dict[str, AudioAnalysis],
) -> list[tuple[float, float]]:
    windows: list[tuple[float, float]] = []
    out_cursor = 0.0
    for seg in segments:
        aa = audio_map.get(seg.asset_id)
        if aa:
            for ts in aa.transcript_segments:
                ov_in = max(seg.source_in, ts.start_sec)
                ov_out = min(seg.source_out, ts.end_sec)
                if ov_out - ov_in > 0.15:
                    w0 = max(0.0, out_cursor + seg.source_to_output(ov_in) - 0.12)
                    w1 = out_cursor + seg.source_to_output(ov_out) + 0.12
                    windows.append((round(w0, 3), round(w1, 3)))
            for evt in aa.acoustic_events:
                if evt.event_type == "speech" and evt.confidence >= 0.58:
                    ov_in = max(seg.source_in, evt.start_sec)
                    ov_out = min(seg.source_out, evt.end_sec)
                    if ov_out - ov_in > 0.25:
                        w0 = max(0.0, out_cursor + seg.source_to_output(ov_in) - 0.10)
                        w1 = out_cursor + seg.source_to_output(ov_out) + 0.10
                        windows.append((round(w0, 3), round(w1, 3)))
        out_cursor += seg.output_duration_sec

    if not windows:
        return []

    windows.sort()
    merged: list[tuple[float, float]] = [windows[0]]
    for s_t, e_t in windows[1:]:
        p_s, p_e = merged[-1]
        if s_t <= p_e + 0.25:
            merged[-1] = (p_s, max(p_e, e_t))
        else:
            merged.append((s_t, e_t))
    return merged


def _overlaps_windows(t_sec: float, windows: list[tuple[float, float]]) -> bool:
    return any((w0 + 0.08) <= t_sec <= (w1 - 0.08) for w0, w1 in windows)


def build_genre_sound_design_plan(
    effective_genre: str,
    segments: list[TimelineSegmentPlan],
    graphics: list[GraphicOverlaySpec],
    audio_map: dict[str, AudioAnalysis],
    profile: FootageMusicProfile,
    intensity: GraphicsIntensity,
    beat_decisions: list[BeatSyncDecision],
) -> tuple[list[dict[str, float | str]], list[tuple[float, float]], str, str]:
    """Generate spaced, dialogue-safe SFX cues and duck windows per genre."""
    rule = _GENRE_SOUND_RULES.get(effective_genre, _DEFAULT_RULE)
    duck_windows = _compute_dialogue_duck_windows(segments, audio_map)

    candidates: list[dict[str, float | str]] = []
    cursor_t = 0.0
    for idx, seg in enumerate(segments):
        if idx > 0 and seg.transition_in != TransitionType.HARD_CUT:
            has_drop = any(
                d.decision_type == "drop_transition" and abs(d.timestamp_sec - cursor_t) <= 0.3
                for d in beat_decisions
            )
            cue_name = "bass_drop" if has_drop else rule.transition_sfx
            candidates.append(
                {
                    "cue": cue_name,
                    "time_sec": round(max(0.0, cursor_t - 0.10), 3),
                    "gain_db": rule.sfx_gain_db,
                }
            )
        if seg.freeze_at_end_sec >= 0.5 and intensity != GraphicsIntensity.MINIMAL:
            raw_end = cursor_t + seg.output_duration_sec - seg.freeze_at_end_sec
            freeze_t = round(max(0.0, raw_end), 3)
            candidates.append(
                {
                    "cue": "shutter_click",
                    "time_sec": freeze_t,
                    "gain_db": rule.sfx_gain_db - 1.0,
                }
            )
        cursor_t += seg.output_duration_sec

    if intensity != GraphicsIntensity.MINIMAL:
        accent_types = {GraphicType.DATA_CARD, GraphicType.SCOREBOARD, GraphicType.CALLOUT}
        for ov in graphics:
            if ov.graphic_type in accent_types:
                t_c = round(ov.start_sec, 3)
                pod_clash = (
                    effective_genre == "podcast_interview"
                    and _overlaps_windows(t_c, duck_windows)
                )
                if not pod_clash:
                    candidates.append(
                        {
                            "cue": rule.accent_sfx,
                            "time_sec": t_c,
                            "gain_db": rule.sfx_gain_db - 2.0,
                        }
                    )

    # Space SFX cleanly to avoid cluttering spoken sentences or overlapping peaks
    candidates.sort(key=lambda c: float(c["time_sec"]))
    spaced: list[dict[str, float | str]] = []
    last_t = -99.0
    for item in candidates:
        t_val = float(item["time_sec"])
        if t_val - last_t < rule.min_gap_sec:
            continue
        if effective_genre in {"podcast_interview", "educational"} and _overlaps_windows(
            t_val, duck_windows
        ):
            item["gain_db"] = min(-14.0, float(item.get("gain_db", -12.0)))
        spaced.append(item)
        last_t = t_val

    notes = f"{rule.notes} {profile.reasoning}".strip()
    return spaced, duck_windows, rule.profile_name, notes
