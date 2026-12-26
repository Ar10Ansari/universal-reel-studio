"""Ball-and-bat style strikes: loud, sharp hits that stand alone, heard while the picture moves."""

from __future__ import annotations

from app.models.media import AudioAnalysis, ImpactMoment, SceneSegment
from engine.audio_intelligence.impacts import MAX_IMPACTS, impact_limit

# The detector's threshold is relative to each clip, so every clip yields some "impacts".
# These limits are absolute: a real strike is near full scale, sharp, and far above the clip.
MIN_PEAK_DB = -12.0
MIN_SHARPNESS = 0.60
MIN_ABOVE_CLIP_DB = 18.0
# Hammering, chopping, drums, clapping and applause repeat faster than this; a ball in play
# does not.  One rule replaces separate tests for rate, runs and regularity.
MIN_GAP_SEC = 1.0
COMPARABLE_DB = 12.0  # a neighbour this much quieter does not count as a repeat

MIN_STRIKES_PER_CLIP = 2
MIN_STRIKES = 4
MIN_CLIP_SHARE = 0.30  # one odd bang does not make a project; strikes must run through it
FULL_CLIP_SHARE = 0.40


def _in_moving_scene(time_sec: float, scenes: list[SceneSegment]) -> bool:
    return any(
        s.start_sec <= time_sec <= s.end_sec and "high_motion" in s.visual_tags for s in scenes
    )


def isolated_strikes(audio: AudioAnalysis, scenes: list[SceneSegment]) -> list[ImpactMoment]:
    """Strikes of one clip.  ``scenes`` are that clip's scenes."""
    events = audio.impact_events
    # The list was cut by the length of the sound, which may end before the picture does.
    clip_sec = (
        audio.acoustic_events[-1].end_sec
        if audio.acoustic_events
        else max((s.end_sec for s in scenes), default=0.0)
    )
    # Exactly MAX_IMPACTS is what every clip was cut to before long clips could keep more.
    if len(events) == MAX_IMPACTS or len(events) >= impact_limit(clip_sec):
        return []  # the stored list is cut off: the gaps between its events mean nothing
    return [
        e
        for i, e in enumerate(events)
        if e.peak_db >= MIN_PEAK_DB
        and e.sharpness >= MIN_SHARPNESS
        and e.peak_db - audio.rms_db >= MIN_ABOVE_CLIP_DB
        and _in_moving_scene(e.time_sec, scenes)
        and not any(
            j != i
            and abs(o.time_sec - e.time_sec) < MIN_GAP_SEC
            and o.peak_db >= e.peak_db - COMPARABLE_DB
            for j, o in enumerate(events)
        )
    ]


def strike_cue(audio_analyses: list[AudioAnalysis], scenes: list[SceneSegment]) -> float:
    """How clearly strikes run through the footage, 0..1.

    Sound cannot tell a bat from an axe: isolated wood chopping or dropped pans filmed with a
    moving camera also score.  It is evidence for a genre, not proof of a sport.
    """
    by_asset: dict[str, list[SceneSegment]] = {}
    for scene in scenes:
        by_asset.setdefault(scene.asset_id, []).append(scene)
    # Songs in the folder have no picture: they can never show a strike, so they do not count.
    counts = [
        len(isolated_strikes(a, by_asset[a.asset_id]))
        for a in audio_analyses
        if a.asset_id in by_asset
    ]
    clips = [n for n in counts if n >= MIN_STRIKES_PER_CLIP]
    if not counts or sum(clips) < MIN_STRIKES:
        return 0.0
    share = len(clips) / len(counts)
    return min(1.0, share / FULL_CLIP_SHARE) if share >= MIN_CLIP_SHARE else 0.0
