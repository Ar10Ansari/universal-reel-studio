"""Intelligent beat-synced editing engine with strict dialogue preservation."""

from __future__ import annotations

from app.models.common import GraphicsIntensity
from app.models.media import AudioAnalysis, MediaAsset
from app.models.plan import (
    BeatSyncDecision,
    GraphicOverlaySpec,
    TimelineSegmentPlan,
    TransitionType,
)
from engine.music_intelligence.models import FootageMusicProfile, MusicMatchResult


def _span_has_dialogue(
    asset_id: str,
    src_in: float,
    src_out: float,
    audio_map: dict[str, AudioAnalysis],
    margin_sec: float = 0.25,
) -> bool:
    aa = audio_map.get(asset_id)
    if aa is None:
        return False
    lo = max(0.0, src_in - margin_sec)
    hi = src_out + margin_sec
    for seg in aa.transcript_segments:
        if min(seg.end_sec, hi) - max(seg.start_sec, lo) > 0.12:
            return True
    for evt in aa.acoustic_events:
        if (
            evt.event_type == "speech"
            and evt.confidence >= 0.55
            and min(evt.end_sec, hi) - max(evt.start_sec, lo) > 0.15
        ):
            return True
    return False


def _point_in_dialogue(
    asset_id: str,
    point_sec: float,
    audio_map: dict[str, AudioAnalysis],
    margin_sec: float = 0.22,
) -> bool:
    aa = audio_map.get(asset_id)
    if aa is None:
        return False
    for seg in aa.transcript_segments:
        if (seg.start_sec + 0.08) <= point_sec <= (seg.end_sec - 0.08):
            return True
        if abs(point_sec - seg.end_sec) <= margin_sec * 0.4:
            return False
    for evt in aa.acoustic_events:
        if (
            evt.event_type == "speech"
            and evt.confidence >= 0.6
            and (evt.start_sec + 0.1) <= point_sec <= (evt.end_sec - 0.1)
        ):
            return True
    return False


def _nearest_beat(
    target_t: float,
    beats: list[float],
    max_shift_sec: float = 0.42,
) -> float | None:
    if not beats:
        return None
    best = min(beats, key=lambda b: abs(b - target_t))
    if abs(best - target_t) <= max_shift_sec and abs(best - target_t) >= 0.04:
        return round(best, 3)
    return None


def _collect_beat_grid(
    music_match: MusicMatchResult,
    audio_map: dict[str, AudioAnalysis],
) -> tuple[list[float], list[float]]:
    cand_analysis = music_match.candidate.analysis
    if cand_analysis and cand_analysis.beat_timestamps:
        beats = sorted(cand_analysis.beat_timestamps)
        drops = sorted(cand_analysis.drop_timestamps)
        return beats, drops

    all_beats: list[float] = []
    for aa in audio_map.values():
        all_beats.extend(aa.beat_timestamps)
    if all_beats:
        return sorted(set(all_beats)), []

    bpm = music_match.candidate.bpm or 120.0
    step = 60.0 / max(60.0, bpm)
    synth_beats = [round(i * step, 3) for i in range(1, 90) if i * step <= 60.0]
    return synth_beats, []


def apply_beat_synced_editing(
    segments: list[TimelineSegmentPlan],
    graphics: list[GraphicOverlaySpec],
    audio_map: dict[str, AudioAnalysis],
    asset_map: dict[str, MediaAsset],
    profile: FootageMusicProfile,
    music_match: MusicMatchResult,
    intensity: GraphicsIntensity,
    effective_genre: str,
) -> tuple[
    list[TimelineSegmentPlan],
    list[GraphicOverlaySpec],
    list[BeatSyncDecision],
]:
    """Align non-dialogue cuts, drops, speed dynamics, and graphics to musical beats."""
    beats, drops = _collect_beat_grid(music_match, audio_map)
    new_segments: list[TimelineSegmentPlan] = []
    decisions: list[BeatSyncDecision] = []

    timeline_t = 0.0
    for idx, seg in enumerate(segments):
        updated = seg.model_copy()
        asset = asset_map.get(seg.asset_id)
        max_asset_dur = asset.duration_sec if asset and asset.duration_sec > 0 else 9999.0
        has_dialogue = _span_has_dialogue(seg.asset_id, seg.source_in, seg.source_out, audio_map)

        # 1. Check beat/drop transition alignment at segment entry
        drop_near_entry = any(abs(d - timeline_t) <= 0.55 for d in drops)
        if idx > 0 and not has_dialogue and not profile.dialogue_heavy and drop_near_entry:
            chosen_trans = (
                TransitionType.WHIP_PAN
                if effective_genre in {"motovlogging", "travel", "product_beauty"}
                else TransitionType.FLASH_CUT
            )
            updated.transition_in = chosen_trans
            decisions.append(
                BeatSyncDecision(
                    timestamp_sec=round(timeline_t, 3),
                    decision_type="drop_transition",
                    dialogue_guarded=False,
                    rationale=(
                        f"Matched musical drop near {timeline_t:.2f}s with {chosen_trans.value}."
                    ),
                )
            )
        elif has_dialogue and beats:
            decisions.append(
                BeatSyncDecision(
                    timestamp_sec=round(timeline_t, 3),
                    decision_type="dialogue_pause_preserved",
                    dialogue_guarded=True,
                    rationale="Preserved natural spoken phrasing/pauses over forced beat cutting.",
                )
            )

        # 2. Snap out-point onto musical beat ONLY outside active spoken dialogue
        projected_end = timeline_t + updated.output_duration_sec
        if not has_dialogue and not profile.dialogue_heavy and beats:
            beat_match = _nearest_beat(projected_end, beats, max_shift_sec=0.40)
            if beat_match is not None:
                delta = beat_match - projected_end
                new_out = min(max_asset_dur, updated.source_out + delta * updated.speed)
                if new_out - updated.source_in >= 1.35:
                    if _point_in_dialogue(seg.asset_id, new_out, audio_map):
                        decisions.append(
                            BeatSyncDecision(
                                timestamp_sec=round(projected_end, 3),
                                decision_type="dialogue_pause_preserved",
                                dialogue_guarded=True,
                                rationale=(
                                    "Blocked mid-dialogue beat snap to protect speech integrity."
                                ),
                            )
                        )
                    else:
                        old_end = projected_end
                        updated.source_out = round(new_out, 3)
                        decisions.append(
                            BeatSyncDecision(
                                timestamp_sec=round(beat_match, 3),
                                decision_type="beat_cut",
                                beat_snapped_from_sec=round(old_end, 3),
                                dialogue_guarded=False,
                                rationale=(
                                    f"Snapped segment cut to musical beat at {beat_match:.2f}s."
                                ),
                            )
                        )
        elif _point_in_dialogue(seg.asset_id, updated.source_out, audio_map):
            decisions.append(
                BeatSyncDecision(
                    timestamp_sec=round(projected_end, 3),
                    decision_type="dialogue_pause_preserved",
                    dialogue_guarded=True,
                    rationale="Skipped beat snapping inside active spoken sentence.",
                )
            )

        # 3. Expressive pacing (speed ramp build-up / slow-motion climax / brief freeze)
        if (
            not has_dialogue
            and not profile.dialogue_heavy
            and intensity != GraphicsIntensity.MINIMAL
        ):
            raw_dur = updated.source_out - updated.source_in
            is_last = idx == len(segments) - 1
            if idx == 0 and raw_dur >= 2.2 and effective_genre in {
                "sports",
                "motovlogging",
                "travel",
                "product_beauty",
            }:
                updated.speed = 1.22
                decisions.append(
                    BeatSyncDecision(
                        timestamp_sec=round(timeline_t, 3),
                        decision_type="build_up_ramp",
                        dialogue_guarded=False,
                        rationale=(
                            "Subtle 1.22x speed ramp accelerates non-dialogue build-up into drop."
                        ),
                    )
                )
            elif (
                "climax" in updated.rationale.lower() or is_last
            ) and raw_dur >= 2.0 and profile.energy_target >= 0.65:
                if updated.speed == 1.0:
                    updated.speed = 0.80
                    decisions.append(
                        BeatSyncDecision(
                            timestamp_sec=round(timeline_t, 3),
                            decision_type="slow_mo_emphasis",
                            dialogue_guarded=False,
                            rationale="Applied 0.80x slow-motion emphasis on visual climax.",
                        )
                    )
                if (
                    is_last
                    and intensity == GraphicsIntensity.DYNAMIC
                    and effective_genre in {"sports", "motovlogging", "comedy"}
                ):
                    updated.freeze_at_end_sec = 0.85
                    decisions.append(
                        BeatSyncDecision(
                            timestamp_sec=round(timeline_t + updated.output_duration_sec - 0.85, 3),
                            decision_type="freeze_frame",
                            dialogue_guarded=False,
                            rationale="Added 0.85s peak-action freeze frame accent.",
                        )
                    )

        new_segments.append(updated)
        timeline_t += updated.output_duration_sec

    # 4. Rhythm-align non-CTA kinetic overlays cleanly toward beats
    new_graphics: list[GraphicOverlaySpec] = []
    for graphic in graphics:
        g_copy = graphic.model_copy()
        if beats and g_copy.start_sec > 0.25 and g_copy.overlay_id.endswith("_hook") is False:
            b = _nearest_beat(g_copy.start_sec, beats, max_shift_sec=0.30)
            if b is not None and b < g_copy.end_sec - 0.8:
                shift = b - g_copy.start_sec
                g_copy.start_sec = round(b, 3)
                g_copy.end_sec = round(g_copy.end_sec + shift, 3)
                decisions.append(
                    BeatSyncDecision(
                        timestamp_sec=g_copy.start_sec,
                        decision_type="kinetic_caption_accent",
                        dialogue_guarded=profile.dialogue_heavy,
                        rationale=f"Synchronized overlay '{g_copy.overlay_id}' arrival with beat.",
                    )
                )
        new_graphics.append(g_copy)

    return new_segments, new_graphics, decisions
