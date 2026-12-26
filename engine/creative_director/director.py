"""Local AI Creative Director producing validated EditDecisionPlan JSON."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from app.models.analysis import CandidateMoment, GenrePrediction
from app.models.common import GraphicsIntensity, StoryRole
from app.models.media import AudioAnalysis, AudioWord, MediaAsset, SceneSegment
from app.models.motion import CaptionWord
from app.models.plan import (
    BeatLock,
    BeatSyncDecision,
    CaptionLine,
    CaptionSpec,
    EditDecisionPlan,
    GraphicOverlaySpec,
    GraphicType,
    MusicOutputMode,
    MusicRecommendation,
    RevisionRequest,
    SoundDesignSpec,
    TimelineSegmentPlan,
    TransitionType,
)
from app.models.project import ProjectResponse
from engine.audio_intelligence.sound_design import build_genre_sound_design_plan
from engine.audio_intelligence.speech_reliability import (
    segment_has_reliable_speech as _segment_has_reliable_speech,
)
from engine.creative_director.beat_plan import (
    beat_lock_for,
    describe_beat_plan,
    snap_overlays_to_beats,
    try_beat_plan,
)
from engine.creative_director.beat_sync import apply_beat_synced_editing
from engine.creative_director.formats import build_creative_direction_summary
from engine.genre_detection.registry import EditingPreset, GenreRegistry
from engine.music_intelligence import (
    MusicCandidate,
    analyze_footage_musical_profile,
    get_default_music_directions,
    score_music_compatibility,
    select_best_music,
)
from engine.music_intelligence.models import MusicMatchResult
from engine.reel_planner.beat_planner import BeatTimeline
from engine.reel_planner.planner import ReelPlanDraft
from engine.reference_intelligence.models import ProjectReferenceProfile

if TYPE_CHECKING:
    from engine.creative_director.studio_edit import StudioEdit

_STOPWORDS = {"the", "and", "for", "this", "that", "with", "from", "just", "have", "your", "into"}
_RAW_ISO6709_RE = re.compile(r"^[+-]\d+(?:\.\d+)?[+-]\d+(?:\.\d+)?")


def _is_raw_gps_tag(text: str) -> bool:
    return bool(_RAW_ISO6709_RE.match(text.strip()))


def _pick_highlight_word(text: str) -> str | None:
    words: list[str] = re.findall(r"[A-Za-z0-9']+", text)
    candidates = [w for w in words if len(w) >= 4 and w.lower() not in _STOPWORDS]
    if not candidates:
        return words[0] if words else None
    return max(candidates, key=len)


def _snap_to_nearest_beat(timestamp: float, beats: list[float], max_shift: float = 0.45) -> float:
    if not beats:
        return timestamp
    nearest = min(beats, key=lambda b: abs(b - timestamp))
    return nearest if abs(nearest - timestamp) <= max_shift else timestamp


def _words_on_reel(
    seg: TimelineSegmentPlan, words: list[AudioWord], out_cursor: float
) -> list[CaptionWord]:
    """Word timings moved from the clip's clock to the reel's, for animated captions."""
    out: list[CaptionWord] = []
    for w in words:
        start = out_cursor + seg.source_to_output(w.start_sec)
        end = out_cursor + seg.source_to_output(w.end_sec)
        if w.word.strip() and end > start:
            out.append(
                CaptionWord(
                    text=w.word.strip(), start_sec=round(start, 3), end_sec=round(end, 3)
                )
            )
    return out


def _map_captions_to_timeline(
    segments: list[TimelineSegmentPlan],
    audio_by_asset: dict[str, AudioAnalysis],
) -> list[CaptionLine]:
    cues: list[CaptionLine] = []
    out_cursor = 0.0
    for seg in segments:
        aud = audio_by_asset.get(seg.asset_id)
        seg_out_dur = seg.output_duration_sec
        if aud:
            for tseg in aud.transcript_segments:
                if not _segment_has_reliable_speech(tseg):
                    continue
                # Prefer word-level 4-word caption chunks for crisp vertical readability
                valid_words = [
                    w
                    for w in tseg.words
                    if w.end_sec > seg.source_in and w.start_sec < seg.source_out
                ]
                if valid_words:
                    chunk_size = 4
                    for i in range(0, len(valid_words), chunk_size):
                        chunk = valid_words[i : i + chunk_size]
                        c_in = max(seg.source_in, chunk[0].start_sec)
                        c_out = min(seg.source_out, chunk[-1].end_sec)
                        if c_out - c_in < 0.15:
                            continue
                        rel_start = out_cursor + seg.source_to_output(c_in)
                        rel_end = out_cursor + seg.source_to_output(c_out)
                        phrase = " ".join(w.word for w in chunk).strip()
                        if phrase and rel_end > rel_start:
                            cues.append(
                                CaptionLine(
                                    start_sec=round(rel_start, 3),
                                    end_sec=round(rel_end, 3),
                                    text=phrase[:80],
                                    highlight_word=_pick_highlight_word(phrase),
                                    words=_words_on_reel(seg, chunk, out_cursor),
                                )
                            )
                    continue

                overlap_in = max(seg.source_in, tseg.start_sec)
                overlap_out = min(seg.source_out, tseg.end_sec)
                if overlap_out - overlap_in < 0.2:
                    continue
                rel_start = out_cursor + seg.source_to_output(overlap_in)
                rel_end = out_cursor + seg.source_to_output(overlap_out)
                text = tseg.text.strip()
                if text and rel_end > rel_start:
                    cues.append(
                        CaptionLine(
                            start_sec=round(rel_start, 3),
                            end_sec=round(rel_end, 3),
                            text=text[:140],
                            highlight_word=_pick_highlight_word(text),
                        )
                    )
        out_cursor += seg_out_dur
    return cues


def _choose_transition(
    preset: EditingPreset,
    idx: int,
    intensity: GraphicsIntensity,
) -> TransitionType:
    if idx == 0:
        return TransitionType.HARD_CUT
    if intensity == GraphicsIntensity.MINIMAL:
        return TransitionType.HARD_CUT
    # Hard cuts carry the rhythm; a styled transition is an accent on every fourth cut only.
    if idx % 4 != 0:
        return TransitionType.HARD_CUT
    raw = preset.preferred_transitions[(idx // 4) % len(preset.preferred_transitions)]
    try:
        return TransitionType(raw)
    except ValueError:
        return TransitionType.HARD_CUT


def _choose_visual_effects(genre: str, intensity: GraphicsIntensity) -> list[str]:
    if intensity == GraphicsIntensity.MINIMAL:
        return []
    if genre in {"cinematic", "travel"}:
        return ["film_grain"] if intensity == GraphicsIntensity.BALANCED else [
            "film_grain",
            "light_leak",
        ]
    if genre in {"motovlogging", "sports"} and intensity == GraphicsIntensity.DYNAMIC:
        return ["subtle_glow"]
    return []


MIN_AUDIBLE_MUSIC_INTENSITY = 0.01  # at or below this the renderer mixes no music at all
MAX_PLAN_DURATION_SEC = 180.0  # EditDecisionPlan.target_duration_sec accepts no more
MIN_CLASSIC_SHOT_SEC = 0.8


def _fit_classic_timeline(
    segments: list[TimelineSegmentPlan],
    overlays: list[GraphicOverlaySpec],
    decisions: list[BeatSyncDecision],
    limit_sec: float,
) -> tuple[list[TimelineSegmentPlan], list[GraphicOverlaySpec], list[BeatSyncDecision]]:
    """Give back time from the tail of a classic timeline that runs past ``limit_sec``.

    The end freeze goes first, then the last shot is shortened, then whole shots are dropped.
    Graphics and stored decisions are kept inside the new length.
    """

    def total(segs: list[TimelineSegmentPlan]) -> float:
        return round(sum(s.output_duration_sec for s in segs), 3)

    if total(segments) <= limit_sec:
        return segments, overlays, decisions
    kept = list(segments)
    while len(kept) > 0 and total(kept) > limit_sec:
        over = total(kept) - limit_sec + 0.002  # land just inside the limit, not on it
        last = kept[-1]
        if last.freeze_at_end_sec > 0.0:
            left = max(0.0, math.floor((last.freeze_at_end_sec - over) * 1000.0) / 1000.0)
            kept[-1] = last.model_copy(update={"freeze_at_end_sec": left})
        elif not last.speed_ramp and last.output_duration_sec - over >= MIN_CLASSIC_SHOT_SEC:
            new_out = math.floor((last.source_out - over * last.speed) * 1000.0) / 1000.0
            kept[-1] = last.model_copy(update={"source_out": new_out})
        elif len(kept) > 1:
            kept.pop()
        else:
            break
    end = total(kept)
    fitted: list[GraphicOverlaySpec] = []
    for ov in overlays:
        stop = min(ov.end_sec, end - 0.1)
        start = ov.start_sec
        if stop - start < 0.5:  # pushed off the end: keep its length, as late as it fits
            start = max(0.0, stop - (ov.end_sec - ov.start_sec))
        if stop - start >= 0.5:
            fitted.append(
                ov.model_copy(update={"start_sec": round(start, 3), "end_sec": round(stop, 3)})
            )
    return kept, fitted, [d for d in decisions if d.timestamp_sec <= end]


def _resolve_music_mode(
    music_match: MusicMatchResult, override: MusicOutputMode | None, music_intensity: float = 1.0
) -> MusicOutputMode:
    """Output mode after the user's override; a mix needs a verified, embeddable track.

    A mix at zero intensity is no mix: the reel is then planned and levelled as a clean export
    instead of being cut to (and ducked under) music that nobody will hear.
    """
    cand = music_match.candidate
    mode: MusicOutputMode = music_match.recommended_output_mode
    if override == "disabled":
        mode = "disabled"
    elif override == "clean_export":
        mode = "clean_export"
    elif override == "licensed_music_mix":
        if cand.license_verified and cand.embed_allowed and cand.track_path:
            mode = "licensed_music_mix"
        else:
            mode = "clean_export"
    if mode == "licensed_music_mix" and music_intensity <= MIN_AUDIBLE_MUSIC_INTENSITY:
        mode = "clean_export"
    return mode


def _reliable_speech_spans(
    audio_analyses: list[AudioAnalysis],
) -> dict[str, list[tuple[float, float]]]:
    """Source spans per clip that hold trustworthy speech (not transcriber noise)."""
    return {
        a.asset_id: [
            (t.start_sec, t.end_sec)
            for t in a.transcript_segments
            if _segment_has_reliable_speech(t)
        ]
        for a in audio_analyses
    }


def _build_overlays(
    project: ProjectResponse,
    draft: ReelPlanDraft,
    effective_genre: str,
    intensity: GraphicsIntensity,
    hook_text: str,
    scene_map: dict[str, SceneSegment],
    assets: list[MediaAsset],
    total_out_dur: float,
) -> list[GraphicOverlaySpec]:
    """Title, location, stats and sign-off cards timed against the given reel length."""
    lead_cand = draft.candidates[0]
    overlays: list[GraphicOverlaySpec] = []
    # Adaptive overlay vertical clearance: avoid portrait head/face band (0.16..0.44)
    lead_scene = scene_map.get(lead_cand.narrative_unit.clip_spans[0].scene_id)
    hook_anchor_y = (
        0.68
        if (lead_scene is None or lead_scene.has_face or lead_scene.subject_center_y <= 0.62)
        else 0.22
    )
    # Kinetic title hook in first 2.6 seconds (unless minimal)
    if intensity != GraphicsIntensity.MINIMAL and total_out_dur >= 2.5 and hook_text.strip():
        overlays.append(
            GraphicOverlaySpec(
                overlay_id=f"{draft.reel_id}_hook",
                graphic_type=GraphicType.KINETIC_TITLE,
                start_sec=0.15,
                end_sec=min(2.6, total_out_dur * 0.45),
                title=hook_text[:54] or draft.title[:54],
                # A genre goes under the title only when the user named it.  A guessed one
                # is a claim about the footage nobody checked (cricket nets came out
                # labelled "TRAVEL").
                subtitle=(
                    effective_genre.replace("_", " ").title()
                    if project.manual_genre_override
                    else ""
                ),
                anchor_x=0.5,
                anchor_y=hook_anchor_y,
                rationale="Establishes immediate context while clearing subject head/face",
            )
        )

    # Verified Location Card ONLY when readable location string exists (skip raw ISO6709 GPS)
    verified_loc = project.verified_location
    loc_source = "User verified location"
    if not verified_loc:
        for asset in assets:
            tag_loc = asset.metadata_tags.get("location")
            if tag_loc and not _is_raw_gps_tag(tag_loc):
                verified_loc = tag_loc
                loc_source = "Media metadata location"
                break

    if verified_loc and intensity != GraphicsIntensity.MINIMAL and total_out_dur >= 4.0:
        overlays.append(
            GraphicOverlaySpec(
                overlay_id=f"{draft.reel_id}_loc",
                graphic_type=GraphicType.LOCATION_CARD,
                start_sec=min(2.8, total_out_dur * 0.35),
                end_sec=min(5.2, total_out_dur * 0.75),
                title=verified_loc[:60],
                subtitle="",  # where the name came from is for the report, not for the viewer
                anchor_x=0.45,
                anchor_y=0.24,
                verified_data=True,
                data_source=loc_source,
                rationale="Anchors viewer in verified location metadata",
            )
        )

    # Verified Scoreboard / Data card ONLY when user supplied verified_stats
    if project.verified_stats and intensity != GraphicsIntensity.MINIMAL and total_out_dur >= 4.5:
        g_type = (
            GraphicType.SCOREBOARD
            if effective_genre == "sports"
            else GraphicType.DATA_CARD
        )
        overlays.append(
            GraphicOverlaySpec(
                overlay_id=f"{draft.reel_id}_stats",
                graphic_type=g_type,
                start_sec=min(3.0, total_out_dur * 0.4),
                end_sec=min(5.8, total_out_dur * 0.8),
                title="Highlights",
                anchor_x=0.46,
                anchor_y=0.30,
                verified_data=True,
                data_source="User verified stats",
                stats_items=project.verified_stats,
                rationale="Displays verified telemetry/statistics supplied for project",
            )
        )

    # Transitions are centred on their cuts and never shorten the reel.
    effective_out_dur = max(1.0, total_out_dur)
    if (project.brand.cta_text or project.brand.handle) and effective_out_dur >= 5.0:
        overlays.append(
            GraphicOverlaySpec(
                overlay_id=f"{draft.reel_id}_cta",
                graphic_type=GraphicType.CTA_CARD,
                start_sec=round(max(0.5, effective_out_dur - 2.3), 3),
                end_sec=round(effective_out_dur - 0.15, 3),
                title=project.brand.cta_text or f"Follow {project.brand.handle}",
                subtitle=project.brand.creator_name,
                anchor_x=0.46,
                anchor_y=0.62,
                rationale="Consistent creator brand sign-off without crowding bottom UI",
            )
        )

    return overlays


def build_edit_decision_plan(
    project: ProjectResponse,
    genre_prediction: GenrePrediction,
    registry: GenreRegistry,
    draft: ReelPlanDraft,
    assets: list[MediaAsset],
    scenes: list[SceneSegment],
    audio_analyses: list[AudioAnalysis],
    user_preferences: dict[str, Any] | None = None,
    trend_references: list[str] | None = None,
    music_candidates: list[MusicCandidate] | None = None,
    selected_music_id: str | None = None,
    music_output_mode_override: MusicOutputMode | None = None,
    music_intensity: float = 0.45,
    preserve_original_audio: bool = True,
    reference_profile: ProjectReferenceProfile | None = None,
    reserve_candidates: list[CandidateMoment] | None = None,
    blocked_source_ranges: list[tuple[str, float, float]] | None = None,
    beat_pace: int = 0,
    studio: StudioEdit | None = None,
) -> EditDecisionPlan:
    """Synthesize a story-motivated, schema-validated EditDecisionPlan JSON.

    ``studio`` switches on the studio edit for beat-locked reels: shots chosen by looking at the
    footage, then camera, joins, colour match, animated type and designed sound.
    """
    effective_genre = genre_prediction.effective_genre
    preset = registry.get_preset(effective_genre)
    if reference_profile is not None and reference_profile.item_count > 0:
        valid_trans = [
            t
            for t in reference_profile.preferred_transitions
            if t in {"hard_cut", "cross_dissolve", "whip_pan", "flash_cut", "zoom_punch"}
        ]
        raw_blend = (preset.avg_cut_sec + reference_profile.recommended_avg_cut_sec) / 2.0
        blended_cut = round(max(1.0, min(8.0, raw_blend)), 2)
        preset = preset.model_copy(
            update={
                "color_grade": reference_profile.recommended_color_grade,
                "caption_style": reference_profile.recommended_caption_style,
                "preferred_transitions": valid_trans or preset.preferred_transitions,
                "avg_cut_sec": blended_cut,
            }
        )
    prefs = user_preferences or {}

    asset_map = {a.asset_id: a for a in assets}
    scene_map = {s.scene_id: s for s in scenes}
    audio_map = {a.asset_id: a for a in audio_analyses}

    intensity = project.graphics_intensity
    if prefs.get("preferred_graphics_intensity") in {"minimal", "balanced", "dynamic"}:
        intensity = GraphicsIntensity(str(prefs["preferred_graphics_intensity"]))

    timeline_segments: list[TimelineSegmentPlan] = []
    remaining_budget = draft.target_duration_sec

    for idx, cand in enumerate(draft.candidates):
        if remaining_budget <= 0.8:
            break
        span = cand.narrative_unit.clip_spans[0]
        asset = asset_map.get(span.asset_id)
        scene = scene_map.get(span.scene_id)
        audio = audio_map.get(span.asset_id)

        src_in = span.start_sec
        src_out = span.end_sec
        if asset and asset.duration_sec > 0.0:
            src_out = min(src_out, asset.duration_sec)
        speech_sec = (
            sum(
                max(0.0, min(t.end_sec, src_out) - max(t.start_sec, src_in))
                for t in audio.transcript_segments
                if _segment_has_reliable_speech(t)
            )
            if audio
            else 0.0
        )
        has_reliable = speech_sec >= 1.8
        if (
            reference_profile is not None
            and reference_profile.item_count > 0
            and not has_reliable
            and (src_out - src_in) > max(2.4, reference_profile.recommended_avg_cut_sec * 1.35)
        ):
            cap_dur = round(max(2.2, min(4.2, reference_profile.recommended_avg_cut_sec * 1.35)), 3)
            mid = (src_in + src_out) * 0.5
            src_in = max(src_in, round(mid - cap_dur * 0.5, 3))
            src_out = min(src_out, round(src_in + cap_dur, 3))
        if audio and audio.beat_timestamps and idx > 0:
            snapped = _snap_to_nearest_beat(src_out, audio.beat_timestamps)
            if snapped - src_in >= 1.5:
                src_out = snapped

        clip_dur = src_out - src_in
        if clip_dur > remaining_budget:
            src_out = src_in + remaining_budget
            clip_dur = remaining_budget
        if clip_dur < 0.8:
            continue

        speed = 1.0
        if prefs.get("pacing_bias") == "relaxed":
            speed = 0.95
        elif prefs.get("pacing_bias") == "snappy" and effective_genre in {"motovlogging", "sports"}:
            speed = 1.1

        zoom = "none"
        if intensity != GraphicsIntensity.MINIMAL and cand.narrative_unit.story_role in {
            StoryRole.HOOK,
            StoryRole.CLIMAX,
        }:
            zoom = "gentle_push_in"

        transition = _choose_transition(preset, idx, intensity)
        cx = scene.subject_center_x if scene else 0.5
        cy = scene.subject_center_y if scene else 0.5
        seg_gain = 4.0 if (audio and audio.rms_db < -26.0) else 0.0

        timeline_segments.append(
            TimelineSegmentPlan(
                asset_id=span.asset_id,
                source_in=round(src_in, 3),
                source_out=round(src_out, 3),
                speed=speed,
                crop_center_x=cx,
                crop_center_y=cy,
                zoom_effect=zoom,
                transition_in=transition,
                audio_gain_db=seg_gain,
                rationale=(
                    f"Serves {cand.narrative_unit.story_role.value} beat "
                    f"(score={cand.score.composite_score:.2f})"
                ),
            )
        )
        remaining_budget -= clip_dur / speed

    if not timeline_segments:
        first_cand = draft.candidates[0]
        first_span = first_cand.narrative_unit.clip_spans[0]
        timeline_segments.append(
            TimelineSegmentPlan(
                asset_id=first_span.asset_id,
                source_in=first_span.start_sec,
                source_out=max(first_span.start_sec + 1.0, first_span.end_sec),
                rationale="Fallback anchor segment",
            )
        )

    total_out_dur = round(sum(s.output_duration_sec for s in timeline_segments), 3)
    caption_lines = _map_captions_to_timeline(timeline_segments, audio_map)
    caption_style = str(prefs.get("caption_style") or preset.caption_style)
    captions = CaptionSpec(
        enabled=True,
        style=caption_style,
        lines=caption_lines,
    )

    lead_cand = draft.candidates[0]
    lead_asset_id = lead_cand.narrative_unit.clip_spans[0].asset_id
    lead_audio = audio_map.get(lead_asset_id)
    raw_transcript = lead_cand.narrative_unit.transcript_summary[:64].strip()
    transcript_ok = bool(
        raw_transcript
        and (
            not lead_audio
            or any(
                _segment_has_reliable_speech(t)
                for t in lead_audio.transcript_segments
                if t.end_sec > lead_cand.narrative_unit.clip_spans[0].start_sec
                and t.start_sec < lead_cand.narrative_unit.clip_spans[0].end_sec
            )
        )
    )
    raw_hook = raw_transcript if transcript_ok else lead_cand.narrative_unit.title[:64]
    if re.search(r"asset_[0-9a-f]{6,}_s\d+", raw_hook, flags=re.IGNORECASE) or not transcript_ok:
        pname = project.name.strip()
        is_generic_name = not pname or any(
            kw in pname.lower()
            for kw in ("single reel", "perfection", "reel batch", "cli project", "test")
        )
        # With no trustworthy words to show, say nothing rather than invent a claim about the
        # footage (time of day, place, "session") that nobody verified.
        hook_text = "" if is_generic_name else pname[:64]
    else:
        hook_text = raw_hook
    hook_rationale = (
        f"Opening {lead_cand.narrative_unit.story_role.value} selected for "
        f"hook_potential={lead_cand.score.hook_potential:.2f} under {preset.hook_strategy}"
    )

    overlays = _build_overlays(
        project=project,
        draft=draft,
        effective_genre=effective_genre,
        intensity=intensity,
        hook_text=hook_text,
        scene_map=scene_map,
        assets=assets,
        total_out_dur=total_out_dur,
    )

    sfx_cues: list[dict[str, float | str]] = []
    # V2 Music Intelligence profiling + smart compatibility matching
    music_profile = analyze_footage_musical_profile(
        reel_id=draft.reel_id,
        effective_genre=effective_genre,
        scenes=scenes,
        audio_analyses=audio_map,
        candidates=draft.candidates,
        target_duration_sec=total_out_dur,
        genre_preset=preset,
    )
    pool = (
        list(music_candidates)
        if music_candidates is not None
        else get_default_music_directions()
    )
    if not pool:
        pool = get_default_music_directions()

    # What the user decided about music comes before any song is weighed.  "No music" set on the
    # project holds until a song or a mode is named for this cut.
    project_mode = project.music_selection_mode
    silenced_by_project = False
    if (
        (project_mode == "clean_export" or project_mode == "disabled")
        and music_output_mode_override is None
        and not selected_music_id
    ):
        music_output_mode_override = project_mode
        silenced_by_project = True
    music_heard = (
        music_output_mode_override not in {"clean_export", "disabled"}
        and music_intensity > MIN_AUDIBLE_MUSIC_INTENSITY
    )

    if selected_music_id:
        chosen = next((c for c in pool if c.candidate_id == selected_music_id), None)
        if chosen is not None:
            bd = score_music_compatibility(music_profile, chosen)
            can_embed = music_heard and bool(
                chosen.embed_allowed and chosen.license_verified and chosen.track_path
            )
            sel_mode: MusicOutputMode = "licensed_music_mix" if can_embed else "clean_export"
            music_match = MusicMatchResult(
                candidate=chosen,
                compatibility=bd,
                recommended_output_mode="licensed_music_mix" if can_embed else "clean_export",
                selection_reasoning=(
                    f"User selected '{chosen.title}' (compatibility={bd.composite_score:.2f}, "
                    f"mode={sel_mode})."
                ),
                runner_ups=[],
            )
        else:
            music_match = select_best_music(music_profile, pool, embed=music_heard)
    else:
        music_match = select_best_music(music_profile, pool, embed=music_heard)

    # Beat-accurate planning when a licensed track with a measured beat grid is mixed in:
    # whole-beat shots on the real grid, hits pinned to beats, the drop on the best moment.
    planned_mode = _resolve_music_mode(music_match, music_output_mode_override, music_intensity)
    beat_timeline: BeatTimeline | None = None
    beat_why: list[str] = []
    if planned_mode == "licensed_music_mix":
        beat_timeline = try_beat_plan(
            reel_id=draft.reel_id,
            candidate=music_match.candidate,
            draft_candidates=draft.candidates,
            reserve_candidates=reserve_candidates or [],
            assets=assets,
            scenes=scenes,
            audio_analyses=audio_analyses,
            target_duration_sec=draft.target_duration_sec,
            speech=_reliable_speech_spans(audio_analyses),
            blocked=blocked_source_ranges,
            keep_ambience=(
                music_profile.preserve_ambient_audio or music_profile.preserve_engine_audio
            ),
            pace=beat_pace,
            why=beat_why,
            studio=studio,
        )
    beat_decisions: list[BeatSyncDecision]
    if beat_timeline is not None:
        timeline_segments = list(beat_timeline.segments)
        if intensity != GraphicsIntensity.MINIMAL and studio is None:
            hero_at = beat_timeline.hero_index
            timeline_segments[hero_at] = timeline_segments[hero_at].model_copy(
                update={"zoom_effect": "gentle_push_in"}
            )
        beat_total = round(beat_timeline.total_beats * beat_timeline.period, 3)
        overlays = snap_overlays_to_beats(
            _build_overlays(
                project=project,
                draft=draft,
                effective_genre=effective_genre,
                intensity=intensity,
                hook_text=hook_text,
                scene_map=scene_map,
                assets=assets,
                total_out_dur=beat_total,
            ),
            beat_timeline.period,
            beat_total,
        )
        beat_decisions = describe_beat_plan(beat_timeline)
    else:
        # V2 Intelligent beat-synced editing & dialogue preservation
        timeline_segments, overlays, beat_decisions = apply_beat_synced_editing(
            segments=timeline_segments,
            graphics=overlays,
            audio_map=audio_map,
            asset_map=asset_map,
            profile=music_profile,
            music_match=music_match,
            intensity=intensity,
            effective_genre=effective_genre,
        )
        # Slow motion and the end freeze are added after the budget was filled: a long reel
        # must still fit the longest plan the model accepts.
        timeline_segments, overlays, beat_decisions = _fit_classic_timeline(
            timeline_segments, overlays, beat_decisions, MAX_PLAN_DURATION_SEC
        )

    total_out_dur = round(sum(s.output_duration_sec for s in timeline_segments), 3)
    # Recompute captions AFTER beat-sync & speed updates so caption timing stays exact
    captions = CaptionSpec(
        enabled=captions.enabled,
        style=captions.style,
        # A beat-cut montage shows 1-2 s windows: sentence fragments would only flash by.
        lines=(
            []
            if beat_timeline is not None
            else _map_captions_to_timeline(timeline_segments, audio_map)
        ),
    )

    sfx_cues, duck_windows, sd_profile, sd_notes = build_genre_sound_design_plan(
        effective_genre=effective_genre,
        segments=timeline_segments,
        graphics=overlays,
        audio_map=audio_map,
        profile=music_profile,
        intensity=intensity,
        beat_decisions=beat_decisions,
    )
    if beat_timeline is not None:
        duck_windows = []  # the cut is locked to this music: never pump it under ambience

    bpm_vals = [a.bpm_estimate for a in audio_analyses if a.bpm_estimate is not None]
    avg_bpm = round(sum(bpm_vals) / len(bpm_vals), 1) if bpm_vals else None
    matched_cand = music_match.candidate

    resolved_mode: MusicOutputMode = planned_mode

    creative_summary = build_creative_direction_summary(
        effective_genre=effective_genre,
        draft_title=draft.title,
        hook_text=hook_text,
        preset=preset,
        intensity=intensity,
        candidates=draft.candidates,
        segments=timeline_segments,
        captions=captions,
        graphics=overlays,
        profile=music_profile,
        music_match=music_match,
        beat_decisions=beat_decisions,
        trend_references=trend_references or [],
        reference_profile=reference_profile,
    )

    bpm_lo, bpm_hi = matched_cand.bpm_range
    ref_style = (
        f"{matched_cand.title} ({matched_cand.target_mood.value}, {bpm_lo}-{bpm_hi} BPM)"
    )
    music_rec = MusicRecommendation(
        mood=matched_cand.target_mood.value,
        bpm_range=matched_cand.bpm_range,
        reference_style=ref_style,
        embed_unlicensed_audio=False,
        note=matched_cand.licensing_notes,
        candidate_id=matched_cand.candidate_id,
        compatibility_score=music_match.compatibility.composite_score,
        energy_level=matched_cand.energy_level,
        license_status=matched_cand.license_status,
    )

    plan_title = (
        f"Reel {draft.reel_index}: {hook_text[:48] or effective_genre.replace('_', ' ').title()}"
        if (
            re.search(r"asset_[0-9a-f]{6,}_s\d+", draft.title, flags=re.IGNORECASE)
            or not transcript_ok
        )
        else draft.title
    )

    beat_sound: dict[str, Any] = {}
    beat_lock: BeatLock | None = None
    beat_grid = matched_cand.analysis.beat_grid if matched_cand.analysis else None
    if beat_timeline is not None and beat_grid is not None:
        beat_sound = {
            "music_start_sec": beat_timeline.music_start_sec,
            "music_bpm": round(beat_grid.bpm, 4),
            "music_first_beat_sec": beat_grid.first_beat_sec,
            "music_fade_in_sec": 0.2 if beat_timeline.drop_synced else 0.04,
            "music_fade_out_sec": 0.8,
        }
        beat_lock = beat_lock_for(
            beat_timeline, beat_grid.bpm, matched_cand.candidate_id, beat_pace
        )

    plan = EditDecisionPlan(
        reel_id=draft.reel_id,
        project_id=project.project_id,
        revision=1,
        title=plan_title,
        platform_targets=draft.platform_targets,
        target_duration_sec=total_out_dur,
        genre=effective_genre,
        style_preset=preset.style_preset,
        color_grade=preset.color_grade,
        visual_effects=_choose_visual_effects(effective_genre, intensity),
        pacing_bpm_sync=bool(avg_bpm is not None or matched_cand.bpm is not None),
        beat_lock=beat_lock,
        beat_note=" ".join(beat_why),
        bed_levels=beat_lock is not None,
        hook_text=hook_text,
        hook_rationale=hook_rationale,
        timeline_segments=timeline_segments,
        captions=captions,
        graphics=overlays,
        sound_design=SoundDesignSpec(
            normalize_lufs=-14.0 if beat_lock is not None else -12.0,
            duck_ambient_during_speech=beat_lock is None,
            **beat_sound,
            sfx_cues=sfx_cues,
            music_recommendation=music_rec,
            music_output_mode=resolved_mode,
            music_track_path=(
                matched_cand.track_path if resolved_mode == "licensed_music_mix" else None
            ),
            music_intensity=(
                0.0
                if resolved_mode == "disabled" and not silenced_by_project
                else round(music_intensity, 2)
            ),
            preserve_original_audio=preserve_original_audio,
            music_license_verified=(
                bool(matched_cand.license_verified)
                if resolved_mode == "licensed_music_mix"
                else False
            ),
            music_license_terms=(
                matched_cand.licensing_notes
                if resolved_mode == "licensed_music_mix"
                else "No unlicensed commercial music embedded."
            ),
            sound_design_profile=sd_profile,
            sound_design_notes=sd_notes,
            dialogue_duck_windows=duck_windows,
        ),
        brand=project.brand,
        export_width=1080,
        export_height=1920,
        export_fps=30,
        trend_references=trend_references or [],
        creative_direction=creative_summary,
        ai_source=(
            "local_creative_director_v2+beat_grid"
            if beat_lock is not None
            else "local_creative_director_v2"
        ),
    )
    if studio is None or beat_lock is None:
        return plan
    from engine.creative_director.studio_edit import finish

    sections = matched_cand.analysis.sections if matched_cand.analysis else []
    return finish(plan, studio, assets, audio_analyses, sections)


def revise_edit_decision_plan(
    plan: EditDecisionPlan,
    revision: RevisionRequest,
) -> EditDecisionPlan:
    """Apply targeted or full revision feedback deterministically and increment revision."""
    new_segments = [s.model_copy() for s in plan.timeline_segments]
    if not revision.preserve_timeline and not revision.music_only:
        if revision.pacing_delta == "slower":
            new_segments = [
                s.model_copy(update={"speed": max(0.75, round(s.speed * 0.9, 2))})
                for s in new_segments
            ]
        elif revision.pacing_delta == "faster":
            new_segments = [
                s.model_copy(update={"speed": min(1.35, round(s.speed * 1.12, 2))})
                for s in new_segments
            ]

    new_graphics = [g.model_copy() for g in plan.graphics]
    new_hook = plan.hook_text
    if not revision.music_only:
        if revision.hook_text_override:
            new_hook = revision.hook_text_override.strip()[:120]
            for idx, g in enumerate(new_graphics):
                if g.graphic_type == GraphicType.KINETIC_TITLE:
                    new_graphics[idx] = g.model_copy(update={"title": new_hook[:90]})
                    break
        if revision.graphics_intensity == "minimal":
            keep_types = {GraphicType.CTA_CARD, GraphicType.LOCATION_CARD}
            new_graphics = [g for g in new_graphics if g.graphic_type in keep_types]
        elif revision.graphics_intensity == "dynamic" and not any(
            g.graphic_type == GraphicType.CALLOUT for g in new_graphics
        ):
            dur = sum(s.output_duration_sec for s in new_segments)
            if dur >= 3.5:
                new_graphics.append(
                    GraphicOverlaySpec(
                        overlay_id=f"{plan.reel_id}_rev_callout",
                        graphic_type=GraphicType.CALLOUT,
                        start_sec=1.0,
                        end_sec=min(3.2, dur - 0.3),
                        title=new_hook[:48] or plan.title[:48],
                        anchor_y=0.68,
                        rationale=f"Added per revision request: {revision.feedback_text[:60]}",
                    )
                )

    new_captions = plan.captions.model_copy()
    if not revision.music_only and revision.caption_enabled is not None:
        new_captions.enabled = revision.caption_enabled

    total_dur = round(sum(s.output_duration_sec for s in new_segments), 3)
    return plan.model_copy(
        update={
            "revision": plan.revision + 1,
            "style_preset": (
                plan.style_preset
                if revision.music_only
                else (revision.style_override or plan.style_preset)
            ),
            "color_grade": (
                plan.color_grade
                if revision.music_only
                else (revision.color_grade_override or plan.color_grade)
            ),
            "hook_text": new_hook,
            "timeline_segments": new_segments,
            "target_duration_sec": min(180.0, max(1.0, total_dur)),
            "graphics": new_graphics,
            "captions": new_captions,
        }
    )
