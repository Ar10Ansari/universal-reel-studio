"""Glue between the creative director and the beat planner (pure: no file access)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from app.models.analysis import CandidateMoment
from app.models.media import AudioAnalysis, MediaAsset, SceneSegment
from app.models.plan import BeatLock, BeatSyncDecision, EditDecisionPlan, GraphicOverlaySpec
from engine.music_intelligence.models import MusicCandidate
from engine.reel_planner.beat_planner import (
    BeatPlanRefused,
    BeatTimeline,
    Range,
    choose_music_start,
    plan_beat_timeline,
)

if TYPE_CHECKING:
    from engine.creative_director.studio_edit import StudioEdit

logger = logging.getLogger("reel_studio.beat_plan")


def try_beat_plan(
    reel_id: str,
    candidate: MusicCandidate,
    draft_candidates: list[CandidateMoment],
    reserve_candidates: list[CandidateMoment],
    assets: list[MediaAsset],
    scenes: list[SceneSegment],
    audio_analyses: list[AudioAnalysis],
    target_duration_sec: float,
    speech: dict[str, list[tuple[float, float]]],
    blocked: list[Range] | None = None,
    keep_ambience: bool = False,
    pace: int = 0,
    export_fps: int = 30,
    why: list[str] | None = None,
    studio: StudioEdit | None = None,
) -> BeatTimeline | None:
    """Beat-plan the reel on the candidate's measured grid, or say why not and return None.

    With a ``studio`` edit the shots are first chosen by looking at the footage; the plain
    planner (which only listens to it) is the fallback.

    The reason (or, on success, what the plan did) is appended to ``why`` when given.
    """

    def refuse(reason: str) -> None:
        logger.info("Beat plan skipped for %s: %s", reel_id, reason)
        if why is not None:
            why.append(f"Not cut on the beat: {reason}.")

    analysis = candidate.analysis
    if analysis is None or analysis.beat_grid is None:
        refuse("the track has no measured beat grid")
        return None
    asset_map = {a.asset_id: a for a in assets}
    audio_ids = {a.asset_id for a in audio_analyses}
    scene_ids = {s.scene_id for s in scenes}
    for cand in draft_candidates:
        span = cand.narrative_unit.clip_spans[0]
        asset = asset_map.get(span.asset_id)
        missing_audio = asset is not None and asset.has_audio and span.asset_id not in audio_ids
        if asset is None or missing_audio or span.scene_id not in scene_ids:
            refuse("footage analysis is missing")
            return None
    if studio is not None:
        from engine.creative_director.studio_edit import story_timeline

        told, note = story_timeline(
            studio, candidate, assets, scenes, audio_analyses, target_duration_sec, speech,
            blocked, keep_ambience, pace, export_fps,
            candidate_scores={
                c.narrative_unit.clip_spans[0].scene_id: c.score.composite_score
                for c in [*reserve_candidates, *draft_candidates]
            },
        )  # fmt: skip
        if told is not None:
            logger.info("Story cut for %s: %s", reel_id, "; ".join(told.notes))
            if why is not None:
                why.append(f"Cut on the beat ({note}): " + "; ".join(told.notes) + ".")
            return told
        logger.info("Story cut skipped for %s: %s", reel_id, note)
        if why is not None:
            why.append(f"Shots not chosen by the story planner: {note}.")
    try:
        timeline = plan_beat_timeline(
            draft_candidates=draft_candidates,
            reserve_candidates=reserve_candidates,
            assets=assets,
            scenes=scenes,
            audio_analyses=audio_analyses,
            grid=analysis.beat_grid,
            sections=analysis.sections,
            drops=analysis.grid_drops,
            blocks=analysis.grid_blocks,
            target_duration_sec=target_duration_sec,
            export_fps=export_fps,
            speech=speech,
            blocked=blocked,
            keep_ambience=keep_ambience,
            pace=pace,
        )
    except BeatPlanRefused as reason:
        refuse(str(reason))
        return None
    except Exception:  # any planner fault must fall back to the classic path, not kill the job
        logger.exception("Beat plan failed for %s; using the classic planner", reel_id)
        if why is not None:
            why.append("Not cut on the beat: the beat planner failed (see the log).")
        return None
    logger.info("Beat plan for %s: %s", reel_id, "; ".join(timeline.notes))
    if why is not None:
        why.append("Cut on the beat: " + "; ".join(timeline.notes) + ".")
    return timeline


def beat_lock_for(
    timeline: BeatTimeline, bpm: float, candidate_id: str, pace: int = 0
) -> BeatLock:
    return BeatLock(
        bpm=bpm,
        beat_period_sec=timeline.period,
        total_beats=timeline.total_beats,
        hero_index=timeline.hero_index,
        hero_time_sec=timeline.hero_time_sec,
        drop_track_sec=timeline.drop_track_sec,
        drop_synced=timeline.drop_synced,
        music_candidate_id=candidate_id,
        pace=max(-1, min(1, pace)),
        pinned_indices=list(timeline.hit_indices),
    )


def _hero_note(drop_synced: bool) -> str:
    if drop_synced:
        return "The music's drop lands on the strongest moment"
    return "Strongest moment placed on a bar line (the track has no usable drop)"


_BEAT_ONLY_DECISIONS = {"beat_cut", "drop_transition", "kinetic_caption_accent"}


def decisions_after_retime(
    plan: EditDecisionPlan, plan_updates: dict[str, Any]
) -> list[BeatSyncDecision] | None:
    """Stored beat decisions that still hold after ``retime_kept_timeline``; None = unchanged.

    ``plan`` is the plan before the change, ``plan_updates`` what the retime returned.
    """
    cd = plan.creative_direction
    if cd is None or plan.beat_lock is None or "beat_lock" not in plan_updates:
        return None
    new_lock: BeatLock | None = plan_updates["beat_lock"]
    if new_lock is None:
        # The cuts stay where they are, but they are no longer tied to any music.
        return [d for d in cd.beat_sync_decisions if d.decision_type not in _BEAT_ONLY_DECISIONS]
    note = _hero_note(new_lock.drop_synced)
    return [
        d.model_copy(update={"rationale": note}) if d.decision_type == "drop_transition" else d
        for d in cd.beat_sync_decisions
    ]


def describe_beat_plan(timeline: BeatTimeline) -> list[BeatSyncDecision]:
    """Document what the beat plan did: every cut, the drop, the pinned hits, slow motion."""
    period = timeline.period
    out: list[BeatSyncDecision] = []
    for i, slot in enumerate(timeline.slots):
        at = round(slot.start_beat * period, 3)
        if i > 0:
            out.append(
                BeatSyncDecision(
                    timestamp_sec=at,
                    decision_type="beat_cut",
                    rationale=f"Cut on beat {slot.start_beat:g} ({slot.beats:g}-beat shot)",
                )
            )
        slowed = any(key.speed < 0.95 for key in timeline.segments[i].velocity)
        if timeline.segments[i].speed_ramp or slowed:
            out.append(
                BeatSyncDecision(
                    timestamp_sec=at,
                    decision_type="slow_mo_emphasis",
                    rationale="Real-time wind-up, slow-motion follow-through after the hit",
                )
            )
    out.append(
        BeatSyncDecision(
            timestamp_sec=round(timeline.hero_time_sec, 3),
            decision_type="drop_transition",
            rationale=_hero_note(timeline.drop_synced),
        )
    )
    for hit in timeline.hit_times:
        if abs(hit - timeline.hero_time_sec) > 1e-3:
            out.append(
                BeatSyncDecision(
                    timestamp_sec=round(hit, 3),
                    decision_type="kinetic_caption_accent",
                    rationale="Camera-audio hit pinned to this beat",
                )
            )
    return sorted(out, key=lambda d: d.timestamp_sec)


def snap_overlays_to_beats(
    overlays: list[GraphicOverlaySpec], period: float, total_sec: float
) -> list[GraphicOverlaySpec]:
    """Titles and cards come and go on beats (beat 0 is the start of the reel)."""
    snapped: list[GraphicOverlaySpec] = []
    for ov in overlays:
        start = round(ov.start_sec / period) * period
        end = round(ov.end_sec / period) * period
        if start < 0.1:
            start = min(ov.start_sec, 0.15)  # never pop in on the very first frame
        end = min(end, total_sec - 0.1)
        if end - start < max(1.0, 2.0 * period):
            end = min(total_sec - 0.1, start + max(1.0, 2.0 * period))
        if end - start < 0.5:
            continue  # no room left for this card
        times = {"start_sec": round(start, 3), "end_sec": round(end, 3)}
        snapped.append(ov.model_copy(update=times))
    return snapped


_NO_GRID: dict[str, Any] = {
    "music_start_sec": 0.0,
    "music_bpm": None,
    "music_first_beat_sec": None,
    "music_gain_db": None,
    "music_fade_in_sec": 0.04,
    "music_fade_out_sec": 0.55,
}


def retime_kept_timeline(
    plan: EditDecisionPlan,
    mode: str,
    track_path: str | None,
    candidate: MusicCandidate | None,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Music timing when the track or mode changes but the cuts are kept.

    Returns (sound-design updates, plan updates, note). The music's in-point, tempo and beat
    phase belong to one track: they are never carried over to another. A beat lock survives
    only when the new track has the same tempo; then the music is re-placed so its drop (or a
    bar line) still falls on the reel's key moment.
    """
    sd = plan.sound_design
    lock = plan.beat_lock
    had_music = sd.music_output_mode == "licensed_music_mix"
    if mode != "licensed_music_mix":
        updates: dict[str, Any] = {"beat_lock": None} if lock is not None else {}
        note = "Not cut on the beat: the reel carries no music." if had_music else None
        if lock is not None or plan.bed_levels:
            # Shots were muted or levelled for the music bed; without it they play as shot.
            # (The lock may be long gone: an earlier track change drops it, not the levels.)
            updates["timeline_segments"] = [
                s.model_copy(update={"mute_audio": False, "audio_gain_db": 0.0})
                for s in plan.timeline_segments
            ]
            updates["bed_levels"] = False
            note = "Camera sound restored: the reel no longer carries music."
        if lock is not None:
            note = "Beat lock dropped: the reel no longer carries music."
        return dict(_NO_GRID), updates, note
    if had_music and track_path == sd.music_track_path:
        return {}, {}, None  # same track: its timing still holds
    grid = candidate.analysis.beat_grid if candidate and candidate.analysis else None
    if lock is None or candidate is None or candidate.analysis is None or grid is None:
        note = (
            "Beat lock dropped: the new track has no measured beat grid."
            if lock
            else "Not cut on the beat: the cuts were kept. Regenerate the reel to cut it "
            "to this track."
        )
        return dict(_NO_GRID), ({"beat_lock": None} if lock else {}), note
    period = lock.beat_period_sec
    # Same tempo means: by the end of the reel the new beats have drifted off the cuts by
    # less than half a frame.
    drift = abs(grid.beat_period_sec - period) * lock.total_beats
    if drift > 0.5 / max(1, plan.export_fps):
        note = (
            f"Beat lock dropped: the reel was cut to {lock.bpm:.1f} BPM and the new track "
            f"runs at {grid.bpm:.1f} BPM. Regenerate the reel to cut it to the new track."
        )
        return dict(_NO_GRID), {"beat_lock": None}, note
    analysis = candidate.analysis
    hero_beat = round((lock.hero_time_sec or 0.0) / period)
    try:
        start, drop_sec, _why = choose_music_start(
            grid, analysis.sections, analysis.grid_drops, analysis.grid_blocks,
            float(hero_beat), lock.total_beats,
        )  # fmt: skip
    except BeatPlanRefused:
        note = "Beat lock dropped: the new track has no steady stretch long enough."
        return dict(_NO_GRID), {"beat_lock": None}, note
    new_lock = lock.model_copy(
        update={
            "bpm": grid.bpm,
            "drop_track_sec": drop_sec,
            "drop_synced": drop_sec is not None,
            "music_candidate_id": candidate.candidate_id,
        }
    )
    timing = {
        "music_start_sec": start,
        "music_bpm": round(grid.bpm, 4),
        "music_first_beat_sec": grid.first_beat_sec,
        "music_gain_db": None,
        "music_fade_in_sec": 0.2 if drop_sec is not None else 0.04,
    }
    return timing, {"beat_lock": new_lock}, "Beat lock kept: same tempo, music re-placed."
