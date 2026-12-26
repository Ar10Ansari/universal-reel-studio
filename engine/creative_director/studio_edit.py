"""The studio edit: story cut plus finishing pass, chosen by an edit style.

This is the one place where the planner side meets the motion engine.  ``StudioEdit`` carries
what the pass needs (style and clip tracks); the director and the orchestrator only ask for

* ``story_timeline``: the shots, cut to the music by looking at the footage, and
* ``finish`` / ``refinish``: camera, joins, colour match, type and sound on top of them.

Every step can fail without costing the reel: the caller then keeps the plain beat cut.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.models.media import AudioAnalysis, MediaAsset, SceneSegment
from app.models.motion import MotionTrack
from app.models.plan import EditDecisionPlan
from engine.creative_director.edit_style import EditStyle, style_for
from engine.creative_director.finishing import finish_plan, refresh_after_edit
from engine.creative_director.style_reference import blend_style, reference_from_data
from engine.music_intelligence.models import MusicCandidate
from engine.music_intelligence.tempo import MusicSection
from engine.reel_planner.beat_planner import BeatPlanRefused, BeatTimeline, Range
from engine.reel_planner.story_cut import plan_story_cut
from engine.reference_intelligence.models import ProjectReferenceProfile

logger = logging.getLogger("reel_studio.creative_director")

CLASSIC = "classic"  # the edit style that means: no studio edit, the engine's plain cut
AUTO = "auto"


@dataclass(frozen=True)
class StudioEdit:
    """What the studio edit works with for one reel."""

    style: EditStyle
    tracks: dict[str, MotionTrack] = field(default_factory=dict)
    keep_look: bool = False  # the user chose the colour grade: the style must not change it


def studio_for(
    wanted: str,
    genre: str,
    tracks: dict[str, MotionTrack],
    reference: ProjectReferenceProfile | None = None,
    use_reference: bool = True,
    bpm: float | None = None,
) -> StudioEdit | None:
    """The studio edit for a genre, or None when the project asked for the classic cut."""
    if wanted == CLASSIC:
        return None
    named = None if wanted in ("", AUTO) else wanted
    style = style_for(genre, named)
    if use_reference and reference is not None and reference.item_count > 0:
        style = blend_style(style, reference_from_data(reference.model_dump(mode="json")), bpm=bpm)
    return StudioEdit(style=style, tracks=tracks)


def story_timeline(
    studio: StudioEdit,
    candidate: MusicCandidate,
    assets: list[MediaAsset],
    scenes: list[SceneSegment],
    audio_analyses: list[AudioAnalysis],
    target_duration_sec: float,
    speech: dict[str, list[tuple[float, float]]],
    blocked: list[Range] | None,
    keep_ambience: bool,
    pace: int,
    export_fps: int,
    candidate_scores: dict[str, float] | None = None,
) -> tuple[BeatTimeline | None, str]:
    """(shots chosen by looking at the footage, note); no timeline when it cannot do well."""
    analysis = candidate.analysis
    if analysis is None or analysis.beat_grid is None:
        return None, "the track has no measured beat grid"
    try:
        timeline = plan_story_cut(
            assets=assets,
            tracks=studio.tracks,
            scenes=scenes,
            audio_analyses=audio_analyses,
            grid=analysis.beat_grid,
            sections=analysis.sections,
            drops=analysis.grid_drops,
            blocks=analysis.grid_blocks,
            target_duration_sec=target_duration_sec,
            style=studio.style,
            export_fps=export_fps,
            speech=speech,
            blocked=blocked,
            keep_ambience=keep_ambience,
            pace=pace,
            candidate_scores=candidate_scores,
        )
    except BeatPlanRefused as reason:
        return None, str(reason)
    except Exception:
        logger.exception("Story cut failed; using the plain beat planner")
        return None, "the story planner failed (see the log)"
    return timeline, f"story cut in the '{studio.style.name}' style"


def finish(
    plan: EditDecisionPlan,
    studio: StudioEdit,
    assets: list[MediaAsset],
    audio_analyses: list[AudioAnalysis],
    sections: list[MusicSection],
) -> EditDecisionPlan:
    """The plan with camera, joins, colour match, type and sound; unchanged when that fails."""
    try:
        return finish_plan(
            plan,
            assets,
            studio.tracks,
            studio.style,
            audio_analyses,
            sections,
            keep_look=studio.keep_look,
        )
    except Exception:
        logger.exception("Finishing pass failed for %s; the plain cut is kept", plan.reel_id)
        return plan


def refinish(
    plan: EditDecisionPlan,
    studio: StudioEdit | None,
    assets: list[MediaAsset],
    audio_analyses: list[AudioAnalysis],
    sections: list[MusicSection],
) -> EditDecisionPlan:
    """Bring the finish back in line after a shot, the music, the hook or the look changed."""
    if studio is None or not plan.edit_style:
        return plan
    try:
        return refresh_after_edit(
            plan,
            assets,
            studio.tracks,
            studio.style,
            audio_analyses,
            sections,
            keep_look=studio.keep_look,
        )
    except Exception:
        logger.exception("Refreshing the finish failed for %s", plan.reel_id)
        return plan
