"""Short-form story format classifier and creative blueprint generator (V2)."""

from __future__ import annotations

import re

from app.models.analysis import CandidateMoment
from app.models.common import GraphicsIntensity, StoryRole
from app.models.plan import (
    BeatSyncDecision,
    CaptionSpec,
    CreativeDirectionSummary,
    GraphicOverlaySpec,
    StoryFormatPattern,
    TimelineSegmentPlan,
)
from engine.genre_detection.registry import EditingPreset
from engine.music_intelligence.models import FootageMusicProfile, MusicMatchResult
from engine.reference_intelligence.models import ProjectReferenceProfile


def select_short_form_format(
    effective_genre: str,
    candidates: list[CandidateMoment],
    profile: FootageMusicProfile,
) -> StoryFormatPattern:
    """Select an honest short-form story architecture fitted to footage and genre."""
    roles = [c.narrative_unit.story_role for c in candidates]
    titles_blob = " ".join(c.narrative_unit.title.lower() for c in candidates)
    transcript_blob = " ".join(c.narrative_unit.transcript_summary.lower() for c in candidates)

    if effective_genre == "educational":
        if "?" in transcript_blob or "why" in transcript_blob or "secret" in transcript_blob:
            return "curiosity_gap"
        return "educational_breakdown"

    if effective_genre == "comedy":
        if "unexpected" in titles_blob or "plot" in titles_blob or "wait" in transcript_blob:
            return "unexpected_twist"
        return "loop_friendly_ending"

    if effective_genre == "podcast_interview":
        return "curiosity_gap" if "?" in transcript_blob else "hook_payoff"

    if effective_genre == "product_beauty":
        return "loop_friendly_ending" if len(candidates) >= 2 else "hook_payoff"

    if StoryRole.HOOK in roles and (StoryRole.CLIMAX in roles or StoryRole.PAYOFF in roles):
        if effective_genre in {"sports", "motovlogging"}:
            return "hook_payoff"
        return "story_progression"

    if profile.emotional_tone.intensity_trajectory == "rising_climax":
        return "story_progression"
    return "hook_payoff"


def build_creative_direction_summary(
    effective_genre: str,
    draft_title: str,
    hook_text: str,
    preset: EditingPreset,
    intensity: GraphicsIntensity,
    candidates: list[CandidateMoment],
    segments: list[TimelineSegmentPlan],
    captions: CaptionSpec,
    graphics: list[GraphicOverlaySpec],
    profile: FootageMusicProfile,
    music_match: MusicMatchResult,
    beat_decisions: list[BeatSyncDecision],
    trend_references: list[str],
    reference_profile: ProjectReferenceProfile | None = None,
) -> CreativeDirectionSummary:
    """Assemble explainable creative direction, title suggestion, and cover concept."""
    story_format = select_short_form_format(effective_genre, candidates, profile)
    genre_label = effective_genre.replace("_", " ").title()

    role_flow = " -> ".join(c.narrative_unit.story_role.value for c in candidates[:5])
    seq_label = role_flow or "sequence"
    story_structure = (
        f"Format '{story_format}' across {len(segments)} timeline beats ({seq_label}). "
        f"Pacing targets ~{preset.avg_cut_sec:.1f}s visual cadence calibrated to footage motion."
    )

    hook_strategy = (
        f"{preset.hook_strategy} anchored on '{hook_text[:52] or draft_title[:52]}'"
        if hook_text
        else f"{preset.hook_strategy} opening on highest-interest visual frame"
    )

    trans_set = sorted({s.transition_in.value for s in segments})
    pulse_note = (
        "drop/beat transitions aligned to musical pulse."
        if beat_decisions
        else "natural story transitions."
    )
    transition_plan = f"Uses {', '.join(trans_set)} under {intensity.value} intensity; {pulse_note}"

    caption_strategy = (
        f"Safe-zone '{captions.style}' chunks ({len(captions.lines)} timed lines) above bottom UI."
        if captions.enabled and captions.lines
        else (
            f"Safe-zone '{captions.style}' ready (minimal/visual-led footage with light speech)."
        )
    )

    graphic_kinds = sorted({g.graphic_type.value for g in graphics})
    graphics_plan = (
        f"{len(graphics)} verified overlays ({', '.join(graphic_kinds)}) inside 9:16 safe bounds."
        if graphics
        else "Zero extra graphic overlays to keep visual frame unobstructed."
    )

    raw_title = hook_text.strip() or draft_title.strip() or f"{genre_label} Highlight"
    if re.search(r"asset_[0-9a-f]{6,}_s\d+", raw_title, flags=re.IGNORECASE):
        raw_title = f"{genre_label} Highlight"
    clean_title = raw_title.rstrip(".")
    if len(clean_title) > 68:
        clean_title = clean_title[:65].rstrip() + "..."

    peak_seg = max(
        segments,
        key=lambda s: (s.freeze_at_end_sec > 0.0, s.zoom_effect != "none", s.output_duration_sec),
    )
    cover_thumbnail_concept = (
        f"Extract sharp frame near peak action (~{peak_seg.source_in:.1f}s) with centered "
        f"upper-third title '{clean_title[:36]}' leaving lower 25% UI zone clear."
    )

    cand = music_match.candidate
    trend_note = (
        f"Guided by {len(trend_references)} documented trend/recommendation pattern(s)."
        if trend_references
        else "Driven directly by local footage pacing and acoustic signals."
    )
    ref_summary = ""
    ref_palette: list[str] = []
    ref_zone = ""
    if reference_profile is not None and reference_profile.item_count > 0:
        ref_summary = reference_profile.inspiration_summary
        ref_palette = list(reference_profile.palette_hex)
        ref_zone = reference_profile.recommended_caption_zone

    creative_reasoning = (
        f"{profile.reasoning} {music_match.selection_reasoning} {trend_note} {ref_summary}"
    ).strip()

    return CreativeDirectionSummary(
        detected_mood=profile.primary_mood.value,
        secondary_mood=profile.secondary_mood.value if profile.secondary_mood else None,
        emotional_arc_summary=profile.emotional_tone.arc_summary,
        story_format=story_format,
        story_structure=story_structure,
        hook_strategy=hook_strategy,
        editing_style=preset.style_preset,
        caption_strategy=caption_strategy,
        transition_plan=transition_plan,
        graphics_plan=graphics_plan,
        suggested_title=clean_title,
        cover_thumbnail_concept=cover_thumbnail_concept,
        music_candidate_id=cand.candidate_id,
        music_direction_title=cand.title,
        music_compatibility_score=music_match.compatibility.composite_score,
        music_energy=cand.analysis.avg_energy if cand.analysis else cand.energy_level,
        music_bpm=cand.bpm,
        music_selection_reasoning=music_match.selection_reasoning,
        beat_sync_decisions=beat_decisions,
        reference_inspiration_summary=ref_summary,
        reference_palette_hex=ref_palette,
        reference_caption_zone=ref_zone,
        creative_reasoning=creative_reasoning,
    )
