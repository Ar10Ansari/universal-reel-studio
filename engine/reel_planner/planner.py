"""Reel planner allocating non-overlapping distinct clips and pacing targets."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.models.analysis import CandidateMoment, FeasibilityReport
from app.models.common import PlatformTarget, StoryRole
from app.models.media import SceneSegment
from engine.reel_planner.feasibility import deduplicate_candidates
from engine.reference_intelligence.models import ProjectReferenceProfile


class ReelPlanDraft(BaseModel):
    """Pre-creative-direction timeline allocation for a single Reel."""

    reel_id: str
    reel_index: int
    title: str
    candidates: list[CandidateMoment] = Field(min_length=1)
    target_duration_sec: float = Field(gt=0.0)
    platform_targets: list[PlatformTarget] = Field(min_length=1)


def _max_duration_for_platforms(
    platforms: list[PlatformTarget],
    custom_target_sec: float | None,
) -> float:
    if custom_target_sec is not None:
        return custom_target_sec
    if PlatformTarget.YOUTUBE_SHORTS in platforms:
        return 55.0
    return 60.0


def _build_curated_single_reel(
    project_id: str,
    deduped: list[CandidateMoment],
    platforms: list[PlatformTarget],
    max_dur: float,
    custom_duration_sec: float | None,
    scenes: list[SceneSegment] | None,
    reference_profile: ProjectReferenceProfile | None,
) -> list[ReelPlanDraft]:
    """Select the single strongest, shot-varied, unobstructed chronological narrative."""
    scene_map = {s.scene_id: s for s in (scenes or [])}
    clean = [
        c
        for c in deduped
        if not (
            (sc := scene_map.get(c.narrative_unit.clip_spans[0].scene_id))
            and (sc.is_obstructed or sc.obstruction_ratio >= 0.25)
        )
    ]
    pool = clean or deduped

    # Target cohesive duration calibrated to reference length (typically ~34-44s)
    if custom_duration_sec is not None:
        target_dur = min(max_dur, custom_duration_sec)
    elif reference_profile and reference_profile.items:
        vid_durs = [i.duration_sec for i in reference_profile.items if i.media_kind == "video"]
        ref_dur = float(sum(vid_durs) / len(vid_durs)) if vid_durs else 38.0
        target_dur = round(max(18.0, min(max_dur, ref_dur * 0.92, 44.0)), 2)
    else:
        target_dur = round(min(max_dur, 38.0), 2)

    avg_cut = reference_profile.recommended_avg_cut_sec if reference_profile else 2.8
    shot_budget = max(6, min(15, round(target_dur / max(1.8, avg_cut))))

    ranked = sorted(
        pool,
        key=lambda c: (
            1 if c.narrative_unit.story_role in {StoryRole.HOOK, StoryRole.CLIMAX} else 0,
            c.score.composite_score,
        ),
        reverse=True,
    )

    selected: list[CandidateMoment] = []
    used_scenes: set[str] = set()
    asset_counts: dict[str, int] = {}
    scale_counts: dict[str, int] = {}
    distinct_assets = {c.narrative_unit.clip_spans[0].asset_id for c in ranked}
    max_per_asset = 2 if len(distinct_assets) >= 4 else 4

    # Pass 1: diversify across wide / medium / close_up / detail and quality peaks
    for target_pass in range(2):
        for cand in ranked:
            if len(selected) >= shot_budget:
                break
            span = cand.narrative_unit.clip_spans[0]
            if span.scene_id in used_scenes:
                continue
            if asset_counts.get(span.asset_id, 0) >= max_per_asset and target_pass == 0:
                continue
            sc = scene_map.get(span.scene_id)
            scale = sc.shot_scale if sc else "medium"
            if target_pass == 0 and scale_counts.get(scale, 0) >= max(2, shot_budget // 3):
                # Give missing scales (e.g., close_up/detail/wide) a fair slot first
                continue
            selected.append(cand)
            used_scenes.add(span.scene_id)
            asset_counts[span.asset_id] = asset_counts.get(span.asset_id, 0) + 1
            scale_counts[scale] = scale_counts.get(scale, 0) + 1

    if not selected:
        selected = ranked[:1]

    selected_sorted = sorted(selected, key=lambda c: c.narrative_unit.chronology_order)
    # Put strongest clear opening hook first while body stays chronological
    hook_cand = max(
        selected_sorted,
        key=lambda c: (
            1 if c.narrative_unit.story_role == StoryRole.HOOK else 0,
            c.score.hook_potential,
            c.score.visual_interest,
        ),
    )
    if selected_sorted and hook_cand.candidate_id != selected_sorted[0].candidate_id:
        if any(c.narrative_unit.requires_chronology for c in selected_sorted):
            pass
        else:
            selected_sorted = [hook_cand] + [
                c for c in selected_sorted if c.candidate_id != hook_cand.candidate_id
            ]

    est_total = sum(c.estimated_duration_sec for c in selected_sorted)
    lead_title = selected_sorted[0].narrative_unit.title
    bounded_dur = max(4.0, round(min(max_dur, max(target_dur, min(est_total, max_dur))), 2))
    return [
        ReelPlanDraft(
            reel_id=f"{project_id}_reel_01",
            reel_index=1,
            title=f"Reel 1: {lead_title[:48]}",
            candidates=selected_sorted,
            target_duration_sec=bounded_dur,
            platform_targets=platforms,
        )
    ]


def build_reel_drafts(
    project_id: str,
    candidates: list[CandidateMoment],
    feasibility: FeasibilityReport,
    platforms: list[PlatformTarget],
    target_count: int | None = None,
    custom_duration_sec: float | None = None,
    allow_clip_reuse: bool = False,
    scenes: list[SceneSegment] | None = None,
    reference_profile: ProjectReferenceProfile | None = None,
) -> list[ReelPlanDraft]:
    """Allocate distinct candidate moments across N independent Reel drafts."""
    _ = project_id
    desired = target_count if target_count is not None else feasibility.recommended_reels
    if desired <= 0:
        return []

    deduped, _ = deduplicate_candidates(candidates, allow_clip_reuse=allow_clip_reuse)
    if not deduped:
        return []

    actual_count = min(desired, len(deduped)) if not allow_clip_reuse else desired
    max_dur = _max_duration_for_platforms(platforms, custom_duration_sec)
    if actual_count == 1:
        return _build_curated_single_reel(
            project_id=project_id,
            deduped=deduped,
            platforms=platforms,
            max_dur=max_dur,
            custom_duration_sec=custom_duration_sec,
            scenes=scenes,
            reference_profile=reference_profile,
        )

    ideal_reel_dur = custom_duration_sec or min(max_dur, 28.0)

    buckets: list[list[CandidateMoment]] = [[] for _ in range(actual_count)]
    bucket_durations = [0.0 for _ in range(actual_count)]

    # Seed each Reel with one unique top-scoring anchor (prefer HOOK/CLIMAX anchors first)
    ordered_pool = sorted(
        deduped,
        key=lambda c: (
            1 if c.narrative_unit.story_role in {StoryRole.HOOK, StoryRole.CLIMAX} else 0,
            c.score.composite_score,
        ),
        reverse=True,
    )

    used_indices: set[int] = set()
    for r_idx in range(actual_count):
        pick = ordered_pool[r_idx % len(ordered_pool)]
        buckets[r_idx].append(pick)
        bucket_durations[r_idx] += pick.estimated_duration_sec
        if r_idx < len(ordered_pool):
            used_indices.add(r_idx)

    # Distribute remaining distinct moments greedily to Reels under ideal duration
    for c_idx, cand in enumerate(ordered_pool):
        if c_idx in used_indices:
            continue
        target_bucket = min(
            range(actual_count),
            key=lambda i: (bucket_durations[i], len(buckets[i])),
        )
        if bucket_durations[target_bucket] + cand.estimated_duration_sec <= max_dur:
            buckets[target_bucket].append(cand)
            bucket_durations[target_bucket] += cand.estimated_duration_sec

    drafts: list[ReelPlanDraft] = []
    for r_idx, items in enumerate(buckets):
        # Preserve chronological order whenever clips share chronological context
        if any(c.narrative_unit.requires_chronology for c in items):
            items_sorted = sorted(items, key=lambda c: c.narrative_unit.chronology_order)
        else:
            items_sorted = items
        total_dur = round(min(max_dur, sum(c.estimated_duration_sec for c in items_sorted)), 2)
        if total_dur <= 0.0:
            continue
        lead_title = items_sorted[0].narrative_unit.title
        capped = ideal_reel_dur if total_dur > max_dur else total_dur
        drafts.append(
            ReelPlanDraft(
                reel_id=f"{project_id}_reel_{r_idx + 1:02d}",
                reel_index=r_idx + 1,
                title=f"Reel {r_idx + 1}: {lead_title[:48]}",
                candidates=items_sorted,
                target_duration_sec=max(2.0, min(total_dur, capped)),
                platform_targets=platforms,
            )
        )
    return drafts
