"""Realistic Reel quantity feasibility estimator."""

from __future__ import annotations

from typing import Literal

from app.models.analysis import CandidateMoment, FeasibilityReport


def deduplicate_candidates(
    candidates: list[CandidateMoment],
    allow_clip_reuse: bool = False,
) -> tuple[list[CandidateMoment], int]:
    """Keep strongest take per duplicate_group_id unless clip reuse is explicitly allowed."""
    usable = [c for c in candidates if c.usable_for_reel]
    if allow_clip_reuse:
        return usable, 0

    best_by_group: dict[str, CandidateMoment] = {}
    merged = 0
    for cand in sorted(usable, key=lambda c: c.score.composite_score, reverse=True):
        grp = cand.narrative_unit.duplicate_group_id or cand.candidate_id
        if grp not in best_by_group:
            best_by_group[grp] = cand
        else:
            merged += 1
    deduped = list(best_by_group.values())
    deduped.sort(key=lambda c: c.score.composite_score, reverse=True)
    return deduped, merged


def estimate_reel_feasibility(
    candidates: list[CandidateMoment],
    requested_reels: int = 1,
    min_reel_duration_sec: float = 6.0,
    allow_clip_reuse: bool = False,
) -> FeasibilityReport:
    """Assess how many distinct, non-repetitive Reels raw footage genuinely supports."""
    total_dur = round(sum(c.estimated_duration_sec for c in candidates), 2)
    deduped, merged_count = deduplicate_candidates(candidates, allow_clip_reuse=allow_clip_reuse)
    usable_dur = round(sum(c.estimated_duration_sec for c in deduped), 2)
    excluded_count = sum(1 for c in candidates if not c.usable_for_reel)

    strong = [c for c in deduped if c.score.composite_score >= 0.30]
    distinct_count = len(strong)

    if distinct_count == 0 or usable_dur < 3.0:
        return FeasibilityReport(
            requested_reels=requested_reels,
            recommended_reels=0,
            feasibility_status="insufficient",
            total_source_duration_sec=total_dur,
            usable_duration_sec=usable_dur,
            distinct_story_count=0,
            duplicate_clusters_merged=merged_count,
            reasons=[
                "No usable high-quality segments survived visual/audio filtering "
                f"({excluded_count} excluded)."
            ],
        )

    # A distinct Reel requires either >= min_reel_duration_sec or a standalone distinct clip
    by_duration_cap = max(1, int(usable_dur // min_reel_duration_sec))
    max_distinct_reels = min(distinct_count, by_duration_cap)
    recommended = min(requested_reels, max_distinct_reels)

    reasons: list[str] = []
    if merged_count > 0:
        reasons.append(f"Merged {merged_count} duplicate/retake clip(s) to avoid repetitive Reels.")
    if excluded_count > 0:
        reasons.append(f"Excluded {excluded_count} black, frozen, or too-short segment(s).")

    status: Literal["full", "reduced", "insufficient"]
    if recommended < requested_reels:
        status = "reduced"
        reasons.append(
            f"Requested {requested_reels} Reels, but {distinct_count} distinct quality moment(s) "
            f"({usable_dur:.1f}s usable) genuinely support {recommended} distinct Reel(s) "
            "without repetition."
        )
    else:
        status = "full"
        reasons.append(
            f"Footage supports all {requested_reels} requested Reels across "
            f"{distinct_count} distinct story moments ({usable_dur:.1f}s usable)."
        )

    return FeasibilityReport(
        requested_reels=requested_reels,
        recommended_reels=recommended,
        feasibility_status=status,
        total_source_duration_sec=total_dur,
        usable_duration_sec=usable_dur,
        distinct_story_count=distinct_count,
        duplicate_clusters_merged=merged_count,
        reasons=reasons,
    )
