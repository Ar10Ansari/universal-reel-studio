"""Beat-sync verification for beat-locked reels: planned cuts, audible phase, picture cuts."""

from __future__ import annotations

from pathlib import Path

from app.models.plan import EditDecisionPlan
from app.models.qc import BeatSyncMeasure
from engine.music_intelligence.tempo import GRID_SPREAD_LIMIT_MS
from engine.quality_control.measured import (
    detect_cut_times,
    find_music_phase,
    match_planned_cuts,
)

MAX_PHASE_MS = 30.0  # audible beat may sit this far from the planned grid
MAX_SPREAD_MS = GRID_SPREAD_LIMIT_MS  # and the windows of one reel must agree this closely


def planned_cut_times(plan: EditDecisionPlan) -> list[float]:
    """Timeline seconds of every cut (not the start of the reel), from the plan itself."""
    cuts: list[float] = []
    t = 0.0
    for seg in plan.timeline_segments[:-1]:
        t += seg.output_duration_sec
        cuts.append(t)
    return cuts


def timeline_beat_phase(plan: EditDecisionPlan) -> float | None:
    """Timeline time of a music beat, or None when the plan carries no music grid."""
    sd = plan.sound_design
    if not sd.music_bpm or sd.music_first_beat_sec is None:
        return None
    period = 60.0 / sd.music_bpm
    return (sd.music_first_beat_sec - sd.music_start_sec) % period


def off_grid_sec(t: float, period: float, phase: float) -> float:
    """Distance from a time to the nearest beat of the grid."""
    return abs((t - phase + period / 2.0) % period - period / 2.0)


def measure_beat_sync(plan: EditDecisionPlan, video_path: Path | None) -> BeatSyncMeasure | None:
    """Check a beat-locked plan against its grid, and its render against the plan."""
    phase = timeline_beat_phase(plan)
    if plan.beat_lock is None or phase is None or not plan.sound_design.music_bpm:
        return None
    bpm = plan.sound_design.music_bpm
    period = 60.0 / bpm
    frame = 1.0 / max(1, plan.export_fps)
    cuts = planned_cut_times(plan)
    on_grid = sum(1 for t in cuts if off_grid_sec(t, period, phase) <= frame + 1e-6)
    out = BeatSyncMeasure(
        planned_cuts=len(cuts), planned_on_grid=on_grid / len(cuts) if cuts else 1.0
    )
    if video_path is None or not video_path.exists():
        return out
    heard, examined = find_music_phase(video_path, bpm, phase)
    if examined:
        out.music_beat_found = heard is not None
    if heard is not None:
        out.music_phase_worst_ms = round(heard.worst_abs_ms, 1)
        out.music_phase_spread_ms = round(heard.spread_ms, 1)
    seen = detect_cut_times(video_path)
    if seen is not None and cuts:
        match = match_planned_cuts(seen, cuts, tolerance_sec=1.5 * frame)
        out.picture_cuts_found = match.matched
        out.picture_cuts_unmatched = match.unmatched_detections
    return out


def music_is_on_grid(measure: BeatSyncMeasure) -> bool | None:
    """True/False when the audible beat was measured, None when it could not be."""
    if measure.music_phase_worst_ms is None or measure.music_phase_spread_ms is None:
        return None
    return (
        measure.music_phase_worst_ms <= MAX_PHASE_MS
        and measure.music_phase_spread_ms <= MAX_SPREAD_MS
    )


def off_grid_reason(measure: BeatSyncMeasure) -> str:
    """Why ``music_is_on_grid`` said no, naming the figure that is over its limit."""
    worst = measure.music_phase_worst_ms or 0.0
    spread = measure.music_phase_spread_ms or 0.0
    if worst > MAX_PHASE_MS:
        return f"The music's audible beat is {worst:.0f} ms off the grid the reel was cut to."
    return (
        f"The music's audible beat wanders by {spread:.0f} ms over the reel "
        f"(limit {MAX_SPREAD_MS:.0f} ms): it does not hold the grid the reel was cut to."
    )
