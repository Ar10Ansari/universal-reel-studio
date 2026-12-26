"""Beat-accurate planning for the automatic pipeline.

Turns a reel draft into whole-beat shots on the real music grid: slots are laid out first
(so the reel length and the drop position never move), then filled with source windows.
Camera-audio hits are pinned to beats and the music's drop lands on the best moment.
The module is pure: no file access, everything comes in as analysed data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from app.models.analysis import CandidateMoment
from app.models.media import AudioAnalysis, MediaAsset, SceneSegment
from app.models.plan import TimelineSegmentPlan
from engine.music_intelligence.tempo import (
    GRID_SPREAD_LIMIT_MS,
    BeatGrid,
    DropPoint,
    GridBlock,
    MusicSection,
)
from engine.reel_planner.shotlist import ShotSpec, compile_shot

MIN_GRID_CONFIDENCE = 0.15
MIN_BLOCK_COHERENCE = 0.30
MAX_BLOCK_PHASE_MS = 25.0
# Quality control fails a reel whose audible beat wanders more than GRID_SPREAD_LIMIT_MS;
# the planner stays a little inside that, so it never accepts a track the check rejects.
MAX_BLOCK_SPREAD_MS = GRID_SPREAD_LIMIT_MS - 5.0
MIN_BEAT_BLOCK_SHARE = 0.75
HIT_MIN_SHARPNESS = 0.6
HIT_MIN_PEAK_DB = -10.0
HIT_MIN_GAP_SEC = 1.5
HITS_PER_CANDIDATE = 3
SHOTS_PER_CLIP = 4
SHOTS_PER_CLIP_ROOMY = 2  # when there are enough clips to fill the reel this way
MAX_SPEECH_SHARE = 0.25
MAX_SILENT_SHOT_SEC = 5.8
MAX_OPENER_SEC = 4.0
MIN_SHOT_SEC = 0.7
CLIP_HEAD_CLEAR_SEC = 0.5
CLIP_TAIL_CLEAR_SEC = 0.7
OTHER_REEL_OVERLAP_SEC = 0.5
SAME_CLIP_GAP_SEC = 0.5  # two shots from one clip never show footage closer than this
CLOSING_CHOICES = 3  # the closing shot comes from the last few moments of the shoot
EXTRA_WINDOW_MIN_SEC = 6.0  # a scene this long may give a second and third window
STANDARD_RATES = (24.0, 25.0, 30.0, 50.0, 60.0, 120.0, 240.0)


@dataclass(frozen=True)
class Slot:
    """A fixed place on the timeline, measured in beats."""

    start_beat: float
    beats: float
    kind: str  # "lead", "hero", "body", "last"


@dataclass(frozen=True)
class Source:
    """A stretch of one clip a shot may be cut from, around a hit or a point of interest."""

    asset: MediaAsset
    win_in: float  # usable source range (the scene, widened to free neighbouring scenes)
    win_out: float
    focus_sec: float  # the hit, or the moment a hit-less window is centred on
    is_hit: bool
    score: float
    crop: tuple[float, float]
    hit_peak_db: float = -60.0
    candidate_id: str = ""
    scene_id: str = ""
    in_draft: bool = True
    order: int = 0  # position in the draft (story order)


@dataclass
class BeatTimeline:
    """Result of beat planning: compiled segments plus the music placement."""

    segments: list[TimelineSegmentPlan]
    slots: list[Slot]
    period: float
    total_beats: float
    music_start_sec: float
    hero_index: int
    hero_time_sec: float
    drop_track_sec: float | None
    drop_synced: bool
    hit_times: list[float] = field(default_factory=list)  # timeline seconds of pinned hits
    hit_indices: list[int] = field(default_factory=list)  # the shots those hits are in
    notes: list[str] = field(default_factory=list)


class BeatPlanRefused(Exception):
    """Beat planning is not possible for this reel; the message says why."""


def beat_unit(bpm: float) -> float:
    """Smallest shot step in beats, so pacing in seconds stays similar across tempos."""
    if bpm > 160.0:
        return 2.0
    if bpm < 85.0:
        return 0.5
    return 1.0


def slow_motion_speed(asset_fps: float, export_fps: int) -> float | None:
    """Slowest clean speed for a clip, or None when it has no spare frames."""
    if not any(abs(asset_fps - r) <= 0.02 * r for r in STANDARD_RATES):
        return None
    speed = export_fps / asset_fps
    return round(max(0.5, speed), 4) if speed <= 0.6 else None


def _units_for(seconds: float, period: float, unit: float) -> float:
    """Beats (a multiple of the unit) covering at least the given seconds."""
    return max(unit, math.ceil(seconds / period / unit - 1e-9) * unit)


def hit_lead_beats(slot_beats: float, period: float, unit: float) -> float:
    """Beats of picture shown before a pinned hit inside a slot of the given length."""
    tail = _units_for(0.4, period, unit)
    want = tail
    if slot_beats >= 4.0 * unit:
        want = max(_units_for(0.6, period, unit), 2.0 * unit)
    return max(0.0, min(want, slot_beats - tail))


_BODY_PATTERNS: dict[int, tuple[float, ...]] = {
    -1: (4.0, 4.0, 8.0),
    0: (2.0, 2.0, 4.0),
    1: (2.0, 2.0, 2.0, 4.0),
}


def layout_slots(
    total_beats: float, hero_beat: float, period: float, unit: float, pace: int = 0
) -> list[Slot]:
    """Fixed slot list: lead-in shots, the hero around hero_beat, quick body, a long last shot."""
    run = hit_lead_beats(4.0 * unit, period, unit)
    hero_tail = max(2.0 * unit, _units_for(0.5, period, unit))
    hero_start = max(0.0, hero_beat - run)
    hero_end = min(total_beats, hero_beat + hero_tail)
    slots: list[Slot] = []
    lead_len = 4.0 * unit if 4.0 * unit * period <= MAX_OPENER_SEC else 2.0 * unit
    cursor = 0.0
    while (
        hero_start - cursor >= lead_len + 2.0 * unit - 1e-9
        or abs(hero_start - cursor - lead_len) < 1e-9
    ):
        slots.append(Slot(cursor, lead_len, "lead"))
        cursor += lead_len
    rest = hero_start - cursor
    if rest >= 2.0 * unit - 1e-9:
        slots.append(Slot(cursor, rest, "lead"))
    elif rest > 1e-9:
        hero_start = cursor  # too short for a shot of its own: the hero starts earlier
    slots.append(Slot(hero_start, hero_end - hero_start, "hero"))
    last_len = 8.0 * unit if 8.0 * unit * period <= MAX_SILENT_SHOT_SEC else 4.0 * unit
    last_len = min(last_len, max(0.0, total_beats - hero_end))
    body_end = total_beats - last_len
    cursor = hero_end
    pattern = _BODY_PATTERNS.get(pace, _BODY_PATTERNS[0])
    n = 0
    while body_end - cursor >= 2.0 * unit - 1e-9:
        want = pattern[n % len(pattern)] * unit
        left = body_end - cursor
        take = want if left - want >= 2.0 * unit - 1e-9 or abs(left - want) < 1e-9 else left
        if take * period > MAX_SILENT_SHOT_SEC:
            take = 2.0 * unit
        slots.append(Slot(cursor, take, "body"))
        cursor += take
        n += 1
    if body_end - cursor > 1e-9 and slots:
        prev = slots[-1]
        slots[-1] = Slot(prev.start_beat, prev.beats + (body_end - cursor), prev.kind)
    if last_len > 1e-9:
        slots.append(Slot(body_end, last_len, "last"))
    return slots


def _scene_usable(scene: SceneSegment | None) -> bool:
    if scene is None:
        return True
    if scene.is_black_or_blank or scene.is_frozen or scene.is_obstructed:
        return False
    return scene.obstruction_ratio < 0.25 and scene.sharpness_score >= 0.22


def _widened_window(
    scene: SceneSegment | None, start: float, end: float, clip_scenes: list[SceneSegment]
) -> tuple[float, float]:
    """The candidate span plus directly adjoining usable scenes of the same clip."""
    lo, hi = start, end
    for other in clip_scenes:
        if scene is not None and other.scene_id == scene.scene_id:
            continue
        if not _scene_usable(other):
            continue
        if abs(other.end_sec - start) < 0.05:
            lo = min(lo, other.start_sec)
        elif abs(other.start_sec - end) < 0.05:
            hi = max(hi, other.end_sec)
    return lo, hi


def _qualifying_hits(
    audio: AudioAnalysis | None, lo: float, hi: float
) -> list[tuple[float, float, float]]:
    """(time, sharpness, peak_db) of loud, sharp hits inside [lo, hi], best first, spaced apart."""
    if audio is None:
        return []
    found = [
        (e.time_sec, e.sharpness, e.peak_db)
        for e in audio.impact_events
        if lo <= e.time_sec <= hi
        and e.sharpness >= HIT_MIN_SHARPNESS
        and e.peak_db >= HIT_MIN_PEAK_DB
    ]
    found.sort(key=lambda h: -(h[1] + 0.02 * h[2]))
    kept: list[tuple[float, float, float]] = []
    for hit in found:
        if all(abs(hit[0] - k[0]) >= HIT_MIN_GAP_SEC for k in kept):
            kept.append(hit)
        if len(kept) >= HITS_PER_CANDIDATE:
            break
    return kept


def _hit_score(
    hit: tuple[float, float, float], audio: AudioAnalysis, asset: MediaAsset, composite: float
) -> float:
    t, sharp, peak = hit
    level = max(0.0, min(1.0, (peak + 12.0) / 12.0))
    score = 0.45 * sharp + 0.25 * level + 0.20 * composite
    near = sum(1 for e in audio.impact_events if e.time_sec != t and abs(e.time_sec - t) <= 1.0)
    if near >= 2:
        score -= 0.15  # a rattle or repeated knocks, not one clean hit
    if t < 0.5 or t > asset.duration_sec - 0.5:
        score -= 0.20  # record-button handling noise
    return score


def _focus_without_hit(audio: AudioAnalysis | None, lo: float, hi: float) -> float:
    """Where to centre a window that has no qualifying hit."""
    if audio is not None:
        soft = [
            e
            for e in audio.impact_events
            if lo + 0.3 <= e.time_sec <= hi - 0.3 and e.sharpness >= 0.35
        ]
        if soft:
            return max(soft, key=lambda e: e.sharpness + 0.02 * e.peak_db).time_sec
    return (lo + hi) / 2.0


def collect_sources(
    draft_candidates: list[CandidateMoment],
    reserve_candidates: list[CandidateMoment],
    assets: dict[str, MediaAsset],
    scenes: list[SceneSegment],
    audio: dict[str, AudioAnalysis],
) -> list[Source]:
    """Every usable stretch of footage: one source per hit, one per hit-less candidate."""
    scene_by_id = {s.scene_id: s for s in scenes}
    clip_scenes: dict[str, list[SceneSegment]] = {}
    for sc in scenes:
        clip_scenes.setdefault(sc.asset_id, []).append(sc)
    seen: set[str] = set()
    out: list[Source] = []
    ordered = [(c, True) for c in draft_candidates] + [(c, False) for c in reserve_candidates]
    for order, (cand, in_draft) in enumerate(ordered):
        if cand.candidate_id in seen or not cand.usable_for_reel:
            continue
        seen.add(cand.candidate_id)
        span = cand.narrative_unit.clip_spans[0]
        asset = assets.get(span.asset_id)
        scene = scene_by_id.get(span.scene_id)
        if asset is None or asset.duration_sec <= 0.0 or not _scene_usable(scene):
            continue
        start, end = span.start_sec, min(span.end_sec, asset.duration_sec)
        if end - start < MIN_SHOT_SEC:
            continue
        lo, hi = _widened_window(scene, start, end, clip_scenes.get(asset.asset_id, []))
        hi = min(hi, asset.duration_sec)
        # The first and last moments of a clip hold the record button being pressed: a hit
        # there is never pinned, and the picture avoids them when the clip can spare them.
        head, tail = CLIP_HEAD_CLEAR_SEC, asset.duration_sec - CLIP_TAIL_CLEAR_SEC
        if min(hi, tail) - max(lo, head) >= MAX_SILENT_SHOT_SEC:
            lo, hi = max(lo, head), min(hi, tail)
        crop = (scene.subject_center_x, scene.subject_center_y) if scene else (0.5, 0.5)
        clip_audio = audio.get(asset.asset_id)
        composite = cand.score.composite_score
        hits = [h for h in _qualifying_hits(clip_audio, start, end) if head <= h[0] <= tail]
        common: dict[str, Any] = {
            "asset": asset,
            "win_in": lo,
            "win_out": hi,
            "crop": crop,
            "candidate_id": cand.candidate_id,
            "scene_id": span.scene_id,
            "in_draft": in_draft,
            "order": order,
        }
        for hit in hits:
            assert clip_audio is not None
            out.append(
                Source(
                    focus_sec=hit[0],
                    is_hit=True,
                    score=_hit_score(hit, clip_audio, asset, composite),
                    hit_peak_db=hit[2],
                    **common,
                )
            )
        if not hits:
            motion = scene.motion_score if scene else 0.0
            out.append(
                Source(
                    focus_sec=_focus_without_hit(clip_audio, start, end),
                    is_hit=False,
                    score=0.20 * composite + 0.05 * motion,
                    **common,
                )
            )
        if end - start >= EXTRA_WINDOW_MIN_SEC:
            # Long scenes can be visited again; these are the last footage to be used.
            for share in (0.2, 0.8):
                out.append(
                    Source(
                        focus_sec=start + share * (end - start),
                        is_hit=False,
                        score=0.02 * composite,
                        **common,
                    )
                )
    return out


Range = tuple[str, float, float]  # asset id, source in, source out
NOT_ENOUGH_MOMENTS = "too few different clips and moments to fill a reel this long"


def _overlap(ranges: list[Range], asset_id: str, lo: float, hi: float) -> float:
    return max(
        (min(hi, b) - max(lo, a) for aid, a, b in ranges if aid == asset_id),
        default=0.0,
    )


def _covered(ranges: list[Range], asset_id: str, lo: float, hi: float) -> float:
    """Seconds of [lo, hi] lying inside the clip's ranges; overlapping ranges count once."""
    inside = sorted(
        (max(lo, a), min(hi, b))
        for aid, a, b in ranges
        if aid == asset_id and min(hi, b) > max(lo, a)
    )
    total, edge = 0.0, lo
    for a, b in inside:
        a = max(a, edge)
        if b > a:
            total += b - a
            edge = b
    return total


def camera_gain_db(source: Source, keep_ambience: bool) -> float | None:
    """Hits are levelled to about -8 dBFS under the music; other shots are muted."""
    if source.is_hit:
        return round(max(-12.0, min(6.0, -8.0 - source.hit_peak_db)), 1)
    return -18.0 if keep_ambience else None


def place_source(
    source: Source,
    slot: Slot,
    period: float,
    unit: float,
    export_fps: int,
    used: list[Range],
    blocked: list[Range],
    keep_ambience: bool = False,
    fixed_lead: float | None = None,
) -> tuple[TimelineSegmentPlan, float | None] | None:
    """Cut the slot from this source. Returns (segment, beat of the pinned hit) or None."""
    asset = source.asset
    slow = slow_motion_speed(asset.fps, export_fps)
    base: dict[str, Any] = {
        "clip": asset.asset_id,
        "beats": slot.beats,
        "crop": source.crop,
        "audio_db": camera_gain_db(source, keep_ambience),
        "note": f"{slot.kind} shot from {asset.filename}",
    }
    attempts: list[tuple[ShotSpec, float | None]] = []
    if source.is_hit or fixed_lead is not None:
        leads = [fixed_lead] if fixed_lead is not None else []
        if fixed_lead is None:
            lead = hit_lead_beats(slot.beats, period, unit)
            while lead >= unit - 1e-9:
                on_beat = slot.start_beat + lead
                if abs(on_beat - round(on_beat)) < 1e-6:  # never pin a hit to a half beat
                    leads.append(lead)
                lead -= unit
        for lead_beats in leads:
            assert lead_beats is not None
            tail = slot.beats - lead_beats
            speeds: list[float | list[tuple[float, float]]] = []
            # The closing shot plays in real time: the end card sits on it.
            roomy = slot.kind == "hero" or (slot.beats >= 4.0 * unit and slot.kind != "last")
            if slow is not None and source.is_hit and roomy and tail > 0:
                speeds.append([(lead_beats, 1.0), (tail, slow)] if lead_beats > 0 else slow)
            speeds.append(1.0)
            for speed in speeds:
                spec = ShotSpec(
                    anchor=source.focus_sec, anchor_beat=lead_beats, speed=speed, **base
                )
                attempts.append((spec, lead_beats))
    if fixed_lead is None:
        # Unpinned window: as close to the point of interest as free footage allows.
        # A hit that is not on a beat must not be played loud, so it gets the ordinary level.
        quiet = {**base, "audio_db": -18.0 if keep_ambience else None}
        length = slot.beats * period
        room = source.win_out - source.win_in - length
        if room >= -1e-6:
            centred = source.focus_sec - length / 2.0
            ideal = max(source.win_in, min(centred, source.win_out - length))
            steps = [source.win_in + k * 0.25 for k in range(int(max(0.0, room) / 0.25) + 1)]
            for start in [ideal, *sorted(steps, key=lambda t: abs(t - ideal))]:
                attempts.append((ShotSpec(start=round(max(0.0, start), 4), **quiet), None))
    for spec, hit_beat in attempts:
        try:
            seg = compile_shot(spec, asset, period)
        except ValueError:
            continue
        if seg.source_in < source.win_in - 1e-3 or seg.source_out > source.win_out + 1e-3:
            continue
        gap = SAME_CLIP_GAP_SEC
        if _overlap(used, asset.asset_id, seg.source_in - gap, seg.source_out + gap) > 0.0:
            continue
        shared = _covered(blocked, asset.asset_id, seg.source_in, seg.source_out)
        if shared > min(OTHER_REEL_OVERLAP_SEC, 0.2 * (seg.source_out - seg.source_in)):
            continue
        return seg, hit_beat
    return None


def blocks_carry_beat(
    blocks: list[GridBlock], start: float, end: float, judge_from: float | None = None
) -> bool:
    """True when the music inside [start, end] has an audible beat that sits on the grid.

    An audible beat that is off the grid, or that wanders too far between blocks, refuses the
    whole span. The share of music that must carry a beat is counted from ``judge_from``
    onwards: the bars before a drop are often a breakdown with no beat at all.
    """
    count_from = start if judge_from is None else max(start, judge_from)
    total = carrying = 0.0
    errors: list[float] = []
    for b in blocks:
        if min(end, b.end_sec) - max(start, b.start_sec) <= 0.0:
            continue
        audible = b.coherence >= MIN_BLOCK_COHERENCE
        if audible:
            if abs(b.phase_err_ms) > MAX_BLOCK_PHASE_MS:
                return False  # the beat is audible here and it is off the grid
            errors.append(b.phase_err_ms)
        share = min(end, b.end_sec) - max(count_from, b.start_sec)
        if share <= 0.0:
            continue
        total += share
        if audible:
            carrying += share
    if errors and max(errors) - min(errors) > MAX_BLOCK_SPREAD_MS:
        return False  # each block is close, but the beat drifts across the reel
    return total <= 0.0 or carrying / total >= MIN_BEAT_BLOCK_SHARE - 1e-3


def _stays_loud(sections: list[MusicSection], start: float, end: float) -> bool:
    """After a drop the music should stay in its loud sections for most of the reel."""
    if not sections or end <= start:
        return True
    loud = sum(
        max(0.0, min(end, s.end_sec) - max(start, s.start_sec))
        for s in sections
        if s.label in {"drop", "main"}
    )
    return loud / (end - start) >= 0.75


def choose_music_start(
    grid: BeatGrid,
    sections: list[MusicSection],
    drops: list[DropPoint],
    blocks: list[GridBlock],
    hero_beat: float,
    total_beats: float,
) -> tuple[float, float | None, str]:
    """(track time at the start of the reel, track time of the drop or None, note)."""
    period = grid.beat_period_sec
    reel = total_beats * period

    def fits(start: float) -> bool:
        return start >= 0.0 and start + reel + 0.1 <= grid.duration_sec

    for drop in drops:
        drop_sec = grid.first_beat_sec + drop.beat_index * period
        start = drop_sec - hero_beat * period
        if not fits(start) or not _stays_loud(sections, drop_sec, start + reel):
            continue
        if blocks_carry_beat(blocks, start, start + reel, judge_from=drop_sec):
            return round(start, 4), round(drop_sec, 4), f"drop at {drop_sec:.2f}s on the hero"
    # No usable drop: start on a bar inside the loudest part that carries a beat.
    bar = period * 4.0
    loud_first = sorted(sections, key=lambda s: -s.energy_db) or [
        MusicSection(grid.first_downbeat_sec, grid.duration_sec, 0.0, 0.0, "main")
    ]
    for section in loud_first:
        if section.label == "intro" and len(sections) > 1:
            continue
        k = max(0, math.ceil((section.start_sec - grid.first_downbeat_sec) / bar - 1e-6))
        for step in range(0, 64, 4):
            start = grid.first_downbeat_sec + (k + step) * bar
            if start >= section.end_sec or not fits(start):
                break
            if blocks_carry_beat(blocks, start, start + reel):
                return round(start, 4), None, f"no usable drop; music starts at {start:.2f}s"
    raise BeatPlanRefused("the track has no stretch with a steady audible beat long enough")


def _story_key(source: Source) -> tuple[str, str, str, float]:
    """Sort key that keeps footage in the order it was shot.

    Clips without a recording time (or with the same one) follow their file names, which
    cameras number in order.  The asset id is random per project: ordering by it gave the
    same footage a different cut on every run.
    """
    asset = source.asset
    return (
        asset.metadata_tags.get("creation_time", ""),
        asset.filename.lower(),
        asset.asset_id,
        source.focus_sec,
    )


def _pick_hero(
    sources: list[Source],
    slot: Slot,
    hero_beat: float,
    period: float,
    unit: float,
    export_fps: int,
    blocked: list[Range],
    keep_ambience: bool,
) -> tuple[Source, TimelineSegmentPlan] | None:
    """Best moment that can sit in the hero slot with its focus exactly on hero_beat."""
    lead = hero_beat - slot.start_beat

    def rank(src: Source) -> float:
        score = src.score + (0.5 if src.is_hit else 0.0) + (0.1 if src.in_draft else 0.0)
        if src.focus_sec - src.win_in >= lead * period:
            score += 0.10
        if slow_motion_speed(src.asset.fps, export_fps) is not None:
            score += 0.05
        return score

    for src in sorted(sources, key=lambda s: -rank(s)):
        placed = place_source(
            src, slot, period, unit, export_fps, [], blocked, keep_ambience, fixed_lead=lead
        )
        if placed is not None:
            return src, placed[0]
    return None


def _shortlist(
    sources: list[Source], hero: Source, count: int
) -> tuple[list[Source], list[Source]]:
    """(the footage to use besides the hero, the rest as fallback).

    The chosen footage is ordered as passes through the shoot: every clip's earliest chosen
    moment in shooting order, then every clip's second one, and so on. A clip can come back
    without the reel jumping back and forth in time between clips.
    """
    nth: dict[int, int] = {}
    seen: dict[tuple[str, bool], int] = {}
    for src in sorted(sources, key=lambda s: -s.score):
        key = (src.asset.asset_id, src.is_hit)
        nth[id(src)] = seen.get(key, 0)  # 0 = this clip's best window of its kind
        seen[key] = nth[id(src)] + 1
    ranked = sorted(
        (s for s in sources if s is not hero),
        key=lambda s: (not s.in_draft, not s.is_hit, nth[id(s)], -s.score),
    )
    # With plenty of clips nothing is shown more than twice; thin footage may be revisited.
    clips = {s.asset.asset_id for s in sources}
    cap = SHOTS_PER_CLIP_ROOMY if SHOTS_PER_CLIP_ROOMY * len(clips) > count else SHOTS_PER_CLIP
    per_clip: dict[str, int] = {hero.asset.asset_id: 1}
    chosen: list[Source] = []
    spare: list[Source] = []
    for src in ranked:
        aid = src.asset.asset_id
        if len(chosen) < count and per_clip.get(aid, 0) < cap:
            chosen.append(src)
            per_clip[aid] = per_clip.get(aid, 0) + 1
        else:
            spare.append(src)
    visit: dict[int, int] = {}
    seen_clip: dict[str, int] = {hero.asset.asset_id: 1}  # the hero is its clip's first visit
    for src in sorted(chosen, key=_story_key):
        aid = src.asset.asset_id
        visit[id(src)] = seen_clip.get(aid, 0)
        seen_clip[aid] = visit[id(src)] + 1
    return sorted(chosen, key=lambda s: (visit[id(s)], _story_key(s))), spare


Placed = tuple[Slot, Source, TimelineSegmentPlan, float | None]


def _fill_slots(
    slots: list[Slot],
    hero_idx: int,
    hero: Placed,
    queue: list[Source],
    period: float,
    unit: float,
    export_fps: int,
    blocked: list[Range],
    keep_ambience: bool,
    closers: list[Source] | None = None,
) -> dict[int, Placed]:
    """Give every slot a source in queue order; neighbours come from different clips.

    The closing slot is filled first, from ``closers`` (the last footage of the shoot), so the
    reel ends where the shoot ended.
    """
    placed: dict[int, Placed] = {hero_idx: hero}
    used: list[Range] = [(hero[1].asset.asset_id, hero[2].source_in, hero[2].source_out)]
    clip_count = {hero[1].asset.asset_id: 1}
    last = len(slots) - 1
    if last != hero_idx and slots[last].kind == "last":
        for src in closers or []:
            res = place_source(
                src, slots[last], period, unit, export_fps, used, blocked, keep_ambience
            )
            if res is not None:
                placed[last] = (slots[last], src, res[0], res[1])
                queue.remove(src)
                used.append((src.asset.asset_id, res[0].source_in, res[0].source_out))
                clip_count[src.asset.asset_id] = clip_count.get(src.asset.asset_id, 0) + 1
                break
    for i, slot in enumerate(slots):
        if i in placed:
            continue
        near = {placed[j][1].asset.asset_id for j in (i - 1, i + 1) if j in placed}
        recent = near | {placed[j][1].asset.asset_id for j in (i - 2,) if j in placed}
        found: Placed | None = None
        for avoid in (recent, near, set()):
            for src in queue:
                aid = src.asset.asset_id
                if clip_count.get(aid, 0) >= SHOTS_PER_CLIP or aid in avoid:
                    continue
                res = place_source(
                    src, slot, period, unit, export_fps, used, blocked, keep_ambience
                )
                if res is not None:
                    found = (slot, src, res[0], res[1])
                    break
            if found is not None:
                break
        if found is None:
            continue
        queue.remove(found[1])
        used.append((found[1].asset.asset_id, found[2].source_in, found[2].source_out))
        clip_count[found[1].asset.asset_id] = clip_count.get(found[1].asset.asset_id, 0) + 1
        placed[i] = found
    return placed


def _absorb_gaps(
    slots: list[Slot],
    placed: dict[int, Placed],
    hero_beat: float,
    period: float,
    unit: float,
    export_fps: int,
    blocked: list[Range],
    keep_ambience: bool,
) -> list[Placed]:
    """A slot nobody could fill is given to the shot before it, which is re-cut longer."""
    out: list[Placed] = []
    for i, slot in enumerate(slots):
        if i in placed:
            out.append(placed[i])
            continue
        if not out:
            raise BeatPlanRefused("no footage fits the opening shot")
        prev_slot, src, _, _ = out[-1]
        longer = Slot(prev_slot.start_beat, prev_slot.beats + slot.beats, prev_slot.kind)
        if longer.beats * period > MAX_SILENT_SHOT_SEC:
            raise BeatPlanRefused(NOT_ENOUGH_MOMENTS)
        used = [(p[1].asset.asset_id, p[2].source_in, p[2].source_out) for p in out[:-1]]
        used += [
            (p[1].asset.asset_id, p[2].source_in, p[2].source_out)
            for j, p in placed.items()
            if j > i
        ]
        lead = hero_beat - longer.start_beat if longer.kind == "hero" else None
        res = place_source(
            src, longer, period, unit, export_fps, used, blocked, keep_ambience, fixed_lead=lead
        )
        if res is None:
            raise BeatPlanRefused(NOT_ENOUGH_MOMENTS)
        out[-1] = (longer, src, res[0], res[1])
    return out


def plan_beat_timeline(
    draft_candidates: list[CandidateMoment],
    reserve_candidates: list[CandidateMoment],
    assets: list[MediaAsset],
    scenes: list[SceneSegment],
    audio_analyses: list[AudioAnalysis],
    grid: BeatGrid,
    sections: list[MusicSection],
    drops: list[DropPoint],
    blocks: list[GridBlock],
    target_duration_sec: float,
    export_fps: int = 30,
    speech: dict[str, list[tuple[float, float]]] | None = None,
    blocked: list[Range] | None = None,
    keep_ambience: bool = False,
    pace: int = 0,
) -> BeatTimeline:
    """Plan the reel in whole beats of the given grid. Raises BeatPlanRefused when it cannot."""
    period = grid.beat_period_sec
    if grid.confidence < MIN_GRID_CONFIDENCE or not 60.0 <= grid.bpm <= 200.0 or period <= 0.0:
        raise BeatPlanRefused("the track has no reliable beat grid")
    unit = beat_unit(grid.bpm)
    bar = 4.0 * period
    bars = math.floor(min(target_duration_sec, grid.duration_sec - 0.3) / bar + 1e-6)
    if bars * bar < 0.6 * target_duration_sec:
        raise BeatPlanRefused("the track is too short for this reel")
    if bars < 4:
        raise BeatPlanRefused("the reel is shorter than four bars at this tempo")
    total = bars * 4.0
    hero_beat = 16.0 if total > 48.0 else 8.0
    while hero_beat > total / 2.0:
        hero_beat /= 2.0
    slots = layout_slots(total, hero_beat, period, unit, pace)
    asset_map = {a.asset_id: a for a in assets}
    audio_map = {a.asset_id: a for a in audio_analyses}
    sources = collect_sources(draft_candidates, reserve_candidates, asset_map, scenes, audio_map)
    hero_idx = next(i for i, s in enumerate(slots) if s.kind == "hero")
    other_reels = list(blocked or [])
    picked = _pick_hero(
        sources, slots[hero_idx], hero_beat, period, unit, export_fps, other_reels, keep_ambience
    )
    if picked is None:
        raise BeatPlanRefused("no moment fits the hero slot")
    hero_src, hero_seg = picked
    hero_lead = hero_beat - slots[hero_idx].start_beat
    hero: Placed = (slots[hero_idx], hero_src, hero_seg, hero_lead)
    chosen, spare = _shortlist(sources, hero_src, len(slots) - 1)
    closers = sorted(chosen, key=_story_key, reverse=True)[:CLOSING_CHOICES]
    placed = _fill_slots(
        slots, hero_idx, hero, chosen + spare, period, unit, export_fps, other_reels,
        keep_ambience, closers,
    )  # fmt: skip
    final = _absorb_gaps(
        slots, placed, hero_beat, period, unit, export_fps, other_reels, keep_ambience
    )
    if len(final) < min(len(slots), 6 if total / unit >= 32.0 else 3):
        raise BeatPlanRefused("too few usable shots for a beat-cut reel")
    segments: list[TimelineSegmentPlan] = []
    shown = spoken = 0.0
    for _slot, src, seg, _hit in final:
        talk = sum(
            max(0.0, min(b, seg.source_out) - max(a, seg.source_in))
            for a, b in (speech or {}).get(src.asset.asset_id, [])
        )
        shown += seg.source_out - seg.source_in
        spoken += talk
        segments.append(seg.model_copy(update={"mute_audio": True}) if talk >= 0.3 else seg)
    if shown > 0.0 and spoken / shown >= MAX_SPEECH_SHARE:
        raise BeatPlanRefused("the reel is carried by speech; beat cuts would chop it")
    start, drop_sec, note = choose_music_start(grid, sections, drops, blocks, hero_beat, total)
    hero_pos = next(i for i, p in enumerate(final) if p[0].kind == "hero")
    pinned = [
        i
        for i, ((_slot, src, _seg, hit), cut) in enumerate(zip(final, segments, strict=True))
        if hit is not None and src.is_hit and not cut.mute_audio
    ]
    return BeatTimeline(
        segments=segments,
        slots=[p[0] for p in final],
        period=period,
        total_beats=total,
        music_start_sec=start,
        hero_index=hero_pos,
        hero_time_sec=round(hero_beat * period, 4),
        drop_track_sec=drop_sec,
        drop_synced=drop_sec is not None,
        hit_times=[
            round((final[i][0].start_beat + (final[i][3] or 0.0)) * period, 4) for i in pinned
        ],
        hit_indices=pinned,
        notes=[note, f"{len(final)} shots over {int(total)} beats at {grid.bpm:.2f} BPM"],
    )
