"""Automatic beat-synced action montage: detected impacts are pinned to the music's beats.

The builder needs no visual understanding: it takes the sharp transients found in each clip's
audio (bat on ball, a kick, a clap), ranks them, and writes a beat-measured ShotList whose
strongest section change (the drop) lands on an impact.  The result is an ordinary shot list,
so it can be rendered as is or edited by hand first.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.models.media import MediaAsset
from engine.audio_intelligence.impacts import ImpactEvent
from engine.music_intelligence.tempo import BeatGrid, MusicSection, find_drops
from engine.reel_planner.shotlist import MusicSpec, ShotList, ShotSpec

MIN_SHARPNESS = 0.6
MIN_PEAK_DB = -4.0  # absolute level: a real hit is loud, incidental clicks and rustles are not
SAME_MOMENT_SEC = 1.5


@dataclass(frozen=True)
class Moment:
    """A usable impact inside one clip."""

    asset: MediaAsset
    time_sec: float
    score: float


def collect_moments(
    assets: list[MediaAsset],
    impacts: dict[str, list[ImpactEvent]],
    period: float,
    per_clip: int = 3,
) -> list[Moment]:
    """Rank impacts across all clips, keeping room for a lead-in and a follow-through."""
    lead = 2.0 * period  # two beats before the hit at normal speed
    tail = 1.0 * period
    moments: list[Moment] = []
    for asset in assets:
        kept: list[Moment] = []
        def loud_and_sharp(ev: ImpactEvent) -> float:
            return ev.sharpness + 0.05 * min(ev.peak_db, 3.0)

        events = sorted(impacts.get(asset.asset_id, []), key=lambda e: -loud_and_sharp(e))
        for ev in events:
            if ev.sharpness < MIN_SHARPNESS or ev.peak_db < MIN_PEAK_DB:
                continue
            if ev.time_sec < lead or ev.time_sec + tail > asset.duration_sec:
                continue
            if any(abs(ev.time_sec - k.time_sec) < SAME_MOMENT_SEC for k in kept):
                continue
            kept.append(Moment(asset, ev.time_sec, loud_and_sharp(ev)))
            if len(kept) >= per_clip:
                break
        moments.extend(kept)
    return sorted(moments, key=lambda m: -m.score)


def _interleave(moments: list[Moment]) -> list[Moment]:
    """Order moments so neighbouring shots come from different clips where possible."""
    pool = list(moments)
    ordered: list[Moment] = []
    while pool:
        last = ordered[-1].asset.asset_id if ordered else None
        pick = next((m for m in pool if m.asset.asset_id != last), pool[0])
        ordered.append(pick)
        pool.remove(pick)
    return ordered


def clip_names(assets: list[MediaAsset]) -> dict[str, str]:
    """Readable name per asset for a shot list: the file stem when unique, else the asset id."""
    stems = {a.asset_id: Path(a.filename).name.split(".")[0] for a in assets}
    counts: dict[str, int] = {}
    for stem in stems.values():
        counts[stem.lower()] = counts.get(stem.lower(), 0) + 1
    return {
        asset_id: stem if stem and counts[stem.lower()] == 1 else asset_id
        for asset_id, stem in stems.items()
    }


def build_auto_montage(
    assets: list[MediaAsset],
    impacts: dict[str, list[ImpactEvent]],
    music_path: str,
    grid: BeatGrid,
    sections: list[MusicSection],
    reel_id: str = "auto_montage",
    project_id: str = "auto",
    target_beats: int = 48,
    lead_in_beats: int = 8,
    license_terms: str = "",
) -> ShotList:
    """Build a beat-measured montage with the music's hardest drop landing on an impact."""
    period = grid.beat_period_sec
    names = clip_names(assets)
    moments = collect_moments(assets, impacts, period)
    if not moments:
        raise ValueError("No usable impacts were found in the footage audio")
    drops = find_drops(sections)
    drop_beat = round((drops[0] - grid.first_downbeat_sec) / period) if drops else lead_in_beats
    lead_in = min(lead_in_beats, max(0, drop_beat)) // 4 * 4
    first_downbeat_index = round((grid.first_downbeat_sec - grid.first_beat_sec) / period)
    start_beat = max(0, first_downbeat_index + drop_beat - lead_in)

    # The hero is the best impact that has room for a four-beat run-up to the drop.
    def run_up_ok(m: Moment) -> bool:
        need = 4.0 * period * (0.5 if m.asset.fps >= 50.0 else 1.0)
        return m.time_sec >= need

    hero = next((m for m in moments if run_up_ok(m)), moments[0])
    queue = _interleave([m for m in moments if m is not hero])
    shots: list[ShotSpec] = []
    used = 0

    def add(moment: Moment, beats: int, anchor_beat: int, slow: bool) -> None:
        nonlocal used
        smooth = slow and moment.asset.fps >= 50.0  # half speed needs a 50/60 fps source
        speed: float | list[tuple[float, float]] = 1.0
        if smooth:
            speed = [(float(anchor_beat), 1.0), (float(beats - anchor_beat), 0.5)]
        shots.append(
            ShotSpec(
                clip=names[moment.asset.asset_id],
                anchor=round(moment.time_sec, 3),
                anchor_beat=anchor_beat,
                beats=beats,
                speed=speed,
                audio_db=-6.0,
                motion_blur=not smooth,
                note=f"impact at {moment.time_sec:.2f}s in {moment.asset.filename}",
            )
        )
        used += beats

    # Lead-in: unhurried four-beat shots, then the hero's run-up so its hit lands on the drop.
    while lead_in - used > 4 and queue:
        add(queue.pop(0), 4, 2, slow=False)
    run_up = lead_in - used if run_up_ok(hero) else 0
    hero_speed: float | list[tuple[float, float]] = 1.0
    if run_up and hero.asset.fps >= 50.0:
        hero_speed = [(float(run_up), 0.5), (2.0, 1.0)]  # slow-motion run-up, real-time hit
    shots.append(
        ShotSpec(
            clip=names[hero.asset.asset_id],
            anchor=round(hero.time_sec, 3),
            anchor_beat=run_up,
            beats=run_up + 2,
            speed=hero_speed,
            audio_db=-5.0,
            note=f"hero impact on the drop ({hero.asset.filename})",
        )
    )
    used += run_up + 2
    # Body: quick two-beat hits, every third shot breathes in slow motion.
    n = 0
    while used < target_beats and queue:
        n += 1
        if n % 3 == 0 and target_beats - used >= 4:
            add(queue.pop(0), 4, 1, slow=True)
        else:
            add(queue.pop(0), 2, 1, slow=False)
    music = MusicSpec(
        path=music_path,
        bpm=grid.bpm,
        first_beat_sec=grid.first_beat_sec,
        start_beat=start_beat,
        gain_db=-7.0,
        fade_in_sec=0.2,
        fade_out_sec=0.8,
        license_terms=license_terms,
    )
    return ShotList(
        reel_id=reel_id, project_id=project_id, title="Auto montage", music=music, shots=shots
    )
