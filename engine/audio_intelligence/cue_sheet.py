"""Cue sheet: which designed sound plays when, how loud, and how the music rides around the drop.

The plan already says where things happen (moves between shots, real hits, the drop, titles); this
module decides which of those moments deserve a sound.  Taste, in order:

* the drop comes first and gets several layers; everything else is one sound at a time;
* the clip's own hit stays the star, a designed hit only gives some of them weight;
* two sounds that would tread on each other are settled by importance, never by who came first;
* nothing plays over speech, and sounds with bass play on grid beats only, because the music's
  beat is measured down there.

Times are seconds on the reel.  Music sections come in TRACK time and are moved to the reel with
``sound_design.music_start_sec``.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from app.models.motion import GainPoint, JoinHalf
from app.models.plan import (
    EditDecisionPlan,
    GraphicType,
    TimelineSegmentPlan,
    TransitionType,
)
from engine.audio_intelligence.sfx_synth import (
    CATALOGUE,
    FILE_PEAK_DB,
    SR,
    DesignedSound,
    FloatArray,
    SoundSpec,
)
from engine.creative_director.edit_style import EditStyle

logger = logging.getLogger("reel_studio.sound")

Cue = dict[str, float | str]
Window = tuple[float, float]

MIN_GAP_SEC = 0.35  # between two supporting sounds, and around the drop
BREATH_SEC = 0.07  # a riser peaks this long before the drop, so there is air before it lands
ON_BEAT_SEC = 0.012  # further off the grid than this, a sound with bass would blur the beat
MAX_DIP_SEC = 1.2  # quality control rejects 1.8 s of near-silence
KEEP_CONTRAST_LU = 3.0  # the drop stays at least this much louder than a lifted lead
RISER_UNDER_DROP_LU = 4.0  # and a riser this much quieter than the drop it announces
_RISER_HEARD_DB = -4.0  # loudness of a riser's last half second against its peak level
LAND_SEC = 0.10  # an animated title is on its place about this long after it starts
SLAM_SEC = 0.134  # a "slam" title falls this long and lands on its first accent (graphics.kinetic)
_MUSIC_BACK_SEC = (0.030, 0.006)  # the dip ends between these two moments before the drop
_SPEECH_ROLES = {"speech", "dialogue", "talk", "voice"}


class Impact(Protocol):
    """What the cue sheet reads of a detected hit (ImpactEvent and ImpactMoment both fit)."""

    @property
    def time_sec(self) -> float: ...
    @property
    def strength(self) -> float: ...


class Section(Protocol):
    """What the cue sheet reads of a music section (tempo.MusicSection), in track time."""

    @property
    def start_sec(self) -> float: ...
    @property
    def end_sec(self) -> float: ...
    @property
    def energy_db(self) -> float: ...
    @property
    def low_band_ratio(self) -> float: ...


# --- what the plan says ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Shot:
    index: int
    segment: TimelineSegmentPlan
    start: float
    end: float


@dataclass(frozen=True)
class _Moment:
    """Something on screen that could have a sound."""

    at: float
    sound: str  # family in the catalogue
    level_db: float  # wanted peak in the mix, dBFS
    importance: float
    kind: str  # group: drop, join, hit, text, cut, freeze
    why: str
    movement: str = "centre"
    pan: float = 0.0


@dataclass
class _Music:
    """The music under the reel, in reel time.  ``on`` is False when none will be heard."""

    on: bool = False
    period: float = 0.0
    phase: float | None = None
    sections: list[tuple[float, float, float, float]] = field(default_factory=list)
    drop: float | None = None  # where the music really steps up
    contrast_db: float = 0.0  # heard level after the drop minus before it (estimated)
    gain_db: float = 0.0  # what the mixer does to the track

    def bass_allowed(self, t: float) -> bool:
        """True when a sound with bass at ``t`` cannot disturb the measured beat."""
        if not self.on or self.phase is None or self.period <= 0.0:
            return True
        off = (t - self.phase + self.period / 2.0) % self.period - self.period / 2.0
        return abs(off) <= ON_BEAT_SEC


def _shots(plan: EditDecisionPlan) -> list[_Shot]:
    out: list[_Shot] = []
    t = 0.0
    for i, segment in enumerate(plan.timeline_segments):
        end = t + segment.output_duration_sec
        out.append(_Shot(i, segment, t, end))
        t = end
    return out


def _music_on(plan: EditDecisionPlan) -> bool:
    """The renderer's own rule for mixing music, without touching the disk."""
    sd = plan.sound_design
    return bool(
        sd.music_output_mode == "licensed_music_mix"
        and sd.music_license_verified
        and sd.music_track_path
        and (sd.music_gain_db is not None or sd.music_intensity > 0.01)
    )


def _sections_on_reel(
    sections: Sequence[Section], music_start: float, total: float
) -> list[tuple[float, float, float, float]]:
    """(start, end, energy dB, bass share) on the reel; a short track repeats, as it does there."""
    if not sections:
        return []
    track = max(s.end_sec for s in sections)
    out: list[tuple[float, float, float, float]] = []
    for lap in range(int((music_start + total) / max(track, 1.0)) + 1):
        for s in sections:
            a = max(0.0, s.start_sec + lap * track - music_start)
            b = min(total, s.end_sec + lap * track - music_start)
            if b - a > 0.05:
                out.append((a, b, s.energy_db, s.low_band_ratio))
    return sorted(out)


def _mean_level(
    sections: Sequence[tuple[float, float, float, float]], a: float, b: float
) -> tuple[float, float] | None:
    """(level in dB, bass share) of the music between two reel times."""
    power = bass = weight = 0.0
    for start, end, level, low in sections:
        share = min(b, end) - max(a, start)
        if share > 0.0:
            power += share * 10.0 ** (level / 10.0)
            bass += share * low
            weight += share
    if weight <= 0.0:
        return None
    return 10.0 * math.log10(power / weight), bass / weight


def _step_up(sections: Sequence[tuple[float, float, float, float]], t: float) -> float:
    """How much louder the music is HEARD to be after ``t`` than before it, in dB.

    Section levels are plain RMS, and most of a drop's RMS is bass: on the track this was checked
    with, 11.9 dB of RMS is 5.5 LU to the ear and nothing at all on a phone speaker.  The more
    of the step comes with new bass, the less of it counts.
    """
    before, after = _mean_level(sections, 0.0, t), _mean_level(sections, t, t + 8.0)
    if before is None or after is None:
        return 0.0
    new_bass = min(1.0, max(0.0, after[1] - before[1]))
    return (after[0] - before[0]) * (1.0 - 0.65 * new_bass)


def _read_music(plan: EditDecisionPlan, sections: Sequence[Section], total: float) -> _Music:
    if not _music_on(plan):
        return _Music()
    sd, lock = plan.sound_design, plan.beat_lock
    music = _Music(on=True)
    if lock is not None:
        music.period = lock.beat_period_sec
    elif sd.music_bpm:
        music.period = 60.0 / sd.music_bpm
    if music.period > 0.0:
        if sd.music_first_beat_sec is not None:
            music.phase = (sd.music_first_beat_sec - sd.music_start_sec) % music.period
        elif lock is not None:
            music.phase = 0.0  # a locked reel starts on a beat
    music.sections = _sections_on_reel(sections, sd.music_start_sec, total)
    if lock is not None and lock.hero_time_sec is not None:
        steps_up = _step_up(music.sections, lock.hero_time_sec) >= 2.0
        if lock.drop_synced or steps_up:
            music.drop = lock.hero_time_sec
    else:
        steps = [(_step_up(music.sections, s[0]), s[0]) for s in music.sections[1:]]
        lift, at = max(steps, default=(0.0, 0.0))
        music.drop = at if lift >= 3.0 and at >= 1.0 else None
    if music.drop is not None:
        music.contrast_db = _step_up(music.sections, music.drop)
    # The renderer's bed level (engine.rendering.two_stage), needed to keep a riser under it.
    linear = max(0.05, min(0.85, sd.music_intensity * 0.72))
    music.gain_db = 20.0 * math.log10(linear) if sd.music_gain_db is None else sd.music_gain_db
    return music


def _build_up_level(music: _Music, hero_at: float, wanted_db: float) -> float:
    """Peak level for a sound that climbs into the hero, kept under the music that follows.

    A riser is dense and sits where the ear is keenest: at a peak of -13 dBFS it is louder than
    most drops, and then the drop feels like a step down.
    """
    after = _mean_level(music.sections, hero_at, hero_at + 8.0)
    loud = after[0] if after is not None else -13.0  # about where a mastered track sits
    return min(wanted_db, loud + music.gain_db - RISER_UNDER_DROP_LU - _RISER_HEARD_DB)


def _speech_windows(
    plan: EditDecisionPlan, shots: list[_Shot], extra: Sequence[Window]
) -> list[Window]:
    """Every stretch of the reel in which someone is talking, as far as the plan knows."""
    found = [*extra, *plan.sound_design.dialogue_duck_windows]
    for line in plan.captions.lines:
        found.append((line.start_sec, line.end_sec))
    for shot in shots:
        if shot.segment.role.lower() in _SPEECH_ROLES and not shot.segment.mute_audio:
            found.append((shot.start, shot.end))
    merged: list[Window] = []
    for a, b in sorted(w for w in found if w[1] > w[0]):
        if merged and a <= merged[-1][1] + 0.1:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


# --- moments ---------------------------------------------------------------------------------

_CLASSIC_JOINS: dict[TransitionType, str] = {
    TransitionType.WHIP_PAN: "whip",
    TransitionType.FLASH_CUT: "flash",
    TransitionType.ZOOM_PUNCH: "push",
    TransitionType.DIP_TO_BLACK: "dip",
}
_JOIN_WEIGHT = {"whip": 0.80, "push": 0.78, "pull": 0.76, "spin": 0.82, "flash": 0.72,
                "dip": 0.70, "shake": 0.68}  # fmt: skip


def _join_sound(kind: str, direction: str, sec: float) -> tuple[str, str]:
    """(family, movement) for a move.  The sound travels the way the picture travels."""
    if kind == "whip":
        movement = {"right": "lr", "left": "rl"}.get(direction, "centre")
        return ("whoosh_long" if sec > 0.24 else "whoosh_short"), movement
    if kind == "spin":
        return "whoosh_spin", "ccw" if direction in ("ccw", "left") else "cw"
    if kind == "dip":
        return "reverse_swell_short", "centre"
    return {"push": "whoosh_push", "pull": "whoosh_pull"}.get(kind, kind), "centre"


def _join_moments(plan: EditDecisionPlan, shots: list[_Shot], style: EditStyle,
                  music: _Music) -> list[_Moment]:  # fmt: skip
    hero = plan.beat_lock.hero_index if plan.beat_lock else None
    out: list[_Moment] = []
    for prev, shot in itertools.pairwise(shots):
        half: JoinHalf | None = shot.segment.join_in or prev.segment.join_out
        if half is not None:
            kind, direction, sec, amount = half.kind, half.direction, half.sec, half.amount
            if amount <= 0.0:
                continue
        elif shot.segment.transition_in in _CLASSIC_JOINS:
            kind = _CLASSIC_JOINS[shot.segment.transition_in]  # type: ignore[assignment]
            direction, sec, amount = "none", shot.segment.transition_duration_sec / 2.0, 1.0
        else:
            continue
        weight, reason = _JOIN_WEIGHT[kind], ""
        if shot.index == hero:
            weight, reason = weight + 0.15, " into the hero shot"
        elif any(abs(s[0] - shot.start) < 0.1 for s in music.sections[1:]):
            weight, reason = weight + 0.10, " into a new part of the song"
        size = max(-6.0, min(2.0, 20.0 * math.log10(amount)))
        sound, movement = _join_sound(kind, direction, sec)
        trim = -1.5 if not reason else 0.0  # the moves that carry the story are the loudest
        way = f" {direction}" if direction != "none" else ""
        out.append(_Moment(shot.start, sound, style.sound.whoosh_db + size + trim, weight, "join",
                           f"{kind}{way}{reason}", movement))  # fmt: skip
    return out


def _hit_time(
    shot: _Shot, impacts: Mapping[str, Sequence[Impact]], music: _Music
) -> tuple[float, float] | None:
    """(reel time, strength) of the hit this shot was pinned by, or None when it is not found."""
    seg = shot.segment
    best: tuple[float, float] | None = None
    for hit in impacts.get(seg.asset_id, ()):
        if not seg.source_in <= hit.time_sec <= seg.source_out:
            continue
        if seg.sound_anchor is not None:  # the clip sound runs at natural speed around the anchor
            at = shot.start + seg.sound_anchor.t + hit.time_sec - seg.sound_anchor.source_sec
        else:
            at = shot.start + seg.source_to_output(hit.time_sec) - seg.audio_advance_sec
        heard = shot.start <= at < shot.end and music.bass_allowed(at)
        if heard and (best is None or hit.strength > best[1]):
            best = (at, hit.strength)
    if best is not None:
        return best
    if seg.sound_anchor is not None:
        return shot.start + seg.sound_anchor.t, 0.6
    if seg.punches:
        top = max(seg.punches, key=lambda p: p.zoom)
        return shot.start + top.t, 0.6
    return None


def _hit_moments(plan: EditDecisionPlan, shots: list[_Shot], style: EditStyle, music: _Music,
                 impacts: Mapping[str, Sequence[Impact]]) -> list[_Moment]:  # fmt: skip
    lock = plan.beat_lock
    if lock is not None:
        pinned = [s for s in shots if s.index in lock.pinned_indices and s.index != lock.hero_index]
    else:
        pinned = [s for s in shots if s.segment.punches]
    out: list[_Moment] = []
    for shot in pinned:
        found = _hit_time(shot, impacts, music)
        if found is not None:
            at, strength = found
            out.append(_Moment(at, "hit", style.sound.impact_db - 9.0, 0.35 + 0.2 * strength, "hit",
                               "weight under the real hit"))  # fmt: skip
    return out


def _text_moments(plan: EditDecisionPlan, style: EditStyle) -> list[_Moment]:
    out: list[_Moment] = []
    tick = style.sound.tick_db
    big = {GraphicType.KINETIC_TITLE: ("title lands", 0.62, 6.0),
           GraphicType.CTA_CARD: ("end card lands", 0.58, 4.0)}  # fmt: skip
    for spec in plan.graphics:
        moving = bool(spec.animation) or spec.motion != "none" or spec.fade_in_sec > 0.01
        land = spec.start_sec + (LAND_SEC if moving else 0.0)
        if spec.animation == "slam":
            inside = [t for t in spec.accent_times if spec.start_sec <= t < spec.end_sec]
            land = max(SLAM_SEC, min(inside, default=spec.start_sec))
        if spec.graphic_type in big:
            why, weight, louder = big[spec.graphic_type]
            first = CATALOGUE["text_hit_a"].peak_sec  # nothing can land sooner than its own air
            out.append(_Moment(max(first, land), "text_hit", tick + louder, weight, "text", why))
        else:
            out.append(_Moment(land, "tick", tick, 0.45, "text", "text appears"))
        for at in spec.accent_times:
            if land + MIN_GAP_SEC <= at < spec.end_sec:
                out.append(_Moment(at, "tick", tick - 2.0, 0.25, "text", "the title reacts"))
    return out


def _small_moments(shots: list[_Shot], style: EditStyle, music: _Music) -> list[_Moment]:
    """Frozen pictures, and plain cuts while the music has no beat of its own to carry them."""
    out: list[_Moment] = []
    for shot in shots:
        if shot.segment.freeze_at_end_sec >= 0.3:
            at = shot.end - shot.segment.freeze_at_end_sec
            out.append(_Moment(at, "camera_shutter", style.sound.whoosh_db - 4.0, 0.55, "freeze",
                               "the picture freezes"))  # fmt: skip
    if music.drop is None:
        return out
    side = 1.0
    for prev, shot in itertools.pairwise(shots):
        plain = shot.segment.join_in is None and prev.segment.join_out is None
        level = _mean_level(music.sections, shot.start - 0.5, shot.start + 0.5)
        if plain and shot.start < music.drop and level is not None and level[1] < 0.3:
            out.append(_Moment(shot.start, "tick", style.sound.tick_db, 0.30, "cut",
                               "a cut in the quiet part", pan=0.25 * side))  # fmt: skip
            side = -side
    return out


def _riser_for(wanted_sec: float, room_sec: float) -> str | None:
    """Family name (without variant) of the best riser that fits, or None."""
    if wanted_sec <= 0.0:
        return None
    lengths = sorted({s.length_sec for s in CATALOGUE.values() if s.kind == "riser"})
    fitting = [sec for sec in lengths if sec <= min(room_sec, wanted_sec * 1.12)]
    return f"riser_{round(fitting[-1] * 1000)}" if fitting else None


def _drop_moments(plan: EditDecisionPlan, style: EditStyle, music: _Music, shots: list[_Shot],
                  speech: list[Window]) -> list[_Moment]:  # fmt: skip
    """The layers of the hero moment: tension before it, then crack, body and sub on it."""
    lock, sound = plan.beat_lock, style.sound
    at = lock.hero_time_sec if lock is not None else None
    if at is None and music.drop is not None:
        # An unlocked reel: only a cut that falls on the drop makes it a moment of the picture.
        at = next((s.start for s in shots[1:] if abs(s.start - (music.drop or 0.0)) <= 0.04), None)
    if at is None:
        return []
    out: list[_Moment] = []
    builds = music.on and music.drop is not None and abs(music.drop - at) <= 0.04
    bass = music.bass_allowed(at)
    if bass:
        level = sound.impact_db if builds else sound.impact_db - 3.0
        out.append(_Moment(at, "impact", level, 1.0, "drop", "the drop" if builds else "the hero"))
    else:
        out.append(_Moment(at, "hit", sound.impact_db - 3.0, 1.0, "drop", "the hero, off the beat"))
    if not music.on:
        return out  # nothing builds up to a moment that no music marks
    if builds and bass:
        out.append(_Moment(at, "sub_drop", sound.sub_db, 0.99, "drop", "the floor under the drop"))
    peak = at - BREATH_SEC
    quiet_since = max((b for _, b in speech if b <= at), default=0.0)
    room = peak - quiet_since
    riser = _riser_for(sound.riser_beats * music.period, room) if builds else None
    level = _build_up_level(music, at, sound.riser_db)
    if riser is not None:
        out.append(_Moment(peak, riser, level, 0.97, "drop", "tension into the drop"))
    elif sound.riser_beats > 0.0 and room >= CATALOGUE["reverse_swell_short_a"].peak_sec:
        out.append(_Moment(peak, "reverse_swell_short", level - 2.0, 0.95, "drop",
                           "a breath in before the hero"))  # fmt: skip
    return out


# --- choosing --------------------------------------------------------------------------------


def _variants(sound: str, movement: str) -> list[SoundSpec]:
    if sound.startswith("riser_"):
        return [s for name, s in CATALOGUE.items() if name.rsplit("_", 1)[0] == sound]
    return [s for s in CATALOGUE.values() if s.kind == sound and s.movement == movement]


def _in_speech(moment: _Moment, spec: SoundSpec, speech: list[Window]) -> bool:
    """True when the audible part of the sound touches a stretch of speech."""
    before = 0.0 if spec.percussive else min(0.5 * spec.peak_sec, 0.2)
    if spec.kind == "riser":
        before = spec.peak_sec
    return any(a < moment.at + 0.12 and moment.at - before < b for a, b in speech)


def _apart(moments: list[_Moment], drop_at: float | None) -> list[_Moment]:
    """Settle collisions by importance: the lesser of two sounds that are too close goes."""
    kept: list[_Moment] = []
    taken = [] if drop_at is None else [drop_at]
    for moment in sorted(moments, key=lambda m: (-m.importance, m.at)):
        # A move that peaks on the drop itself is one of its layers, not a rival.
        if drop_at is not None and moment.kind == "join" and abs(moment.at - drop_at) < 0.02:
            kept.append(moment)
            continue
        if all(abs(moment.at - t) >= MIN_GAP_SEC - 1e-6 for t in taken):
            kept.append(moment)
            taken.append(moment.at)
    return kept


def _thin_out(moments: list[_Moment], density: float) -> list[_Moment]:
    """Keep the most important share of every group.

    A move without its whoosh looks like a mistake, so moves are thinned last; real hits speak for
    themselves, so even at full density only half of them get help.
    """
    share = {"join": 1.6 * density, "text": 1.3 * density, "freeze": 1.6 * density,
             "cut": density, "hit": 0.5 * density}  # fmt: skip
    kept: list[_Moment] = []
    for kind, part in share.items():
        group = sorted((m for m in moments if m.kind == kind), key=lambda m: (-m.importance, m.at))
        kept += group[: math.ceil(min(1.0, part) * len(group) - 1e-9)]
    return kept


def _to_cues(moments: list[_Moment], seed: int, total: float) -> list[Cue]:
    """Give every moment a file: variants take turns, starting anywhere, so none repeats at once."""
    turn: dict[tuple[str, str], int] = {}
    cues: list[Cue] = []
    for m in sorted(moments, key=lambda m: (m.at, -m.importance)):
        options = _variants(m.sound, m.movement)
        if not options:
            raise ValueError(f"No designed sound for {m.sound}/{m.movement}")
        key = (m.sound, m.movement)
        n = turn.get(key, seed % len(options))
        turn[key] = n + 1
        spec = options[n % len(options)]
        start = m.at - spec.peak_sec
        if start < -1e-6 or m.at >= total - 0.05:
            logger.info("No room for %s at %.2f s (%s)", spec.name, m.at, m.why)
            continue
        cues.append({
            "cue": spec.name,
            "time_sec": round(max(0.0, start), 6),
            "gain_db": round(m.level_db - FILE_PEAK_DB, 2),
            "pan": round(m.pan, 3),
            "peak_at_sec": round(max(m.at, spec.peak_sec), 6),
            "kind": m.kind,
            "why": m.why,
        })  # fmt: skip
    return sorted(cues, key=lambda c: (float(c["time_sec"]), str(c["cue"])))


# --- the music's own curve -------------------------------------------------------------------


def _music_curve(music: _Music, style: EditStyle, is_hero: bool, speech: list[Window],
                 ) -> list[GainPoint]:  # fmt: skip
    """Lift a quiet lead, ease it back, dip for a moment, and be at full level on the drop."""
    drop, sound = music.drop, style.sound
    if not music.on or drop is None:
        return []
    talk = sum(max(0.0, min(b, drop) - max(a, 0.0)) for a, b in speech)
    lift = min(sound.lead_lift_db, music.contrast_db - KEEP_CONTRAST_LU)
    if lift < 0.5 or talk > 0.25 * drop:  # louder music under a voice helps nobody
        lift = 0.0
    dip_sec = min(sound.dip_beats * music.period, MAX_DIP_SEC, 0.4 * drop) if is_hero else 0.0
    dip = sound.dip_db if dip_sec > 0.12 else 0.0
    if lift == 0.0 and dip == 0.0:
        return []
    back, full = drop - _MUSIC_BACK_SEC[0], drop - _MUSIC_BACK_SEC[1]
    low_from = drop - dip_sec if dip else back
    ease = min(8.0 * music.period if music.period > 0.0 else 3.0, 0.6 * low_from)
    points = [(0.0, lift), (low_from - ease, lift), (low_from, 0.0)] if lift else [(low_from, 0.0)]
    if dip:
        points += [(low_from + min(0.12, 0.35 * dip_sec), dip), (back, dip), (full, 0.0)]
    return [GainPoint(t=round(t, 4), gain_db=round(g, 2)) for t, g in points]


# --- public ----------------------------------------------------------------------------------


def build_cue_sheet(
    plan: EditDecisionPlan,
    style: EditStyle,
    sections: Sequence[Section],
    impacts: Mapping[str, Sequence[Impact]] | None = None,
    speech: Sequence[Window] = (),
) -> tuple[list[Cue], list[GainPoint]]:
    """Cues and the music's gain curve for a finished plan.

    ``sections`` are the track's sections in track time, ``impacts`` the detected hits per asset
    id in source seconds, ``speech`` extra reel windows in which someone talks (the plan's own
    captions and dialogue windows are always respected).  Call it again whenever cuts, music or
    titles change: cues are tied to all three.
    """
    shots = _shots(plan)
    total = shots[-1].end
    music = _read_music(plan, sections, total)
    talk = _speech_windows(plan, shots, speech)

    drop = _drop_moments(plan, style, music, shots, talk)
    hero_at = max((m.at for m in drop), default=None)
    rest = [
        *_join_moments(plan, shots, style, music),
        *_hit_moments(plan, shots, style, music, impacts or {}),
        *_text_moments(plan, style),
        *_small_moments(shots, style, music),
    ]
    quieter = min(3.0, 0.2 * max(0.0, music.contrast_db))
    if music.drop is not None:  # in the quiet part the same sound needs less level
        rest = [
            _with_level(m, m.level_db - quieter) if m.at < music.drop - 0.1 else m for m in rest
        ]

    def clear(moment: _Moment) -> bool:
        return not _in_speech(moment, _variants(moment.sound, moment.movement)[0], talk)

    chosen = _thin_out(_apart([m for m in rest if clear(m)], hero_at), style.sound.density)
    if style.sound.density > 0.0:
        chosen += [m for m in drop if clear(m)]
    cues = _to_cues(chosen, zlib.crc32(plan.reel_id.encode()), total)
    is_hero = hero_at is not None and music.drop is not None and abs(hero_at - music.drop) <= 0.04
    return cues, _music_curve(music, style, is_hero, talk)


def _with_level(moment: _Moment, level_db: float) -> _Moment:
    return _Moment(moment.at, moment.sound, level_db, moment.importance, moment.kind, moment.why,
                   moment.movement, moment.pan)  # fmt: skip


def music_curve_filter(points: Sequence[GainPoint]) -> str | None:
    """The curve as an FFmpeg filter chain, or None when it changes nothing.

    Straight lines in dB between the points, held before the first and after the last.  ``volume``
    works out its expression once per audio frame, so the frames are first made so short that no
    step is off by more than 0.15 dB; at the usual 21 ms a fast ramp would move in stairs and
    click.  Put it after the filter that sets the music's timestamps to start at 0; in a filter
    graph string it needs no escaping.
    """
    kept: list[GainPoint] = []
    for point in sorted(points, key=lambda p: p.t):
        if kept and point.t - kept[-1].t < 1e-4:
            kept.pop()
        kept.append(point)
    if not kept or all(abs(p.gain_db) < 0.005 for p in kept):
        return None
    # A sum of ramps, one per change: each holds 0 before its start and its full step after it.
    terms = [f"{kept[0].gain_db:.3f}"]
    for a, b in itertools.pairwise(kept):
        step = b.gain_db - a.gain_db
        if abs(step) >= 0.0005:
            terms.append(f"{step:+.3f}*clip((t-{a.t:.4f})/{b.t - a.t:.4f},0,1)")
    steepest = max((abs(b.gain_db - a.gain_db) / (b.t - a.t) for a, b in itertools.pairwise(kept)),
                   default=0.0)  # fmt: skip
    frame = max(4, min(256, int(0.15 * 2.0 * SR / max(steepest, 1.0))))
    middle = frame / 2.0 / SR  # t is the start of a frame; its middle is the fair moment to use
    curve = "".join(terms).replace("(t-", f"(t+{middle:.6f}-")
    return (
        f"asetnsamples=n={frame}:p=0,volume='pow(10,({curve})/20)':eval=frame,"
        "asetnsamples=n=1024:p=0"
    )


def _read_sound(sound: DesignedSound) -> FloatArray:
    rate, data = wavfile.read(sound.path)
    x = np.asarray(data, dtype=np.float64)
    if np.issubdtype(data.dtype, np.integer):
        x /= float(np.iinfo(data.dtype).max)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    if rate != SR:
        common = math.gcd(int(rate), SR)
        x = np.asarray(resample_poly(x, SR // common, int(rate) // common, axis=0))
    return x[:, :2]


def render_cue_stem(
    cues: Sequence[Mapping[str, float | str]],
    sounds: Mapping[str, DesignedSound],
    total_sec: float,
    out_path: Path,
) -> Path:
    """Write all cues into one float stereo 48 kHz WAV that is exactly as long as the reel.

    Every cue starts on its own sample, with its gain and a constant-power pan.  A cue name the
    pack does not know stops the render: a planned sound must never vanish quietly.
    """
    unknown = sorted({str(c.get("cue", "")) for c in cues} - set(sounds))
    if unknown:
        raise ValueError(f"Unknown sound cue(s): {', '.join(repr(n) for n in unknown)}")
    n = round(total_sec * SR)
    if n <= 0:
        raise ValueError(f"A cue stem needs a positive length, not {total_sec} s")
    mix = np.zeros((n, 2), dtype=np.float32)
    loaded: dict[str, FloatArray] = {}
    for cue in cues:
        name = str(cue["cue"])
        if name not in loaded:
            loaded[name] = _read_sound(sounds[name])
        start = round(float(cue["time_sec"]) * SR)
        if start < 0 or start >= n:
            raise ValueError(f"Cue {name} at {cue['time_sec']} s is outside the reel")
        angle = (max(-1.0, min(1.0, float(cue.get("pan", 0.0)))) + 1.0) * math.pi / 4.0
        gain = 10.0 ** (float(cue.get("gain_db", 0.0)) / 20.0) * math.sqrt(2.0)
        x = loaded[name][: n - start] * gain * np.array([math.cos(angle), math.sin(angle)])
        mix[start : start + len(x)] += x.astype(np.float32)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.name + ".part")
    wavfile.write(part, SR, mix)
    os.replace(part, out_path)
    return out_path
