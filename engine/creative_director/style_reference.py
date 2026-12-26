"""Learning from a reference video: read its measured profile and lean an edit style towards it.

Two kinds of profile are read: the ``reference_style/1`` file of the reference analyser (measured
values plus what a person saw) and the engine's own ``ProjectReferenceProfile``.  What travels is
behaviour: how long a picture stays, how bursts and holds mix, how much moves, how warm the colours
are, how words appear, how much sound is added.  Nothing of the content travels, neither drawings
nor characters nor words, and a value the profile does not hold stays ``None`` and changes nothing.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from engine.creative_director.edit_style import EditStyle

if TYPE_CHECKING:
    from engine.quality_control.picture_qc import PictureReport

Kind = Literal["drawn", "graphic", "footage", "unknown"]
Verdict = Literal["close", "different", "not comparable"]

# Fields of the engine's profile that its analyser guesses from other values (a transition from
# the pace, a typeface from the saturation) instead of measuring them.
GUESSED_FIELDS = (
    "preferred_transitions", "recommended_caption_style", "recommended_caption_zone",
    "recommended_graphics_intensity", "camera_motion_style", "recommended_color_grade",
)  # fmt: skip


class ReferenceStyle(BaseModel):
    """What is known about a reference.  ``None`` means it was not measured or not described."""

    name: str
    source: Literal["reference_style/1", "engine_profile"]
    kind: Kind = "unknown"
    format: str = ""
    length_sec: float | None = None
    # rhythm
    shot_sec: float | None = Field(default=None, description="Mean time until the next picture")
    shot_sec_median: float | None = None
    shot_sec_longest: float | None = None
    shots_per_minute: float | None = None
    one_take: bool | None = Field(
        default=None, description="Mostly one moving picture; its few cuts say nothing about pace"
    )
    bpm: float | None = None
    on_beat: bool | None = Field(default=None, description="Pictures change on the beat")
    # movement
    picture_change: float | None = Field(
        default=None, description="Usual change from frame to frame, 0..255"
    )
    snaps_and_holds: bool | None = Field(default=None, description="Quick changes, then stillness")
    camera: Literal["locked", "drifting", "whipping"] | None = None
    moves_share: float | None = Field(default=None, description="Share of joins that are a move")
    move_kinds: dict[str, float] = Field(default_factory=dict)
    move_sec: float | None = None
    never_used: list[str] = Field(default_factory=list)
    # look
    warmth: float | None = Field(
        default=None, description="Share of the picture in warm hues minus cool hues, -1..1"
    )
    saturation: float | None = Field(default=None, ge=0.0, le=1.0)
    contrast: float | None = Field(default=None, ge=0.0, le=1.0)
    lightness: float | None = Field(default=None, description="Median L* 0..100")
    neutral_share: float | None = None
    # type
    word_build: Literal["pop", "light_up"] | None = None
    capitals: bool | None = None
    words_per_sec: float | None = None
    # sound
    added_sounds: bool | None = Field(default=None, description="Sounds beside the music")
    # honesty
    do_not_copy: list[str] = Field(default_factory=list)
    ignored: list[str] = Field(default_factory=list, description="Fields left out, and why")

    @property
    def energy(self) -> float | None:
        """Movement on a scale from 0 (still) to 1 (wild), in even steps of doubling."""
        if self.picture_change is None:
            return None
        return min(1.0, max(0.0, math.log(max(0.1, self.picture_change) / 3.0) / math.log(10.0)))

    @property
    def is_empty(self) -> bool:
        """True when nothing in it could change a style."""
        return all(
            value is None for value in (
                self.shot_sec, self.picture_change, self.warmth, self.saturation, self.moves_share,
                self.word_build, self.added_sounds,
            )
        )  # fmt: skip


# --- reading --------------------------------------------------------------------------------------


def _get(data: Any, *path: str) -> Any:
    """A nested value, or None as soon as something on the way is missing or has another shape."""
    for key in path:
        if not isinstance(data, Mapping):
            return None
        data = data.get(key)
    return data


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def _texts(value: Any) -> list[str]:
    """Every string in a described field, whatever its shape: text, list, or nested dictionary."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [t for v in value.values() for t in _texts(v)]
    if isinstance(value, Sequence):
        return [t for v in value for t in _texts(v)]
    return []


def _said(texts: Sequence[str], pattern: str) -> bool:
    return any(re.search(pattern, t, re.IGNORECASE) for t in texts)


def _kind_of(format_text: str) -> Kind:
    """What sort of picture it is.  Drawn is asked first: 'not edited camera footage' is said of
    drawings too."""
    if re.search(r"drawn|cartoon|hand.?made|anime", format_text, re.IGNORECASE):
        return "drawn"
    if re.search(r"\b3D\b|type\b|cut-out|card|lyrics|motion graphic", format_text, re.IGNORECASE):
        return "graphic"
    if re.search(r"footage|camera|filmed|vlog|clips", format_text, re.IGNORECASE):
        return "footage"
    return "unknown"


def load_reference_style(path: str | Path) -> ReferenceStyle:
    """Read a profile file of either format.

    Raises ``FileNotFoundError`` or ``ValueError`` (not JSON, or neither format); everything
    missing inside a valid file stays ``None``.
    """
    file = Path(path)
    try:
        data = json.loads(file.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{file} is not a JSON profile: {exc}") from exc
    name = file.parent.name if file.stem == "reference_style" else file.stem
    return reference_from_data(data, name)


def reference_from_data(data: Any, name: str = "reference") -> ReferenceStyle:
    """The same from data already read (also ``ProjectReferenceProfile.model_dump()``)."""
    if isinstance(_get(data, "measured"), Mapping):
        return _from_analyser(data, name)
    # The project report wraps the engine's profile.
    inner = _get(data, "reference_profile")
    profile = inner if isinstance(inner, Mapping) else data
    if isinstance(profile, Mapping) and ("item_count" in profile or "items" in profile):
        return _from_engine(profile, name)
    raise ValueError(f"{name}: neither a reference_style/1 file nor an engine reference profile")


def _from_analyser(data: Mapping[str, Any], name: str) -> ReferenceStyle:
    measured, seen = data["measured"], data.get("seen") or {}
    out = ReferenceStyle(name=name, source="reference_style/1")
    out.format = str(_get(seen, "format") or "")
    out.kind = _kind_of(out.format)
    out.do_not_copy = _texts(_get(seen, "do_not_copy"))
    out.length_sec = _number(_get(measured, "timing", "story_length_s"))
    _read_rhythm(out, measured, _texts(_get(seen, "transitions")))
    _read_movement(out, measured, seen)
    _read_colour(out, measured)
    typography = _texts(_get(seen, "typography"))
    if _said(typography, r"faint|unlit|light(s|ing)? up|switch(es)? on"):
        out.word_build = "light_up"
    elif _said(typography, r"one word at a time|words? (land|stack|pop)|\bpop\b"):
        out.word_build = "pop"
    if _said(typography, r"capitals|upper.?case|all caps"):
        out.capitals = True
    elif _said(typography, r"lower.?case"):
        out.capitals = False
    out.words_per_sec = _number(_get(measured, "sync", "words_on_screen_per_s"))
    sound = _texts(_get(seen, "sound"))
    if _said(sound, r"no added (effect|sound)|(song|music) alone|no sound effects?"):
        out.added_sounds = False
    elif _said(sound, r"whoosh|impact|riser|sound effects? on|foley"):
        out.added_sounds = True
    return out


def _read_rhythm(out: ReferenceStyle, measured: Any, transitions: list[str]) -> None:
    lengths = _get(measured, "cuts", "scene_length_s")
    mean, longest = _number(_get(lengths, "mean")), _number(_get(lengths, "max"))
    scenes = _number(_get(measured, "cuts", "scenes"))
    # One picture that fills most of the film: the few 'cuts' around it are not its pace.
    if scenes is not None and longest is not None and out.length_sec:
        out.one_take = scenes <= 1 or longest >= 0.5 * out.length_sec
    if out.one_take:
        out.ignored.append(
            f"cut length: {longest:.0f} of {out.length_sec:.0f} s are one moving picture, the "
            "detected cuts say nothing about its pace"
        )
    else:
        out.shot_sec, out.shot_sec_longest = mean, longest
        out.shot_sec_median = _number(_get(lengths, "median"))
        out.shots_per_minute = _number(_get(measured, "cuts", "scenes_per_minute"))
        if _said(transitions, r"whips, not cuts|one long camera move|one continuous"):
            out.one_take = True  # whips change the picture as often as cuts would
    out.bpm = _number(_get(measured, "sound", "bpm"))
    usual = _number(_get(measured, "sync", "scene_start_to_beat_ms", "median_distance"))
    chance = _number(_get(measured, "sync", "scene_start_to_beat_ms", "expected_by_chance"))
    if usual is not None and chance:
        out.on_beat = usual <= 0.75 * chance


MOVE_WORDS = {
    "whip": r"\bwhips?\b|\bswings?\b", "spin": r"\bspins?\b", "push": r"push.?in to|zoom through",
    "flash": r"\bflash(es)?\b",
}  # fmt: skip
NEVER_WORDS = {
    "whip": r"\bwhip", "dip": r"dissolve|fade", "flash": r"\bflash", "spin": r"\bspin",
    "shake": r"\bshake|glitch",
}  # fmt: skip


def _read_movement(out: ReferenceStyle, measured: Any, seen: Any) -> None:
    fresh = _number(_get(measured, "timing", "change_on_new_drawing"))
    still = _number(_get(measured, "timing", "change_while_held"))
    held = _number(_get(measured, "timing", "frames_per_drawing")) or 1.0
    if fresh is not None:
        out.picture_change = round((fresh + (held - 1.0) * (still or 0.0)) / held, 1)
    transitions, motion = _get(seen, "transitions"), _texts(_get(seen, "motion"))
    never = _texts(_get(transitions, "never_used"))
    out.never_used = [kind for kind, words in NEVER_WORDS.items() if _said(never, words)]
    straight = _number(_get(transitions, "straight_cut"))
    hidden = _get(transitions, "hidden_in_a_gag")
    if straight is not None and isinstance(hidden, Sequence) and straight + len(hidden) > 0:
        out.moves_share = round(len(hidden) / (straight + len(hidden)), 3)
    told = [t for t in _texts(transitions) if t not in never] + motion
    if out.one_take:
        # Without cuts every change of place is a move.
        found = [kind for kind, words in MOVE_WORDS.items() if _said(told, words)]
        if found:
            out.moves_share = 1.0
            out.move_kinds = {kind: round(1.0 / len(found), 3) for kind in found}
    for text in told:
        timing = re.search(r"whip[^;.]*?median (\d+(?:\.\d+)?) s", text, re.IGNORECASE)
        if timing:
            out.move_sec = float(timing.group(1))
            break
    if _said(motion, r"locked|static camera|tripod"):
        out.camera = "locked"
    elif _said(motion, r"\bwhips?\b|\bswings?\b|\bspins?\b"):
        out.camera = "whipping"
    elif _said(motion, r"drift|push.?in"):
        out.camera = "drifting"
    if _said(motion, r"snap|almost still.*then"):
        out.snaps_and_holds = True


def _read_colour(out: ReferenceStyle, measured: Any) -> None:
    share = _get(measured, "colour", "share_by_hue")
    if isinstance(share, Mapping):
        warm = _number(share.get("pink_red_orange_skin"))
        cool = [_number(share.get(k)) for k in ("cyan_teal", "blue", "violet_purple")]
        out.neutral_share = _number(share.get("neutral"))
        if warm is not None and None not in cool:
            out.warmth = round(warm - sum(c or 0.0 for c in cool), 3)
        if out.warmth is not None and (out.neutral_share or 0.0) > 0.85:
            out.warmth = None
            out.ignored.append(
                f"colour temperature: {out.neutral_share:.0%} of the picture has no colour"
            )
    chroma = _number(_get(measured, "colour", "chroma_median"))
    steps = _get(measured, "colour", "lightness_percentiles_2_25_50_75_98")
    levels = [_number(v) for v in steps] if isinstance(steps, Sequence) else []
    if out.kind == "graphic":
        # A white page or black bars around the picture are layout, not a grade for footage.
        if chroma is not None or levels:
            out.ignored.append("lightness, contrast and saturation: layout of a graphic, no grade")
        return
    if chroma is not None:
        out.saturation = round(min(1.0, chroma / 50.0), 3)
    if len(levels) == 5 and None not in levels:
        clean = [float(v or 0.0) for v in levels]
        out.lightness = clean[2]
        out.contrast = round(min(1.0, max(0.0, clean[4] - clean[0]) / 100.0), 3)


def _from_engine(profile: Mapping[str, Any], name: str) -> ReferenceStyle:
    out = ReferenceStyle(name=name, source="engine_profile")
    items = [i for i in profile.get("items") or [] if isinstance(i, Mapping)]
    if not items:
        out.ignored.append("the profile holds no references, its values are only defaults")
        return out
    names = [str(i["filename"]) for i in items if i.get("filename")]
    out.name = names[0] if len(names) == 1 and len(items) == 1 else f"{len(items)} references"
    guessed = [f.replace("_", " ") for f in GUESSED_FIELDS if profile.get(f)]
    if guessed:
        out.ignored.append(f"guessed instead of measured: {', '.join(guessed)}")
    videos = [i for i in items if i.get("media_kind") == "video"]
    if videos:
        out.kind = "footage"
        time = sum(_number(i.get("duration_sec")) or 0.0 for i in videos)
        shots = sum(_number(i.get("shot_count")) or 0.0 for i in videos)
        if time > 0.0 and shots >= 2:
            out.length_sec, out.shot_sec = round(time, 2), round(time / shots, 3)
            out.shots_per_minute = round(60.0 * shots / time, 1)
        tempi = sorted(b for i in videos if (b := _number(i.get("reference_bpm"))) is not None)
        out.bpm = tempi[len(tempi) // 2] if tempi else None

    def mean(key: str) -> float | None:
        values = [v for i in items if (v := _number(i.get(key))) is not None]
        return round(sum(values) / len(values), 3) if values else None

    out.warmth, out.saturation = mean("warmth_score"), mean("saturation_score")
    out.contrast = mean("contrast_score")
    return out


# --- leaning a style towards it -------------------------------------------------------------------

LIVE_ACTION_SEC = 0.6  # a filmed picture takes longer to read than a drawn one with one hero
SHORTEST_SEC = 0.36
ASSUMED_BPM = 110.0
_LENGTHS = (1.0, 2.0, 4.0, 8.0)

# Whole-bar phrases to choose from: bursts first, the hold last, as a drummer would fill.
PHRASES: tuple[tuple[float, ...], ...] = (
    (1, 1, 2), (1, 1, 1, 1), (2, 2), (4,), (1, 1, 2, 4), (1, 1, 1, 1, 4), (1, 1, 2, 2, 2),
    (2, 1, 1, 4), (2, 2, 2, 2), (2, 2, 4), (4, 2, 2), (4, 4), (1, 1, 2, 1, 1, 2), (8,),
)  # fmt: skip


def _pace(phrases: Sequence[Sequence[float]]) -> float:
    """Mean shot length in beats when the phrases are used in turn."""
    return sum(map(sum, phrases)) / max(1, sum(map(len, phrases)))


def _mix(phrases: Sequence[Sequence[float]]) -> float:
    """How far holds stand out from the usual shot, in doublings."""
    beats = sorted(b for phrase in phrases for b in phrase)
    return math.log2(beats[-1] / beats[len(beats) // 2])


def _choose_phrases(
    own: list[list[float]], pace: float, mix: float, shortest: float
) -> list[list[float]]:
    """As many whole-bar phrases as the style has, closest to the wanted pace and mix."""
    usable = [p for p in PHRASES if min(p) >= shortest] or [(4.0,)]
    kept = {tuple(p) for p in own}

    def far(phrases: tuple[tuple[float, ...], ...]) -> float:
        even = sum(1 for p in phrases if len(set(p)) == 1 and len(p) > 2) / len(phrases)
        new = sum(1 for p in phrases if tuple(p) not in kept) / len(phrases)
        return (
            abs(math.log2(_pace(phrases) / pace)) + 0.25 * abs(_mix(phrases) - mix)
            + 0.12 * even + 0.05 * new
        )  # fmt: skip

    best = min(itertools.combinations(usable, min(len(own), len(usable))), key=far)
    return [[float(b) for b in p] for p in best]


def _regroup(beats: list[float], factor: float, shortest: float) -> list[float]:
    """A row of shots with the same total and a new pace: its last long shots are split, so that
    it tightens towards its end, or its first short ones are joined."""
    if not beats:
        return beats
    row, wanted = list(beats), sum(beats) / len(beats) * factor

    def off(rows: list[float]) -> float:
        return abs(math.log2(sum(rows) / len(rows) / wanted))

    while True:
        tries: list[list[float]] = []
        for i, b in enumerate(row):
            if b >= 2.0 and b / 2.0 >= shortest:
                tries.append([*row[:i], b / 2.0, b / 2.0, *row[i + 1 :]])
        tries.reverse()  # the last one first
        for i, (b, c) in enumerate(itertools.pairwise(row)):
            if b + c in _LENGTHS:
                tries.append([*row[:i], b + c, *row[i + 2 :]])
        better = [t for t in tries if off(t) < off(row) - 0.05]
        if not better:
            return row
        row = min(better, key=off)


def _lean(own: float, wanted: float, strength: float) -> float:
    return own + (wanted - own) * strength


def _reference_beats(ref: ReferenceStyle, beat_sec: float) -> float | None:
    """How long the reference holds a picture, in beats of our music."""
    if ref.shot_sec is None:
        return None
    beats = ref.shot_sec / beat_sec
    if ref.on_beat and ref.bpm:  # it is cut to its music: its own beats count as much as seconds
        beats = math.sqrt(beats * ref.shot_sec * ref.bpm / 60.0)
    if ref.kind != "footage":
        beats = max(beats, LIVE_ACTION_SEC / beat_sec)
    return beats


def _lean_rhythm(
    style: EditStyle, ref: ReferenceStyle, strength: float, bpm: float | None
) -> list[str]:
    tempo = bpm or ref.bpm or ASSUMED_BPM
    beat_sec = 60.0 / tempo
    wanted = _reference_beats(ref, beat_sec)
    if wanted is None:
        return []
    rhythm = style.rhythm
    own_body, own_lead = _pace(rhythm.body), _pace(rhythm.lead)
    pace = own_body ** (1.0 - strength) * wanted**strength
    pace = min(8.0, max(1.0, pace))
    if abs(math.log2(pace / own_body)) < 0.12:
        return [f"Rhythm kept: the reference holds a picture about as long ({ref.shot_sec:.2f} s)"]
    mix = _mix(rhythm.body)
    if ref.shot_sec_longest and ref.shot_sec_median:
        mix = _lean(mix, math.log2(ref.shot_sec_longest / ref.shot_sec_median), strength)
    shortest = SHORTEST_SEC / beat_sec
    factor = pace / own_body
    before = (rhythm.body, rhythm.lead)
    rhythm.body = _choose_phrases(rhythm.body, pace, mix, shortest)
    # The lead stays calmer than the body, or the drop has nothing to add.
    lead_pace = min(8.0, max(1.25 * _pace(rhythm.body), own_lead * factor))
    rhythm.lead = _choose_phrases(rhythm.lead, lead_pace, _mix(rhythm.lead), shortest)
    if _pace(rhythm.lead) < _pace(rhythm.body):
        rhythm.lead = before[1]
    rhythm.cold_open = _regroup(rhythm.cold_open, factor, shortest)
    rhythm.lead_out = _regroup(rhythm.lead_out, factor, shortest)
    least = min(b for p in [*rhythm.body, *rhythm.lead, rhythm.lead_out] for b in p) * beat_sec
    rhythm.min_shot_sec = round(min(3.0, max(0.25, min(rhythm.min_shot_sec, 0.95 * least))), 3)
    longest = max(b for p in [*rhythm.body, *rhythm.lead] for b in p) * beat_sec
    rhythm.max_shot_sec = round(min(5.8, max(rhythm.max_shot_sec, 1.02 * longest)), 3)
    lead = f", before it {_pace(rhythm.lead):.1f} instead of {own_lead:.1f}"
    return [
        f"Rhythm: after the drop a shot lasts {_pace(rhythm.body):.1f} beats instead of "
        f"{own_body:.1f}{lead if abs(_pace(rhythm.lead) - own_lead) >= 0.05 else ''} (the "
        f"reference changes its picture every {ref.shot_sec:.2f} s; counted at "
        f"{tempo:.0f} BPM, whole bars kept)"
    ]


def _lean_joins(style: EditStyle, ref: ReferenceStyle, strength: float) -> list[str]:
    joins, notes = style.joins, []
    if ref.moves_share is not None:
        # Even a film without a single cut lends no more than every second cut.
        share = round(_lean(joins.share, min(0.5, ref.moves_share), strength), 3)
        if abs(share - joins.share) >= 0.02:
            why = ("it changes place by moving, not by cutting" if ref.one_take
                   else f"{ref.moves_share:.0%} of its joins are more than a cut")  # fmt: skip
            notes.append(f"Joins: {share:.0%} of the cuts carry a move instead of "
                         f"{joins.share:.0%} ({why})")  # fmt: skip
            joins.share = share
    weights: dict[str, float] = {str(k): v for k, v in joins.kinds.items()}
    total = sum(weights.values()) or 1.0
    weights = {k: v / total for k, v in weights.items()}
    mixed = dict(weights)
    if ref.move_kinds:
        for kind in {*weights, *ref.move_kinds}:
            mixed[kind] = _lean(weights.get(kind, 0.0), ref.move_kinds.get(kind, 0.0), strength)
    for kind in ref.never_used:
        if kind in mixed and any(v > 0.0 for k, v in mixed.items() if k not in ref.never_used):
            mixed[kind] *= 1.0 - strength
    size = sum(mixed.values()) or 1.0
    mixed = {k: round(v / size, 3) for k, v in mixed.items() if v / size >= 0.02}
    if any(abs(mixed.get(k, 0.0) - weights.get(k, 0.0)) >= 0.03 for k in {*mixed, *weights}):
        joins.kinds = type(joins).model_validate({"kinds": mixed}).kinds
        notes.append("Kinds of moves: " + ", ".join(
            f"{k} {v:.0%}" for k, v in sorted(mixed.items(), key=lambda i: -i[1])
        ) + (f" (the reference never uses: {', '.join(ref.never_used)})" if ref.never_used
             else ""))  # fmt: skip
    if ref.move_sec is not None:
        sec = round(min(0.6, max(0.04, _lean(joins.sec, ref.move_sec, strength))), 3)
        if abs(sec - joins.sec) >= 0.01:
            notes.append(f"Moves last {sec:.2f} s instead of {joins.sec:.2f} s")
            joins.sec = sec
    return notes


def _lean_energy(style: EditStyle, ref: ReferenceStyle, strength: float) -> list[str]:
    """Camera energy from how much the reference moves.  Weak evidence, so half the strength."""
    camera, notes = style.camera, []
    energy = ref.energy
    if energy is not None:
        part = 0.5 * strength
        locked = ref.camera == "locked"
        targets = {
            "hit_punch": 0.05 + 0.10 * energy, "hit_shake_px": 14.0 * energy,
            "hero_punch": 0.10 + 0.14 * energy, "hero_shake_px": 26.0 * energy,
            "beat_punch": 0.02 * energy if locked else 0.05 * energy,
            "drift": 0.015 if locked else 0.03 + 0.05 * energy,
        }  # fmt: skip
        if locked:  # its energy comes from what is filmed, not from the camera
            targets["hit_shake_px"] *= 0.5
        before = camera.model_copy()
        for field, target in targets.items():
            setattr(camera, field, round(_lean(getattr(camera, field), target, part), 3))
        notes.append(
            f"Camera energy leans to {energy:.0%} (picture change {ref.picture_change:.0f} of 255 "
            f"a frame{', camera locked' if locked else ''}): hit punch {before.hit_punch:.2f} to "
            f"{camera.hit_punch:.2f}, drift {before.drift:.3f} to {camera.drift:.3f}, beat punch "
            f"{before.beat_punch:.3f} to {camera.beat_punch:.3f}"
        )
    if ref.snaps_and_holds:
        ramp = style.ramp
        ramp.ease_in_sec = round(max(0.03, ramp.ease_in_sec * (1.0 - 0.35 * strength)), 3)
        ramp.hold_sec = round(min(2.0, ramp.hold_sec + 0.12 * strength), 3)
        notes.append(
            f"Speed snaps in faster ({ramp.ease_in_sec:.2f} s) and holds longer "
            f"({ramp.hold_sec:.2f} s), as the reference snaps and then holds"
        )
    return notes


# What each look does to a colour chart, measured through ffmpeg: shift of b* (+ warmer), chroma
# and mid contrast as factors, shift of the middle lightness.  Black and white looks are left out:
# taking the colour away is a decision for a person.
LOOK_TRAITS: dict[str, tuple[float, float, float, float]] = {
    "clean": (1.7, 1.04, 1.05, -1.0),
    "night_arena": (4.1, 1.22, 1.18, -0.6),
    "dusk_warm": (6.7, 1.18, 1.11, 0.8),
    "punch": (1.5, 1.33, 1.25, -1.1),
    "vibrant": (1.5, 1.11, 1.05, -1.0),
    "moody": (1.4, 1.03, 1.14, -1.5),
    "night_drama": (4.8, 1.29, 1.22, -1.7),
    "night_sport": (-0.7, 1.09, 1.19, -6.0),
    "travel_warm": (3.6, 1.07, 1.11, 0.6),
    "clean_bright": (0.1, 1.04, 1.07, 4.5),
    "film_moody": (0.9, 1.02, 1.09, -5.5),
    "moto_teal": (1.1, 1.09, 1.17, -1.1),
}
_TRAIT_STEP = (2.0, 0.08, 0.06, 2.5)  # differences that weigh the same


def _between(value: float, points: Sequence[tuple[float, float]]) -> float:
    """Straight lines between the points, flat outside them."""
    if value <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
        if value <= x1:
            return y0 + (y1 - y0) * (value - x0) / (x1 - x0)
    return points[-1][1]


def _wanted_look(ref: ReferenceStyle) -> tuple[float | None, ...]:
    """The reference's colours as the look that would push footage that way."""
    warmth = None if ref.warmth is None else 3.0 + 3.7 * ref.warmth
    if ref.kind == "drawn":  # paint is not a grade: only its temperature travels
        return warmth, None, None, None
    return (
        warmth,
        None if ref.saturation is None
        else _between(ref.saturation, [(0.1, 1.02), (0.4, 1.07), (0.9, 1.28)]),
        None if ref.contrast is None
        else _between(ref.contrast, [(0.6, 1.05), (0.85, 1.12), (1.0, 1.22)]),
        None if ref.lightness is None
        else _between(ref.lightness, [(20.0, -6.0), (50.0, -1.0), (80.0, 4.5)]),
    )  # fmt: skip


def _lean_look(style: EditStyle, ref: ReferenceStyle, strength: float) -> list[str]:
    from engine.rendering.color import LOOK_ALIASES

    wanted = _wanted_look(ref)
    name = LOOK_ALIASES.get(style.look.look, style.look.look)
    own = LOOK_TRAITS.get(name)
    if own is None or all(v is None for v in wanted):
        return []
    goal = [o if w is None else _lean(o, w, strength) for o, w in zip(own, wanted, strict=True)]

    # What the reference says nothing about should stay roughly as it is, but must not outvote
    # what it does say.
    weights = [
        (0.3 if w is None else 1.0) / step for w, step in zip(wanted, _TRAIT_STEP, strict=True)
    ]

    def far(traits: tuple[float, float, float, float]) -> float:
        return sum(
            abs(a - b) * weight for a, b, weight in zip(traits, goal, weights, strict=True)
        )

    best = min(LOOK_TRAITS, key=lambda n: (far(LOOK_TRAITS[n]), n))
    # A change of look must be worth it; close calls stay with what the genre chose.
    if best == name or far(LOOK_TRAITS[best]) > 0.75 * far(own):
        return [f"Look kept: '{name}' is as close to the reference's colours as any other look"]
    words = []
    if ref.warmth is not None:
        words.append("cool colours" if ref.warmth < -0.1 else
                     "warm colours" if ref.warmth > 0.1 else "neutral colours")  # fmt: skip
    if ref.kind != "drawn" and ref.contrast is not None:
        words.append("strong contrast" if ref.contrast > 0.85 else "soft contrast")
    style.look.look = best
    return [f"Look: '{best}' instead of '{name}' (the reference has {' and '.join(words)})"]


def _lean_type(style: EditStyle, ref: ReferenceStyle, strength: float) -> list[str]:
    """Behaviour of type.  It cannot be half changed, so a weak pull changes nothing."""
    if strength < 0.4 or ref.word_build is None:
        return []
    kind, notes = style.type, []
    title, captions, why = {
        "pop": ("slam", "word_pop", "its words land one at a time"),
        "light_up": ("outline_fill", "karaoke", "its words wait faintly and light up"),
    }[ref.word_build]
    if (kind.title, kind.captions) != (title, captions):
        changed = [
            f"{what} '{new}' instead of '{old}'" for what, new, old in
            (("title", title, kind.title), ("captions", captions, kind.captions)) if new != old
        ]  # fmt: skip
        notes.append(f"Type: {' and '.join(changed)} ({why})")
        kind.title, kind.captions = title, captions
    if ref.capitals is not None and ref.capitals != kind.upper:
        kind.upper = ref.capitals
        notes.append(f"Type in {'capitals' if ref.capitals else 'small letters'}")
    return notes


def _lean_sound(style: EditStyle, ref: ReferenceStyle, strength: float) -> list[str]:
    if ref.added_sounds is None:
        return []
    before = style.sound.density
    wanted = 0.7 if ref.added_sounds else 0.1
    if ref.added_sounds and before >= wanted:
        return []
    style.sound.density = round(_lean(before, wanted, strength), 3)
    why = "it adds sounds to its music" if ref.added_sounds else "its music stands alone"
    return [f"Designed sound: density {style.sound.density:.2f} instead of {before:.2f} ({why})"]


def blend_style(
    style: EditStyle, ref: ReferenceStyle, strength: float = 0.6, bpm: float | None = None
) -> EditStyle:
    """A copy of ``style`` moved towards the reference; the original is not touched.

    ``strength`` 0 changes nothing, 1 goes as far as footage allows.  ``bpm`` is the tempo of OUR
    music (as the planner counts it); without it the reference's tempo is used.  Every change is
    a sentence in ``notes``.  The name stays, so plans still find the style.
    """
    pull = min(1.0, max(0.0, strength))
    out = style.model_copy(deep=True)
    if pull == 0.0:
        return out
    notes = [
        *_lean_rhythm(out, ref, pull, bpm), *_lean_joins(out, ref, pull),
        *_lean_energy(out, ref, pull), *_lean_look(out, ref, pull), *_lean_type(out, ref, pull),
        *_lean_sound(out, ref, pull),
    ]  # fmt: skip
    if ref.is_empty:
        notes = [f"Reference '{ref.name}' holds no measured values, the style stays as it is"]
    else:
        notes.insert(0, f"Leaning {pull:.0%} towards the reference '{ref.name}'"
                     + (f" ({ref.format})" if ref.format else ""))  # fmt: skip
        if ref.kind in ("drawn", "graphic"):
            notes.append(
                "Only rhythm, energy, colour temperature and the behaviour of type are taken "
                "over; its drawing, characters, lettering and words are not"
            )
        if ref.ignored:
            notes.append("Not used: " + "; ".join(ref.ignored))
    out.notes = [*style.notes, *notes]
    return EditStyle.model_validate(out.model_dump())


# --- how close did we get -------------------------------------------------------------------------


class ComparisonRow(BaseModel):
    """One line of the similarity report."""

    what: str
    reference: str
    ours: str
    verdict: Verdict
    why: str = ""


class _Side(BaseModel):
    """The values of one of the two videos that can be laid side by side."""

    shot_sec: float | None = None
    shot_sec_median: float | None = None
    shot_sec_longest: float | None = None
    moves_share: float | None = None
    picture_change: float | None = None
    warmth: float | None = None
    saturation: float | None = None
    lightness: float | None = None
    contrast: float | None = None
    words_per_sec: float | None = None
    added_sounds: bool | None = None
    word_build: str | None = None


def _side_of_report(report: PictureReport) -> _Side:
    lengths = sorted(s.end_sec - s.start_sec for s in report.shots)
    side = _Side()
    if lengths:
        side.shot_sec = sum(lengths) / len(lengths)
        side.shot_sec_median, side.shot_sec_longest = lengths[len(lengths) // 2], lengths[-1]
    moves = report.check("moves_between_shots")
    if moves is not None and moves.status == "measured":
        side.moves_share = _number(moves.measured.get("share"))
    sounds = report.check("designed_sounds")
    if sounds is not None and sounds.status == "measured":
        side.added_sounds = bool(_number(sounds.measured.get("cues")))
    elif sounds is not None and sounds.status == "not_applicable":
        side.added_sounds = False
    if report.look is not None:
        # Through the same reader as the reference, so both sides mean the same.
        read = ReferenceStyle(name="ours", source="reference_style/1", kind="footage")
        _read_colour(read, {"colour": {
            "share_by_hue": report.look.share_by_hue, "chroma_median": report.look.chroma,
            "lightness_percentiles_2_25_50_75_98": report.look.lightness,
        }})  # fmt: skip
        side.picture_change = report.look.picture_change
        side.warmth, side.saturation = read.warmth, read.saturation
        side.lightness, side.contrast = read.lightness, read.contrast
    return side


def _side_of(value: Any) -> _Side:
    if isinstance(value, _Side):
        return value
    if isinstance(value, Mapping):
        return _Side.model_validate({k: v for k, v in value.items() if k in _Side.model_fields})
    if isinstance(value, ReferenceStyle):
        return _Side.model_validate(
            {k: v for k, v in value.model_dump().items() if k in _Side.model_fields}
        )
    if hasattr(value, "shots") and hasattr(value, "check"):
        return _side_of_report(value)
    raise TypeError(f"Cannot compare a {type(value).__name__} with a reference")


def _row(
    what: str, theirs: float | None, ours: float | None, unit: str, *, ratio: float | None = None,
    step: float | None = None, digits: int = 2, blocked: str = "",
) -> ComparisonRow:  # fmt: skip
    """Close when within a factor (``ratio``) or a distance (``step``)."""

    def show(value: float | None) -> str:
        if value is None:
            return "not measured"
        return f"{value:.0%}" if unit == "%" else f"{value:.{digits}f} {unit}".strip()

    verdict: Verdict = "not comparable"
    why = blocked
    if not blocked and (theirs is None or ours is None):
        why = "not measured in the " + ("reference" if theirs is None else "reel")
    elif not blocked and theirs is not None and ours is not None:
        if ratio is not None:
            apart = abs(math.log(max(1e-6, ours) / max(1e-6, theirs)))
            near = apart <= math.log(ratio) + 1e-9
        else:
            near = abs(ours - theirs) <= (step or 0.0) + 1e-9
        verdict = "close" if near else "different"
    return ComparisonRow(
        what=what, reference=show(theirs), ours=show(ours), verdict=verdict, why=why
    )


def compare_with_reference(
    report_or_measurements: PictureReport | ReferenceStyle | Mapping[str, Any], ref: ReferenceStyle
) -> list[ComparisonRow]:
    """An honest similarity table of a finished reel and the reference.

    Takes a ``PictureReport``, a profile of our reel made with the same analyser, or a mapping
    with some of the names of ``ReferenceStyle`` (``shot_sec``, ``moves_share``, ...).  What was
    not measured on both sides, or means different things there, is "not comparable".
    """
    ours = _side_of(report_or_measurements)
    drawn = ref.kind in ("drawn", "graphic")
    paint = "in the reference this is paint or layout, not a grade" if drawn else ""
    take = ("the reference is mostly one moving picture without cuts"
            if ref.one_take and ref.shot_sec is None else "")  # fmt: skip
    if ref.moves_share is not None and ref.one_take and not take:
        moves_note = "the reference changes place by moving; a share of cuts means little there"
    else:
        moves_note = ""
    rows = [
        _row("Time until the next picture, mean", ref.shot_sec, ours.shot_sec, "s", ratio=1.25,
             blocked=take),
        _row("Usual shot", ref.shot_sec_median, ours.shot_sec_median, "s", ratio=1.25,
             blocked=take),
        _row("Longest shot", ref.shot_sec_longest, ours.shot_sec_longest, "s", ratio=1.4,
             blocked=take),
        _row("Joins that are more than a cut", ref.moves_share, ours.moves_share, "%", step=0.08,
             blocked=moves_note),
        _row("Change from frame to frame (0 to 255)", ref.picture_change, ours.picture_change, "",
             ratio=1.4, digits=1),
        _row("Warm minus cool colours (-1 to 1)", ref.warmth, ours.warmth, "", step=0.15),
        _row("Saturation (0 to 1)", ref.saturation, ours.saturation, "", step=0.1, blocked=paint),
        _row("Middle lightness (L*)", ref.lightness, ours.lightness, "", step=8.0, digits=0,
             blocked=paint),
        _row("Contrast, dark to light (0 to 1)", ref.contrast, ours.contrast, "", step=0.1,
             blocked=paint),
        _row("New words", ref.words_per_sec, ours.words_per_sec, "a second", ratio=1.4),
    ]  # fmt: skip
    for what, theirs, mine in (
        ("How words appear", ref.word_build, ours.word_build),
        ("Sounds beside the music", ref.added_sounds, ours.added_sounds),
    ):
        known = theirs is not None and mine is not None
        rows.append(ComparisonRow(
            what=what, reference=_say(theirs), ours=_say(mine),
            verdict=("close" if theirs == mine else "different") if known else "not comparable",
            why="" if known else
            f"not measured in the {'reference' if theirs is None else 'reel'}",
        ))  # fmt: skip
    if drawn:
        rows.append(ComparisonRow(
            what="Drawing, characters and lettering", reference=ref.format or ref.kind,
            ours="filmed clips", verdict="not comparable",
            why="a filmed reel cannot look like it, and copying it is not wanted",
        ))  # fmt: skip
    return rows


def _say(value: object) -> str:
    words = {None: "not measured", True: "yes", False: "no", "pop": "one word at a time",
             "light_up": "waiting words light up"}  # fmt: skip
    return words.get(value, str(value))  # type: ignore[call-overload,no-any-return]
