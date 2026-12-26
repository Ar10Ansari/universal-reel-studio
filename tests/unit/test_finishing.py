"""The finishing pass on synthetic clips: what it may touch, and the taste it has to keep."""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from app.models.common import PlatformTarget
from app.models.media import AudioAnalysis, ImpactMoment, MediaAsset, MediaType
from app.models.motion import MotionTrack, SoundAnchor, VelocityKey, velocity_offset
from app.models.plan import (
    BeatLock,
    CaptionLine,
    CaptionSpec,
    EditDecisionPlan,
    GraphicOverlaySpec,
    GraphicType,
    SoundDesignSpec,
    TimelineSegmentPlan,
    TransitionType,
)
from engine.creative_director import finishing
from engine.creative_director.edit_style import EditStyle, load_styles
from engine.creative_director.finishing import finish_plan, refresh_after_edit, strip_motion
from engine.motion.camera import CameraPath
from engine.music_intelligence.tempo import MusicSection

BEAT = 0.5  # 120 BPM keeps the sums readable
STYLES = load_styles()
SPORT = STYLES["sport_punchy"]
RATE = 15.0
UNTOUCHED = (
    "asset_id", "source_in", "source_out", "speed", "speed_ramp", "velocity",
    "sound_anchor", "transition_in", "freeze_at_end_sec", "role", "audio_advance_sec",
)  # fmt: skip


# --- synthetic material ---------------------------------------------------------------------------


def _asset(name: str, width: int = 2160, height: int = 3840) -> MediaAsset:
    return MediaAsset(
        asset_id=name, project_id="p", source_path=f"/none/{name}.mov", filename=f"{name}.mov",
        sha256_prefix="0", file_size_bytes=1, media_type=MediaType.VIDEO, duration_sec=20.0,
        width=width, height=height, fps=60.0,
    )  # fmt: skip


def _track(
    name: str, *, x: Any = 0.5, y: Any = 0.5, w: float = 0.2, h: float = 0.4, conf: float = 1.0,
    cam_x: float = 0.0, action: float = 0.5, seconds: float = 20.0,
) -> MotionTrack:  # fmt: skip
    """A subject at ``x``/``y``: numbers, or functions of the source second."""
    t = np.arange(int(seconds * RATE)) / RATE

    def values(v: Any) -> list[float]:
        return [float(v(s)) if callable(v) else float(v) for s in t]

    flat = {
        "w": w, "h": h, "conf": conf, "action": action, "cam_x": cam_x, "cam_y": 0.0,
        "shake": 0.0, "sharp": 1.0, "luma": 0.5, "blocked": 0.0,
    }  # fmt: skip
    rest = {k: values(v) for k, v in flat.items()}
    return MotionTrack(asset_id=name, rate=RATE, cx=values(x), cy=values(y), **rest)


def _shot(name: str, beats: float = 2.0, start: float = 1.0, **more: Any) -> TimelineSegmentPlan:
    return TimelineSegmentPlan(
        asset_id=name, source_in=start, source_out=start + beats * BEAT, rationale="test", **more
    )


def _title(text: str = "One more run", start: float = 0.15, end: float = 2.8, **more: Any
           ) -> GraphicOverlaySpec:  # fmt: skip
    base: dict[str, Any] = {"graphic_type": GraphicType.KINETIC_TITLE, "anchor_y": 0.68}
    return GraphicOverlaySpec(
        overlay_id=text, title=text, start_sec=start, end_sec=end, rationale="test", **(base | more)
    )


def _plan(
    shots: Sequence[TimelineSegmentPlan], *, hero: int | None = None, pinned: Sequence[int] = (),
    locked: bool = True, **more: Any,
) -> EditDecisionPlan:  # fmt: skip
    starts = [0.0, *itertools.accumulate(s.output_duration_sec for s in shots)]
    lock = BeatLock(
        bpm=60.0 / BEAT, beat_period_sec=BEAT, total_beats=starts[-1] / BEAT, hero_index=hero,
        hero_time_sec=starts[hero] + BEAT if hero is not None else None,
        pinned_indices=list(pinned),
    )  # fmt: skip
    return EditDecisionPlan(
        reel_id="reel", project_id="p", title="t", genre="sports", style_preset="x",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS], target_duration_sec=starts[-1],
        hook_rationale="because",
        timeline_segments=list(shots), beat_lock=lock if locked else None, **more,
    )  # fmt: skip


_Reel = tuple[EditDecisionPlan, list[MediaAsset], dict[str, MotionTrack], list[AudioAnalysis]]


def _reel(count: int = 12, hero: int = 5) -> _Reel:
    """Shots of three clips; every one but the first and last holds a contact on a beat."""
    names = ["a", "b", "c"]
    roles = ["hook", "prep", "prep", "ready", "action", "hero", *["action"] * 5, "release"]
    shots = [
        _shot(names[i % 3], start=1.0 + i, role=roles[i],
              sound_anchor=SoundAnchor(t=BEAT, source_sec=1.0 + i + BEAT) if i > 3 else None)
        for i in range(count)
    ]  # fmt: skip
    tracks = {
        "a": _track("a", h=0.36, action=0.9),
        "b": _track("b", x=lambda s: 0.45 + 0.03 * s % 0.2, h=0.3, action=0.7),
        "c": _track("c", h=0.55, w=0.35, action=0.2),
    }
    sounds = [
        AudioAnalysis(asset_id=n, impact_events=[
            ImpactMoment(time_sec=1.0 + i + BEAT, strength=0.5 + 0.04 * i, sharpness=0.9)
            for i in range(count)
        ]) for n in names
    ]  # fmt: skip
    plan = _plan(
        shots, hero=hero, pinned=range(4, count - 1),
        graphics=[_title(), _title("Follow", 9.7, 11.9, graphic_type=GraphicType.CTA_CARD)],
    )  # fmt: skip
    return plan, [_asset(n) for n in names], tracks, sounds


def _finish(plan: EditDecisionPlan, assets: Sequence[MediaAsset],
            tracks: Mapping[str, MotionTrack] | None = None, style: EditStyle = SPORT,
            audio: Sequence[AudioAnalysis] = (), **more: Any) -> EditDecisionPlan:  # fmt: skip
    return finish_plan(plan, assets, tracks or {}, style, audio, (), **more)


def _windows(segment: TimelineSegmentPlan, asset: MediaAsset) -> tuple[np.ndarray, ...]:
    """Edges of the framing at every frame as the renderer sees it: left, right, top, bottom."""
    path = CameraPath(strip_joins(segment), segment.output_duration_sec, 30, asset.width,
                      asset.height)  # fmt: skip
    t = np.arange(0.0, segment.output_duration_sec, 1 / 30)
    f = path.framing(t)
    wide, high = path.window_w / f.zoom / asset.width, path.window_h / f.zoom / asset.height
    x, y = f.x / asset.width, f.y / asset.height
    return t, x - wide / 2, x + wide / 2, y - high / 2, y + high / 2


def strip_joins(segment: TimelineSegmentPlan) -> TimelineSegmentPlan:
    return segment.model_copy(update={"join_in": None, "join_out": None, "punches": []})


# --- what must not change -------------------------------------------------------------------------


@pytest.mark.parametrize("style", STYLES.values(), ids=list(STYLES))
def test_the_cut_is_never_touched(style: EditStyle) -> None:
    plan, assets, tracks, audio = _reel()
    before = plan.model_dump()
    done = _finish(plan, assets, tracks, style, audio)
    assert plan.model_dump() == before
    assert done.beat_lock == plan.beat_lock
    for old, new in zip(plan.timeline_segments, done.timeline_segments, strict=True):
        for name in UNTOUCHED:
            assert getattr(new, name) == getattr(old, name)
        assert new.transition_in == TransitionType.HARD_CUT
        assert new.camera
    assert done.edit_style == style.name
    assert done.sound_design.designed_sfx


def test_same_input_same_result_and_again_on_its_own_result() -> None:
    plan, assets, tracks, audio = _reel()
    once = _finish(plan, assets, tracks, audio=audio, seed=3)
    assert _finish(plan, assets, tracks, audio=audio, seed=3) == once
    assert _finish(once, assets, tracks, audio=audio, seed=3) == once


def test_strip_motion_takes_everything_off_but_the_cut() -> None:
    plan, assets, tracks, audio = _reel()
    bare = strip_motion(_finish(plan, assets, tracks, audio=audio))
    assert bare.timeline_segments == plan.timeline_segments
    assert not bare.sound_design.designed_sfx and bare.sound_design.sfx_cues == []
    assert all(g.animation == "" and not g.accent_times for g in bare.graphics)
    assert bare.edit_style == ""


def test_cues_of_the_classic_sound_design_survive_a_strip() -> None:
    cues = [{"cue": "whoosh", "timestamp_sec": 1.0}]
    plan = _plan([_shot("a")], sound_design=SoundDesignSpec(sfx_cues=cues))
    assert strip_motion(plan).sound_design.sfx_cues == cues


# --- camera ---------------------------------------------------------------------------------------


def test_a_small_subject_is_brought_closer_and_stays_whole() -> None:
    clip, track = _asset("a"), _track("a", x=0.35, h=0.3, action=0.9)
    done = _finish(_plan([_shot("a", 4, role="action")]), [clip], {"a": track})
    shot = done.timeline_segments[0]
    assert shot.camera[0].zoom > 1.5
    _t, left, right, top, bottom = _windows(shot, clip)
    assert np.all((left < 0.35 - 0.1) & (right > 0.35 + 0.1))
    assert np.all((top < 0.5 - 0.15) & (bottom > 0.5 + 0.15))
    assert left.min() >= -1e-6 and right.max() <= 1 + 1e-6


def test_the_source_must_have_the_pixels() -> None:
    """A 1080p clip stays near its full picture however small the subject is."""
    for clip, most in ((_asset("a", 1080, 1920), 1.15), (_asset("a", 3840, 2160), 1.3)):
        done = _finish(_plan([_shot("a", 4, role="action")]), [clip], {"a": _track("a", h=0.2)})
        for key in done.timeline_segments[0].camera:
            assert 1.0 <= key.zoom <= most


def test_small_wobble_gives_a_still_frame() -> None:
    wobble = _track("a", x=lambda s: 0.5 + 0.012 * math.sin(9 * s), h=0.3, action=0.9)
    done = _finish(_plan([_shot("a", 4, role="action")]), [_asset("a")], {"a": wobble})
    assert len(done.timeline_segments[0].camera) == 1


def test_the_frame_travels_with_a_walk_softly() -> None:
    clip = _asset("a", 3840, 2160)
    walk = _track("a", x=lambda s: 0.25 + 0.11 * s, w=0.08, h=0.55, action=0.9)
    plan = _plan([_shot("a", 8, start=0.5, role="action")])
    shot = _finish(plan, [clip], {"a": walk}).timeline_segments[0]
    assert 3 <= len(shot.camera) <= 4.0 / 0.3
    t, left, right, _top, _bottom = _windows(shot, clip)
    where = 0.25 + 0.11 * (0.5 + t)
    assert np.all((where - 0.04 > left) & (where + 0.04 < right))
    speed = np.gradient((left + right) / 2, t) / (right - left)
    assert np.abs(speed).max() < 0.9
    assert np.abs(np.gradient(speed, t)).max() < 4.0
    # Look-room: more picture in front of the walker than behind.
    middle = len(t) // 2
    assert right[middle] - where[middle] > where[middle] - left[middle]


@pytest.mark.parametrize("fault", ["unsure", "jumps"])
def test_a_track_that_cannot_be_trusted_is_not_followed(fault: str) -> None:
    if fault == "unsure":
        track = _track("a", x=lambda s: 0.2 + 0.2 * s, h=0.3, conf=0.1)
    else:
        track = _track("a", x=lambda s: 0.2 if s % 1.0 < 0.5 else 0.8, h=0.2)
    done = _finish(_plan([_shot("a", 4, role="action")]), [_asset("a")], {"a": track})
    keys = done.timeline_segments[0].camera
    assert len(keys) == 1 and keys[0].zoom <= 1.1


def test_neighbours_differ_in_size() -> None:
    """The same framing twice in a row looks like a mistake, above all within one clip."""
    shots = [_shot("a", 2, start=1.0 + 2 * i, role="action") for i in range(6)]
    done = _finish(_plan(shots), [_asset("a")], {"a": _track("a", h=0.33, action=0.9)})
    zooms = [s.camera[0].zoom for s in done.timeline_segments]
    assert all(max(a, b) / min(a, b) > 1.15 for a, b in itertools.pairwise(zooms))


def test_quiet_shots_drift_and_moving_ones_do_not() -> None:
    plan = _plan([_shot("a", 4, role="prep"), _shot("b", 4, role="action")])
    tracks = {"a": _track("a", action=0.0), "b": _track("b", action=0.9)}
    calm, busy = _finish(plan, [_asset("a"), _asset("b")], tracks).timeline_segments
    assert calm.camera[-1].zoom != calm.camera[0].zoom
    assert busy.camera[-1].zoom == busy.camera[0].zoom


def test_without_tracks_the_planners_crop_is_kept() -> None:
    wide = _asset("a", 3840, 2160)
    shot = _shot("a", 4, crop_center_x=0.0)
    done = _finish(_plan([shot]), [wide]).timeline_segments[0]
    window = 9 / 16 * 2160 / 3840
    assert done.camera[0].x == pytest.approx(window / 2, abs=0.02)
    assert max(k.zoom for k in done.camera) <= 1.1


def test_an_unknown_asset_or_an_empty_track_does_no_harm() -> None:
    plan = _plan([_shot("gone"), _shot("a")])
    done = _finish(plan, [_asset("a")], {"a": MotionTrack(asset_id="a", rate=RATE)})
    assert len(done.timeline_segments) == 2


# --- hits -----------------------------------------------------------------------------------------


def test_punches_sit_on_the_pinned_moment_and_the_hero_is_biggest() -> None:
    plan, assets, tracks, audio = _reel()
    done = _finish(plan, assets, tracks, audio=audio).timeline_segments
    hit = {i: s.punches[0] for i, s in enumerate(done) if s.punches}
    assert 5 in hit and 2 <= len(hit) < 8  # the hero, and some of the others
    assert all(p.t == pytest.approx(BEAT, abs=1e-6) for p in hit.values())
    assert all(p.zoom < hit[5].zoom and p.shake_px < hit[5].shake_px
               for i, p in hit.items() if i != 5)  # fmt: skip
    assert not any({i, i + 1, i + 2} <= set(hit) for i in range(len(done)))


def test_the_ramped_hit_is_found_through_the_speed_curve() -> None:
    curve = [VelocityKey(t=t, speed=v) for t, v in ((0.0, 2.0), (0.5, 0.5), (2.0, 0.5))]
    used = velocity_offset(curve, 2.0)
    contact = 1.0 + velocity_offset(curve, 1.0)
    shot = TimelineSegmentPlan(asset_id="a", source_in=1.0, source_out=1.0 + used, velocity=curve,
                               rationale="test", role="action")  # fmt: skip
    audio = AudioAnalysis(asset_id="a", impact_events=[
        ImpactMoment(time_sec=contact, strength=0.9, sharpness=0.9)])  # fmt: skip
    done = _finish(_plan([shot], pinned=[0]), [_asset("a")], {"a": _track("a")}, audio=[audio])
    assert done.timeline_segments[0].punches[0].t == pytest.approx(1.0, abs=0.004)


def test_calm_styles_do_not_punch() -> None:
    plan, assets, tracks, audio = _reel()
    done = _finish(plan, assets, tracks, STYLES["talk_clean"], audio)
    assert not any(s.punches or s.join_in or s.join_out for s in done.timeline_segments)


def test_beat_punches_only_where_the_style_asks_and_clear_of_cuts() -> None:
    plan = _plan([_shot("a", 2), _shot("a", 8, start=5.0), _shot("a", 2, start=12.0)])
    track = {"a": _track("a", action=0.0)}
    assert not _finish(plan, [_asset("a")], track).timeline_segments[1].punches
    pulses = _finish(plan, [_asset("a")], track, STYLES["music_video"]).timeline_segments[1].punches
    assert pulses
    for p in pulses:
        assert (1.0 + p.t) % (2 * BEAT) == pytest.approx(0.0, abs=1e-6)
        assert 0.2 <= p.t <= 4.0 - 0.25


# --- joins ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["sport_punchy", "motovlog", "travel_montage", "music_video"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_moves_are_few_paired_and_apart(name: str, seed: int) -> None:
    plan, assets, tracks, audio = _reel()
    style = STYLES[name]
    shots = _finish(plan, assets, tracks, style, audio, seed=seed).timeline_segments
    cuts = [i for i, s in enumerate(shots) if s.join_in is not None]
    assert 5 in cuts  # into the hero
    assert len(cuts) <= math.floor(style.joins.share * (len(shots) - 1) + 0.5)
    assert all(b - a >= 2 for a, b in itertools.pairwise(cuts))
    assert [i + 1 for i, s in enumerate(shots) if s.join_out is not None] == cuts
    for i in cuts:
        leave, arrive = shots[i - 1].join_out, shots[i].join_in
        assert leave is not None and arrive is not None
        assert (leave.kind, leave.direction) == (arrive.kind, arrive.direction)
        for shot in (shots[i - 1], shots[i]):
            half = arrive if shot is shots[i] else leave
            assert half.sec < 0.35 * shot.output_duration_sec


def test_no_move_on_a_very_short_shot() -> None:
    shots = [_shot("a", 2), _shot("b", 1), _shot("c", 4, role="hero"), _shot("a", 1, start=8.0)]
    done = _finish(_plan(shots, hero=2), [_asset(n) for n in "abc"])
    assert not any(s.join_in or s.join_out for s in done.timeline_segments)


def test_a_whip_goes_the_way_the_picture_already_moves() -> None:
    plan = _plan([_shot("a", 4, role="action"), _shot("b", 4, role="action"),
                  _shot("c", 4, role="action")])  # fmt: skip
    tracks = {
        "a": _track("a", cam_x=0.7), "b": _track("b", cam_x=0.7), "c": _track("c", cam_x=-0.7),
    }  # fmt: skip
    shots = _finish(plan, [_asset(n) for n in "abc"], tracks).timeline_segments
    assert shots[0].join_out is not None
    assert (shots[0].join_out.kind, shots[0].join_out.direction) == ("whip", "right")
    assert shots[2].join_in is None  # against the movement: a clean cut


def test_flashes_stay_rare() -> None:
    style = STYLES["music_video"]
    style = style.model_copy(update={"joins": style.joins.model_copy(
        update={"kinds": {"flash": 1.0}, "share": 0.6, "into_hero": "flash"})})  # fmt: skip
    plan, assets, tracks, audio = _reel()
    shots = _finish(plan, assets, tracks, style, audio).timeline_segments
    starts = [0.0, *itertools.accumulate(s.output_duration_sec for s in shots)]
    at = [starts[i] for i, s in enumerate(shots) if s.join_in and s.join_in.kind == "flash"]
    at += [starts[i] + p.t for i, s in enumerate(shots) for p in s.punches if p.flash > 0.0]
    assert 1 <= len(at) <= 3
    assert all(b - a >= 1.0 for a, b in itertools.pairwise(sorted(at)))


# --- type -----------------------------------------------------------------------------------------


def _words(plan: EditDecisionPlan) -> set[str]:
    return {f"{g.title}|{g.subtitle}" for g in plan.graphics}


@pytest.mark.parametrize("style", STYLES.values(), ids=list(STYLES))
def test_titles_come_and_go_on_beats_and_no_word_is_added(style: EditStyle) -> None:
    plan, assets, tracks, audio = _reel()
    done = _finish(plan, assets, tracks, style, audio)
    assert _words(done) <= _words(plan)
    for g in done.graphics:
        land = g.start_sec + (0.134 if g.animation == "slam" else 0.0)
        assert land / BEAT == pytest.approx(round(land / BEAT), abs=1e-3)
        assert all(g.start_sec <= t < g.end_sec for t in g.accent_times)
        assert g.end_sec <= 12.0
        if g.graphic_type == GraphicType.KINETIC_TITLE:
            assert g.end_sec / BEAT == pytest.approx(round(g.end_sec / BEAT), abs=1e-3)
            assert not 0.16 <= g.anchor_y <= 0.42


@pytest.mark.parametrize(("place", "above"), [(0.68, True), (0.3, False)])
def test_a_title_goes_where_the_head_is_not(place: float, above: bool) -> None:
    """Head low in the frame: title at the top.  Head high: title at the bottom."""
    track = _track("a", y=place + 0.1, h=0.4, w=0.5)
    plan = _plan([_shot("a", 8, role="prep")], graphics=[_title("Go", anchor_y=0.5)])
    title = _finish(plan, [_asset("a", 1080, 1920)], {"a": track}).graphics[0]
    assert (title.anchor_y < 0.16) if above else (title.anchor_y > 0.42)


def test_a_title_without_a_free_place_is_left_out_and_said_so() -> None:
    # Quick cuts between heads high, in the middle and low: every height hides one of them.
    at = {"a": (0.45, 0.7), "b": (0.7, 0.6), "c": (1.0, 0.7)}
    tracks = {n: _track(n, y=y, h=h, w=0.8) for n, (y, h) in at.items()}
    shots = [_shot("abc"[i % 3], 1, start=1.0 + i) for i in range(9)]
    plan = _plan(shots, graphics=[_title("A title that has no place to go")])
    done = _finish(plan, [_asset(n, 1080, 1920) for n in "abc"], tracks)
    assert done.graphics == []
    assert done.creative_direction is not None
    assert "left out" in done.creative_direction.graphics_plan


def test_titles_leave_room_for_spoken_captions() -> None:
    lines = [CaptionLine(start_sec=0.0, end_sec=4.0, text="hello there")]
    plan = _plan([_shot("a", 8)], graphics=[_title("Go")], captions=CaptionSpec(lines=lines))
    done = _finish(plan, [_asset("a")], {"a": _track("a", y=0.35, h=0.25)})
    assert done.captions.animation == SPORT.type.captions
    for g in done.graphics:
        rect = finishing._title_rect(g, g.animation, g.anchor_y, done.platform_targets)
        assert rect[3] <= 1920 - 440 - finishing.CAPTION_HIGH


def test_a_table_of_numbers_stays_a_still_card() -> None:
    card = _title("Session", 1.0, 3.5, graphic_type=GraphicType.SCOREBOARD,
                  stats_items={"Balls": "36"})  # fmt: skip
    done = _finish(_plan([_shot("a", 8)], graphics=[card]), [_asset("a")])
    assert done.graphics[0].animation == ""
    assert done.graphics[0].stats_items == card.stats_items


# --- colour, sound, notes -------------------------------------------------------------------------


def test_the_look_is_the_styles_unless_somebody_chose_one() -> None:
    plan = _plan([_shot("a", color_grade_preset="vibrant")], color_grade="vibrant",
                 visual_effects=["light_leak"])  # fmt: skip
    ours = _finish(plan, [_asset("a")])
    assert ours.color_grade == SPORT.look.look and ours.visual_effects == SPORT.look.effects
    assert ours.timeline_segments[0].color_grade_preset is None
    kept = _finish(plan, [_asset("a")], keep_look=True)
    assert kept.color_grade == "vibrant" and kept.visual_effects == ["light_leak"]
    assert kept.timeline_segments[0].color_grade_preset == "vibrant"


@pytest.mark.parametrize(
    "module", ["engine.motion.grade", "engine.audio_intelligence.cue_sheet"]
)
def test_a_missing_part_does_not_stop_the_reel(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # makes the import fail
    plan, assets, tracks, audio = _reel()
    done = _finish(plan, assets, tracks, audio=audio)
    assert all(s.camera for s in done.timeline_segments)
    assert done.sound_design.designed_sfx is (module != "engine.audio_intelligence.cue_sheet")


def test_a_failing_colour_match_leaves_the_colours_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    from engine.motion import grade

    def broken(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("no frames")

    monkeypatch.setattr(grade, "shot_stats", broken)
    plan, assets, tracks, _audio = _reel()
    done = _finish(plan, assets, tracks)
    assert all(s.match is None for s in done.timeline_segments)
    assert done.creative_direction is not None
    assert "not colour matched" in done.creative_direction.editing_style


def test_notes_count_what_was_really_done() -> None:
    plan, assets, tracks, audio = _reel()
    sections = [
        MusicSection(0.0, 4.0, -20.0, 0.2, "intro"), MusicSection(4.0, 30.0, -9.0, 0.5, "drop"),
    ]  # fmt: skip
    done = finish_plan(plan, assets, tracks, SPORT, audio, sections)
    moves = sum(s.join_in is not None for s in done.timeline_segments)
    assert done.creative_direction is not None
    assert f"{moves} moves" in done.creative_direction.transition_plan
    assert f"{11 - moves} of 11 cuts" in done.creative_direction.transition_plan
    assert str(len(done.sound_design.sfx_cues)) in done.sound_design.sound_design_notes


# --- after a repair -------------------------------------------------------------------------------


def test_refresh_after_a_swap_leaves_no_half_moves() -> None:
    plan, assets, tracks, audio = _reel()
    done = _finish(plan, assets, tracks, audio=audio)
    shots = list(done.timeline_segments)
    # The repair loop replaces the hero's shot with another clip and takes its finish off.
    shots[5] = strip_motion(shots[5]).model_copy(update={"asset_id": "b"})
    swapped = done.model_copy(update={"timeline_segments": shots})
    again = refresh_after_edit(swapped, assets, tracks, SPORT, audio, (), keep_look=False)
    for a, b in itertools.pairwise(again.timeline_segments):
        assert (a.join_out is None) == (b.join_in is None)
    assert again.timeline_segments[5].camera != done.timeline_segments[5].camera
    fresh = _finish(strip_motion(swapped), assets, tracks, audio=audio)
    assert [s.camera for s in again.timeline_segments] == [
        s.camera for s in fresh.timeline_segments
    ]


def test_a_reel_without_beat_lock_is_finished_too() -> None:
    plan = _plan([_shot("a", 3), _shot("b", 3), _shot("a", 4, start=9.0)], locked=False,
                 graphics=[_title("Go", 0.2, 2.2)])  # fmt: skip
    done = _finish(plan, [_asset("a"), _asset("b")])
    assert done.beat_lock is None and all(s.camera for s in done.timeline_segments)
    assert not any(s.punches for s in done.timeline_segments)
