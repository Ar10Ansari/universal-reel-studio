"""The story cut keeps every beat promise and picks moments the picture confirms."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from app.models.media import AudioAnalysis, ImpactMoment, MediaAsset, MediaType, SceneSegment
from app.models.motion import MotionTrack
from engine.creative_director.edit_style import EditStyle, RampStyle, RhythmStyle
from engine.music_intelligence.tempo import BeatGrid, DropPoint, GridBlock, MusicSection
from engine.reel_planner.beat_planner import BeatPlanRefused, BeatTimeline
from engine.reel_planner.story_cut import plan_story_cut

BPM = 128.0
RATE = 15.0
HITS = (5.0, 9.0, 13.0)  # where every busy clip shows and sounds a hit
DEFAULT = EditStyle(name="plain")
PUNCHY = EditStyle(
    name="punchy",
    rhythm=RhythmStyle(
        cold_open=[2, 2],
        lead=[[2, 2, 4]],
        lead_out=[2, 2],
        body=[[2, 2, 4], [2, 2, 2, 2]],
        closing=6,
        max_per_clip=3,
    ),
    ramp=RampStyle(share=0.7, approach=1.8, hit=0.5, leave=1.0),
)
CALM = EditStyle(
    name="calm",
    rhythm=RhythmStyle(lead=[[4, 4], [8]], body=[[4, 4], [8]], closing=8, max_per_clip=3),
    ramp=RampStyle(share=0.0, calm_speed=0.7),
)


class Shoot:
    """Made-up footage: some clips are calm close views, the others hold clean hits."""

    def __init__(
        self, clips: int = 12, fps: float = 60.0, duration: float = 18.0, seed: int = 3
    ) -> None:
        self.assets: list[MediaAsset] = []
        self.scenes: list[SceneSegment] = []
        self.audio: list[AudioAnalysis] = []
        self.tracks: dict[str, MotionTrack] = {}
        self.fps, self.duration = fps, duration
        rng = np.random.default_rng(seed)
        for i in range(clips):
            # The shoot starts and ends quietly; in between two of three clips show action.
            busy = clips < 5 or (2 <= i < clips - 1 and i % 3 != 2)
            size = 0.30 + 0.05 * (i % 4) if busy else 0.55
            self.add(f"clip_{i:02d}", i, HITS if busy else (), HITS if busy else (), size, rng)

    def add(
        self,
        aid: str,
        order: int,
        heard: tuple[float, ...],
        seen: tuple[float, ...],
        size: float,
        rng: np.random.Generator,
    ) -> None:
        self.assets.append(
            MediaAsset(
                asset_id=aid,
                project_id="p",
                source_path=f"C:/footage/{order:02d}.mp4",
                filename=f"{order:02d}.mp4",
                sha256_prefix="aa",
                file_size_bytes=5,
                media_type=MediaType.VIDEO,
                duration_sec=self.duration,
                width=1080,
                height=1920,
                fps=self.fps,
                has_audio=True,
                metadata_tags={"creation_time": f"2026-01-01T10:{order:02d}:00"},
            )
        )
        self.scenes.append(
            SceneSegment(
                scene_id=f"{aid}_s0",
                asset_id=aid,
                start_sec=0.0,
                end_sec=self.duration,
                sharpness_score=0.7,
                motion_score=0.5,
            )
        )
        self.audio.append(
            AudioAnalysis(
                asset_id=aid,
                impact_events=[
                    ImpactMoment(time_sec=t, strength=1.0, peak_db=-3.0, sharpness=0.9)
                    for t in heard
                ],
            )
        )
        self.tracks[aid] = _track(aid, self.duration, seen, size, rng)

    def plan(
        self, target: float = 30.0, style: EditStyle = DEFAULT, bpm: float = BPM, **kw: object
    ) -> BeatTimeline:
        sections, drops, blocks = _music(bpm)
        args: dict[str, object] = {
            "tracks": self.tracks, "sections": sections, "drops": drops, "blocks": blocks,
            "grid": BeatGrid(bpm, 60.0 / bpm, 0.05, 0.05, 0.9, 200.0), **kw,
        }  # fmt: skip
        return plan_story_cut(
            assets=self.assets, scenes=self.scenes, audio_analyses=self.audio,
            target_duration_sec=target, style=style, **args,  # type: ignore[arg-type]
        )  # fmt: skip

    def renamed(self, new: dict[str, str]) -> Shoot:
        """The same shoot under other asset ids, listed in another order."""
        out = Shoot(0, self.fps, self.duration)
        out.assets = [a.model_copy(update={"asset_id": new[a.asset_id]}) for a in self.assets]
        out.scenes = [
            s.model_copy(update={"asset_id": new[s.asset_id], "scene_id": f"{new[s.asset_id]}_x"})
            for s in self.scenes
        ]
        out.audio = [a.model_copy(update={"asset_id": new[a.asset_id]}) for a in self.audio]
        out.tracks = {
            new[k]: t.model_copy(update={"asset_id": new[k]}) for k, t in self.tracks.items()
        }
        out.assets.sort(key=lambda a: a.asset_id)
        out.scenes.reverse()
        out.audio.reverse()
        return out


def _track(
    aid: str, duration: float, seen: tuple[float, ...], size: float, rng: np.random.Generator
) -> MotionTrack:
    n = int(duration * RATE)
    t = np.arange(n) / RATE
    action = 0.12 + 0.04 * rng.random(n)
    for hit in seen:  # the fastest movement comes just before the contact
        action = np.maximum(action, 0.9 * np.exp(-(((t - hit + 0.1) / 0.15) ** 2)))
    drift = 0.5 + 0.1 * np.sin(t / 3.0 + rng.random())

    def flat(value: float) -> list[float]:
        return [value] * n

    return MotionTrack(
        asset_id=aid, rate=RATE, cx=drift.tolist(), cy=flat(0.55), w=flat(size * 0.6),
        h=flat(size), conf=flat(0.9), action=action.tolist(), cam_x=flat(0.0), cam_y=flat(0.0),
        shake=flat(0.05), sharp=flat(1.0), luma=flat(0.35 + 0.2 * float(rng.random())),
        blocked=flat(0.0),
    )  # fmt: skip


def _music(bpm: float) -> tuple[list[MusicSection], list[DropPoint], list[GridBlock]]:
    period = 60.0 / bpm
    drop = 0.05 + 64 * period
    sections = [
        MusicSection(0.05, drop, -20.0, 0.1, "breakdown"),
        MusicSection(drop, 200.0, -9.0, 0.9, "drop", 11.0),
    ]
    blocks = [
        GridBlock(0.05 + k * 16 * period, 0.05 + (k + 1) * 16 * period, 3.0, 0.8)
        for k in range(int(200.0 / (16 * period)))
    ]
    return sections, [DropPoint(drop, 64, 11.0)], blocks


def _starts(tl: BeatTimeline) -> list[float]:
    out, t = [], 0.0
    for seg in tl.segments:
        out.append(t)
        t += seg.output_duration_sec
    return [*out, t]


def _check_promises(tl: BeatTimeline, shoot: Shoot, style: EditStyle) -> None:
    """Everything the rest of the engine relies on, whatever the footage and style."""
    period, starts = tl.period, _starts(tl)
    clips = {a.asset_id: a for a in shoot.assets}
    assert len(tl.slots) == len(tl.segments)
    assert tl.total_beats % 4 == 0
    assert starts[-1] == pytest.approx(tl.total_beats * period, abs=3e-3)
    for i, (seg, slot) in enumerate(zip(tl.segments, tl.slots, strict=True)):
        assert starts[i] == pytest.approx(slot.start_beat * period, abs=2e-3)
        assert slot.beats == round(slot.beats) and slot.start_beat == round(slot.start_beat)
        assert style.rhythm.min_shot_sec - 1e-3 <= seg.output_duration_sec <= 5.8 + 1e-3
        assert 0.0 <= seg.source_in < seg.source_out <= clips[seg.asset_id].duration_sec
        speeds = [k.speed for k in seg.velocity] or [seg.speed]
        slowest = 0.5 if clips[seg.asset_id].fps >= 50 else 1.0
        assert min(speeds) >= slowest - 1e-6 and max(speeds) <= 2.2 + 1e-6
        assert seg.role and seg.rationale
    for i, seg in enumerate(tl.segments):
        for other in tl.segments[i + 1 :]:
            if other.asset_id == seg.asset_id:  # half a second apart at least
                assert (
                    seg.source_out + 0.49 <= other.source_in
                    or other.source_out + 0.49 <= seg.source_in
                )
    last = tl.segments[-1]
    assert not last.velocity and last.speed == 1.0
    _check_pins(tl, starts)


def _check_pins(tl: BeatTimeline, starts: list[float]) -> None:
    period = tl.period
    assert tl.slots[tl.hero_index].kind == "hero"
    hero = tl.segments[tl.hero_index]
    if hero.sound_anchor is not None:
        at = starts[tl.hero_index] + hero.source_to_output(hero.sound_anchor.source_sec)
        assert at == pytest.approx(tl.hero_time_sec, abs=2e-3)
        assert tl.hero_time_sec in tl.hit_times
    if tl.drop_synced:
        assert tl.drop_track_sec is not None
        assert tl.music_start_sec + tl.hero_time_sec == pytest.approx(tl.drop_track_sec, abs=1e-3)
    assert len(tl.hit_indices) == len(tl.hit_times)
    for i, when in zip(tl.hit_indices, tl.hit_times, strict=True):
        anchor = tl.segments[i].sound_anchor
        assert anchor is not None and not tl.segments[i].mute_audio
        shown = tl.segments[i].source_to_output(anchor.source_sec)
        assert shown == pytest.approx(anchor.t, abs=2e-3) and shown >= 0.39
        assert starts[i] + shown == pytest.approx(when, abs=2e-3)
        assert when / period == pytest.approx(round(when / period), abs=2e-3)


@pytest.mark.parametrize(
    ("style", "target"),
    [(DEFAULT, 60.0), (PUNCHY, 15.0), (PUNCHY, 30.0), (CALM, 30.0)],
    ids=lambda v: v.name if isinstance(v, EditStyle) else f"{v:.0f}s",
)
def test_every_promise_holds_for_any_length_and_style(style: EditStyle, target: float) -> None:
    shoot = Shoot(16)
    tl = shoot.plan(target, style)
    _check_promises(tl, shoot, style)
    assert tl.drop_synced
    assert tl.total_beats == int(target / (4 * 60 / BPM) + 1e-6) * 4
    for a, b in pairwise(tl.segments):
        assert a.asset_id != b.asset_id


@pytest.mark.parametrize("bpm", [70.0, 93.7, 174.0])
def test_other_tempos_keep_whole_beats(bpm: float) -> None:
    shoot = Shoot(8)
    _check_promises(shoot.plan(16.0, bpm=bpm), shoot, DEFAULT)


def test_the_reel_tells_the_shoot_in_order_and_ends_on_its_end() -> None:
    shoot = Shoot(14)
    tl = shoot.plan(30.0)
    order = {a.asset_id: i for i, a in enumerate(shoot.assets)}
    lead = [order[s.asset_id] for s in tl.segments[: tl.hero_index]]
    assert lead == sorted(lead)
    assert order[tl.segments[0].asset_id] <= 2
    assert order[tl.segments[-1].asset_id] >= 12
    assert tl.segments[-1].role == "release" and tl.segments[tl.hero_index].role == "hero"
    firsts = list(dict.fromkeys(order[s.asset_id] for s in tl.segments))
    jumps = sum(b < a for a, b in pairwise(firsts))
    assert jumps <= max(1, len(firsts) // 4) + 1  # the limit of creative_qc


def test_a_cold_open_shows_action_first_but_not_the_hero() -> None:
    tl = Shoot(16).plan(30.0, PUNCHY)
    assert [s.role for s in tl.segments[:2]] == ["hook", "hook"]
    assert {0, 1} <= set(tl.hit_indices)
    hero = tl.segments[tl.hero_index].asset_id
    assert hero not in {s.asset_id for s in tl.segments[:2]}


def test_a_hit_nobody_can_see_is_not_pinned() -> None:
    shoot = Shoot(8)
    rng = np.random.default_rng(0)
    shoot.add("noise", 30, HITS, (), 0.5, rng)  # a loud hit from the next court
    tl = shoot.plan(15.0)
    assert len(tl.hit_indices) >= 3
    for i in tl.hit_indices:
        assert tl.segments[i].asset_id != "noise"
    assert all(s.mute_audio for s in tl.segments if s.asset_id == "noise")
    # Nothing but hits without a picture: there is no action to cut on.
    blind = Shoot(4)
    blind.tracks = {
        k: t.model_copy(update={"action": [0.1] * t.samples}) for k, t in blind.tracks.items()
    }
    with pytest.raises(BeatPlanRefused, match="action moment"):
        blind.plan(15.0)


def test_silent_action_lands_on_beats_without_claiming_a_heard_hit() -> None:
    shoot = Shoot(8)
    shoot.audio = [AudioAnalysis(asset_id=a.asset_id) for a in shoot.assets]
    tl = shoot.plan(15.0)
    _check_promises(tl, shoot, DEFAULT)
    assert tl.hit_times == [] and all(s.mute_audio for s in tl.segments)
    actions = [i for i, s in enumerate(tl.segments) if s.role in {"action", "hero"}]
    starts = _starts(tl)
    assert len(actions) >= 3
    for i in actions:  # the peak of the movement, 0.1 s before the would-be contact
        peak = min(HITS, key=lambda h: abs(h - 0.1 - tl.segments[i].source_in - 0.5)) - 0.1
        beat = (starts[i] + tl.segments[i].source_to_output(peak)) / tl.period
        assert abs(beat - round(beat)) * tl.period <= 0.08


def test_slow_motion_needs_spare_frames() -> None:
    fast, plain = Shoot(8, fps=60.0), Shoot(8, fps=30.0)
    slowed = [s for s in fast.plan(15.0, PUNCHY).segments if s.velocity]
    assert slowed and min(k.speed for s in slowed for k in s.velocity) == pytest.approx(0.5)
    tl = plain.plan(15.0, PUNCHY)
    _check_promises(tl, plain, PUNCHY)
    assert min(k.speed for s in tl.segments for k in [*s.velocity]) >= 1.0


def test_no_ramps_when_the_style_wants_none() -> None:
    flat = DEFAULT.model_copy(update={"ramp": RampStyle(share=0.0)})
    assert not any(s.velocity for s in Shoot(8).plan(15.0, flat).segments)


def test_pace_changes_the_number_of_shots() -> None:
    shoot = Shoot(12)
    slow, normal, fast = (len(shoot.plan(30.0, pace=p).segments) for p in (-1, 0, 1))
    assert slow < normal <= fast


def test_the_same_reel_whatever_the_asset_ids_are() -> None:
    shoot = Shoot(9)
    ids = [a.asset_id for a in shoot.assets]
    new = {aid: f"{(i * 7919) % 101:03d}" for i, aid in enumerate(ids)}
    back = {v: k for k, v in new.items()}
    first, second = shoot.plan(15.0, PUNCHY), shoot.renamed(new).plan(15.0, PUNCHY)
    assert [(s.asset_id, s.source_in, s.source_out) for s in first.segments] == [
        (back[s.asset_id], s.source_in, s.source_out) for s in second.segments
    ]


def test_works_without_tracks() -> None:
    shoot = Shoot(8)
    tl = shoot.plan(15.0, tracks={})
    _check_promises(tl, shoot, DEFAULT)
    assert len(tl.hit_indices) >= 3


def test_scenery_without_a_subject_still_makes_a_reel() -> None:
    shoot = Shoot(8)
    for aid, track in shoot.tracks.items():
        n = track.samples
        shoot.tracks[aid] = track.model_copy(update={"conf": [0.0] * n, "cam_x": [0.3] * n})
    _check_promises(shoot.plan(20.0, CALM), shoot, CALM)


def test_three_clips_are_enough_for_a_short_reel() -> None:
    shoot = Shoot(3)
    tl = shoot.plan(15.0)
    _check_promises(tl, shoot, DEFAULT)
    assert len({s.asset_id for s in tl.segments}) == 3


def test_blocked_and_unusable_footage_is_left_alone() -> None:
    shoot = Shoot(14)
    shoot.tracks["clip_04"] = shoot.tracks["clip_04"].model_copy(
        update={"blocked": [1.0] * shoot.tracks["clip_04"].samples}
    )
    shoot.scenes[6] = shoot.scenes[6].model_copy(update={"is_obstructed": True})
    taken = [("clip_03", 0.0, 18.0), ("clip_07", 0.0, 9.5)]
    tl = shoot.plan(20.0, blocked=taken)
    _check_promises(tl, shoot, DEFAULT)
    assert not {"clip_03", "clip_04", "clip_06"} & {s.asset_id for s in tl.segments}
    for seg in tl.segments:
        if seg.asset_id == "clip_07":
            assert 9.5 - seg.source_in <= 0.5


def test_a_second_reel_uses_other_footage() -> None:
    shoot = Shoot(9)
    first = shoot.plan(15.0)
    taken = [(s.asset_id, s.source_in, s.source_out) for s in first.segments]
    second = shoot.plan(15.0, blocked=taken)
    for aid, lo, hi in taken:
        for seg in second.segments:
            if seg.asset_id == aid:
                assert min(hi, seg.source_out) - max(lo, seg.source_in) <= 0.5


def test_speech_is_muted_or_refuses_the_beat_cut() -> None:
    shoot = Shoot(8)
    tl = shoot.plan(15.0, speech={"clip_04": [(0.0, 18.0)]})
    _check_promises(tl, shoot, DEFAULT)
    assert all(s.mute_audio for s in tl.segments if s.asset_id == "clip_04")
    with pytest.raises(BeatPlanRefused, match="speech"):
        shoot.plan(15.0, speech={a.asset_id: [(0.0, 18.0)] for a in shoot.assets})


def test_camera_sound_levels_stay_as_they_were() -> None:
    shoot = Shoot(8)
    tl = shoot.plan(15.0)
    for i, seg in enumerate(tl.segments):
        assert seg.mute_audio == (i not in tl.hit_indices)
        if not seg.mute_audio:
            assert seg.audio_gain_db == pytest.approx(-5.0)  # a -3 dBFS hit levelled to -8
    kept = shoot.plan(15.0, keep_ambience=True)
    assert not any(s.mute_audio for s in kept.segments)
    assert all(
        s.audio_gain_db == pytest.approx(-18.0)
        for i, s in enumerate(kept.segments)
        if i not in kept.hit_indices
    )


def test_without_a_drop_the_hero_sits_on_a_beat() -> None:
    shoot = Shoot(8)
    tl = shoot.plan(15.0, drops=[])
    _check_promises(tl, shoot, DEFAULT)
    assert not tl.drop_synced and tl.drop_track_sec is None


def test_refusals_say_why() -> None:
    shoot = Shoot(4)
    with pytest.raises(BeatPlanRefused, match="beat grid"):
        shoot.plan(grid=BeatGrid(BPM, 60 / BPM, 0.05, 0.05, 0.01, 200.0))
    with pytest.raises(BeatPlanRefused, match="too short"):
        shoot.plan(grid=BeatGrid(BPM, 60 / BPM, 0.05, 0.05, 0.9, 12.0))
    with pytest.raises(BeatPlanRefused, match="too few"):
        Shoot(1, duration=6.0).plan(30.0)
    still = Shoot(4)
    still.audio = []
    still.tracks = {
        k: t.model_copy(update={"action": [0.05] * t.samples}) for k, t in still.tracks.items()
    }
    with pytest.raises(BeatPlanRefused, match="action moment"):
        still.plan(30.0)
    with pytest.raises(BeatPlanRefused):
        Shoot(0).plan(30.0)
