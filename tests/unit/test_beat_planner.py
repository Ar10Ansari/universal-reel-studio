"""The beat planner lays whole-beat shots on the music grid and lands the drop on a hit."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

import pytest

from app.models.analysis import CandidateMoment, ClipSpanRef, NarrativeUnit, ScoreBreakdown
from app.models.common import StoryRole
from app.models.media import AudioAnalysis, ImpactMoment, MediaAsset, MediaType, SceneSegment
from app.models.plan import EditDecisionPlan
from engine.music_intelligence.tempo import BeatGrid, DropPoint, GridBlock, MusicSection
from engine.reel_planner import beat_planner as bp
from engine.rendering.assemble import plan_layout

BPM = 128.0
PERIOD = 60.0 / BPM


def _asset(asset_id: str, fps: float = 60.0, duration: float = 20.0) -> MediaAsset:
    return MediaAsset(
        asset_id=asset_id,
        project_id="p",
        source_path=f"C:/footage/{asset_id}.mp4",
        filename=f"{asset_id}.mp4",
        sha256_prefix="aa",
        file_size_bytes=5,
        media_type=MediaType.VIDEO,
        duration_sec=duration,
        width=1920,
        height=1080,
        fps=fps,
        has_audio=True,
        metadata_tags={"creation_time": f"2026-01-01T10:{int(asset_id[-2:]):02d}:00"},
    )


def _scene(asset_id: str, n: int, start: float, end: float, **kw: object) -> SceneSegment:
    return SceneSegment(
        scene_id=f"{asset_id}_s{n}",
        asset_id=asset_id,
        start_sec=start,
        end_sec=end,
        sharpness_score=0.7,
        motion_score=0.8,
        **kw,  # type: ignore[arg-type]
    )


def _cand(scene: SceneSegment, score: float = 0.6) -> CandidateMoment:
    return CandidateMoment(
        candidate_id=f"c_{scene.scene_id}",
        narrative_unit=NarrativeUnit(
            unit_id=f"u_{scene.scene_id}",
            title=scene.scene_id,
            story_role=StoryRole.CLIMAX,
            chronology_group="g",
            clip_spans=[
                ClipSpanRef(
                    asset_id=scene.asset_id,
                    scene_id=scene.scene_id,
                    start_sec=scene.start_sec,
                    end_sec=scene.end_sec,
                )
            ],
        ),
        score=ScoreBreakdown(
            storytelling_potential=score,
            visual_interest=score,
            audio_quality=score,
            emotional_impact=score,
            hook_potential=score,
            editing_suitability=score,
            composite_score=score,
        ),
        estimated_duration_sec=scene.end_sec - scene.start_sec,
    )


def _audio(asset_id: str, hits: list[tuple[float, float, float]]) -> AudioAnalysis:
    return AudioAnalysis(
        asset_id=asset_id,
        impact_events=[
            ImpactMoment(time_sec=t, strength=1.0, peak_db=db, sharpness=sharp)
            for t, sharp, db in hits
        ],
    )


def _grid(duration: float = 200.0, bpm: float = BPM) -> BeatGrid:
    return BeatGrid(bpm, 60.0 / bpm, 0.05, 0.05, 0.9, duration)


def _music(bpm: float = BPM) -> tuple[list[MusicSection], list[DropPoint], list[GridBlock]]:
    period = 60.0 / bpm
    drop_sec = 0.05 + 64 * period
    sections = [
        MusicSection(0.05, drop_sec, -20.0, 0.1, "breakdown"),
        MusicSection(drop_sec, 200.0, -9.0, 0.9, "drop", 11.0),
    ]
    blocks = [
        GridBlock(0.05 + k * 16 * period, 0.05 + (k + 1) * 16 * period, 3.0, 0.8)
        for k in range(24)
    ]
    return sections, [DropPoint(drop_sec, 64, 11.0)], blocks


def _footage(clips: int = 8, fps: float = 60.0) -> tuple[
    list[MediaAsset], list[SceneSegment], list[AudioAnalysis], list[CandidateMoment]
]:
    """Clips of 20 s, each one scene 4-14 s with a clean hit at 9.0 s (odd clips have none)."""
    assets, scenes, audio, cands = [], [], [], []
    for i in range(clips):
        aid = f"clip_{i:02d}"
        assets.append(_asset(aid, fps))
        sc = _scene(aid, 0, 4.0, 14.0)
        scenes.append(sc)
        hits = [(9.0, 0.9, -3.0)] if i % 2 == 0 else [(8.0, 0.4, -20.0)]
        audio.append(_audio(aid, hits))
        cands.append(_cand(sc, 0.5 + 0.02 * i))
    return assets, scenes, audio, cands


def _plan(
    target: float = 30.0,
    clips: int = 12,
    fps: float = 60.0,
    grid: BeatGrid | None = None,
    speech: dict[str, list[tuple[float, float]]] | None = None,
    blocked: list[tuple[str, float, float]] | None = None,
    keep_ambience: bool = False,
) -> tuple[bp.BeatTimeline, list[MediaAsset]]:
    assets, scenes, audio, cands = _footage(clips, fps)
    sections, drops, blocks = _music()
    tl = bp.plan_beat_timeline(
        cands, [], assets, scenes, audio, grid or _grid(), sections, drops, blocks, target,
        speech=speech, blocked=blocked, keep_ambience=keep_ambience,
    )  # fmt: skip
    return tl, assets


def test_layout_covers_every_beat_at_any_tempo() -> None:
    for bpm in (70.0, 93.7, 128.0, 174.0):
        period, unit = 60.0 / bpm, bp.beat_unit(bpm)
        for total, hero in ((64.0, 16.0), (32.0, 8.0), (16.0, 4.0)):
            slots = bp.layout_slots(total, hero, period, unit)
            assert sum(s.beats for s in slots) == pytest.approx(total)
            assert slots[0].start_beat == 0.0
            for a, b in pairwise(slots):
                assert a.start_beat + a.beats == pytest.approx(b.start_beat)
            hero_slot = next(s for s in slots if s.kind == "hero")
            assert hero_slot.start_beat < hero < hero_slot.start_beat + hero_slot.beats
            assert max(s.beats for s in slots) * period <= bp.MAX_SILENT_SHOT_SEC + 1e-6
            assert min(s.beats for s in slots) * period >= bp.MIN_SHOT_SEC - 1e-6
            assert slots[0].beats * period <= bp.MAX_OPENER_SEC + 1e-6


def test_every_cut_lands_on_a_beat_and_the_reel_is_whole_bars() -> None:
    tl, _assets = _plan(30.0)
    assert tl.total_beats == 64.0  # 30 s at 128 BPM = 16 whole bars
    durations = [s.output_duration_sec for s in tl.segments]
    assert sum(durations) == pytest.approx(64 * PERIOD, abs=1e-3)
    t = 0.0
    for dur in durations:
        beats = t / PERIOD
        assert abs(beats - round(beats)) < 1e-3
        t += dur
    for seg in tl.segments:
        assert seg.transition_in.value == "hard_cut"


def test_drop_lands_on_the_hero_hit() -> None:
    tl, _assets = _plan(30.0)
    assert tl.drop_synced and tl.drop_track_sec is not None
    # The track time playing when the hero's hit is shown is the drop itself.
    assert tl.music_start_sec + tl.hero_time_sec == pytest.approx(tl.drop_track_sec, abs=1e-3)
    hero = tl.segments[tl.hero_index]
    before = sum(s.output_duration_sec for s in tl.segments[: tl.hero_index])
    assert before + hero.source_to_output(9.0) == pytest.approx(tl.hero_time_sec, abs=2e-3)
    assert tl.hero_time_sec in tl.hit_times
    assert tl.music_start_sec >= 0.0


def test_shots_never_repeat_footage_or_sit_next_to_the_same_clip() -> None:
    tl, _assets = _plan(30.0)
    ranges: dict[str, list[tuple[float, float]]] = {}
    for seg in tl.segments:
        for a, b in ranges.get(seg.asset_id, []):
            assert min(b, seg.source_out) - max(a, seg.source_in) <= 0.05
        ranges.setdefault(seg.asset_id, []).append((seg.source_in, seg.source_out))
        assert seg.source_in >= 4.0 - 1e-3 and seg.source_out <= 14.0 + 1e-3  # in its scene
    for a, b in pairwise(tl.segments):
        assert a.asset_id != b.asset_id
    assert max(len(v) for v in ranges.values()) <= bp.SHOTS_PER_CLIP


def test_slow_motion_only_when_the_clip_has_spare_frames() -> None:
    assert bp.slow_motion_speed(60.0, 30) == 0.5
    assert bp.slow_motion_speed(50.0, 30) == 0.6
    assert bp.slow_motion_speed(30.0, 30) is None
    assert bp.slow_motion_speed(54.0, 30) is None  # odd rate: variable, not safe to slow
    assert bp.slow_motion_speed(60.0, 60) is None
    fast, _ = _plan(30.0, fps=60.0)
    plain, _ = _plan(30.0, fps=30.0)
    assert any(s.speed_ramp for s in fast.segments)
    assert not any(s.speed_ramp for s in plain.segments)
    assert all(s.speed == 1.0 for s in plain.segments)


def test_hit_is_pinned_with_picture_before_it() -> None:
    tl, _assets = _plan(30.0)
    t = 0.0
    pinned = 0
    for seg in tl.segments:
        if seg.source_in < 9.0 < seg.source_out and not seg.mute_audio:
            at = t + seg.source_to_output(9.0)
            if any(abs(at - h) < 2e-3 for h in tl.hit_times):
                pinned += 1
                assert seg.source_to_output(9.0) >= 0.4  # the wind-up is visible
                assert abs(at / PERIOD - round(at / PERIOD)) < 5e-3
        t += seg.output_duration_sec
    assert pinned == len(tl.hit_times) >= 3


def test_hit_shots_keep_camera_sound_and_others_are_muted() -> None:
    tl, _assets = _plan(30.0)
    loud = [s for s in tl.segments if not s.mute_audio]
    assert loud and len(loud) < len(tl.segments)
    for seg in loud:
        assert seg.audio_gain_db == pytest.approx(-5.0)  # a -3 dBFS hit levelled to -8
    kept, _ = _plan(30.0, keep_ambience=True)
    assert not any(s.mute_audio for s in kept.segments)


def test_frame_exact_cuts_stay_within_half_a_frame_of_the_grid() -> None:
    tl, assets = _plan(30.0)
    plan = EditDecisionPlan.model_construct(timeline_segments=tl.segments, export_fps=30)
    layout = plan_layout(plan, {a.asset_id: a for a in assets})  # type: ignore[arg-type]
    for cut in layout.cut_times[1:]:
        off = abs(cut / PERIOD - round(cut / PERIOD)) * PERIOD
        assert off <= 0.5 / 30 + 1e-6


def _refused(**kw: object) -> str:
    with pytest.raises(bp.BeatPlanRefused) as err:
        _plan(**kw)  # type: ignore[arg-type]
    return str(err.value)


def test_refuses_when_the_grid_is_unreliable_or_the_track_too_short() -> None:
    weak = BeatGrid(BPM, PERIOD, 0.05, 0.05, 0.05, 200.0)
    assert "beat grid" in _refused(grid=weak)
    assert "too short" in _refused(grid=_grid(duration=12.0))


def test_refuses_speech_carried_reels_and_mutes_stray_speech() -> None:
    talk = {f"clip_{i:02d}": [(0.0, 20.0)] for i in range(12)}
    assert "speech" in _refused(speech=talk)
    one = {"clip_10": [(0.0, 20.0)]}
    tl, _ = _plan(30.0, speech=one)
    assert all(s.mute_audio for s in tl.segments if s.asset_id == "clip_10")


def test_refuses_when_footage_cannot_fill_the_beats() -> None:
    assert _refused(clips=2)


def test_other_reels_footage_is_left_alone() -> None:
    blocked = [("clip_10", 0.0, 20.0), ("clip_08", 0.0, 20.0)]
    tl, _ = _plan(30.0, blocked=blocked)
    assert not any(s.asset_id in {"clip_10", "clip_08"} for s in tl.segments)


def test_without_a_drop_the_music_starts_on_a_bar_of_the_loud_part() -> None:
    assets, scenes, audio, cands = _footage(12)
    sections, _drops, blocks = _music()
    tl = bp.plan_beat_timeline(
        cands, [], assets, scenes, audio, _grid(), sections, [], blocks, 30.0
    )
    assert not tl.drop_synced and tl.drop_track_sec is None
    bars = (tl.music_start_sec - 0.05) / (4 * PERIOD)
    assert abs(bars - round(bars)) < 1e-3
    assert tl.music_start_sec >= sections[1].start_sec - 1e-3
    assert tl.music_start_sec + tl.total_beats * PERIOD <= 200.0


def test_drop_needing_a_negative_start_or_an_off_grid_beat_is_skipped() -> None:
    period = PERIOD
    early = [DropPoint(0.05 + 4 * period, 4, 12.0)]  # hero sits at beat 16: start would be < 0
    start, drop, _note = bp.choose_music_start(_grid(), [], early, [], 16.0, 64.0)
    assert drop is None and start >= 0.0
    drifting = [GridBlock(0.0, 200.0, 60.0, 0.9)]  # audible beat, 60 ms off the grid
    with pytest.raises(bp.BeatPlanRefused):
        bp.choose_music_start(_grid(), [], [], drifting, 16.0, 64.0)
    quiet = [GridBlock(0.0, 200.0, 0.0, 0.05)]  # no audible beat anywhere
    with pytest.raises(bp.BeatPlanRefused):
        bp.choose_music_start(_grid(), [], [], quiet, 16.0, 64.0)


def test_obstructed_and_soft_scenes_are_never_used() -> None:
    assets, scenes, audio, cands = _footage(12)
    scenes[10] = scenes[10].model_copy(update={"is_obstructed": True})
    scenes[8] = scenes[8].model_copy(update={"sharpness_score": 0.1})
    sections, drops, blocks = _music()
    tl = bp.plan_beat_timeline(
        cands, [], assets, scenes, audio, _grid(), sections, drops, blocks, 30.0
    )
    assert not any(s.asset_id in {"clip_10", "clip_08"} for s in tl.segments)


def test_reserve_footage_tops_up_a_thin_draft() -> None:
    assets, scenes, audio, cands = _footage(12)
    sections, drops, blocks = _music()
    with pytest.raises(bp.BeatPlanRefused):
        bp.plan_beat_timeline(
            cands[:3], [], assets, scenes, audio, _grid(), sections, drops, blocks, 30.0
        )
    tl = bp.plan_beat_timeline(
        cands[:3], cands, assets, scenes, audio, _grid(), sections, drops, blocks, 30.0
    )
    assert tl.total_beats == 64.0 and len({s.asset_id for s in tl.segments}) > 3


def _rich_plan(clips: int) -> tuple[bp.BeatTimeline, list[MediaAsset]]:
    """Clips shot a minute apart: one long scene each, holding three clean hits."""
    assets, scenes, audio, cands = [], [], [], []
    for i in range(clips):
        aid = f"clip_{i:02d}"
        assets.append(_asset(aid))
        sc = _scene(aid, 0, 2.0, 18.0)
        scenes.append(sc)
        audio.append(_audio(aid, [(5.0, 0.9, -3.0), (9.0, 0.85, -4.0), (13.0, 0.8, -5.0)]))
        cands.append(_cand(sc, 0.5 + 0.02 * i))
    sections, drops, blocks = _music()
    tl = bp.plan_beat_timeline(
        cands, [], assets, scenes, audio, _grid(), sections, drops, blocks, 30.0
    )
    return tl, assets


def test_with_enough_footage_no_clip_is_shown_more_than_twice() -> None:
    tl, _assets = _rich_plan(12)
    counts = Counter(s.asset_id for s in tl.segments)
    assert max(counts.values()) <= 2 and len(counts) >= 11
    # Thin footage: a clip may come back more often, up to the hard limit.
    tl, _assets = _rich_plan(6)
    counts = Counter(s.asset_id for s in tl.segments)
    assert 3 <= max(counts.values()) <= bp.SHOTS_PER_CLIP


def test_shots_follow_the_shoot_and_the_reel_ends_on_its_last_footage() -> None:
    tl, assets = _rich_plan(12)
    when = {a.asset_id: a.metadata_tags["creation_time"] for a in assets}
    times = [when[s.asset_id] for s in tl.segments]
    jumps = sum(1 for a, b in pairwise(times) if b < a)
    assert jumps <= max(1, len(times) // 4)
    assert times[0] == min(times)
    assert times[-1] == max(times)  # the closing shot comes from the end of the shoot
    assert tl.slots[-1].kind == "last" and tl.segments[-1].speed_ramp == []


Footage = tuple[list[MediaAsset], list[SceneSegment], list[AudioAnalysis], list[CandidateMoment]]


def _hit_footage(
    clips: int, hit_at: float, fps: float = 30.0, scene: tuple[float, float] = (4.0, 14.0),
    duration: float = 20.0, first_hit_at: float | None = None,
) -> Footage:  # fmt: skip
    """Every clip has one clean hit at ``hit_at`` (the first clip may have its own)."""
    assets, scenes, audio, cands = [], [], [], []
    for i in range(clips):
        aid = f"clip_{i:02d}"
        assets.append(_asset(aid, fps, duration))
        sc = _scene(aid, 0, *scene)
        scenes.append(sc)
        at = first_hit_at if i == 0 and first_hit_at is not None else hit_at
        audio.append(_audio(aid, [(at, 0.9, -3.0)]))
        cands.append(_cand(sc, 0.5 + 0.02 * i))
    return assets, scenes, audio, cands


def _tempo_music(
    bpm: float, silent_lead_in: bool = False
) -> tuple[BeatGrid, list[MusicSection], list[DropPoint], list[GridBlock]]:
    """A 400 s track with its drop on beat 64; the 16 beats before it may carry no beat."""
    period = 60.0 / bpm
    drop_sec = round(0.05 + 64 * period, 4)
    sections = [
        MusicSection(0.05, drop_sec, -20.0, 0.1, "breakdown"),
        MusicSection(drop_sec, 400.0, -9.0, 0.9, "drop", 11.0),
    ]
    blocks = [
        GridBlock(
            round(0.05 + k * 16 * period, 4),
            round(0.05 + (k + 1) * 16 * period, 4),
            3.0,
            0.02 if silent_lead_in and k == 3 else 0.8,
        )
        for k in range(40)
    ]
    grid = BeatGrid(bpm, period, 0.05, 0.05, 0.9, 400.0)
    return grid, sections, [DropPoint(drop_sec, 64, 11.0)], blocks


def _tempo_plan(bpm: float, target: float, footage: Footage, **kw: object) -> bp.BeatTimeline:
    assets, scenes, audio, cands = footage
    grid, sections, drops, blocks = _tempo_music(bpm, bool(kw.pop("silent_lead_in", False)))
    return bp.plan_beat_timeline(
        cands, [], assets, scenes, audio, grid, sections, drops, blocks, target, **kw  # type: ignore[arg-type]
    )


def _loud(tl: bp.BeatTimeline) -> list[int]:
    return [i for i, s in enumerate(tl.segments) if not s.mute_audio]


def test_a_hit_that_cannot_sit_on_a_beat_is_not_played_loud() -> None:
    # A hit 0.2 s after the scene starts has no room for the wind-up, so it cannot be pinned.
    for bpm in (93.7, 128.0):
        tl = _tempo_plan(bpm, 30.0, _hit_footage(12, 4.2, first_hit_at=9.0))
        assert len(tl.hit_times) >= 1  # the first clip's hit can be pinned
        assert len(_loud(tl)) == len(tl.hit_times)  # nothing else keeps the hit level
    kept = _tempo_plan(128.0, 30.0, _hit_footage(12, 4.2, first_hit_at=9.0), keep_ambience=True)
    levels = sorted({s.audio_gain_db for s in kept.segments})
    assert levels[0] == pytest.approx(-18.0) and len(kept.hit_times) >= 1
    assert sum(1 for s in kept.segments if s.audio_gain_db > -18.0) == len(kept.hit_times)


@pytest.mark.parametrize("bpm", [70.0, 74.0, 80.0, 84.0, 128.0, 156.0])
def test_pinned_hits_sit_on_whole_beats_at_every_tempo(bpm: float) -> None:
    tl = _tempo_plan(bpm, 30.0, _hit_footage(16, 9.0))
    period = 60.0 / bpm
    assert tl.hit_times
    for at in tl.hit_times:
        assert abs(at / period - round(at / period)) < 1e-3  # never a half beat
    assert len(_loud(tl)) == len(tl.hit_times)


@pytest.mark.parametrize(
    ("bpm", "target", "beats"),
    [(120.0, 30.0, 60.0), (110.0, 30.0, 52.0), (128.0, 27.0, 56.0), (128.0, 15.0, 32.0),
     (130.0, 15.0, 32.0), (128.0, 30.0, 64.0)],
)  # fmt: skip
def test_drop_is_kept_when_the_bars_before_it_carry_no_beat(
    bpm: float, target: float, beats: float
) -> None:
    # The lead-in of a drop is usually a breakdown: it must not cost the reel its drop.
    tl = _tempo_plan(bpm, target, _hit_footage(12, 9.0), silent_lead_in=True)
    assert tl.total_beats == beats
    assert tl.drop_synced and tl.drop_track_sec == pytest.approx(0.05 + 64 * 60.0 / bpm, abs=1e-3)


def test_beat_check_counts_from_the_drop_but_still_refuses_an_off_grid_lead_in() -> None:
    quiet_then_beat = [GridBlock(0.0, 8.0, 0.0, 0.02), GridBlock(8.0, 40.0, 2.0, 0.9)]
    assert not bp.blocks_carry_beat(quiet_then_beat, 0.0, 24.0)  # a third of it has no beat
    assert bp.blocks_carry_beat(quiet_then_beat, 0.0, 24.0, judge_from=8.0)
    off_then_beat = [GridBlock(0.0, 8.0, 60.0, 0.9), GridBlock(8.0, 40.0, 2.0, 0.9)]
    assert not bp.blocks_carry_beat(off_then_beat, 0.0, 24.0, judge_from=8.0)


def test_a_beat_that_wanders_across_the_reel_is_refused() -> None:
    # Every block is inside the per-block limit, but together they drift further than
    # quality control accepts on the finished reel.
    steady = [GridBlock(k * 8.0, (k + 1) * 8.0, err, 0.9) for k, err in enumerate((9.0, 4.0, -9.0))]
    assert bp.blocks_carry_beat(steady, 0.0, 24.0)
    drifting = [
        GridBlock(k * 8.0, (k + 1) * 8.0, err, 0.9) for k, err in enumerate((14.0, 7.0, -21.0))
    ]
    assert all(abs(b.phase_err_ms) <= bp.MAX_BLOCK_PHASE_MS for b in drifting)
    assert not bp.blocks_carry_beat(drifting, 0.0, 24.0)
    assert bp.blocks_carry_beat(drifting, 0.0, 16.0)  # the drifting part is outside the reel
    from engine.quality_control.beat_sync_check import MAX_SPREAD_MS

    assert bp.MAX_BLOCK_SPREAD_MS < MAX_SPREAD_MS  # the planner is the stricter of the two


def test_hits_muted_for_speech_are_not_listed_as_pinned() -> None:
    plain, _ = _plan(30.0)
    assert len(plain.hit_times) >= 3
    shout = {f"clip_{i:02d}": [(8.8, 9.15)] for i in range(12)}  # a call as the ball is struck
    tl, _ = _plan(30.0, speech=shout)
    assert all(s.mute_audio for s in tl.segments)
    assert tl.hit_times == []


def test_fast_tracks_and_short_reels_are_judged_by_their_own_layout() -> None:
    # Above 160 BPM a shot is at least four beats, so a 15 s reel has five slots, not six.
    footage = _hit_footage(20, 9.0)
    for bpm, target, pace in ((174.0, 15.0, -1), (166.0, 15.0, -1), (174.0, 12.0, 0)):
        tl = _tempo_plan(bpm, target, footage, pace=pace)
        assert len(tl.segments) == len(tl.slots) >= 4
    with pytest.raises(bp.BeatPlanRefused) as err:
        _tempo_plan(62.0, 15.0, footage)  # three bars: too short a reel, not too short a track
    assert "four bars" in str(err.value) and "track" not in str(err.value)
    with pytest.raises(bp.BeatPlanRefused) as err:
        _plan(clips=2)
    assert "too few different clips" in str(err.value)


def test_record_button_moments_are_never_pinned_and_long_clips_keep_clear_of_them() -> None:
    # Hits in the first half second or the last 0.7 s of a file are handling noise.
    for hit_at in (19.5, 0.3):
        tl = _tempo_plan(128.0, 30.0, _hit_footage(16, hit_at, scene=(0.0, 20.0)))
        assert tl.hit_times == [] and _loud(tl) == []
        assert min(s.source_in for s in tl.segments) >= bp.CLIP_HEAD_CLEAR_SEC - 1e-3
        assert max(s.source_out for s in tl.segments) <= 20.0 - bp.CLIP_TAIL_CLEAR_SEC + 1e-3
    # A real hit well inside the clip is still pinned.
    tl = _tempo_plan(128.0, 30.0, _hit_footage(16, 9.0, scene=(0.0, 20.0)))
    assert len(tl.hit_times) >= 6
    # Short clips cannot spare their edges, but a hit at the very end is still left alone.
    short = _hit_footage(16, 5.5, scene=(0.0, 6.0), duration=6.0)
    tl = _tempo_plan(128.0, 30.0, short)
    assert tl.total_beats == 64.0 and tl.hit_times == [] and _loud(tl) == []


def test_a_second_reel_does_not_replay_the_first_reels_hits() -> None:
    assets, scenes, audio, cands = _footage(12, 30.0)
    sections, drops, blocks = _music()
    first = bp.plan_beat_timeline(
        cands, [], assets, scenes, audio, _grid(), sections, drops, blocks, 15.0, pace=1
    )
    taken = [(s.asset_id, s.source_in, s.source_out) for s in first.segments]
    assert any(b - a < 1.0 for _aid, a, b in taken)  # short hit shots: half of one is 0.47 s
    second = bp.plan_beat_timeline(
        cands, [], assets, scenes, audio, _grid(), sections, drops, blocks, 30.0, blocked=taken
    )
    for seg in second.segments:
        shared = bp._covered(taken, seg.asset_id, seg.source_in, seg.source_out)
        assert shared <= 0.2 * (seg.source_out - seg.source_in) + 1e-6
        for aid, a, b in taken:  # no hit the first reel showed is shown again
            if aid == seg.asset_id and a <= 9.0 <= b:
                assert not seg.source_in <= 9.0 <= seg.source_out


def test_covered_counts_overlapping_ranges_once() -> None:
    ranges = [("a", 1.0, 3.0), ("a", 2.0, 4.0), ("b", 0.0, 9.0), ("a", 6.0, 7.0)]
    assert bp._covered(ranges, "a", 0.0, 10.0) == pytest.approx(4.0)
    assert bp._covered(ranges, "a", 2.5, 6.5) == pytest.approx(2.0)
    assert bp._covered(ranges, "c", 0.0, 10.0) == 0.0


def _under_other_ids(footage: Footage, ids: dict[str, str]) -> Footage:
    """The same footage as another project sees it: other asset ids, no recording times."""

    def swap(text: str) -> str:
        for n, old in enumerate(ids):
            text = text.replace(old, f"<<{n}>>")
        for n, new in enumerate(ids.values()):
            text = text.replace(f"<<{n}>>", new)
        return text

    assets, scenes, audio, cands = footage
    back = {new: old for old, new in ids.items()}
    renamed = [type(a).model_validate_json(swap(a.model_dump_json())) for a in assets]
    renamed = [
        a.model_copy(update={"filename": f"IMG_{back[a.asset_id][-2:]}.mp4", "metadata_tags": {}})
        for a in renamed
    ]
    return (
        renamed,
        [type(s).model_validate_json(swap(s.model_dump_json())) for s in scenes],
        [type(a).model_validate_json(swap(a.model_dump_json())) for a in audio],
        [type(c).model_validate_json(swap(c.model_dump_json())) for c in cands],
    )


def test_footage_without_recording_times_is_cut_the_same_whatever_its_ids_are() -> None:
    base = _footage(10)
    names = [a.asset_id for a in base[0]]
    orders = []
    for other in (names, names[::-1], names[3:] + names[:3]):
        footage = _under_other_ids(base, dict(zip(names, other, strict=True)))
        plan = _tempo_plan(128.0, 30.0, footage)
        file_of = {a.asset_id: a.filename for a in footage[0]}
        orders.append([(file_of[s.asset_id], s.source_in) for s in plan.segments])
    # Asset ids are random per project: the cut must not depend on them.
    assert orders[0] == orders[1] == orders[2]
    first_seen = list(dict.fromkeys(name for name, _at in orders[0]))
    assert first_seen[:3] == sorted(first_seen)[:3]  # the reel opens on the first files shot
