"""Speed-ramp timing helper on the plan model, and the stored beat lock."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from pydantic import ValidationError

from app.models.common import PlatformTarget
from app.models.media import AcousticEvent, AudioAnalysis, AudioWord, TranscriptSegment
from app.models.plan import (
    BeatLock,
    EditDecisionPlan,
    SpeedRampPoint,
    TimelineSegmentPlan,
    speed_pieces,
)
from engine.audio_intelligence.sound_design import _compute_dialogue_duck_windows
from engine.creative_director.director import _map_captions_to_timeline
from engine.rendering.assemble import _planned_duration
from engine.rendering.segments import build_speed_pieces

SPEEDS = (0.1, 0.25, 0.4, 0.5, 0.8, 1.0, 1.5, 2.0, 4.0)


def _seg(**kw: object) -> TimelineSegmentPlan:
    base: dict[str, object] = {
        "asset_id": "a1",
        "source_in": 2.0,
        "source_out": 4.0,
        "rationale": "test clip",
    }
    base.update(kw)
    return TimelineSegmentPlan.model_validate(base)


def _plan(segments: list[TimelineSegmentPlan], **kw: object) -> EditDecisionPlan:
    base: dict[str, object] = {
        "reel_id": "r",
        "project_id": "p",
        "title": "t",
        "platform_targets": [PlatformTarget.INSTAGRAM_REELS],
        "target_duration_sec": 10.0,
        "genre": "sports",
        "style_preset": "s",
        "hook_rationale": "why",
        "timeline_segments": segments,
    }
    base.update(kw)
    return EditDecisionPlan.model_validate(base)


def _uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(rng.uniform(low, high))


def _pick(rng: np.random.Generator, options: Sequence[float]) -> float:
    return float(options[int(rng.integers(len(options)))])


def _random_ramp_point(rng: np.random.Generator, src_in: float, src_out: float) -> float:
    """A ramp position from every corner case: before, on and just off the edges, inside, after."""
    kind = int(rng.integers(8))
    if kind == 0:
        return max(0.0, src_in - _uniform(rng, 0.0, 3.0))  # before the shot: sets the start speed
    if kind == 1:
        return src_in  # exactly on the in point: also sets the start speed
    if kind == 2:
        return src_out  # exactly on the out point: ignored
    if kind == 3:
        return src_in + _uniform(rng, 0.0, 0.0009)  # leaves a first piece under 1 ms
    if kind == 4:
        return max(0.0, src_out - _uniform(rng, 0.0, 0.0009))  # leaves a last piece under 1 ms
    if kind == 5:
        return src_out + _uniform(rng, 0.0, 3.0)  # after the shot: ignored
    return _uniform(rng, src_in, src_out)  # inside


def _random_ramped_segment(rng: np.random.Generator) -> TimelineSegmentPlan:
    src_in = _pick(rng, [0.0, round(_uniform(rng, 0.0, 30.0), 3), _uniform(rng, 0.0, 30.0)])
    src_out = src_in + _pick(rng, [0.05, 0.5, 1.0, _uniform(rng, 0.002, 8.0)])
    points = [_random_ramp_point(rng, src_in, src_out) for _ in range(int(rng.integers(1, 6)))]
    if rng.random() < 0.2:
        points.append(points[0])  # two points on the same moment
    return _seg(
        source_in=src_in,
        source_out=src_out,
        speed=_pick(rng, SPEEDS),
        speed_ramp=[SpeedRampPoint(source_sec=t, speed=_pick(rng, SPEEDS)) for t in points],
        freeze_at_end_sec=_pick(rng, [0.0, 0.0, 0.5, _uniform(rng, 0.0, 3.0), 3.0]),
    )


def _reference_pieces(
    segment: TimelineSegmentPlan, source_in: float, source_out: float
) -> list[tuple[float, float, float]]:
    """The renderer's original splitting rules, kept here word for word as the reference."""
    points = sorted(
        (p for p in segment.speed_ramp if source_in < p.source_sec < source_out),
        key=lambda p: p.source_sec,
    )
    current = segment.speed
    for p in sorted(segment.speed_ramp, key=lambda q: q.source_sec):
        if p.source_sec <= source_in:
            current = p.speed
    pieces: list[tuple[float, float, float]] = []
    cursor = source_in
    for p in points:
        if p.source_sec - cursor >= 1e-3:
            pieces.append((cursor - source_in, p.source_sec - source_in, current))
        cursor, current = p.source_sec, p.speed
    if source_out - cursor >= 1e-3:
        pieces.append((cursor - source_in, source_out - source_in, current))
    return pieces


def test_ramped_duration_is_exactly_the_renderers() -> None:
    rng = np.random.default_rng(20261224)
    ramped = 0
    for _ in range(3000):
        seg = _random_ramped_segment(rng)
        assert seg.output_duration_sec == _planned_duration(seg)
        reference = _reference_pieces(seg, seg.source_in, seg.source_out)
        assert seg.output_duration_sec == (
            sum((end - start) / speed for start, end, speed in reference) + seg.freeze_at_end_sec
        )
        ramped += len(reference) > 1
    assert ramped > 500  # the generator really produces multi-piece shots


def test_speed_pieces_keep_the_renderers_rules_on_any_range() -> None:
    rng = np.random.default_rng(7)
    for _ in range(2000):
        seg = _random_ramped_segment(rng)
        # The renderer also asks for handle-extended ranges around the shot.
        lo = max(0.0, seg.source_in - _pick(rng, [0.0, _uniform(rng, 0.0, 1.0)]))
        hi = seg.source_out + _pick(rng, [0.0, _uniform(rng, 0.0, 1.0)])
        absolute = speed_pieces(seg, lo, hi)
        relative = [(start - lo, end - lo, speed) for start, end, speed in absolute]
        assert relative == _reference_pieces(seg, lo, hi)
        built = build_speed_pieces(seg, lo, hi)
        assert [(p.rel_start, p.rel_end, p.speed) for p in built] == relative
        assert all(end - start >= 1e-3 for start, end, _ in absolute)
    seg = _seg(speed=2.0, speed_ramp=[{"source_sec": 3.0, "speed": 0.5}])
    assert speed_pieces(seg) == [(2.0, 3.0, 2.0), (3.0, 4.0, 0.5)]  # defaults: the shot's own range


def test_ramp_points_before_and_on_the_edges() -> None:
    before = _seg(speed=1.0, speed_ramp=[{"source_sec": 0.5, "speed": 0.5}])
    assert speed_pieces(before) == [(2.0, 4.0, 0.5)]
    assert before.output_duration_sec == 4.0
    on_in = _seg(speed=1.0, speed_ramp=[{"source_sec": 2.0, "speed": 2.0}])
    assert speed_pieces(on_in) == [(2.0, 4.0, 2.0)]
    on_out = _seg(speed=1.0, speed_ramp=[{"source_sec": 4.0, "speed": 0.25}], freeze_at_end_sec=1.5)
    assert speed_pieces(on_out) == [(2.0, 4.0, 1.0)]
    assert on_out.output_duration_sec == 3.5
    sliver = _seg(speed=1.0, speed_ramp=[{"source_sec": 2.0004, "speed": 0.5}])
    assert speed_pieces(sliver) == [(2.0004, 4.0, 0.5)]  # the 0.4 ms first piece is dropped
    assert sliver.output_duration_sec == _planned_duration(sliver)


def test_no_ramp_values_are_the_same_floats_as_before() -> None:
    rng = np.random.default_rng(11)
    for _ in range(3000):
        src_in = _uniform(rng, 0.0, 40.0)
        src_out = src_in + _pick(rng, [_uniform(rng, 0.0002, 0.002), _uniform(rng, 0.002, 9.0)])
        speed = _pick(rng, [*SPEEDS, _uniform(rng, 0.1, 4.0)])
        freeze = _pick(rng, [0.0, _uniform(rng, 0.0, 3.0)])
        seg = _seg(source_in=src_in, source_out=src_out, speed=speed, freeze_at_end_sec=freeze)
        assert seg.output_duration_sec == ((src_out - src_in) / speed) + freeze
        for t in (src_in, src_out, _uniform(rng, src_in, src_out)):
            assert seg.source_to_output(t) == (t - src_in) / speed
        if src_out - src_in >= 1e-3:
            assert seg.output_duration_sec == _planned_duration(seg)


def test_source_to_output_across_a_slow_down() -> None:
    seg = _seg(
        speed=1.0, speed_ramp=[SpeedRampPoint(source_sec=3.0, speed=0.5)], freeze_at_end_sec=0.5
    )
    shown = [seg.source_to_output(t) for t in (2.0, 2.5, 3.0, 3.25, 3.5, 4.0)]
    assert shown == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    assert seg.source_to_output(0.3) == 0.0  # before the shot: clamped to its start
    assert seg.source_to_output(9.0) == 3.0  # after the shot: where the freeze begins
    assert seg.output_duration_sec == 3.5


def test_source_to_output_is_monotonic_and_ends_where_the_freeze_begins() -> None:
    rng = np.random.default_rng(3)
    for _ in range(1500):
        seg = _random_ramped_segment(rng)
        pieces = _reference_pieces(seg, seg.source_in, seg.source_out)
        moving = sum((end - start) / speed for start, end, speed in pieces)
        edges = [seg.source_in + rel for start, end, _ in pieces for rel in (start, end)]
        inside = [_uniform(rng, seg.source_in - 0.5, seg.source_out + 0.5) for _ in range(12)]
        times = sorted([seg.source_in, seg.source_out, *edges, *inside])
        shown = [seg.source_to_output(t) for t in times]
        assert seg.source_to_output(seg.source_in) == 0.0
        assert seg.source_to_output(seg.source_out) == moving
        assert seg.output_duration_sec == moving + seg.freeze_at_end_sec
        assert shown == sorted(shown) and shown[0] == 0.0 and shown[-1] == moving


def _speech_audio() -> dict[str, AudioAnalysis]:
    """A phrase without word timings inside shot one, and a four-word phrase inside shot two."""
    words = [
        AudioWord(word=w, start_sec=10.2 + 0.4 * i, end_sec=10.6 + 0.4 * i)
        for i, w in enumerate(["straight", "over", "the", "bowler"])
    ]
    audio = AudioAnalysis(
        asset_id="a1",
        transcript_segments=[
            TranscriptSegment(start_sec=2.2, end_sec=3.8, text="Watch this final corner"),
            TranscriptSegment(
                start_sec=10.2, end_sec=11.8, text="straight over the bowler", words=words
            ),
        ],
        acoustic_events=[
            AcousticEvent(event_type="speech", start_sec=10.2, end_sec=11.8, confidence=0.9)
        ],
    )
    return {"a1": audio}


def _two_shots(ramped: bool) -> list[TimelineSegmentPlan]:
    first = [{"source_sec": 3.0, "speed": 0.5}] if ramped else []
    second = [{"source_sec": 11.0, "speed": 1.0}] if ramped else []
    return [
        _seg(source_in=2.0, source_out=4.0, speed=1.0, speed_ramp=first),
        _seg(source_in=10.0, source_out=12.0, speed=0.5, speed_ramp=second),
    ]


def test_captions_and_duck_windows_without_a_ramp_are_unchanged() -> None:
    audio = _speech_audio()
    word_in = audio["a1"].transcript_segments[1].words[0].start_sec
    word_out = audio["a1"].transcript_segments[1].words[-1].end_sec
    cues = _map_captions_to_timeline(_two_shots(ramped=False), audio)
    # The old in-shot formula, written out: cursor + (t - source_in) / speed.
    assert [(c.start_sec, c.end_sec, c.text) for c in cues] == [
        (round(0.0 + ((2.2 - 2.0) / 1.0), 3), round(0.0 + ((3.8 - 2.0) / 1.0), 3),
         "Watch this final corner"),
        (round(2.0 + ((word_in - 10.0) / 0.5), 3), round(2.0 + ((word_out - 10.0) / 0.5), 3),
         "straight over the bowler"),
    ]  # fmt: skip
    windows = _compute_dialogue_duck_windows(_two_shots(ramped=False), audio)
    first = (round(0.0 + ((2.2 - 2.0) / 1.0) - 0.12, 3), round(0.0 + ((3.8 - 2.0) / 1.0) + 0.12, 3))
    second = (
        round(2.0 + ((10.2 - 10.0) / 0.5) - 0.12, 3),
        round(2.0 + ((11.8 - 10.0) / 0.5) + 0.12, 3),
    )
    assert windows == [first, second]


def test_captions_and_duck_windows_follow_a_ramp() -> None:
    audio = _speech_audio()
    shots = _two_shots(ramped=True)
    assert [s.output_duration_sec for s in shots] == [3.0, 3.0]
    cues = _map_captions_to_timeline(shots, audio)
    # Shot one slows to half speed at 3.0 s, so the phrase ending at 3.8 s ends 0.8 s later.
    cue_times = [t for c in cues for t in (c.start_sec, c.end_sec)]
    assert cue_times == pytest.approx([0.2, 2.6, 3.4, 5.8])
    windows = _compute_dialogue_duck_windows(shots, audio)
    assert [t for window in windows for t in window] == pytest.approx([0.08, 2.72, 3.28, 5.92])


def test_beat_lock_round_trips_through_json() -> None:
    lock = BeatLock(
        bpm=128.0,
        beat_period_sec=60.0 / 128.0,
        total_beats=64.0,
        hero_index=3,
        hero_time_sec=3.75,
        drop_track_sec=41.25,
        drop_synced=True,
        music_candidate_id="track_07",
    )
    plan = _plan([_seg()], beat_lock=lock)
    assert plan.beat_locked
    restored = EditDecisionPlan.model_validate_json(plan.model_dump_json())
    assert restored == plan
    assert restored.beat_lock == lock and restored.beat_locked
    assert "beat_locked" not in plan.model_dump()  # a plain property, never stored


def test_old_plan_json_without_the_key_still_loads() -> None:
    old = _plan([_seg()]).model_dump(mode="json")
    assert old.pop("beat_lock") is None
    plan = EditDecisionPlan.model_validate(old)
    assert plan.beat_lock is None and not plan.beat_locked
    minimal = BeatLock(bpm=96.0, beat_period_sec=0.625, total_beats=32.0)
    assert minimal.hero_index is None and minimal.hero_time_sec is None
    assert minimal.drop_track_sec is None and minimal.music_candidate_id is None
    assert minimal.drop_synced is False


@pytest.mark.parametrize("field", ["bpm", "beat_period_sec", "total_beats"])
def test_beat_lock_rejects_non_positive_numbers(field: str) -> None:
    values = {"bpm": 120.0, "beat_period_sec": 0.5, "total_beats": 48.0, field: 0.0}
    with pytest.raises(ValidationError):
        BeatLock.model_validate(values)
