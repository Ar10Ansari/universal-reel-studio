"""Velocity curves and the plan fields of the motion engine."""

from __future__ import annotations

import itertools
import random

import pytest
from pydantic import ValidationError

from app.models.motion import (
    CameraKey,
    MotionTrack,
    VelocityKey,
    velocity_offset,
    velocity_speed,
    velocity_time,
)
from app.models.plan import TimelineSegmentPlan, speed_pieces


def _shot(keys: list[VelocityKey], duration: float, source_in: float = 3.0) -> TimelineSegmentPlan:
    return TimelineSegmentPlan(
        asset_id="a",
        source_in=source_in,
        source_out=source_in + velocity_offset(keys, duration),
        velocity=keys,
        rationale="test shot",
    )


def test_velocity_curve_lengths_are_exact_for_any_curve() -> None:
    rng = random.Random(7)  # noqa: S311
    for _ in range(300):
        times = sorted(rng.uniform(0.0, 2.0) for _ in range(rng.randint(1, 6)))
        keys = [VelocityKey(t=t, speed=rng.uniform(0.2, 4.0)) for t in times]
        duration = rng.uniform(0.4, 3.0)
        shot = _shot(keys, duration)
        assert shot.output_duration_sec == pytest.approx(duration, abs=1e-6)
        pieces = speed_pieces(shot)
        assert sum((b - a) / v for a, b, v in pieces) == pytest.approx(duration, abs=1e-5)
        assert pieces[0][0] == pytest.approx(shot.source_in)
        assert pieces[-1][1] == pytest.approx(shot.source_out)
        for left, right in itertools.pairwise(pieces):
            assert left[1] == pytest.approx(right[0], abs=1e-9)
        at = rng.uniform(0.0, duration)
        moment = shot.source_in + velocity_offset(keys, at)
        assert shot.source_to_output(moment) == pytest.approx(at, abs=1e-6)


def test_velocity_offset_is_the_integral_of_the_speed() -> None:
    keys = [VelocityKey(t=t, speed=v) for t, v in ((0.2, 1.6), (0.5, 0.5), (1.1, 1.0))]
    n = 20000
    numeric = sum(velocity_speed(keys, (i + 0.5) * 1.6 / n) for i in range(n)) * 1.6 / n
    assert velocity_offset(keys, 1.6) == pytest.approx(numeric, abs=1e-6)
    assert velocity_time(keys, velocity_offset(keys, 0.77), 1.6) == pytest.approx(0.77, abs=1e-9)


def test_speed_never_jumps_inside_a_velocity_shot() -> None:
    keys = [VelocityKey(t=0.4, speed=1.8), VelocityKey(t=0.6, speed=0.5)]
    speeds = [velocity_speed(keys, i / 1000.0) for i in range(1000)]
    assert max(abs(b - a) for a, b in itertools.pairwise(speeds)) < 0.02


def test_a_plain_shot_does_not_use_the_motion_renderer() -> None:
    plain = TimelineSegmentPlan(asset_id="a", source_in=1.0, source_out=2.0, rationale="plain")
    assert not plain.uses_motion
    assert plain.model_copy(update={"camera": [CameraKey(t=0.0, zoom=1.2)]}).uses_motion
    assert plain.model_copy(update={"shutter": 0.5}).uses_motion


def test_keys_out_of_order_and_uneven_tracks_are_refused() -> None:
    with pytest.raises(ValidationError):
        TimelineSegmentPlan(
            asset_id="a", source_in=0.0, source_out=1.0, rationale="bad",
            camera=[CameraKey(t=0.5), CameraKey(t=0.5)],
        )  # fmt: skip
    with pytest.raises(ValidationError):
        MotionTrack(asset_id="a", rate=15.0, cx=[0.5, 0.5], cy=[0.5])
