"""The FCPXML timeline: exact frames, speed changes and music."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import pytest

from app.models.common import PlatformTarget
from app.models.media import MediaAsset, MediaType
from app.models.motion import VelocityKey, velocity_offset
from app.models.plan import EditDecisionPlan, SoundDesignSpec, TimelineSegmentPlan
from engine.rendering.resolve_export import export_plan_fcpxml


def _sec(text: str) -> float:
    return float(Fraction(text.removesuffix("s")))


def test_export_keeps_frames_speed_changes_and_music(tmp_path: Path) -> None:
    clip = tmp_path / "a.mp4"
    song = tmp_path / "song.wav"
    clip.write_bytes(b"x")
    song.write_bytes(b"x")
    asset = MediaAsset(
        asset_id="asset_a", project_id="p", filename="a.mp4", source_path=str(clip),
        sha256_prefix="0" * 16, media_type=MediaType.VIDEO, file_size_bytes=1,
        duration_sec=20.0, width=1080, height=1920, fps=60.0, has_audio=True,
    )  # fmt: skip
    keys = [VelocityKey(t=0.4, speed=1.6), VelocityKey(t=0.6, speed=0.5)]
    shots = [
        TimelineSegmentPlan(
            asset_id="asset_a", source_in=2.0, source_out=2.46875, mute_audio=True,
            rationale="plain",
        ),
        TimelineSegmentPlan(
            asset_id="asset_a", source_in=5.0, source_out=5.0 + velocity_offset(keys, 1.40625),
            velocity=keys, rationale="ramped",
        ),
    ]  # fmt: skip
    plan = EditDecisionPlan(
        reel_id="r", project_id="p", title="t", target_duration_sec=1.875, genre="sports",
        style_preset="s", hook_rationale="none", timeline_segments=shots,
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        sound_design=SoundDesignSpec(
            music_output_mode="licensed_music_mix", music_license_verified=True,
            music_track_path=str(song), music_start_sec=12.5,
        ),
    )  # fmt: skip
    root = ET.parse(export_plan_fcpxml(plan, [asset], tmp_path / "t.fcpxml")).getroot()  # noqa: S314
    spine = root.find(".//spine")
    assert spine is not None
    first, second = spine.findall("asset-clip")
    frames = [_sec(c.get(k, "")) * 30 for c in (first, second) for k in ("offset", "duration")]
    assert frames == pytest.approx([0, 14, 14, 42], abs=1e-6)  # whole frames, no gap between shots
    assert first.find("adjust-volume").get("amount") == "-96dB"  # type: ignore[union-attr]
    points = second.findall("timeMap/timept")
    assert _sec(points[0].get("value", "")) == pytest.approx(5.0, abs=1e-4)
    assert _sec(points[-1].get("time", "")) == pytest.approx(1.40625, abs=1e-3)
    assert _sec(points[-1].get("value", "")) == pytest.approx(shots[1].source_out, abs=1e-3)
    music = first.find("asset-clip")
    assert music is not None
    assert (music.get("lane"), _sec(music.get("start", ""))) == ("-1", 12.5)
