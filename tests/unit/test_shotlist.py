"""Beat-measured shot lists compile to exact source ranges and frame-exact layouts."""

from __future__ import annotations

import pytest

from app.models.media import MediaAsset, MediaType
from engine.reel_planner.shotlist import (
    MusicSpec,
    ShotList,
    ShotSpec,
    compile_shot,
    compile_shot_list,
    resolve_clip,
)
from engine.rendering.assemble import plan_layout

BPM = 128.0
PERIOD = 60.0 / BPM


def _asset(name: str = "CLIP_0001.MOV.mp4", duration: float = 12.0) -> MediaAsset:
    return MediaAsset(
        asset_id=f"asset_{name[:8]}",
        project_id="p",
        source_path=f"C:/footage/{name}",
        filename=name,
        sha256_prefix="abcd",
        file_size_bytes=10,
        media_type=MediaType.VIDEO,
        duration_sec=duration,
        width=2160,
        height=3840,
        fps=60.0,
        has_audio=True,
    )


def test_anchor_lands_on_its_beat_at_constant_speed() -> None:
    shot = ShotSpec(clip="CLIP_0001", anchor=5.0, anchor_beat=2, beats=4)
    seg = compile_shot(shot, _asset(), PERIOD)
    assert seg.source_in == pytest.approx(5.0 - 2 * PERIOD, abs=1e-4)
    assert seg.source_out == pytest.approx(5.0 + 2 * PERIOD, abs=1e-4)


def test_anchor_with_slow_motion_lead_and_ramp_point() -> None:
    shot = ShotSpec(
        clip="CLIP_0001", anchor=6.96, anchor_beat=2, beats=4, speed=[(2, 0.5), (2, 1.0)]
    )
    seg = compile_shot(shot, _asset(), PERIOD)
    # Two beats of 0.5x before the anchor consume one beat of source time.
    assert seg.source_in == pytest.approx(6.96 - PERIOD, abs=1e-4)
    assert seg.speed == 0.5
    assert [round(p.source_sec, 3) for p in seg.speed_ramp] == [6.96]
    assert seg.speed_ramp[0].speed == 1.0
    assert seg.source_out == pytest.approx(6.96 + 2 * PERIOD, abs=1e-4)


def test_shot_outside_the_clip_is_rejected_with_a_useful_message() -> None:
    shot = ShotSpec(clip="CLIP_0001", anchor=0.2, anchor_beat=2, beats=4)
    with pytest.raises(ValueError, match="needs source"):
        compile_shot(shot, _asset(), PERIOD)


def test_exactly_one_of_start_or_anchor_is_required() -> None:
    with pytest.raises(ValueError):
        ShotSpec(clip="CLIP_0001", beats=2)
    with pytest.raises(ValueError):
        ShotSpec(clip="CLIP_0001", beats=2, start=1.0, anchor=2.0)


def test_resolve_clip_by_stem_name_or_id() -> None:
    assets = [_asset("CLIP_0001.MOV.mp4"), _asset("CLIP_0002.MOV.mp4")]
    assert resolve_clip("CLIP_0002", assets).filename == "CLIP_0002.MOV.mp4"
    assert resolve_clip("clip_0001.mov.mp4", assets).filename == "CLIP_0001.MOV.mp4"
    with pytest.raises(ValueError):
        resolve_clip("CLIP_9999", assets)


def test_compiled_cuts_sit_on_the_beat_grid_to_the_frame() -> None:
    assets = [_asset("CLIP_0001.MOV.mp4", 30.0)]
    shots = [
        ShotSpec(clip="CLIP_0001", start=1.0, beats=3),
        ShotSpec(clip="CLIP_0001", start=6.0, beats=2, speed=0.5),
        ShotSpec(clip="CLIP_0001", anchor=12.0, anchor_beat=1, beats=4, speed=[(1, 1.0), (3, 0.5)]),
        ShotSpec(clip="CLIP_0001", start=20.0, beats=5, freeze_beats=2),
    ]
    music = MusicSpec(path="track.mp3", bpm=BPM, first_beat_sec=0.01, start_beat=264)
    plan = compile_shot_list(ShotList(reel_id="r", title="t", music=music, shots=shots), assets)
    layout = plan_layout(plan, {a.asset_id: a for a in assets})
    beats_at_cut = [0, 3, 5, 9]
    for cut_frame, beat in zip(layout.cut_frames, beats_at_cut, strict=True):
        assert cut_frame == round(beat * PERIOD * 30)
    assert layout.total_frames == round(14 * PERIOD * 30)
    assert plan.sound_design.music_start_sec == pytest.approx(0.01 + 264 * PERIOD)
    assert sum(job.frame_count for job in layout.jobs) == layout.total_frames


def test_sound_delay_is_carried_into_the_plan_in_seconds() -> None:
    from engine.reel_planner.shotlist import ShotSpec, compile_shot

    asset = MediaAsset(
        asset_id="far",
        project_id="p",
        source_path="C:/footage/far.mp4",
        filename="far.mp4",
        sha256_prefix="aa",
        file_size_bytes=5,
        media_type=MediaType.VIDEO,
        duration_sec=20.0,
        width=2160,
        height=3840,
        fps=60.0,
        has_audio=True,
    )
    near = compile_shot(ShotSpec(clip="far", anchor=6.0, anchor_beat=1, beats=2), asset, 0.5)
    far = compile_shot(
        ShotSpec(clip="far", anchor=6.0, anchor_beat=1, beats=2, sound_delay_ms=70), asset, 0.5
    )
    assert near.audio_advance_sec == 0.0
    assert far.audio_advance_sec == pytest.approx(0.07)
    # Only the sound moves: the picture's in and out points are identical.
    assert (far.source_in, far.source_out) == (near.source_in, near.source_out)
