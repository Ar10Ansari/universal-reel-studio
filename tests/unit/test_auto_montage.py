"""The automatic montage pins loud impacts to beats and lands the best one on the drop."""

from __future__ import annotations

import pytest

from app.models.media import MediaAsset, MediaType
from engine.audio_intelligence.impacts import ImpactEvent
from engine.music_intelligence.tempo import BeatGrid, MusicSection
from engine.reel_planner.auto_montage import build_auto_montage, clip_names, collect_moments
from engine.reel_planner.shotlist import compile_shot_list, resolve_clip

PERIOD = 60.0 / 128.0


def _asset(asset_id: str, fps: float) -> MediaAsset:
    return MediaAsset(
        asset_id=asset_id,
        project_id="p",
        source_path=f"C:/footage/{asset_id}.mp4",
        filename=f"{asset_id}.mp4",
        sha256_prefix="aa",
        file_size_bytes=5,
        media_type=MediaType.VIDEO,
        duration_sec=20.0,
        width=2160,
        height=3840,
        fps=fps,
        has_audio=True,
    )


def _hit(time_sec: float, peak_db: float = 1.0, sharpness: float = 0.9) -> ImpactEvent:
    return ImpactEvent(time_sec=time_sec, strength=1.0, peak_db=peak_db, sharpness=sharpness)


def _fixture() -> tuple[
    list[MediaAsset], dict[str, list[ImpactEvent]], BeatGrid, list[MusicSection]
]:
    assets = [_asset("clip_a", 60.0), _asset("clip_b", 30.0)]
    impacts = {
        "clip_a": [_hit(5.0, 2.5, 0.95), _hit(10.0), _hit(15.0), _hit(17.0, -15.0)],
        "clip_b": [_hit(6.0), _hit(12.0), _hit(0.2, 3.0), _hit(9.0, 1.0, 0.3)],
    }
    grid = BeatGrid(128.0, PERIOD, 0.0, 0.0, 0.9, 200.0)
    sections = [
        MusicSection(0.0, 30.0, -20.0, 0.1, "intro"),
        MusicSection(30.0, 120.0, -9.0, 0.9, "drop", 11.0),
    ]
    return assets, impacts, grid, sections


def test_quiet_dull_or_edge_impacts_are_not_used() -> None:
    assets, impacts, _, _ = _fixture()
    moments = collect_moments(assets, impacts, PERIOD)
    times = sorted((m.asset.asset_id, m.time_sec) for m in moments)
    assert ("clip_a", 17.0) not in times  # too quiet
    assert ("clip_b", 9.0) not in times  # not sharp
    assert ("clip_b", 0.2) not in times  # no room for a lead-in
    assert moments[0].time_sec == 5.0  # loudest and sharpest first


def test_best_impact_lands_exactly_on_the_drop() -> None:
    assets, impacts, grid, sections = _fixture()
    shot_list = build_auto_montage(assets, impacts, "track.mp3", grid, sections, target_beats=24)
    assert shot_list.music.start_beat == 64 - 8  # eight beats of lead-in before the drop
    hero_index = next(i for i, s in enumerate(shot_list.shots) if s.note.startswith("hero"))
    beats_before = sum(s.beats for s in shot_list.shots[:hero_index])
    hero = shot_list.shots[hero_index]
    assert beats_before + hero.anchor_beat == pytest.approx(8.0)
    assert hero.anchor == 5.0
    assert hero.speed == [(4.0, 0.5), (2.0, 1.0)]  # 60 fps source: slow-motion run-up


def test_montage_compiles_and_only_slows_high_frame_rate_clips() -> None:
    assets, impacts, grid, sections = _fixture()
    shot_list = build_auto_montage(assets, impacts, "track.mp3", grid, sections, target_beats=24)
    plan = compile_shot_list(shot_list, assets)
    assert len(plan.timeline_segments) == len(shot_list.shots)
    for shot in shot_list.shots:
        if shot.clip == "clip_b":
            assert shot.speed == 1.0  # 30 fps footage is never slowed (it would stutter)


def test_no_impacts_is_an_error() -> None:
    assets, _, grid, sections = _fixture()
    with pytest.raises(ValueError, match="No usable impacts"):
        build_auto_montage(assets, {}, "track.mp3", grid, sections)


def test_shot_lists_use_readable_clip_names_that_resolve_back() -> None:
    a = _asset("asset_1", 60.0).model_copy(update={"filename": "CLIP_0102.MOV.mp4"})
    b = _asset("asset_2", 60.0).model_copy(update={"filename": "CLIP_0103.mov"})
    c = _asset("asset_3", 60.0).model_copy(update={"filename": "CLIP_0103.mp4"})
    # A stem shared by two files would be ambiguous, so those fall back to the asset id.
    assert clip_names([a, b, c]) == {
        "asset_1": "CLIP_0102",
        "asset_2": "asset_2",
        "asset_3": "asset_3",
    }
    for asset_id, name in clip_names([a, b]).items():
        assert resolve_clip(name, [a, b]).asset_id == asset_id
