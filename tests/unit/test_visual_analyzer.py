"""Unit and synthetic media tests for scene detection and OpenCV visual analysis."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from app.models.media import MediaAsset, MediaType
from engine.media_intelligence.probe import probe_media_asset
from engine.media_intelligence.scenes import detect_scenes
from engine.media_intelligence.visual_analyzer import analyze_visual_scenes
from tests.fixtures.media_factory import create_test_video


@pytest.mark.integration
def test_visual_analyzer_distinguishes_black_frozen_and_motion_clips(tmp_path: Path) -> None:
    motion_mp4 = create_test_video(
        tmp_path / "motion.mp4",
        duration_sec=2.5,
        width=640,
        height=360,
        visual_mode="high_motion",
        audio_mode="none",
    )
    black_mp4 = create_test_video(
        tmp_path / "black.mp4",
        duration_sec=2.0,
        width=640,
        height=360,
        visual_mode="black",
        audio_mode="none",
    )
    frozen_mp4 = create_test_video(
        tmp_path / "frozen.mp4",
        duration_sec=2.0,
        width=640,
        height=360,
        visual_mode="frozen",
        audio_mode="none",
    )

    def _make_asset(aid: str, p: Path) -> MediaAsset:
        raw = MediaAsset(
            asset_id=aid,
            project_id="proj-vis",
            source_path=str(p),
            filename=p.name,
            sha256_prefix=aid,
            file_size_bytes=p.stat().st_size,
            media_type=MediaType.VIDEO,
        )
        return probe_media_asset(raw)

    a_motion = _make_asset("a1", motion_mp4)
    a_black = _make_asset("a2", black_mp4)
    a_frozen = _make_asset("a3", frozen_mp4)

    s_motion = detect_scenes(a_motion)
    s_black = detect_scenes(a_black)
    s_frozen = detect_scenes(a_frozen)

    v_motion = analyze_visual_scenes(a_motion, s_motion)
    v_black = analyze_visual_scenes(a_black, s_black)
    v_frozen = analyze_visual_scenes(a_frozen, s_frozen)

    assert len(v_motion) >= 1
    assert v_motion[0].motion_score > v_frozen[0].motion_score
    assert v_motion[0].is_black_or_blank is False
    assert v_motion[0].perceptual_hash != ""
    assert v_motion[0].shot_scale in {"wide", "medium", "close_up", "detail"}

    assert v_black[0].is_black_or_blank is True
    assert v_frozen[0].is_frozen is True


def test_visual_analyzer_detects_foreground_obstruction_spike() -> None:
    import numpy as np

    from app.models.media import SceneSegment
    from engine.media_intelligence.visual_analyzer import _estimate_shot_scale

    # Flat/blurred frame edge ratio stays tiny; large face box classifies as close_up
    blur_gray = np.full((360, 640), 90, dtype=np.uint8)
    assert _estimate_shot_scale(blur_gray, [], 0.01) == "wide"
    assert _estimate_shot_scale(blur_gray, [(100, 60, 120, 120)], 0.08) == "close_up"
    seg = SceneSegment(
        scene_id="s_ob",
        asset_id="a_ob",
        start_sec=0.0,
        end_sec=3.0,
        sharpness_score=0.08,
        is_obstructed=True,
        obstruction_ratio=0.75,
        shot_scale="detail",
    )
    assert seg.is_obstructed is True
    assert seg.obstruction_ratio == 0.75


def test_fast_consecutive_frame_motion_is_not_static() -> None:
    from app.models.media import CameraMotionType
    from engine.media_intelligence.visual_analyzer import _classify_camera_motion

    score, kind = _classify_camera_motion([3.5, 4.0, 4.2, 3.8])
    assert kind == CameraMotionType.DYNAMIC_ACTION
    assert score > 0.28
    _, shaky = _classify_camera_motion([0.5, 6.0, 0.8, 7.0, 1.0, 6.5])
    assert shaky == CameraMotionType.SHAKY_HANDHELD
    _, still = _classify_camera_motion([0.05, 0.1, 0.08])
    assert still == CameraMotionType.STATIC


def _check_chunks(parts: list[tuple[float, float]], start: float, end: float) -> None:
    assert parts[0][0] == pytest.approx(start)
    assert parts[-1][1] == pytest.approx(end)
    for (_, a_end), (b_start, _) in itertools.pairwise(parts):
        assert a_end == pytest.approx(b_start)
    for s, e in parts:
        assert 3.0 - 1e-6 <= e - s <= 8.0 + 1e-6


@pytest.mark.parametrize("hz", [3.75, 4.0, 4.1667])
def test_split_at_motion_minima_cuts_on_planted_minimum(hz: float) -> None:
    import numpy as np

    from engine.media_intelligence.scenes import _split_at_motion_minima

    start, end = 10.0, 40.0
    curve = np.full(int((end - start) * hz), 5.0)
    planted = 25.0  # deep into the take, where a wrong sample rate would have drifted
    curve[round((planted - start) * hz)] = 0.0
    parts = _split_at_motion_minima(start, end, curve, hz)
    _check_chunks(parts, start, end)
    cuts = [e for _, e in parts[:-1]]
    assert min(abs(c - planted) for c in cuts) <= 0.5 / hz + 1e-3


def test_split_at_motion_minima_tail_and_truncated_curve() -> None:
    import numpy as np

    from engine.media_intelligence.scenes import _split_at_motion_minima

    rng = np.random.default_rng(7)
    for end in (12.5, 16.2, 19.0, 33.3):
        parts = _split_at_motion_minima(0.0, end, rng.random(int(end * 4.0)), 4.0)
        _check_chunks(parts, 0.0, end)
    # Curve covers only the first 6 s of a 30 s take: later cuts fall back to fixed 8 s
    parts = _split_at_motion_minima(0.0, 30.0, rng.random(24), 4.0)
    _check_chunks(parts, 0.0, 30.0)
    assert any(e - s == pytest.approx(8.0) for s, e in parts[1:])
