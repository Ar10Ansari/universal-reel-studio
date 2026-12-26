"""Clip tracker on drawn footage, where the truth is known to the pixel."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from app.models.media import MediaAsset, MediaType
from app.models.motion import MotionTrack
from engine.media_intelligence import motion_track, visual_analyzer
from engine.media_intelligence.motion_track import (
    best_moments,
    dead_share,
    framing_quality,
    track_clips,
    track_signature,
)

Frame = npt.NDArray[np.uint8]
FPS = 30.0
SHIRT, TROUSERS, SKIN = (40, 60, 210), (90, 40, 30), (120, 150, 200)

# --- drawn footage -------------------------------------------------------------------------------


def _texture(
    height: int, width: int, rng: np.random.Generator, base: tuple[int, int, int] = (110, 130, 115)
) -> Frame:
    """Cloudy coloured noise: something for the optical flow to hold on to everywhere."""
    image = np.zeros((height, width, 3), np.float32) + np.array(base, np.float32)
    for size in (4, 16, 64):
        grain = rng.normal(0, 1, (height // size + 2, width // size + 2, 3)).astype(np.float32)
        big = cv2.resize(grain, (width, height), interpolation=cv2.INTER_CUBIC)
        image += big * (6.5 + 6.5 * size / 64)
    return np.clip(image, 0, 255).astype(np.uint8)


def _person(image: Frame, x: float, y: float, height: float, phase: float) -> None:
    """A walking figure around its centre (x, y)."""
    wide, top = height * 0.28, y - height / 2
    head = (int(height * 0.055), int(height * 0.08))
    cv2.ellipse(image, (int(x), int(top + height * 0.08)), head, 0, 0, 360, SKIN, -1)
    upper = (int(x - wide / 2), int(top + height * 0.17))
    cv2.rectangle(image, upper, (int(x + wide / 2), int(top + height * 0.52)), SHIRT, -1)
    for side in (-1, 1):
        hip = (int(x + side * wide * 0.22), int(top + height * 0.52))
        foot = (int(x + side * (wide * 0.25 + np.sin(phase) * height * 0.1)), int(top + height))
        cv2.line(image, hip, foot, TROUSERS, max(2, int(height * 0.09)))
        shoulder = (int(x + side * wide * 0.5), int(top + height * 0.2))
        swing = side * (wide * 0.6 + np.cos(phase) * height * 0.1)
        hand = (int(x + swing), int(top + height * 0.48))
        cv2.line(image, shoulder, hand, SKIN, max(2, int(height * 0.05)))


def _walker(
    count: int = 75, size: tuple[int, int] = (270, 480), tall: float = 0.45, seed: int = 6
) -> Iterator[Frame]:
    """Somebody walks to the right in front of a slowly panning camera."""
    width, height = size
    rng = np.random.default_rng(seed)
    scene = _texture(height, width + count + 20, rng)
    for k in range(count):
        image = scene[:, k : k + width].copy()
        _person(image, *_walker_place(k, size), tall * height, k * 0.35)
        yield image


def _walker_place(k: int, size: tuple[int, int]) -> tuple[float, float]:
    return size[0] * 0.3 + 0.0045 * size[0] * k, size[1] * 0.55


def _landscape(count: int = 60, step: float = 2.0, seed: int = 1) -> Iterator[Frame]:
    """Hills under a cloudy sky, camera panning; nobody there."""
    rng = np.random.default_rng(seed)
    width = 270 + int(step * count) + 10
    ground, sky = (
        _texture(480, width, rng, (90, 120, 100)),
        _texture(480, width, rng, (200, 170, 140)),
    )
    line = 240 + 30 * np.sin(np.arange(width) / 70)
    above = np.arange(480)[:, None] < line[None]
    ground[above] = sky[above]
    for k in range(count):
        yield ground[:, int(step * k) : int(step * k) + 270]


def _road(count: int = 60) -> Iterator[Frame]:
    """Riding down a road: the whole picture flows outwards from the horizon."""
    rng = np.random.default_rng(2)
    surface, sky = _texture(1024, 512, rng, (95, 95, 100)), _texture(480, 270, rng, (210, 190, 170))
    surface[:, 250:262] = 230
    rows = np.arange(202, 480)
    depth = 60.0 / (rows - 200)
    across = ((np.arange(270) - 135)[None] * depth[:, None] * 1.1 + 256).astype(np.float32)
    for k in range(count):
        along = np.broadcast_to(((depth * 60 + k * 20) % 1023)[:, None], across.shape)
        image = sky.copy()
        image[202:] = cv2.remap(surface, across, along.astype(np.float32), cv2.INTER_LINEAR)
        yield image


def _flat(count: int = 45) -> Iterator[Frame]:
    rng = np.random.default_rng(4)
    for _ in range(count):
        noisy = np.full((480, 270, 3), (140, 120, 60)) + rng.normal(0, 2, (480, 270, 3))
        yield np.clip(noisy, 0, 255).astype(np.uint8)


def _still_object(count: int = 60) -> Iterator[Frame]:
    """A red box that never moves, seen by a panning camera: a thing, not somebody acting."""
    scene = _texture(480, 270 + count, np.random.default_rng(5))
    cv2.rectangle(scene, (110, 220), (210, 290), (30, 30, 220), -1)
    for k in range(count):
        yield scene[:, k : k + 270]


def _pan(dx: int, dy: int, count: int = 30) -> Iterator[Frame]:
    """The picture CONTENT travels by (dx, dy) pixels per frame."""
    scene = _texture(480 + 200, 270 + 200, np.random.default_rng(3))
    for k in range(count):
        x, y = 100 - dx * (k - count // 2), 100 - dy * (k - count // 2)
        yield scene[y : y + 480, x : x + 270]


def _write(path: Path, frames: Iterator[Frame] | list[Frame]) -> Path:
    writer: cv2.VideoWriter | None = None
    for frame in frames:
        if writer is None:
            code = cv2.VideoWriter.fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(path), code, FPS, (frame.shape[1], frame.shape[0]))
        writer.write(np.ascontiguousarray(frame))
    assert writer is not None
    writer.release()
    return path


def _asset(name: str, proxy: Path | None, kind: MediaType = MediaType.VIDEO) -> MediaAsset:
    return MediaAsset(
        asset_id=f"asset_{name}", project_id="p", source_path=f"{name}.mp4", filename=f"{name}.mp4",
        sha256_prefix=f"hash{name}", file_size_bytes=1, media_type=kind,
        proxy_path=str(proxy) if proxy else None,
    )  # fmt: skip


def _track(tmp_path: Path, frames: Iterator[Frame] | list[Frame]) -> MotionTrack:
    asset = _asset("clip", _write(tmp_path / "clip.mp4", frames))
    return track_clips([asset], workers=1)[asset.asset_id]


def _plain(n: int = 60, **lists: list[float]) -> MotionTrack:
    """A calm track with a good subject in the middle; single lists can be replaced."""
    base: dict[str, Any] = {
        "cx": [0.5] * n, "cy": [0.5] * n, "w": [0.3] * n, "h": [0.6] * n, "conf": [0.9] * n,
        "action": [0.1] * n, "cam_x": [0.0] * n, "cam_y": [0.0] * n, "shake": [0.0] * n,
        "sharp": [1.0] * n, "luma": [0.5] * n, "blocked": [0.0] * n,
    }  # fmt: skip
    return MotionTrack(asset_id="a", rate=15.0, **(base | lists))


# --- camera --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("dx", "dy"), [(3, 0), (-3, 0), (0, 4), (0, -4)])
def test_camera_travel_is_the_way_the_content_moves(tmp_path: Path, dx: int, dy: int) -> None:
    track = _track(tmp_path, _pan(dx, dy))
    assert np.median(track.cam_x) == pytest.approx(dx * FPS / 270, abs=0.02)
    assert np.median(track.cam_y) == pytest.approx(dy * FPS / 480, abs=0.02)
    assert np.max(track.shake) < 0.2  # a steady pan is not a shaky camera


def test_a_trembling_camera_reads_as_shake(tmp_path: Path) -> None:
    scene = _texture(560, 350, np.random.default_rng(3))
    shifts = np.random.default_rng(8).integers(-7, 8, (45, 2))
    track = _track(tmp_path, [scene[40 + y : 520 + y, 40 + x : 310 + x] for x, y in shifts])
    assert np.median(track.shake) > 0.6


# --- subject -------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", [(270, 480), (480, 270), (320, 320)])
def test_the_box_holds_the_whole_walker(tmp_path: Path, size: tuple[int, int]) -> None:
    track = _track(tmp_path, _walker(size=size))
    assert track.samples == pytest.approx(38, abs=1)
    assert track.rate == pytest.approx(15.0)
    tall, wide = 0.45, 0.45 * 0.45 * size[1] / size[0]
    for k in range(4, track.samples - 4):
        x, y = _walker_place(round(k / track.rate * FPS), size)
        assert track.cx[k] == pytest.approx(x / size[0], abs=0.06)
        assert track.cy[k] == pytest.approx(y / size[1], abs=0.08)
        assert 0.75 * tall < track.h[k] < 1.5 * tall
        assert 0.6 * wide < track.w[k] < 2.5 * wide
    assert np.median(track.conf) > 0.6
    assert np.median(track.action) > 0.25
    assert max(track.blocked) < 0.4


def test_the_centre_is_calm_enough_to_steer_a_camera(tmp_path: Path) -> None:
    centre = np.array(_track(tmp_path, _walker()).cx)
    jerk = np.abs(np.diff(centre, 2)) * 1080
    assert jerk.max() < 6.0  # pixels per sample squared in a 1080 wide picture


@pytest.mark.parametrize("scene", [_landscape, _road, _flat], ids=["landscape", "road", "flat"])
def test_no_subject_no_trust(tmp_path: Path, scene: Callable[[], Iterator[Frame]]) -> None:
    track = _track(tmp_path, scene())
    assert np.median(track.conf) < 0.3
    assert np.percentile(track.action, 90) < 0.3  # a busy picture is not an acting subject
    assert max(track.blocked) < 0.5
    assert best_moments(track, 3, 0.5) == []


def test_a_thing_that_never_moves_earns_little_trust(tmp_path: Path) -> None:
    track = _track(tmp_path, _still_object())
    assert np.median(track.conf) < 0.45
    assert max(track.action) < 0.2


# --- blocked view --------------------------------------------------------------------------------


def _post(image: Frame, u: float) -> Frame:
    left = int(-100 + 370 * u)
    image[:, max(0, left) : max(0, left + 100)] = (25, 22, 20)
    return image


def _hand(image: Frame, u: float) -> Frame:
    reach = int(330 * np.sin(np.pi * u))
    cv2.ellipse(image, (270, 480), (reach, int(1.4 * reach)), 0, 0, 360, (105, 130, 190), -1)
    return cv2.GaussianBlur(image, (0, 0), 3).astype(np.uint8)


def _whip(image: Frame, u: float) -> Frame:
    rolled = np.roll(image, int(600 * u), axis=1)
    return cv2.blur(rolled, (61, 1)).astype(np.uint8)


def _black(image: Frame, u: float) -> Frame:
    return (image * 0.03).astype(np.uint8)


@pytest.mark.parametrize("cover", [_post, _hand, _whip, _black])
def test_a_lost_view_is_reported_while_it_lasts(
    tmp_path: Path, cover: Callable[[Frame, float], Frame]
) -> None:
    frames = list(_walker(count=120))
    for k in range(54, 70):  # 1.8 to 2.33 s
        frames[k] = cover(frames[k], (k - 54) / 15)
    track = _track(tmp_path, frames)
    blocked = np.array(track.blocked)
    assert blocked[27:35].max() > 0.6
    assert blocked[:18].max() < 0.4
    assert blocked[45:].max() < 0.4
    assert dead_share(track, 1.8, 2.3) > 0.2
    assert dead_share(track, 0.0, 1.2) == 0.0


# --- robustness ----------------------------------------------------------------------------------


def test_bad_proxies_are_left_out_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"this is not a video" * 100)
    (tmp_path / "empty.mp4").write_bytes(b"")
    good = _asset("good", _write(tmp_path / "good.mp4", _walker(count=30)))
    bad = [
        _asset("none", None), _asset("gone", tmp_path / "gone.mp4"), _asset("junk", junk),
        _asset("empty", tmp_path / "empty.mp4"),
    ]  # fmt: skip
    with caplog.at_level(logging.WARNING):
        tracks = track_clips([*bad, good])
    assert set(tracks) == {good.asset_id}
    for name in ("none.mp4", "gone.mp4", "junk.mp4", "empty.mp4"):
        assert any(name in r.getMessage() for r in caplog.records)


def test_only_videos_are_tracked(tmp_path: Path) -> None:
    assert track_clips([]) == {}
    assert track_clips([_asset("song", tmp_path / "song.mp3", MediaType.AUDIO)]) == {}


def test_order_and_threads_change_nothing(tmp_path: Path) -> None:
    clips = [
        _asset("a", _write(tmp_path / "a.mp4", _walker(count=40))),
        _asset("b", _write(tmp_path / "b.mp4", _walker(count=50, seed=9))),
        _asset("c", _write(tmp_path / "c.mp4", _landscape(count=36))),
    ]
    first = track_clips(clips, workers=3)
    again = track_clips(clips[::-1], workers=1)
    assert set(first) == {c.asset_id for c in clips}
    assert {k: t.model_dump() for k, t in first.items()} == {
        k: t.model_dump() for k, t in again.items()
    }


def test_progress_counts_up_and_opencv_threads_come_back(tmp_path: Path) -> None:
    clip = _asset("a", _write(tmp_path / "a.mp4", _walker(count=30)))
    before = cv2.getNumThreads()
    calls: list[tuple[int, int]] = []
    track_clips([clip], progress=lambda done, total: calls.append((done, total)))
    assert [done for done, _ in calls] == sorted(done for done, _ in calls)
    assert calls[-1][0] == calls[-1][1]
    assert cv2.getNumThreads() == before


def test_cancel_stops_and_returns_nothing(tmp_path: Path) -> None:
    clip = _asset("a", _write(tmp_path / "a.mp4", _walker(count=60)))
    before = cv2.getNumThreads()
    assert track_clips([clip], cancel_check=lambda: True) == {}
    asked = iter([False, False])
    assert track_clips([clip], cancel_check=lambda: next(asked, True)) == {}
    assert cv2.getNumThreads() == before


def test_a_failing_clip_does_not_take_the_others_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips = [
        _asset(n, _write(tmp_path / f"{n}.mp4", _walker(count=30, seed=s)))
        for n, s in (("a", 1), ("b", 2))
    ]
    real = motion_track._own_motion

    def flaky(sig: motion_track._Signals) -> Any:
        if sig.asset_id == "asset_a":
            raise ValueError("odd clip")
        return real(sig)

    monkeypatch.setattr(motion_track, "_own_motion", flaky)
    assert set(track_clips(clips)) == {"asset_b"}


# --- helpers for the planners --------------------------------------------------------------------


def test_signature_depends_on_the_set_of_clips_only() -> None:
    a, b = _asset("a", None), _asset("b", None)
    assert track_signature([a, b]) == track_signature([b, a, a])
    assert track_signature([a, b]) != track_signature([a])
    assert track_signature([a]) == track_signature([a.model_copy(update={"proxy_path": "x"})])


def test_an_empty_track_is_neutral() -> None:
    empty = MotionTrack(asset_id="a", rate=15.0)
    assert framing_quality(empty, 0.0, 2.0) == pytest.approx(0.4)
    assert dead_share(empty, 0.0, 2.0) == 0.0
    assert best_moments(empty, 5, 1.0) == []


def test_framing_quality_ranks_shots_as_an_editor_would() -> None:
    good = framing_quality(_plain(), 0.0, 4.0)
    nobody = framing_quality(_plain(conf=[0.0] * 60), 0.0, 4.0)
    tiny = framing_quality(_plain(w=[0.02] * 60, h=[0.05] * 60), 0.0, 4.0)
    at_edge = framing_quality(_plain(cx=[0.03] * 60), 0.0, 4.0)
    lost = framing_quality(_plain(blocked=[1.0] * 60), 0.0, 4.0)
    assert good > 0.85
    assert good > tiny > nobody > lost
    assert good > at_edge > lost
    assert nobody == pytest.approx(0.4)
    assert lost == 0.0


def test_dead_share_counts_lost_samples_not_calm_ones() -> None:
    half = _plain(blocked=[0.0] * 30 + [1.0] * 30)
    assert dead_share(half, 0.0, 1.9) == 0.0
    assert dead_share(half, 2.0, 4.0) == 1.0
    assert dead_share(half, 0.0, 4.0) == pytest.approx(0.5)
    assert dead_share(_plain(action=[0.0] * 60), 0.0, 4.0) == 0.0


def test_best_moments_are_clear_peaks_well_apart() -> None:
    action = [0.05] * 60
    for k, value in ((10, 0.7), (14, 0.65), (30, 1.0), (50, 0.9)):
        action[k - 1 : k + 2] = [value] * 3
    blocked = [0.0] * 60
    blocked[28:33] = [1.0] * 5  # the biggest one happens behind a post
    found = best_moments(_plain(action=action, blocked=blocked), 5, 1.0)
    assert found == pytest.approx([50 / 15, 10 / 15], abs=0.04)
    assert best_moments(_plain(action=action), 1, 1.0) == pytest.approx([2.0], abs=0.04)


# --- face detector -------------------------------------------------------------------------------


def test_a_missing_face_detector_is_reported_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(visual_analyzer, "_reported_problems", set())
    monkeypatch.delattr(cv2, "CascadeClassifier")
    with caplog.at_level(logging.WARNING):
        assert visual_analyzer._load_face_cascade() is None
        assert visual_analyzer._load_face_cascade() is None
    assert len([r for r in caplog.records if "Face detection is OFF" in r.getMessage()]) == 1


def test_tracking_works_without_a_face_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(motion_track, "_load_face_cascade", lambda _name: None)
    assert _track(tmp_path, _walker(count=40)).samples > 0
