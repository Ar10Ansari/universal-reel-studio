"""The virtual camera: geometry, easing, punches and joins that meet at the same speed."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.models.plan import TimelineSegmentPlan
from engine.motion.camera import (
    OUT_H,
    OUT_W,
    CameraPath,
    FloatArray,
    WorkWindow,
    punch_envelope,
    smooth_noise,
    window_size,
)

FPS = 30
UHD = (2160, 3840)


def _camera(
    duration: float = 1.0, size: tuple[int, int] = UHD, asset_id: str = "a1", **fields: object
) -> CameraPath:
    segment = TimelineSegmentPlan.model_validate(
        {
            "asset_id": asset_id,
            "source_in": 2.0,
            "source_out": 2.0 + duration,
            "rationale": "test clip",
            **fields,
        }
    )
    return CameraPath(segment, duration, FPS, *size)


def _source_point(camera: CameraPath, t: float, x: float, y: float) -> FloatArray:
    """Source pixel position (edges at whole numbers) shown at an output position."""
    matrix = camera.matrices(np.array([t]), WorkWindow.full(camera.source_w, camera.source_h))[0]
    return np.asarray(matrix @ np.array([x - 0.5, y - 0.5, 1.0]) + 0.5)


# --- framing ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "window"),
    [(UHD, (2160, 3840)), ((3840, 2160), (1215, 2160)), ((1080, 1080), (607.5, 1080))],
)
def test_zoom_one_is_the_largest_upright_window(
    size: tuple[int, int], window: tuple[float, float]
) -> None:
    assert window_size(*size) == pytest.approx(window)


def test_an_untouched_picture_of_the_right_size_is_copied_pixel_for_pixel() -> None:
    camera = _camera(size=(OUT_W, OUT_H), camera=[{"t": 0.0}])
    matrix = camera.matrices(np.array([0.3]), WorkWindow.full(OUT_W, OUT_H))[0]
    assert matrix == pytest.approx(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), abs=1e-9)


def test_a_key_puts_its_point_in_the_middle_at_its_zoom() -> None:
    camera = _camera(camera=[{"t": 0.0, "zoom": 2.0, "x": 0.4, "y": 0.6}])
    middle = _source_point(camera, 0.0, OUT_W / 2, OUT_H / 2)
    right = _source_point(camera, 0.0, OUT_W, OUT_H / 2)
    assert middle == pytest.approx([0.4 * 2160, 0.6 * 3840])
    assert right[0] - middle[0] == pytest.approx(2160 / 2 / 2)


def test_the_window_never_leaves_the_picture_even_when_rolled() -> None:
    keys = [
        {"t": 0.0, "zoom": 1.0, "x": 0.0, "y": 1.0, "roll": 12.0},
        {"t": 0.4, "zoom": 1.6, "x": 1.0, "y": 0.0, "roll": -8.0},
        {"t": 1.0, "zoom": 1.1, "x": 0.9, "y": 0.9, "roll": 0.0},
    ]
    for size in (UHD, (3840, 2160)):
        camera = _camera(size=size, camera=keys, punches=[{"t": 0.5, "zoom": 0.2}])
        for t in np.linspace(0.0, 1.0, 41):
            for x, y in ((0, 0), (OUT_W, 0), (0, OUT_H), (OUT_W, OUT_H)):
                sx, sy = _source_point(camera, float(t), x, y)
                assert -1e-6 <= sx <= size[0] + 1e-6
                assert -1e-6 <= sy <= size[1] + 1e-6


def test_keys_are_reached_without_overshoot_and_zoom_glides_evenly_in_log() -> None:
    camera = _camera(
        camera=[
            {"t": 0.0, "zoom": 1.2, "x": 0.45},
            {"t": 0.4, "zoom": 2.0, "x": 0.55},
            {"t": 1.0, "zoom": 2.0, "x": 0.5},
        ]
    )
    frame = camera.framing(np.linspace(0.0, 1.0, 101))
    assert frame.zoom[[0, 40, 100]] == pytest.approx([1.2, 2.0, 2.0])
    assert frame.x[[0, 40, 100]] / 2160 == pytest.approx([0.45, 0.55, 0.5])
    assert np.all(np.diff(frame.zoom[:41]) >= -1e-9)
    assert frame.zoom.max() <= 2.0 + 1e-9
    assert frame.x.max() <= 0.55 * 2160 + 1e-6
    two = _camera(camera=[{"t": 0.2, "zoom": 1.0}, {"t": 0.8, "zoom": 2.0}])
    assert two.framing(np.array([0.5])).zoom[0] == pytest.approx(math.sqrt(2.0))


def test_a_hold_inside_the_shot_starts_and_stops_softly() -> None:
    camera = _camera(camera=[{"t": 0.2, "zoom": 1.0}, {"t": 0.8, "zoom": 2.0}])
    zoom = np.log(camera.framing(np.array([0.1, 0.2, 0.21, 0.5, 0.51, 0.8, 0.9])).zoom)
    assert zoom[0] == pytest.approx(zoom[1])
    assert zoom[5] == pytest.approx(zoom[6])
    assert zoom[2] - zoom[1] < 0.2 * (zoom[4] - zoom[3])


def test_without_keys_the_older_crop_and_zoom_fields_still_count() -> None:
    camera = _camera(size=(3840, 2160), crop_center_x=0.25, zoom_from=1.0, zoom_to=1.2, shutter=0.5)
    frame = camera.framing(np.array([0.0, 29 / 30]))
    assert frame.zoom == pytest.approx([1.0, 1.2])
    assert frame.x[0] == pytest.approx((3840 - 1215) * 0.25 + 1215 / 2)


# --- punches ---------------------------------------------------------------------------------


def test_a_punch_peaks_on_its_frame_and_settles() -> None:
    camera = _camera(camera=[{"t": 0.0, "zoom": 1.5}], punches=[{"t": 0.4, "zoom": 0.2}])
    hit = 12  # 0.4 s at 30 fps
    zoom = camera.framing(np.arange(30) / FPS).zoom / 1.5 - 1.0
    assert zoom[: hit - 0] == pytest.approx(np.zeros(hit), abs=1e-9)
    assert int(np.argmax(zoom)) == hit
    assert zoom[hit] == pytest.approx(0.2)
    assert np.all(np.diff(zoom[hit:]) < 0.0)
    assert punch_envelope(np.array([0.28]), 0.28, 1 / FPS)[0] == pytest.approx(0.05, abs=0.001)


def test_shake_is_repeatable_noise_that_dies_away() -> None:
    punch = [{"t": 0.1, "zoom": 0.0, "shake_px": 30.0, "shake_decay_sec": 0.3}]
    times = np.arange(0.0, 1.0, 1 / 120)
    move = _camera(punches=punch).screen_move(times)
    again = _camera(punches=punch).screen_move(times)
    other = _camera(asset_id="b2", punches=punch).screen_move(times)
    assert np.array_equal(move.x, again.x)
    assert not np.allclose(move.x, other.x)
    size = np.hypot(move.x, move.y)
    assert size[times < 0.05].max() == 0.0
    assert 15.0 < size.max() <= 30.0 * math.hypot(1.0, 0.8) + 1e-6
    assert size[times > 0.6].max() < 0.05 * size.max()


def test_noise_is_smooth_bounded_and_not_a_sine() -> None:
    x = np.arange(0.0, 40.0, 0.02)
    noise = smooth_noise(7, x)
    assert abs(noise[0]) >= 0.85
    assert np.abs(noise).max() <= 1.0
    assert np.abs(np.diff(noise)).max() < 0.08
    spectrum = np.abs(np.fft.rfft(noise - noise.mean())) ** 2
    assert spectrum.max() / spectrum.sum() < 0.35  # a sine would put everything in one line


# --- joins -----------------------------------------------------------------------------------


def _speeds(camera: CameraPath, at: float, step: float = 1e-5) -> dict[str, float]:
    """Screen speeds just inside the shot at time ``at`` (0 or the end)."""
    a, b = (at, at + step) if at == 0.0 else (at - step, at)
    move = camera.screen_move(np.array([a, b]))
    return {
        "x": float(np.diff(move.x)[0]) / step,
        "y": float(np.diff(move.y)[0]) / step,
        "zoom": float(np.diff(np.log(move.zoom))[0]) / step,
        "roll": float(np.diff(move.roll)[0]) / step,
    }


@pytest.mark.parametrize(
    ("kind", "direction", "channel", "sign"),
    [
        ("whip", "left", "x", -1.0),
        ("whip", "right", "x", 1.0),
        ("whip", "up", "y", -1.0),
        ("whip", "down", "y", 1.0),
        ("push", "none", "zoom", 1.0),
        ("pull", "none", "zoom", -1.0),
        ("spin", "cw", "roll", 1.0),
        ("spin", "ccw", "roll", -1.0),
    ],
)
@pytest.mark.parametrize("amount", [0.6, 1.0, 1.6])
def test_both_halves_cross_the_cut_at_the_same_speed(
    kind: str, direction: str, channel: str, sign: float, amount: float
) -> None:
    half = {"kind": kind, "direction": direction, "amount": amount}
    leaving = _speeds(_camera(join_out={**half, "sec": 0.12}), 1.0)
    arriving = _speeds(_camera(join_in={**half, "sec": 0.25}), 0.0)
    assert leaving[channel] * sign > 0.0
    for name, value in leaving.items():
        assert arriving[name] == pytest.approx(value, rel=0.01, abs=1e-6)


@pytest.mark.parametrize("kind", ["whip", "push", "pull", "spin"])
def test_a_join_speeds_up_on_the_way_out_and_settles_without_a_bounce(kind: str) -> None:
    half = {"kind": kind, "direction": "left" if kind == "whip" else "cw", "sec": 0.2}
    times = np.linspace(0.0, 1.0, 1001)

    def distance(camera: CameraPath) -> FloatArray:
        move = camera.screen_move(times)
        return np.asarray(np.abs(move.x) + np.abs(np.log(move.zoom)) + np.abs(move.roll))

    leaving = distance(_camera(join_out=half))
    assert leaving[times < 0.8].max() == 0.0
    out = np.diff(leaving[times >= 0.8])
    assert np.all(out >= 0.0)
    assert np.all(np.diff(out) >= -1e-9)  # it only ever gets faster
    arriving = distance(_camera(join_in=half))
    assert arriving[times > 0.2].max() == 0.0
    back = np.diff(arriving[times <= 0.2])
    assert np.all(back <= 1e-12)
    assert np.all(np.diff(back) >= -1e-9)  # it only ever gets slower


def test_only_a_strong_entrance_swings_past_its_rest() -> None:
    times = np.linspace(0.0, 0.3, 301)
    for amount, crosses in ((1.0, False), (1.8, True)):
        half = {"kind": "whip", "direction": "left", "sec": 0.3, "amount": amount}
        x = _camera(join_in=half).screen_move(times).x
        assert x[0] > 0.0  # content comes in from the right and travels left
        assert bool(x.min() < -5.0) is crosses


def test_a_shake_join_displaces_both_sides_of_the_cut_alike() -> None:
    half = {"kind": "shake", "sec": 0.2}
    end = _camera(join_out=half).screen_move(np.array([1.0]))
    start = _camera(asset_id="b2", join_in=half).screen_move(np.array([0.0]))
    assert math.hypot(end.x[0], end.y[0]) > 25.0
    assert (end.x[0], end.y[0], end.roll[0]) == pytest.approx(
        (start.x[0], start.y[0], start.roll[0])
    )


def test_flash_and_dip_change_the_light_and_meet_at_the_cut() -> None:
    times = np.array([0.0, 0.5, 1.0])
    flash_out = _camera(join_out={"kind": "flash", "sec": 0.2}).exposure(times)
    flash_in = _camera(join_in={"kind": "flash", "sec": 0.3}).exposure(times)
    assert flash_out[2] == pytest.approx(flash_in[0])
    assert flash_out[2] > 6.0
    dip = _camera(join_out={"kind": "dip", "sec": 0.2}).exposure(times)
    assert dip == pytest.approx([1.0, 1.0, 0.0])
    assert flash_out[:2] == pytest.approx([1.0, 1.0])
    punch = _camera(punches=[{"t": 0.5, "zoom": 0.1, "flash": 0.5}]).exposure(times)
    assert punch[1] == pytest.approx(2.0**1.2)


# --- what the renderer relies on -------------------------------------------------------------


def test_matrices_follow_a_scaled_and_cropped_working_picture() -> None:
    camera = _camera(camera=[{"t": 0.0, "zoom": 1.5, "x": 0.4, "y": 0.6, "roll": 3.0}])
    work = WorkWindow(2160, 3840, 1620, 2880, 100, 300, 1200, 2200)
    points = np.array([[0.0, 0.0, 1.0], [1079.0, 0.0, 1.0], [540.0, 1919.0, 1.0]]).T
    small = camera.matrices(np.array([0.0]), work)[0] @ points
    full = camera.matrices(np.array([0.0]), WorkWindow.full(*UHD))[0] @ points
    back = (small + 0.5 + np.array([[100.0], [300.0]])) / 0.75 - 0.5
    assert back == pytest.approx(full, abs=1e-6)


def test_a_smaller_preview_shows_the_same_framing() -> None:
    camera = _camera(join_in={"kind": "whip", "direction": "left"})
    big = camera.matrices(np.array([0.03]), WorkWindow.full(*UHD))[0]
    small = camera.matrices(np.array([0.03]), WorkWindow.full(*UHD, out_w=270, out_h=480))[0]
    centre_big = big @ np.array([539.5, 959.5, 1.0])
    centre_small = small @ np.array([134.5, 239.5, 1.0])
    assert centre_small == pytest.approx(centre_big, abs=1e-6)


def test_detail_zoom_ignores_a_small_punch_but_not_a_large_one() -> None:
    times = np.arange(30) / FPS
    keys = [{"t": 0.0, "zoom": 1.5}]
    small = _camera(camera=keys, punches=[{"t": 0.4, "zoom": 0.1}])
    large = _camera(camera=keys, punches=[{"t": 0.4, "zoom": 0.5}])
    assert small.detail_zoom(times) == pytest.approx(1.5)
    assert large.detail_zoom(times) == pytest.approx(1.5 * 1.5 / 1.2)


def test_only_a_still_camera_has_a_resting_place() -> None:
    work = WorkWindow.full(*UHD)
    assert _camera(camera=[{"t": 0.0, "zoom": 1.2}]).rest_matrix(work) is not None
    moving = [{"t": 0.0, "zoom": 1.2}, {"t": 1.0, "zoom": 1.3}]
    assert _camera(camera=moving).rest_matrix(work) is None
    assert _camera(zoom_effect="gentle_push_in").rest_matrix(work) is None


def test_a_source_without_a_size_is_refused() -> None:
    with pytest.raises(ValueError, match="size"):
        _camera(size=(0, 0))
