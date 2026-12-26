"""Colour of the motion renderer: baked LUT, per-shot correction, shot matching, looks."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.models.media import MediaAsset
from app.models.motion import CameraKey, ColorMatch, MotionTrack
from app.models.plan import EditDecisionPlan, TimelineSegmentPlan
from engine.motion import grade
from engine.motion.grade import (
    ShotStats,
    apply_color_match,
    bake_lut,
    graded_source_filters,
    look_finish_filters,
    match_shots,
    picture_stats,
    prune_luts,
    shot_stats,
)
from engine.rendering.assemble import build_finish_filters
from engine.rendering.color import (
    LOOK_ALIASES,
    LOOK_EFFECTS,
    LOOKS,
    ToneMapSettings,
    build_sdr_filters,
    look_effects,
    resolve_look,
    split_filters,
    split_look,
)

STYLE_LOOKS = (
    "night_sport", "travel_warm", "clean_bright", "film_moody", "moto_teal", "mono_punch",
)  # fmt: skip
# How far a look may tint a grey, and lift black, on purpose.  Everything else stays neutral.
GREY_TINT = {"travel_warm": 0.06}  # its curves part red and blue by 0.04 to 0.05 at mid-grey
BLACK_LIFT = {"film_moody": 0.05, "moto_teal": 0.035}  # faded blue black; teal shadows
TONE = ToneMapSettings()
STRONG = ColorMatch(
    gain_r=1.12, gain_g=0.95, gain_b=0.88, gamma=1.25, contrast=1.1, saturation=1.2
)  # fmt: skip
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _asset(transfer: str | None = "bt709", **changes: object) -> MediaAsset:
    hdr = transfer in {"arib-std-b67", "smpte2084"}
    values: dict[str, object] = {
        "asset_id": "a", "project_id": "p", "source_path": "x.mov", "filename": "x.mov",
        "sha256_prefix": "0", "file_size_bytes": 1, "media_type": "video", "width": 64,
        "height": 64, "fps": 30.0, "duration_sec": 4.0, "color_transfer": transfer,
        "color_primaries": "bt2020" if hdr else "bt709",
        "color_space": "bt2020nc" if hdr else "bt709",
        "pix_fmt": "yuv420p10le" if hdr else "yuv420p",
    }  # fmt: skip
    return MediaAsset.model_validate({**values, **changes})


def _segment(
    asset_id: str = "a", start: float = 0.0, end: float = 1.0, **more: object
) -> TimelineSegmentPlan:
    return TimelineSegmentPlan.model_validate(
        {"asset_id": asset_id, "source_in": start, "source_out": end, "rationale": "test", **more}
    )


def _plan(*segments: TimelineSegmentPlan) -> EditDecisionPlan:
    return EditDecisionPlan.model_construct(timeline_segments=list(segments))


# --- looks ------------------------------------------------------------------------------------


def test_existing_looks_are_untouched() -> None:
    assert LOOKS["clean"] == "eq=contrast=1.04:saturation=1.04"
    assert LOOKS["moody"] == "curves=all='0/0 0.14/0.09 0.50/0.49 1/1',eq=saturation=0.94"
    assert LOOKS["punch"].endswith("eq=saturation=1.14,unsharp=5:5:0.4")
    assert LOOKS["night_drama"].endswith("vignette=PI/5.5")
    assert LOOK_ALIASES["moody_contrast"] == "moody"


@pytest.mark.parametrize("name", STYLE_LOOKS)
def test_style_looks_fit_into_one_lut(name: str) -> None:
    pixel, finish = split_look(name)
    assert pixel == resolve_look(name)
    assert finish == []


def test_split_look_keeps_the_order_and_leaves_spatial_filters_outside() -> None:
    for name in LOOKS:
        chain = resolve_look(name)
        pixel, finish = split_look(name)
        if chain is not None:
            assert ",".join([*([pixel] if pixel else []), *finish]) == chain
    assert look_finish_filters("sports_cinema") == ["unsharp=5:5:0.4"]
    assert look_finish_filters("night_drama") == ["unsharp=5:5:0.3", "vignette=PI/5.5"]
    assert split_look("no_such_look") == (None, [])
    assert split_look(None) == (None, [])


def test_split_filters_respects_quotes() -> None:
    assert split_filters("a='1,2',b=3, c") == ["a='1,2'", "b=3", "c"]


def test_look_effects_are_known_to_the_finish_stage() -> None:
    assert look_effects("night_sport") == [] == look_effects(None)
    for name, effects in LOOK_EFFECTS.items():
        assert look_effects(name) == effects
        assert build_finish_filters("v", effects)[0]
    look_effects("film_moody").append("changed")
    assert "changed" not in look_effects("film_moody")


# --- per-shot correction ----------------------------------------------------------------------


def test_neutral_match_changes_nothing() -> None:
    rgb = np.random.default_rng(1).random((50, 3))
    assert np.array_equal(apply_color_match(rgb, None), rgb)
    assert np.array_equal(apply_color_match(rgb, ColorMatch()), rgb)


def test_correction_keeps_black_black_and_white_white() -> None:
    ends = apply_color_match(np.array([[0.0] * 3, [1.0] * 3]), STRONG)
    assert ends == pytest.approx(np.array([[0.0] * 3, [1.0] * 3]), abs=1e-9)


def test_correction_never_reverses_a_gradient() -> None:
    ramp = np.repeat(np.linspace(0.0, 1.0, 1001)[:, None], 3, axis=1)
    extremes = [STRONG, ColorMatch(gain_r=0.88, gain_g=1.05, gain_b=1.12, gamma=0.8, contrast=0.9)]
    for match in extremes:
        assert np.diff(apply_color_match(ramp, match), axis=0).min() > 0.0


def test_gamma_is_a_classic_gamma_at_mid_grey_only() -> None:
    lifted = apply_color_match(np.array([[0.5] * 3, [0.02] * 3]), ColorMatch(gamma=1.25))
    assert lifted[0] == pytest.approx([0.5 ** (1 / 1.25)] * 3)
    assert lifted[1][0] < 0.02 ** (1 / 1.25)  # shadows get a plain gain, not lifted noise


# --- the LUT ----------------------------------------------------------------------------------


def test_plain_sdr_needs_no_lut(tmp_path: Path) -> None:
    filters = graded_source_filters(
        _asset(), TONE, 0.0, ColorMatch(), "none", tmp_path, "no-ffmpeg", 1080, 1920
    )
    assert not any("lut3d" in f for f in filters)
    assert filters[0].startswith("zscale=w=1080:h=1920") and filters[-1] == "format=bgr24"
    assert not list(tmp_path.iterdir())


def test_untagged_and_rgb_sources_get_a_matrix(tmp_path: Path) -> None:
    def first(asset: MediaAsset) -> str:
        return graded_source_filters(asset, TONE, 0.0, None, None, tmp_path, "x", 64, 64)[0]

    assert "matrixin=bt709" in first(_asset(None, color_space=None))
    assert "matrixin=gbr" in first(_asset(None, color_space=None, pix_fmt="bgr0"))
    assert "rangein=full" in first(_asset(pix_fmt="yuvj420p"))


def test_lut_is_cached_by_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[str] = []

    def fake(_bin: str, payload: bytes, _in: str, _w: int, _h: int, chain: str, _out: str) -> bytes:
        runs.append(chain)
        return payload

    monkeypatch.setattr(grade, "_run_raw", fake)

    def bake(look: str, match: ColorMatch | None = None, ev: float = 0.0) -> Path:
        return bake_lut(_asset(), TONE, ev, match, look, tmp_path, "ffmpeg")

    first = bake("moody_contrast")
    assert bake("moody") == first and len(runs) == 1  # same look under another name
    assert bake("moody", ColorMatch()) == first and len(runs) == 1
    others = {first, bake("clean"), bake("moody", STRONG), bake("moody", ev=0.3)}
    assert len(others) == 4
    monkeypatch.setitem(LOOKS, "moody", "hue=s=0.5")
    assert bake("moody") not in others  # an edited look is another LUT
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_bake_raises_and_leaves_nothing(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="LUT bake"):
        bake_lut(_asset(), TONE, 0.0, None, "clean", tmp_path, str(tmp_path / "missing.exe"))
    assert not list(tmp_path.iterdir())


def test_prune_removes_only_old_luts(tmp_path: Path) -> None:
    for name in ("grade_old.cube", "grade_new.cube", "other.cube"):
        (tmp_path / name).write_text("x")
    os.utime(tmp_path / "grade_old.cube", (1.0, 1.0))
    os.utime(tmp_path / "other.cube", (1.0, 1.0))
    assert prune_luts(tmp_path) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["grade_new.cube", "other.cube"]


def _colour_field(asset: MediaAsset) -> bytes:
    """A smooth 64x64 field in the asset's own YUV format, without extreme colours."""
    yy, xx = np.mgrid[0:64, 0:64] / 63.0
    top = 4 if asset.pix_fmt == "yuv420p10le" else 1
    luma = (40 + 150 * yy) * top
    cb = (128 + 26 * (xx - 0.5))[::2, ::2] * top
    cr = (128 - 30 * (yy - 0.5))[::2, ::2] * top
    kind = "<u2" if top == 4 else np.uint8
    return b"".join(np.round(p).astype(kind).tobytes() for p in (luma, cb, cr))


def _render(asset: MediaAsset, filters: list[str]) -> np.ndarray:
    tags = (
        f"setparams=color_primaries={asset.color_primaries}:color_trc={asset.color_transfer}"
        f":colorspace={asset.color_space}:range=tv"
    )
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", str(asset.pix_fmt),
         "-s", "64x64", "-i", "-", "-vf", ",".join([tags, *filters]),
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        input=_colour_field(asset), capture_output=True, check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(out, np.uint8).reshape(64, 64, 3).astype(np.float64)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("transfer", "ev"), [("arib-std-b67", 0.0), ("arib-std-b67", 0.4), ("bt709", 0.5)]
)
def test_lut_gives_the_colours_of_the_old_chain(transfer: str, ev: float, tmp_path: Path) -> None:
    asset = _asset(transfer)
    folder = tmp_path / "it's a, [cache]"  # characters FFmpeg treats specially
    to_rgb = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd"
    old_chain = build_sdr_filters(asset, TONE, ev)
    old = _render(asset, [*old_chain, to_rgb + "+full_chroma_int", "format=bgr24"])
    new = _render(
        asset, graded_source_filters(asset, TONE, ev, None, None, folder, "ffmpeg", 64, 64)
    )
    assert np.abs(new - old).mean() < 1.0
    if transfer == "arib-std-b67":
        # The old chain ends in 8-bit 4:2:0, which alone moves a channel by half a code.
        # Without that rounding the two must agree much more closely.
        fine = [*old_chain[:-1], "format=yuv444p16le", to_rgb + "+full_chroma_int", "format=bgr24"]
        difference = new - _render(asset, fine)
        assert np.abs(difference).mean() < 0.5
        assert np.abs(difference.mean(axis=(0, 1))).max() < 0.3


@needs_ffmpeg
@pytest.mark.parametrize("name", STYLE_LOOKS)
def test_style_looks_keep_greys_grey_and_gradients_smooth(name: str) -> None:
    size = 17
    grid = grade._through_filters(grade._identity(size), split_look(name)[0] or "", size, "ffmpeg")
    cube = grid.reshape(size, size, size, 3)
    greys = cube[np.arange(size), np.arange(size), np.arange(size)]
    assert np.diff(greys @ np.array([0.2126, 0.7152, 0.0722])).min() > 0.0
    assert np.ptp(greys[4:], axis=1).max() < GREY_TINT.get(name, 0.035)
    assert greys[0].max() < BLACK_LIFT.get(name, 0.02) and greys[-1].min() > 0.94
    if name == "mono_punch":
        assert np.ptp(cube, axis=-1).max() < 0.02


# --- statistics -------------------------------------------------------------------------------


def _scene(
    cast: tuple[float, float, float] = (1.0, 1.0, 1.0), light: float = 1.0, seed: int = 0
) -> np.ndarray:
    """Grass, a grey wall, a blue shirt and noise, under a chosen light."""
    rng = np.random.default_rng(seed)
    rgb = np.empty((192, 108, 3))
    rgb[:80] = np.linspace(0.25, 0.65, 108)[None, :, None]
    rgb[80:] = (0.45, 0.60, 0.25)
    rgb[60:120, 40:70] = (0.05, 0.40, 0.75)
    rgb += rng.normal(0.0, 0.015, rgb.shape)
    return np.clip(rgb * np.array(cast) * light, 0.0, 1.0)


NOBODY = (np.zeros((192, 108), dtype=bool), 0.0)


def _stats(name: str, rgb: np.ndarray) -> ShotStats:
    return picture_stats(name, [(rgb, *NOBODY)])


def test_grass_and_shirts_are_not_a_cast() -> None:
    stats = _stats("a", _scene())
    assert abs(stats.temp) < 0.03 and abs(stats.tint) < 0.03
    assert stats.neutral_share > 0.1


def test_a_known_cast_is_found() -> None:
    warm = _stats("a", _scene((1.08, 1.0, 0.92)))
    assert warm.temp - _stats("a", _scene()).temp == pytest.approx(0.16, abs=0.05)
    green = _stats("a", _scene((0.98, 1.03, 0.98)))
    assert green.tint > _stats("a", _scene()).tint + 0.02


def test_lamps_and_black_do_not_count() -> None:
    plain = _scene()
    lamps = plain.copy()
    lamps[:20, :40] = 1.0
    lamps[170:] = 0.0
    a, b = _stats("a", plain), _stats("a", lamps)
    assert b.level == pytest.approx(a.level, abs=0.03)
    assert b.temp == pytest.approx(a.temp, abs=0.03)


def test_the_subject_counts_more_than_its_size() -> None:
    rgb = np.full((192, 108, 3), 0.7)
    mask = np.zeros((192, 108), dtype=bool)
    mask[80:110, 40:60] = True
    rgb[mask] = 0.3
    with_subject = picture_stats("a", [(rgb, mask, 1.0)])
    without = picture_stats("a", [(rgb, mask, 0.0)])
    assert with_subject.level < 0.55 < 0.65 < without.level


def _write_clip(path: Path, frames: list[np.ndarray]) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30.0, (width, height))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_shot_stats_measure_only_what_the_shot_shows(tmp_path: Path) -> None:
    dark = np.full((192, 320, 3), 60, np.uint8)  # landscape: left half brighter than the right
    dark[:, :160] = 100
    bright = np.clip(dark.astype(int) + 90, 0, 255).astype(np.uint8)
    clip = tmp_path / "clip.mp4"
    _write_clip(clip, [dark] * 45 + [bright] * 45)
    assets = {"a": _asset(proxy_path=str(clip)), "b": _asset(asset_id="b", proxy_path=None)}
    plan = _plan(
        _segment("a", 0.1, 1.2, crop_center_x=1.0),
        _segment("a", 1.7, 2.8, crop_center_x=1.0),
        _segment("a", 0.1, 1.2, crop_center_x=0.0),
        _segment("a", 0.1, 1.2, camera=[CameraKey(t=0.0, zoom=1.5, x=0.2)]),
        _segment("b"),
        _segment("missing"),
    )
    first, later, left, camera, no_proxy, unknown = shot_stats(plan, assets, {})
    assert first.level == pytest.approx(60 / 255, abs=0.03)
    assert later.level == pytest.approx(150 / 255, abs=0.03)
    assert left.level == pytest.approx(100 / 255, abs=0.03)
    assert camera.level == pytest.approx(100 / 255, abs=0.03)
    assert not no_proxy.measured and not unknown.measured


def test_exposure_trim_is_part_of_the_measurement(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _write_clip(clip, [np.full((192, 108, 3), 110, np.uint8)] * 30)
    assets = {"a": _asset(proxy_path=str(clip))}
    plain, lifted = shot_stats(
        _plan(_segment(end=0.9), _segment(end=0.9, exposure_ev=0.5)), assets, {}
    )
    assert lifted.level > plain.level + 0.05


def test_subject_mask_follows_the_window() -> None:
    n = 10
    flat = [0.0] * n
    track = MotionTrack(
        asset_id="a", rate=10.0, cx=[0.25] * n, cy=[0.5] * n, w=[0.2] * n, h=[0.5] * n,
        conf=[0.9] * n, action=flat, cam_x=flat, cam_y=flat, shake=flat, sharp=flat, luma=flat,
        blocked=[0.0] * 9 + [1.0],
    )  # fmt: skip
    mask, trust = grade._subject_mask(track, 0.0, (0, 0, 50, 100), 100, 100)
    assert trust == 0.9
    assert mask[:, :].any(axis=0).nonzero()[0].mean() == pytest.approx(108 / 2, abs=1.5)
    assert grade._subject_mask(track, 0.9, (0, 0, 50, 100), 100, 100)[1] == 0.0
    assert grade._subject_mask(None, 0.0, (0, 0, 50, 100), 100, 100)[1] == 0.0


# --- matching ---------------------------------------------------------------------------------


def _spread(stats: list[ShotStats], name: str) -> float:
    return float(np.std([getattr(s, name) for s in stats]))


def test_matching_brings_shots_together() -> None:
    lights = [
        ((1.05, 1.0, 0.94), 1.0), ((1.0, 1.0, 1.0), 0.85), ((0.95, 1.0, 1.06), 1.05),
        ((1.0, 1.0, 1.0), 1.15), ((0.97, 1.0, 1.03), 0.95),
    ]  # fmt: skip
    pictures = [_scene(cast, light, seed=i) for i, (cast, light) in enumerate(lights)]
    before = [_stats(f"c{i}", p) for i, p in enumerate(pictures)]
    found = match_shots(before, 0.8)
    after = [
        _stats(f"c{i}", apply_color_match(p, m))
        for i, (p, m) in enumerate(zip(pictures, found, strict=True))
    ]
    assert _spread(after, "temp") < 0.6 * _spread(before, "temp")
    assert _spread(after, "level") < 0.8 * _spread(before, "level")


def _shot(name: str, **values: float) -> ShotStats:
    base = {"level": 0.5, "contrast": 0.5, "saturation": 0.2, "neutral_share": 0.2}
    return ShotStats(asset_id=name, frames=6, **{**base, **values})  # type: ignore[arg-type]


def test_corrections_stay_small_and_skin_stays_skin() -> None:
    wild = [
        _shot("a", temp=0.3, tint=0.08, level=0.4, contrast=0.2, saturation=0.05),
        _shot("b", temp=-0.25, tint=-0.08, level=0.6, contrast=0.9, saturation=0.6),
        _shot("c"), _shot("d"), _shot("e", temp=-0.1, tint=0.06),
    ]  # fmt: skip
    for match in match_shots(wild, 1.0):
        gains = np.array([match.gain_r, match.gain_g, match.gain_b])
        assert np.abs(gains - 1.0).max() <= 0.12 + 1e-6
        assert 0.79 <= match.gamma <= 1.27  # half a stop at mid-grey
        assert 0.9 <= match.contrast <= 1.1 and 0.92 <= match.saturation <= 1.08
        turn, magenta = grade._skin_shift(gains)
        assert turn <= 3.1 and magenta <= 3.1


def test_a_clean_shot_is_not_tinted_to_match_a_tinted_reel() -> None:
    shots = [_shot(f"g{i}", tint=0.05) for i in range(4)] + [_shot("clean", tint=0.0)]
    clean = match_shots(shots, 1.0)[-1]
    assert clean.gain_r == pytest.approx(clean.gain_g, abs=1e-3)


def test_two_shots_of_one_clip_get_one_correction() -> None:
    shots = [_shot("a", level=0.46), _shot("b", temp=0.08), _shot("a", level=0.54, temp=0.05)]
    found = match_shots(shots, 0.7)
    assert found[0] == found[2]


def test_day_and_night_are_not_pulled_together() -> None:
    night = [_shot(f"n{i}", level=0.25 + 0.01 * i) for i in range(3)]
    day = [_shot(f"d{i}", level=0.65 + 0.01 * i) for i in range(3)]
    found = match_shots([night[0], day[0], night[1], day[1], night[2], day[2]], 1.0)
    assert all(abs(m.gamma - 1.0) < 0.06 for m in found)


def test_unmeasured_shots_and_zero_strength_stay_neutral() -> None:
    shots = [_shot("a", temp=0.2), ShotStats(asset_id="x"), _shot("b", temp=-0.1)]
    found = match_shots(shots, 0.7)
    assert found[1] == ColorMatch() and found[0] != ColorMatch()
    assert match_shots(shots, 0.0) == [ColorMatch()] * 3
    assert match_shots([], 0.7) == []
    assert match_shots([_shot("a", temp=0.2)], 0.7) == [ColorMatch()]


def test_the_anchor_shot_sets_the_target() -> None:
    shots = [_shot("a", temp=0.1), _shot("b"), _shot("c"), _shot("d", level=0.45)]
    found = match_shots(shots, 0.8, anchor=0)
    assert found[0] == ColorMatch()
    assert all(m.gain_r > 1.0 > m.gain_b for m in found[1:])
