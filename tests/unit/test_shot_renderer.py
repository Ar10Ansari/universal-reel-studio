"""Motion shots: which source frame is shown when, how blur is drawn, and exact lengths.

The clip of the end-to-end tests is tiny and carries its frame number as black and white blocks, so
the tests can read back which source frame every rendered frame shows.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from app.models.media import MediaAsset, MediaType
from app.models.motion import VelocityKey, velocity_offset
from app.models.plan import TimelineSegmentPlan
from engine.motion import shot_renderer as sr
from engine.motion.camera import OUT_H, OUT_W, CameraPath, FloatArray
from engine.rendering.color import ToneMapSettings
from engine.rendering.segments import SegmentJob, render_segment, segment_cache_key

FPS = 30
Frame = npt.NDArray[np.uint8]
needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg is not installed"
)


def _asset(path: str = "C:/f/a.mp4", **changes: object) -> MediaAsset:
    fields: dict[str, object] = {
        "asset_id": "a1",
        "project_id": "p",
        "source_path": path,
        "filename": "a.mp4",
        "sha256_prefix": "ff",
        "file_size_bytes": 9,
        "media_type": MediaType.VIDEO,
        "duration_sec": 20.0,
        "width": 2160,
        "height": 3840,
        "fps": 60.0,
        "has_audio": True,
        "color_transfer": "arib-std-b67",
    }
    return MediaAsset.model_validate({**fields, **changes})


def _seg(source_in: float = 2.0, duration: float = 1.0, **fields: object) -> TimelineSegmentPlan:
    raw = fields.get("velocity") or []
    assert isinstance(raw, list)
    keys = [VelocityKey.model_validate(k) for k in raw]
    played = velocity_offset(keys, duration)
    return TimelineSegmentPlan.model_validate(
        {
            "asset_id": "a1",
            "source_in": source_in,
            "source_out": source_in + played,
            "rationale": "test clip",
            **fields,
        }
    )


def _job(segment: TimelineSegmentPlan, asset: MediaAsset | None = None) -> SegmentJob:
    return sr.preview_job(segment, asset or _asset(), FPS, ToneMapSettings())


def _uneven(count: int, fps: float = 59.88) -> FloatArray:
    """Frame times like a phone writes them: a slightly odd rate on a coarse 1/600 s clock."""
    n = np.arange(count, dtype=np.float64)
    return np.asarray(np.floor(n * 600.0 / fps + 0.5 + (n * 7 % 5 - 2) * 0.6) / 600.0)


def _plan(segment: TimelineSegmentPlan, stamps: FloatArray | None = None) -> sr.ShotPlan:
    job = _job(segment)
    info = sr.SourceInfo(_uneven(600) if stamps is None else stamps, 0, False)
    times = np.arange(job.frame_count, dtype=np.float64) / FPS
    return sr.plan_shot(job, times, info, sr.SourceClock(job))


# --- choosing source frames ------------------------------------------------------------------


@pytest.mark.parametrize("start", [0.0, 0.7371, 1.0, 2.4519, 4.0])
def test_half_speed_shows_every_uneven_source_frame_once(start: float) -> None:
    stamps = _uneven(600)
    wanted = start + 0.5 * np.arange(60) / FPS
    chosen = sr.pick_frames(wanted, stamps)
    assert np.all(np.diff(chosen) == 1)
    assert np.abs(stamps[chosen] - wanted).max() <= 0.66 / 59.0


def test_a_pinned_moment_gets_its_nearest_frame() -> None:
    stamps = _uneven(600)
    wanted = 1.0083 + 0.5 * np.arange(60) / FPS
    for n in range(5, 60, 7):
        pinned = np.zeros(60, dtype=bool)
        pinned[n] = True
        chosen = sr.pick_frames(wanted, stamps, pinned)
        assert chosen[n] == int(np.argmin(np.abs(stamps - wanted[n])))
        assert np.all(np.diff(chosen) >= 0)


def test_a_real_hole_in_the_footage_repeats_a_frame_but_never_skips_one() -> None:
    stamps = np.delete(np.arange(200) / 60.0, [40, 41, 90])
    chosen = sr.pick_frames(0.5 + 0.5 * np.arange(60) / FPS, stamps)
    assert set(np.diff(chosen)) <= {0, 1}


def test_the_clock_follows_velocity_and_stands_still_in_the_freeze() -> None:
    keys = [{"t": 0.0, "speed": 1.5}, {"t": 0.4, "speed": 0.5}]
    clock = sr.SourceClock(_job(_seg(velocity=keys, freeze_at_end_sec=0.5)))
    models = [VelocityKey.model_validate(k) for k in keys]
    shown = clock.source(np.array([0.0, 0.3, 1.0, 1.4]))
    assert shown[1] == pytest.approx(2.0 + velocity_offset(models, 0.3))
    assert shown[2] == pytest.approx(2.0 + velocity_offset(models, 1.0))
    assert shown[3] == pytest.approx(shown[2])


def test_the_clock_honours_the_older_constant_speed() -> None:
    clock = sr.SourceClock(_job(_seg(duration=2.0, speed=2.0, shutter=0.5)))
    assert clock.source(np.array([0.0, 0.5])) == pytest.approx([2.0, 3.0])


def test_seeking_steps_back_for_frames_stored_behind_a_key_frame() -> None:
    info = sr.SourceInfo(np.arange(200) / 60.0, 0, False, keys=((0.0, -0.05), (2.0, 1.92)))
    assert info.safe_seek(1.95, 1.96) < 1.92  # shown before the key frame, stored after it
    assert info.safe_seek(2.01, 2.02) == 2.01
    assert info.safe_seek(1.5, 1.51) == 1.5


# --- planning --------------------------------------------------------------------------------


def test_the_working_picture_is_never_enlarged_and_holds_the_closest_framing() -> None:
    wide = _plan(_seg(camera=[{"t": 0.0, "zoom": 1.0}])).work
    assert (wide.scaled_w, wide.scaled_h) == (1080, 1920)
    close = _plan(_seg(camera=[{"t": 0.0, "zoom": 1.5, "x": 0.4}])).work
    assert (close.scaled_w, close.scaled_h) == (1620, 2880)
    assert close.width < 1100  # cropped to what the camera sees
    extreme = _plan(_seg(camera=[{"t": 0.0, "zoom": 3.0}])).work
    assert (extreme.scaled_w, extreme.scaled_h) == (2160, 3840)


def test_a_resting_camera_copies_whole_pixels() -> None:
    plan = _plan(_seg(camera=[{"t": 0.0, "zoom": 1.3, "x": 0.41, "y": 0.57}]))
    matrix = plan.frames[3].matrices[0]
    assert matrix == pytest.approx(np.round(matrix), abs=1e-9)


def test_slow_motion_stays_crisp_and_fast_playback_is_swept() -> None:
    keys = [{"t": 0.0, "speed": 2.5}, {"t": 0.3, "speed": 2.5}, {"t": 0.6, "speed": 0.5}]
    plan = _plan(_seg(velocity=keys, shutter=0.5))
    assert all(f.sweep is not None for f in plan.frames[1:8])
    assert all(f.sweep is None and len(f.sources) == 1 for f in plan.frames[18:])
    lengths = [0.0 if f.sweep is None else f.sweep[1] - f.sweep[0] for f in plan.frames[1:]]
    assert np.abs(np.diff(lengths)).max() < 1.0  # the blur does not switch on with a jump
    assert all(f.sweep is None for f in _plan(_seg(velocity=keys)).frames)  # closed shutter


def test_a_whip_is_one_long_box_and_a_push_a_two_pass_streak() -> None:
    whip = _plan(_seg(join_out={"kind": "whip", "direction": "left", "sec": 0.2})).frames
    assert whip[-1].streak is not None and whip[-1].streak[0] > 200
    assert whip[-1].streak[1] == 1
    push = _plan(_seg(join_in={"kind": "push", "sec": 0.2})).frames
    assert push[0].fine is not None
    assert len(push[0].matrices) * len(push[0].fine) >= 24
    assert len(push[10].matrices) == 1


# --- drawing ---------------------------------------------------------------------------------


def _still(matrix: FloatArray | None = None, **changes: object) -> sr.FramePlan:
    eye = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) if matrix is None else matrix
    fields: dict[str, object] = {"sources": (0,), "matrices": eye[None], "gain": 1.0, **changes}
    return sr.FramePlan(**fields)  # type: ignore[arg-type]


def test_an_untouched_frame_is_copied_exactly() -> None:
    frame = np.random.default_rng(1).integers(0, 255, (96, 54, 3), dtype=np.uint8)
    assert np.array_equal(sr.FrameMaker(54, 96).make(_still(), [frame]), frame)


def test_blur_adds_up_light_not_code_values() -> None:
    frame = np.zeros((40, 200, 3), dtype=np.uint8)
    frame[:, 95:105] = 250
    made = sr.FrameMaker(200, 40).make(_still(streak=(41, 1)), [frame])
    line = made[20, :, 0].astype(float)
    expected = 250.0 * np.sqrt(10 / 41)  # a quarter of the light looks like half the brightness
    assert line[100] == pytest.approx(expected, abs=3.0)
    assert line[60] == 0.0
    assert np.abs(np.diff(line[85:115])).max() < 12.0  # flat, no steps


def test_a_swept_bar_is_one_smear_and_not_two_bars() -> None:
    rng = np.random.default_rng(5)
    ground = np.repeat(rng.integers(20, 50, (480, 270, 1), dtype=np.uint8), 3, axis=2)
    frames = []
    for x in (100, 124):
        frame = ground.copy()
        frame[150:330, x : x + 14] = 230
        frames.append(frame)
    plan = _still(sources=(0, 1), sweep=(0.0, 1.0))
    made = sr.FrameMaker(270, 480).make(plan, frames)
    middle = made[200:280, 100:138].mean(axis=(0, 2))
    assert middle[10:28].min() > 0.7 * middle.max()  # two bars would leave a dark gap here
    assert np.array_equal(made[:80], ground[:80])  # what stands still stays untouched


def test_a_sweep_survives_a_camera_that_zooms_at_the_same_time() -> None:
    maker = sr.FrameMaker(270, 480)
    rng = np.random.default_rng(5)
    frames = [rng.integers(0, 255, (640, 360, 3), dtype=np.uint8) for _ in range(4)]
    for n, density in enumerate((1.33, 1.2, 1.0)):
        matrix = np.array([[density, 0.0, 0.0], [0.0, density, 0.0]])
        plan = _still(matrix, sources=(n, n + 1), sweep=(n + 0.0, n + 1.0))
        assert maker.make(plan, frames[n : n + 2]).shape == (480, 270, 3)


def test_exposure_works_in_light_and_never_clips_hard() -> None:
    assert np.array_equal(sr.exposure_table(1.0), np.arange(256))
    assert sr.exposure_table(0.0).max() == 0
    assert sr.exposure_table(0.5)[200] == pytest.approx(200 * 0.5 ** (1 / 2.2), abs=1.0)
    bright = sr.exposure_table(8.0)
    assert np.all(np.diff(bright.astype(int)) >= 0)
    assert bright[128] > 235
    assert bright[60] < bright[120] < 255


# --- cache key -------------------------------------------------------------------------------


def test_a_shot_without_motion_keeps_its_old_cache_key() -> None:
    # Taken from the engine before motion existed; changing it would throw away every cached clip.
    assert segment_cache_key(_job(_seg(duration=2.0))) == "5a5bc5fa9e37864c"


def test_every_motion_field_changes_the_cache_key_but_the_story_role_does_not() -> None:
    changes: list[dict[str, Any]] = [
        {},
        {"velocity": [{"t": 0.0, "speed": 1.0}]},
        {"camera": [{"t": 0.0, "zoom": 1.1}]},
        {"camera": [{"t": 0.0, "zoom": 1.2}]},
        {"punches": [{"t": 0.2}]},
        {"join_in": {"kind": "whip", "direction": "left"}},
        {"join_out": {"kind": "whip", "direction": "left"}},
        {"match": {"gamma": 1.1}},
        {"sound_anchor": {"t": 0.1, "source_sec": 2.1}},
        {"shutter": 0.5},
    ]
    keys = [segment_cache_key(_job(_seg(**c))) for c in changes]
    assert len(set(keys)) == len(keys)
    with_role = _seg(shutter=0.5, role="hook")
    assert segment_cache_key(_job(with_role)) == keys[-1]


# --- attempts and fallbacks ------------------------------------------------------------------


@pytest.fixture
def attempts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[bool, str]]:
    """Replaces the real work; every call is logged as (used the GPU decoder, encoder)."""
    log: list[tuple[bool, str]] = []
    info = sr.SourceInfo(_uneven(600), 0, False)

    def prepare(
        job: SegmentJob, times: FloatArray, _ffmpeg: str, w: int, h: int
    ) -> tuple[sr.ShotPlan, sr.SourceInfo]:
        return sr.plan_shot(job, times, info, sr.SourceClock(job), w, h), info

    def sound(job: SegmentJob, *_: object) -> npt.NDArray[np.float32]:
        return np.zeros((10, 2), dtype=np.float32)

    monkeypatch.setattr(sr, "_prepare", prepare)
    monkeypatch.setattr(sr, "shot_sound", sound)
    monkeypatch.setattr(sr, "colour_filters", lambda *_: ["null"])
    monkeypatch.setattr(sr, "finish_filters", lambda *_: [])
    return log


def _fake_render(
    log: list[tuple[bool, str]], fails: Callable[[bool, str], str | None]
) -> Callable[..., dict[str, float]]:
    def run(
        _plan: sr.ShotPlan, decode: list[str], encode: list[str], _guard: object
    ) -> dict[str, float]:
        gpu, encoder = "cuda" in decode, encode[encode.index("-c:v") + 1]
        log.append((gpu, encoder))
        Path(encode[-1]).write_bytes(b"x" * 4096)
        stage = fails(gpu, encoder)
        if stage:
            raise sr.StageError(stage, "broken")
        return {}

    return run


def test_each_side_falls_back_on_its_own(
    attempts: list[tuple[bool, str]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fails(gpu: bool, encoder: str) -> str | None:
        return "decode" if gpu else ("encode" if encoder == "h264_nvenc" else None)

    monkeypatch.setattr(sr, "_render_once", _fake_render(attempts, fails))
    out, hit = sr.render_motion_segment(_job(_seg(shutter=0.5)), tmp_path, "h264_nvenc", "ffmpeg")
    assert not hit and out.exists()
    assert attempts == [(True, "h264_nvenc"), (False, "h264_nvenc"), (False, "libx264")]
    assert [p.name for p in tmp_path.iterdir()] == [out.name]
    assert sr.render_motion_segment(_job(_seg(shutter=0.5)), tmp_path, "x", "ffmpeg") == (out, True)


def test_a_shot_that_cannot_be_rendered_raises_and_leaves_nothing_behind(
    attempts: list[tuple[bool, str]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sr, "_render_once", _fake_render(attempts, lambda *_: "encode"))
    with pytest.raises(RuntimeError, match="motion render failed"):
        sr.render_motion_segment(_job(_seg(shutter=0.5)), tmp_path, "h264_nvenc", "ffmpeg")
    assert len(attempts) == 2
    assert list(tmp_path.iterdir()) == []


def test_the_guard_reports_a_timeout_as_a_failed_attempt_and_a_cancel_as_the_end() -> None:
    with pytest.raises(sr.StageError, match="timed out") as late:
        sr._Guard(0.0).check("decode")
    assert late.value.stage == "decode"
    with pytest.raises(sr.RenderCancelled):
        sr._Guard(float("inf"), lambda: True).check("decode")


# --- end to end on a tiny clip ---------------------------------------------------------------

CLIP_W, CLIP_H, CLIP_FRAMES = 180, 320, 90


def _numbered(n: int) -> Frame:
    frame = np.full((CLIP_H, CLIP_W, 3), 90, dtype=np.uint8)
    for bit in range(8):
        frame[140:180, 10 + bit * 20 : 30 + bit * 20] = 255 if n >> bit & 1 else 0
    return frame


def _number(frame: Frame) -> int:
    k = frame.shape[1] / CLIP_W
    spots = [frame[round(160 * k), round((20 + bit * 20) * k)].mean() for bit in range(8)]
    return sum(1 << bit for bit, level in enumerate(spots) if level > 128)


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> MediaAsset:
    """1.5 s at about 60 fps with uneven frame times and a click every half second."""
    folder = tmp_path_factory.mktemp("clip")
    sound = np.zeros(int(1.5 * 48000), dtype="<f4")
    for at in (24000, 48000):
        sound[at : at + 24] = 0.8
    sound.tofile(folder / "clicks.f32")
    path = folder / "clip.mov"
    pictures = b"".join(_numbered(n).tobytes() for n in range(CLIP_FRAMES))
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-video_size", f"{CLIP_W}x{CLIP_H}", "-framerate", "60", "-i", "-",
        "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", str(folder / "clicks.f32"),
        "-vf", "settb=1/600,setpts='floor(N*10.02+1.5+(mod(N*7,5)-2)*0.6)'",
        "-fps_mode", "passthrough", "-enc_time_base", "1/600", "-video_track_timescale", "600",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-bf", "2", "-g", "30",
        "-pix_fmt", "yuv420p", "-threads", "2", "-c:a", "pcm_s16le", str(path),
    ]  # fmt: skip
    subprocess.run(cmd, input=pictures, check=True, capture_output=True)
    return _asset(str(path), width=CLIP_W, height=CLIP_H, duration_sec=1.5, color_transfer="bt709")


def _picture_frames(path: Path) -> Frame:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, OUT_H, OUT_W, 3)


def _samples(path: Path) -> npt.NDArray[np.float32]:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4")


@needs_ffmpeg
def test_a_slow_shot_has_exact_length_even_steps_and_its_sound_on_time(
    clip: MediaAsset, tmp_path: Path
) -> None:
    segment = _seg(
        0.35, 0.8, velocity=[{"t": 0.0, "speed": 0.5}], sound_anchor={"t": 0.3, "source_sec": 0.5}
    )
    # An unknown encoder is a real failure of FFmpeg: libx264 has to take over.
    out, hit = render_segment(_job(segment, clip), tmp_path, "h264_nonsense", "ffmpeg", False)
    assert not hit
    numbers = [_number(f) for f in _picture_frames(out)]
    assert len(numbers) == 24
    assert set(np.diff(numbers)) == {1}
    assert numbers[0] == pytest.approx(0.35 * 59.88, abs=1.0)
    sound = _samples(out)
    assert len(sound) == 24 * 1600
    assert int(np.argmax(np.abs(sound) > 0.4)) == pytest.approx(0.3 * 48000, abs=48)
    assert [p.name for p in tmp_path.glob("seg_*")] == [out.name]


@needs_ffmpeg
def test_the_intermediate_matches_the_plain_ones_so_both_can_be_joined(
    clip: MediaAsset, tmp_path: Path
) -> None:
    wanted = "codec_name,width,height,pix_fmt,color_space,color_range,sample_rate,channels"

    def streams(segment: TimelineSegmentPlan) -> object:
        out, _ = render_segment(_job(segment, clip), tmp_path, "libx264", "ffmpeg", False)
        cmd = ["ffprobe", "-v", "error", "-show_entries", f"stream={wanted},r_frame_rate"]
        done = subprocess.run([*cmd, "-of", "json", str(out)], check=True, capture_output=True)
        return json.loads(done.stdout)["streams"]

    assert streams(_seg(0.2, 0.2)) == streams(_seg(0.2, 0.2, camera=[{"t": 0.0}]))


@needs_ffmpeg
def test_a_cancelled_render_stops_and_cleans_up(clip: MediaAsset, tmp_path: Path) -> None:
    calls = 0

    def cancel() -> bool:
        nonlocal calls
        calls += 1
        return calls > 12

    job = _job(_seg(0.2, 1.0, shutter=0.5), clip)
    with pytest.raises(sr.RenderCancelled):
        sr.render_motion_segment(job, tmp_path, "libx264", "ffmpeg", False, cancel)
    assert list(tmp_path.glob("seg_*")) == []


@needs_ffmpeg
def test_preview_frames_come_back_in_the_order_asked_for(clip: MediaAsset) -> None:
    segment = _seg(0.3, 0.8, velocity=[{"t": 0.0, "speed": 0.5}], camera=[{"t": 0.0}])
    tone = ToneMapSettings()
    every = [_number(f) for f in sr.render_frames(segment, clip, FPS, tone, width=360)]
    some = sr.render_frames(segment, clip, FPS, tone, times=[0.5, 0.1], width=360)
    assert some.shape == (2, 640, 360, 3)
    assert [_number(f) for f in some] == [every[15], every[3]]
    assert sr.render_frames(segment, clip, FPS, tone, times=[]).shape[0] == 0


def test_a_long_camera_path_reports_its_joins() -> None:
    camera = CameraPath(_seg(join_out={"kind": "whip", "sec": 0.2}), 1.0, FPS, 2160, 3840)
    assert camera.in_join(np.array([0.5, 0.9])).tolist() == [False, True]
