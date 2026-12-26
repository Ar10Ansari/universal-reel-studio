"""The finished-picture inspection on small made-up reels: clean ones pass, damaged ones do not."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from app.models.media import MediaAsset, MediaType
from app.models.motion import CameraKey, JoinHalf, MotionTrack, VelocityKey
from app.models.plan import (
    BeatLock,
    EditDecisionPlan,
    PlatformTarget,
    SoundDesignSpec,
    TimelineSegmentPlan,
)
from engine.quality_control import picture_qc as pq

FPS = 30.0
W, H = 270, 480
SHOT = 24  # frames per shot
CUES = [("impact_a", 0.8), ("impact_b", 2.4)]
Frame = NDArray[np.uint8]
Mix = NDArray[np.float32]


# --- a made-up reel -------------------------------------------------------------------------------


def _scene(seed: int) -> NDArray[np.float32]:
    """A wide picture (B, G, R) with large shapes and fine grain, of middle brightness."""
    rng = np.random.default_rng(seed)
    big = cv2.resize(rng.uniform(30, 200, (9, 7, 3)).astype(np.float32), (W + 120, H + 60),
                     interpolation=cv2.INTER_CUBIC)  # fmt: skip
    grain = cv2.GaussianBlur(rng.normal(0, 60, (H + 60, W + 120)).astype(np.float32), (0, 0), 0.8)
    picture = big + grain[..., None]
    return np.asarray(picture * (105.0 / picture.mean()), dtype=np.float32)


def _clip(seed: int, frames: int = 60, speed: float = 1.5, sway: float = 25.0) -> list[Frame]:
    """A camera panning over the scene, a dark figure moving in it."""
    scene, out = _scene(seed), []
    for i in range(frames):
        shift = np.float32([[1, 0, 5 + i * speed], [0, 1, 20]])
        how = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        picture = cv2.warpAffine(scene, shift, (W, H), flags=how)
        x = int(W * 0.5 + sway * np.sin(i / 7.0))
        cv2.rectangle(picture, (x - 30, 150), (x + 30, 360), (60, 40, 150), -1)
        out.append(np.clip(picture, 0, 255).astype(np.uint8))
    return out


def _yuv(picture: Frame) -> Frame:
    """Planar 4:2:0 in video levels, as the decoder hands it over."""
    rgb = picture[..., ::-1].astype(np.float32) / 255.0
    y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    small = cv2.resize(np.dstack([(rgb[..., 2] - y) / 1.8556, (rgb[..., 0] - y) / 1.5748]),
                       (W // 2, H // 2), interpolation=cv2.INTER_AREA)  # fmt: skip
    out = np.empty((H * 3 // 2, W), np.uint8)
    out[:H] = np.clip(np.rint(16 + 219 * y), 0, 255)
    out[H:] = np.clip(np.rint(128 + 224 * small.transpose(2, 0, 1)), 0, 255).reshape(H // 2, W)
    return out


def _plan(shots: int = 5, **extra: object) -> EditDecisionPlan:
    roles = ["prep", "prep", "hero", "action", "action"]
    segments = [
        TimelineSegmentPlan(
            asset_id=f"c{i}", source_in=0.2, source_out=0.2 + SHOT / FPS, rationale="test",
            role=roles[i % 5], camera=[CameraKey(t=0.0)],
        )
        for i in range(shots)
    ]  # fmt: skip
    fields: dict[str, object] = {
        "reel_id": "r", "project_id": "p", "title": "t",
        "platform_targets": [PlatformTarget.INSTAGRAM_REELS], "target_duration_sec": 4.0,
        "genre": "education", "style_preset": "x", "edit_style": "talk_clean",
        "hook_rationale": "test", "timeline_segments": segments,
        "sound_design": SoundDesignSpec(sfx_cues=[
            {"cue": name, "time_sec": round(at - _peak(name), 4), "gain_db": -6.0,
             "peak_at_sec": at} for name, at in CUES
        ]),
        **extra,
    }  # fmt: skip
    return EditDecisionPlan.model_validate(fields)


def _peak(name: str) -> float:
    sound = pq._cue_sound(name)
    assert sound is not None
    return sound[1]


def _asset(i: int, proxy: str = "") -> MediaAsset:
    return MediaAsset(
        asset_id=f"c{i}", project_id="p", source_path=f"/none/{i}.mov", filename=f"{i}.mov",
        sha256_prefix="0", file_size_bytes=1, media_type=MediaType.VIDEO, duration_sec=2.0,
        width=1080, height=1920, fps=FPS, proxy_path=proxy or None,
    )  # fmt: skip


def _track(i: int, x: float = 0.5, h: float = 0.44) -> MotionTrack:
    n = 30
    even = [0.0] * n
    return MotionTrack(
        asset_id=f"c{i}", rate=15.0, cx=[x] * n, cy=[0.53] * n, w=[0.22] * n, h=[h] * n,
        conf=[1.0] * n, action=[0.5] * n, cam_x=even, cam_y=even, shake=even, sharp=[0.5] * n,
        luma=[0.5] * n, blocked=even,
    )  # fmt: skip


@pytest.fixture(scope="module")
def clips() -> list[list[Frame]]:
    return [_clip(seed) for seed in (3, 11, 27, 40, 58)]


@pytest.fixture(scope="module")
def reel(clips: list[list[Frame]]) -> list[Frame]:
    return [f for clip in clips for f in clip[6 : 6 + SHOT]]


@pytest.fixture(scope="module")
def mix() -> Mix:
    """Quiet noise as music, with the two designed sounds where the plan puts them."""
    rate = pq.AUDIO_RATE
    out = np.random.default_rng(5).normal(0.0, 0.05, (4 * rate, 2))
    for name, at in CUES:
        found = pq._cue_sound(name)
        assert found is not None
        sound = found[0][: rate]
        first = round((at - found[1]) * rate)
        part = sound[: len(out) - first]
        out[first : first + len(part)] += 0.5 * part
    return out.astype(np.float32)


def _inspect(
    frames: list[Frame], sound: Mix | None, plan: EditDecisionPlan | None = None,
    tracks: dict[str, MotionTrack] | None = None,
) -> pq.PictureReport:  # fmt: skip
    """The whole inspection, with the decoder replaced by frames from memory."""
    plan = plan or _plan()
    cuts = [i * SHOT / FPS for i in range(len(plan.timeline_segments))]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pq, "_probe_size", lambda *_: (W, H))
        patch.setattr(pq, "_decode", lambda *_: (_yuv(f) for f in frames))
        patch.setattr(pq, "_read_sound", lambda *_: sound)
        return pq.inspect_picture(
            Path("reel.mp4"), plan, cuts, FPS, tracks, {f"c{i}": _asset(i) for i in range(5)}
        )


@pytest.fixture(scope="module")
def clean(reel: list[Frame], mix: Mix) -> pq.PictureReport:
    return _inspect(reel, mix, tracks={f"c{i}": _track(i) for i in range(5)})


def _check(report: pq.PictureReport, name: str) -> pq.PictureCheck:
    found = report.check(name)
    assert found is not None
    return found


def _gain(frame: Frame, stops: float) -> Frame:
    light = (frame / 255.0) ** 2.4 * 2.0**stops
    return np.asarray(np.clip(light, 0, 1) ** (1 / 2.4) * 255, dtype=np.uint8)


# --- whole reels ----------------------------------------------------------------------------------


def test_clean_reel_passes(clean: pq.PictureReport) -> None:
    failed = {c.name for c in clean.failed}
    assert failed == {"follows_plan"}, "\n".join(clean.lines())  # there are no proxies here
    assert _check(clean, "follows_plan").status == "unmeasured" and not clean.passed
    assert _check(clean, "cuts_on_plan").measured["on_time"] == 4
    assert _check(clean, "designed_sounds").measured["heard_on_time"] == 2
    assert _check(clean, "real_slow_motion").status == "not_applicable"
    assert len(clean.shots) == 5 and clean.look is not None


def test_scorecard_is_flat_and_honest(clean: pq.PictureReport) -> None:
    card = pq.craft_scorecard(clean)
    assert card["shots"] == 5.0 and card["score.cuts_on_plan"] == 1.0
    assert card["score.follows_plan"] is None  # not measured is not zero in a table
    assert all(v is None or isinstance(v, float) for v in card.values())
    table = pq.scorecard_table(card, {"shots": 7.0})
    assert "shots" in table and "7" in table


def test_stall_late_cut_and_dark_shot_are_found(reel: list[Frame]) -> None:
    bad = list(reel)
    for i in range(6, 16):  # ten times the same frame in shot 1
        bad[i] = reel[6]
    for i in range(6):  # the cut into shot 3 comes 200 ms late
        bad[2 * SHOT + i] = reel[2 * SHOT - 2 - i]
    for i in range(3 * SHOT, 4 * SHOT):  # shot 4 is 1.5 stops darker
        bad[i] = _gain(reel[i], -1.5)
    threads = cv2.getNumThreads()
    report = _inspect(bad, None)
    assert cv2.getNumThreads() == threads  # the caller's setting comes back
    stall = _check(report, "no_frozen_frames")
    assert not stall.passed and stall.shots == [0]
    assert stall.times[0] == pytest.approx(0.23, abs=0.04)
    cuts = _check(report, "cuts_on_plan")
    assert not cuts.passed and 2 in cuts.shots and cuts.measured["largest_offset_frames"] == 6
    light = _check(report, "light_between_shots")
    assert not light.passed and light.shots == [3]
    for name in ("subject_in_frame", "subject_size", "designed_sounds", "opening_sound"):
        check = _check(report, name)  # neither tracks nor sound were given
        assert check.status == "unmeasured" and not check.passed and check.score == 0.0
        assert "Could not be measured" in check.detail


def test_black_gap_strobe_shake_and_bad_sound_are_found(reel: list[Frame], mix: Mix) -> None:
    rng, bad = np.random.default_rng(1), list(reel)
    for i in range(8, 13):
        bad[i] = np.zeros_like(reel[i])
    for i in range(SHOT, 2 * SHOT):
        shift = np.float32([[1, 0, rng.normal(0, 2)], [0, 1, rng.normal(0, 2)]])
        bad[i] = cv2.warpAffine(reel[i], shift, (W, H), borderMode=cv2.BORDER_REPLICATE)
    for i in range(3 * SHOT, 5 * SHOT):
        if (i // 3) % 2:
            bad[i] = np.asarray(0.3 * reel[i] + 0.7 * 255, dtype=np.uint8)
    quiet = mix.copy()
    quiet[: round(1.1 * pq.AUDIO_RATE)] *= 0.004
    plan = _plan()
    cues = [dict(c) for c in plan.sound_design.sfx_cues]
    for key in ("time_sec", "peak_at_sec"):  # planned 0.1 s before it can be heard
        cues[1][key] = float(cues[1][key]) - 0.1
    plan.sound_design.sfx_cues = cues
    report = _inspect(bad, quiet, plan)
    blank = _check(report, "no_blank_frames")
    assert not blank.passed and blank.measured["blank_frames"] == 5
    steady = _check(report, "steady_picture")
    assert not steady.passed and 1 in steady.shots
    flashes = _check(report, "flash_safety")
    assert not flashes.passed and flashes.severity == "error" and flashes.score == 0.0
    assert not _check(report, "opening_sound").passed
    sounds = _check(report, "designed_sounds")
    assert not sounds.passed and "+100 ms" in sounds.detail


def test_repeated_slow_motion_and_a_calm_drop_are_found(clips: list[list[Frame]]) -> None:
    lock = BeatLock(bpm=120, beat_period_sec=0.5, total_beats=8, hero_index=2,
                    hero_time_sec=2 * SHOT / FPS)  # fmt: skip
    plan = _plan(beat_lock=lock)
    segment = plan.timeline_segments[1]
    plan.timeline_segments[1] = segment.model_copy(
        update={"velocity": [VelocityKey(t=0.0, speed=0.5)],
                "source_out": segment.source_in + 0.5 * SHOT / FPS}
    )  # fmt: skip
    frames = clips[0][6 : 6 + SHOT] + [clips[1][6 + i // 2] for i in range(SHOT)]
    for seed in (27, 40, 58):  # after the drop the camera hardly moves
        frames += _clip(seed, SHOT, speed=0.1, sway=2.0)
    report = _inspect(frames, None, plan)
    slow = _check(report, "real_slow_motion")
    assert not slow.passed and slow.shots == [1]
    energy = _check(report, "energy_curve")
    assert energy.status == "measured" and not energy.passed


def test_repetition_unseen_moves_and_bad_framing_are_found(reel: list[Frame]) -> None:
    plan = _plan(edit_style="sport_punchy", genre="sports")
    shots = plan.timeline_segments
    shots[1] = shots[1].model_copy(update={"asset_id": "c0"})
    for i in (1, 2):  # two in a row, and nothing of them can be seen in the frames
        shots[i].join_in = JoinHalf(kind="whip", direction="left", sec=0.16)
    shots[3].camera = [CameraKey(t=0.0, zoom=2.2, x=0.1)]
    tracks = {f"c{i}": _track(i, x=0.85 if i == 3 else 0.5, h=0.12 if i in (2, 4) else 0.44)
              for i in range(5)}  # fmt: skip
    frames = list(reel)
    frames[SHOT : 2 * SHOT] = reel[:SHOT]
    report = _inspect(frames, None, plan, tracks)
    variety = _check(report, "variety")
    assert not variety.passed and 1 in variety.shots
    assert variety.measured["repeated_footage"] == 1
    moves = _check(report, "moves_between_shots")
    assert not moves.passed and moves.measured["in_a_row"] == 1
    assert "cannot be seen" in moves.detail
    assert _check(report, "subject_in_frame").shots == [3]
    assert set(_check(report, "subject_size").shots) >= {2, 4}


# --- parts ----------------------------------------------------------------------------------------


def _shot(track: MotionTrack, **camera: float) -> pq._Shot:
    segment = _plan(1).timeline_segments[0].model_copy(
        update={"camera": [CameraKey(t=0.0, **camera)]}
    )
    return pq._Shot(0, segment, 0, SHOT, FPS, _asset(0), track)


def _view(shot: pq._Shot) -> pq._SubjectView:
    view = pq._subject_view(shot, pq._busy([shot], SHOT))
    assert view is not None
    return view


def test_subject_follows_the_planned_camera() -> None:
    whole = _view(_shot(_track(0)))
    assert whole.inside().min() > 0.99
    assert float(whole.height.mean()) == pytest.approx(0.44 * 1.15, abs=0.01)
    close = _view(_shot(_track(0), zoom=2.0, x=0.5, y=0.53))
    assert float(close.height.mean()) == pytest.approx(2.0 * 0.44 * 1.15, abs=0.02)
    beside = _view(_shot(_track(0, x=0.85), zoom=2.0, x=0.1))
    assert beside.inside().max() < 0.05
    headless = _view(_shot(_track(0), zoom=1.8, y=0.95))
    assert headless.inside(headless.head_line).max() < 0.5


def test_type_over_the_head_is_found() -> None:
    shot = _shot(_track(0))
    plan = _plan(1)
    view = _view(shot)
    top, line = float(view.top[0]) * 1920, float(view.head_line[0]) * 1920

    def judge(box: pq.TextBox) -> pq.PictureCheck:
        reel = object.__new__(pq._Reel)
        reel.plan, reel.shots, reel.subjects = plan, [shot], [view]
        reel.texts, reel.texts_known = [box], True
        plan.captions.enabled = True
        return pq._check_type(reel)

    plan.captions.lines = [_caption()]
    assert not judge(pq.TextBox(0.0, 0.8, 200, top, 680, line - top)).passed
    assert judge(pq.TextBox(0.0, 0.8, 200, 1450, 680, 200)).passed


def _caption() -> object:
    from app.models.plan import CaptionSpec

    kind = CaptionSpec.model_fields["lines"].annotation
    assert kind is not None
    line = kind.__args__[0]
    return line.model_construct(start_sec=0.0, end_sec=0.8, text="hi")


def test_flash_counting_follows_the_general_flash_rule() -> None:
    def turns(values: list[float], area: float = 1.0) -> int:
        light = np.full((len(values), 16, 9), 0.3)
        rows = round(16 * area)
        light[:, :rows] = np.asarray(values)[:, None, None]
        return len(pq._light_turns(light, FPS))

    assert turns([0.2, 0.2, 0.6, 0.6, 0.2, 0.2, 0.6]) == 3
    assert turns([0.2, 0.25, 0.2, 0.25, 0.2]) == 0  # under a tenth of relative luminance
    assert turns([0.85, 1.0, 0.85, 1.0]) == 0  # the darker state is bright already
    assert turns([0.2, 0.6, 0.2, 0.6], area=0.12) == 0  # too small a part of the picture


def test_a_known_sound_is_found_under_louder_music() -> None:
    rate = pq.AUDIO_RATE
    found = pq._cue_sound("tick_a")
    assert found is not None
    sound, peak = found
    rng = np.random.default_rng(2)
    t = np.arange(2 * rate) / rate
    music = np.stack([0.4 * np.sin(2 * np.pi * 70 * t)] * 2, axis=1)
    music += rng.normal(0, 0.01, (2 * rate, 2))
    first = round(0.9 * rate)
    with_cue = music.copy()
    with_cue[first : first + len(sound)] += 0.5 * sound[: len(music) - first]
    hit = pq._find_cue(with_cue.astype(np.float32), sound, 0.9, peak, "tick_a")
    miss = pq._find_cue(music.astype(np.float32), sound, 0.9, peak, "tick_a")
    assert hit is not None and miss is not None
    assert abs(hit.off_ms) < 1.0 and hit.gain == pytest.approx(0.5, abs=0.08)
    assert hit.clearness > 2.0 * pq.CUE_CLEARNESS > 2.0 * miss.clearness


def test_unknown_cue_names_are_no_sounds() -> None:
    assert pq._cue_sound("no_such_sound") is None


def test_a_broken_check_is_unmeasured_not_a_crash() -> None:
    def broken() -> pq.PictureCheck:
        raise ValueError("boom")

    check = pq._safely("x", "X", broken)
    assert check.status == "unmeasured" and not check.passed and "boom" in check.detail


# --- once with real files -------------------------------------------------------------------------


def _write(path: Path, frames: list[Frame]) -> None:
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
        "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v",
        "libx264", "-threads", "2", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_range", "tv", str(path),
    ]  # fmt: skip
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


def test_real_files_are_compared_with_their_proxies(
    clips: list[list[Frame]], reel: list[Frame], tmp_path: Path
) -> None:
    assets = {}
    for i, clip in enumerate(clips):
        _write(tmp_path / f"{i}.mp4", clip[: 6 + SHOT + 4])
        assets[f"c{i}"] = _asset(i, str(tmp_path / f"{i}.mp4"))
    shown = list(reel)
    shown[3 * SHOT : 4 * SHOT] = [np.ascontiguousarray(f[:, ::-1]) for f in reel[:SHOT]]
    video = tmp_path / "reel.mp4"
    _write(video, shown)
    plan = _plan(sound_design=SoundDesignSpec())
    cuts = [i * SHOT / FPS for i in range(5)]
    report = pq.inspect_picture(video, plan, cuts, FPS, None, assets)
    match = _check(report, "follows_plan")
    assert match.shots == [3], match.detail  # another clip than the planned one
    others = [s.match for s in report.shots if s.index != 3]
    assert min(m for m in others if m is not None) > 0.95
    assert _check(report, "opening_sound").status == "unmeasured"  # the file has no sound

    sheet = pq.make_review_sheet(video, plan, cuts, tmp_path / "sheet.jpg", report)
    with Image.open(sheet) as picture:
        assert picture.width > 1200 and picture.height > 400

    with pytest.raises(pq.PictureError):
        pq.inspect_picture(tmp_path / "missing.mp4", plan, cuts, FPS)
