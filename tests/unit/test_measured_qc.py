"""Tests for QC measurements taken from the rendered file itself."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest

import engine.quality_control.checks as qc_checks
import engine.quality_control.creative_qc as creative_qc
from app.models.common import PlatformTarget
from app.models.media import MediaAsset, MediaType
from app.models.plan import (
    CreativeDirectionSummary,
    EditDecisionPlan,
    SoundDesignSpec,
    TimelineSegmentPlan,
)
from app.models.qc import QCCheckResult, QCReport
from engine.quality_control.measured import (
    LoudnessStats,
    PictureStats,
    beat_alignment,
    detect_cut_times,
    measure_loudness,
    measure_picture,
    read_color_tags,
)
from engine.rendering.renderer import RenderResult
from tests.fixtures.media_factory import create_test_video, ensure_ffmpeg_available


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("measured") / "clip.mp4"
    return create_test_video(out, duration_sec=2.0, width=320, height=568)


@pytest.fixture(scope="module")
def white_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("measured_white") / "white.mp4"
    cmd = [
        ensure_ffmpeg_available(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=white:s=320x568:r=30:d=1.5",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-color_range", "tv", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=60, shell=False)
    return out


def test_measure_loudness_returns_finite_numbers(clip: Path) -> None:
    stats = measure_loudness(clip)
    assert stats is not None
    assert math.isfinite(stats.integrated_lufs)
    assert math.isfinite(stats.true_peak_dbtp)
    assert math.isfinite(stats.loudness_range_lu)
    assert -70.0 < stats.integrated_lufs < 0.0
    assert stats.true_peak_dbtp <= 3.0


def test_measure_picture_on_normal_clip(clip: Path) -> None:
    stats = measure_picture(clip, samples=8)
    assert stats is not None
    assert stats.frames_sampled > 0
    assert 0.0 <= stats.mean_luma <= 255.0
    assert 0.0 <= stats.mean_saturation <= 1.0
    assert stats.clipped_high_pct < 90.0


def test_measure_picture_flags_white_clip_as_clipped(white_clip: Path) -> None:
    stats = measure_picture(white_clip, samples=6)
    assert stats is not None
    assert stats.clipped_high_pct > 90.0
    assert stats.crushed_low_pct < 1.0
    assert stats.mean_saturation < 0.05


def test_measure_loudness_none_without_audio(white_clip: Path) -> None:
    assert measure_loudness(white_clip) is None


def test_read_color_tags_returns_pix_fmt(clip: Path) -> None:
    tags = read_color_tags(clip)
    assert tags is not None
    assert tags.pix_fmt.startswith("yuv")


def test_detect_cut_times_finds_known_hard_cut(tmp_path: Path) -> None:
    out = tmp_path / "cut.mp4"
    cmd = [
        ensure_ffmpeg_available(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=320x568:r=30:d=1.0",
        "-f", "lavfi", "-i", "color=c=blue:s=320x568:r=30:d=1.0",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=60, shell=False)
    cuts = detect_cut_times(out)
    assert cuts is not None
    assert len(cuts) == 1
    assert cuts[0] == pytest.approx(1.0, abs=0.1)


def test_detect_cut_times_finds_a_cut_between_shots_that_differ_only_in_colour(
    tmp_path: Path,
) -> None:
    # Rotating the hue leaves the luma plane as it was: scored on YUV planes this cut falls
    # under the threshold, although the two shots are plainly different on screen.
    out = tmp_path / "hue_cut.mp4"
    source = "testsrc2=s=320x568:r=30:d=1.0"
    cmd = [
        ensure_ffmpeg_available(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", source,
        "-f", "lavfi", "-i", f"{source},hue=h=135",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, timeout=60, shell=False)
    assert detect_cut_times(out) == [pytest.approx(1.0, abs=0.05)]


def test_detect_cut_times_empty_on_single_shot(white_clip: Path) -> None:
    assert detect_cut_times(white_clip) == []


def test_silence_is_measured_not_unmeasured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import engine.quality_control.measured as measured

    fake = tmp_path / "silent.mp4"
    fake.write_bytes(b"x")
    stderr = "Summary:\n  I: -70.0 LUFS\n  LRA: 0.0 LU\n  Peak: -inf dBFS\n"
    proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr=stderr)
    monkeypatch.setattr(measured, "_run", lambda cmd: proc)
    stats = measure_loudness(fake, ffmpeg_path="ffmpeg")
    assert stats is not None
    assert stats.integrated_lufs == -70.0
    assert stats.true_peak_dbtp == -120.0
    nan_err = stderr.replace("-70.0 LUFS", "nan LUFS")
    proc_nan = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr=nan_err)
    monkeypatch.setattr(measured, "_run", lambda cmd: proc_nan)
    assert measure_loudness(fake, ffmpeg_path="ffmpeg") is None


def test_beat_alignment() -> None:
    fraction, mean_offset = beat_alignment([0.469, 0.938, 1.40], 128.0, 0.0)
    assert fraction == 1.0
    assert 0.0 <= mean_offset <= 0.06
    assert beat_alignment([], 128.0, 0.0) == (1.0, 0.0)
    off_fraction, off_mean = beat_alignment([0.234], 128.0, 0.0)
    assert off_fraction == 0.0
    assert off_mean == pytest.approx(0.234, abs=1e-6)


def test_missing_file_returns_none(tmp_path: Path) -> None:
    missing = tmp_path / "nope.mp4"
    assert measure_loudness(missing) is None
    assert measure_picture(missing) is None
    assert read_color_tags(missing) is None
    assert detect_cut_times(missing) is None


def _plan_and_render(video: Path) -> tuple[EditDecisionPlan, RenderResult]:
    plan = EditDecisionPlan(
        reel_id="r1",
        project_id="p1",
        title="QC Reel",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=2.0,
        genre="travel",
        style_preset="cinematic",
        hook_text="Opening",
        hook_rationale="test",
        timeline_segments=[
            TimelineSegmentPlan(asset_id="a1", source_in=0.0, source_out=2.0, rationale="test")
        ],
        sound_design=SoundDesignSpec(),
    )
    render = RenderResult(
        reel_id="r1",
        video_path=video,
        secondary_paths={PlatformTarget.INSTAGRAM_REELS: video},
        thumbnail_path=video.with_suffix(".jpg"),
        ass_path=None,
        overlay_placements=[],
        encoder_used="libx264",
        expected_duration_sec=2.0,
    )
    return plan, render


def _asset(video: Path) -> MediaAsset:
    return MediaAsset(
        asset_id="a1",
        project_id="p1",
        source_path=str(video),
        filename=video.name,
        sha256_prefix="abc",
        file_size_bytes=1,
        media_type=MediaType.VIDEO,
        duration_sec=2.0,
    )


def _qc_checks(
    video: Path, monkeypatch: pytest.MonkeyPatch, **patches: object
) -> dict[str, QCCheckResult]:
    for name, value in patches.items():
        monkeypatch.setattr(qc_checks, name, value)
    plan, render = _plan_and_render(video)
    report = qc_checks.run_quality_control(plan, [plan], [_asset(video)], render)
    return {c.name: c for c in report.checks}


def test_qc_unmeasured_loudness_and_picture_fail(
    clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    by_name = _qc_checks(
        clip, monkeypatch, measure_loudness=lambda p: None, measure_picture=lambda p: None
    )
    for name in ("loudness_and_true_peak", "exposure_and_colour"):
        assert by_name[name].passed is False
        assert by_name[name].detail == "unmeasured"


def test_qc_loudness_and_exposure_thresholds(
    clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quiet = LoudnessStats(integrated_lufs=-30.0, true_peak_dbtp=-12.0, loudness_range_lu=2.0)
    blown = PictureStats(
        mean_luma=230.0, clipped_high_pct=40.0, crushed_low_pct=0.0,
        mean_saturation=0.2, frames_sampled=8,
    )
    by_name = _qc_checks(
        clip, monkeypatch, measure_loudness=lambda p: quiet, measure_picture=lambda p: blown
    )
    assert by_name["loudness_and_true_peak"].passed is False
    assert "-30.0 LUFS" in by_name["loudness_and_true_peak"].detail
    assert by_name["exposure_and_colour"].passed is False
    assert "clipped highlights" in by_name["exposure_and_colour"].detail
    hot = LoudnessStats(integrated_lufs=-14.0, true_peak_dbtp=-0.1, loudness_range_lu=2.0)
    good = LoudnessStats(integrated_lufs=-14.0, true_peak_dbtp=-1.5, loudness_range_lu=2.0)
    assert not _qc_checks(clip, monkeypatch, measure_loudness=lambda p: hot)[
        "loudness_and_true_peak"
    ].passed
    assert _qc_checks(clip, monkeypatch, measure_loudness=lambda p: good)[
        "loudness_and_true_peak"
    ].passed


def test_qc_inspect_failure_fails_checks(clip: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    by_name = _qc_checks(
        clip, monkeypatch, _run_ffmpeg_inspect=lambda p, a: (-1, "ffmpeg inspect failed: boom")
    )
    assert by_name["black_frames"].passed is False
    assert "rc=-1" in by_name["black_frames"].detail
    assert "boom" in by_name["black_frames"].detail
    assert by_name["frozen_frames"].passed is False


def test_run_ffmpeg_inspect_reports_timeout(clip: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=120)

    monkeypatch.setattr(subprocess, "run", _boom)
    rc, err = qc_checks._run_ffmpeg_inspect(clip, [])
    assert rc == -1
    assert "timed out" in err


def _creative_checks(video: Path) -> dict[str, tuple[bool, float, str]]:
    plan, render = _plan_and_render(video)
    tech = QCReport(reel_id="r1", output_path=str(video), passed=True, checks=[])
    report = creative_qc.evaluate_creative_quality(
        plan=plan,
        render_result=render,
        tech_qc=tech,
        assets=[_asset(video)],
        scenes=[],
        audio_analyses=[],
    )
    return {c.name: (c.passed, c.score, c.detail) for c in report.checks}


@pytest.mark.parametrize(("licensed", "severity"), [(True, "warning"), (False, "error")])
def test_a_song_that_suits_poorly_is_a_remark_and_an_unlicensed_one_a_failure(
    clip: Path, licensed: bool, severity: str
) -> None:
    plan, render = _plan_and_render(clip)
    # The model refuses an unlicensed mix; the check is the second net, so go around the first.
    sound = SoundDesignSpec().model_copy(
        update={"music_output_mode": "licensed_music_mix", "music_license_verified": licensed}
    )
    direction = CreativeDirectionSummary(music_compatibility_score=0.55)
    report = creative_qc.evaluate_creative_quality(
        plan=plan.model_copy(update={"sound_design": sound, "creative_direction": direction}),
        render_result=render,
        tech_qc=QCReport(reel_id="r1", output_path=str(clip), passed=True, checks=[]),
        assets=[_asset(clip)],
        scenes=[],
        audio_analyses=[],
    )
    check = next(c for c in report.checks if c.name == "music_compatibility")
    assert not check.passed and check.severity == severity
    assert check.weakness in report.weaknesses


def test_creative_qc_unmeasured_when_no_frames(
    clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(creative_qc, "_sample_rendered_frames", lambda p, t: [])
    by_name = _creative_checks(clip)
    for name in ("hook_strength", "graphics", "colour_consistency", "ending_quality"):
        passed, score, detail = by_name[name]
        assert passed is False
        assert score == 0.0
        assert detail.startswith("unmeasured")


def test_creative_qc_partial_sampling_marks_missing_end_frame(
    clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = creative_qc._sample_rendered_frames
    monkeypatch.setattr(creative_qc, "_sample_rendered_frames", lambda p, t: real(p, t)[:-1])
    by_name = _creative_checks(clip)
    passed, score, detail = by_name["ending_quality"]
    assert (passed, score) == (False, 0.0)
    assert detail.startswith("unmeasured")
    assert not by_name["hook_strength"][2].startswith("unmeasured")
    monkeypatch.setattr(creative_qc, "_sample_rendered_frames", lambda p, t: real(p, t)[1:])
    by_name = _creative_checks(clip)
    assert by_name["hook_strength"][2].startswith("unmeasured")
    assert by_name["hook_strength"][:2] == (False, 0.0)
    assert not by_name["ending_quality"][2].startswith("unmeasured")


# --- audible music phase and planned-cut matching ---------------------------------------

import numpy as np  # noqa: E402

import engine.quality_control.measured as measured_qc  # noqa: E402
from engine.music_intelligence import tempo  # noqa: E402
from engine.quality_control.measured import (  # noqa: E402
    CutMatch,
    MusicPhaseStats,
    match_planned_cuts,
    measure_music_phase,
)
from tests.fixtures.media_factory import create_beat_track  # noqa: E402

_BEAT_BPM = 128.0
_BEAT_PERIOD = 60.0 / _BEAT_BPM
_FIRST_BEAT = 0.23  # timeline time of the first kick in the fixture below


@pytest.fixture(scope="module")
def beat_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """12 s mp4 whose audio is a kick on every beat at a known tempo and phase.

    Each third is 4 s = 8.53 beats, so a probe that forgot the window start would disagree
    with itself from window to window.
    """
    folder = tmp_path_factory.mktemp("measured_beat")
    wav = create_beat_track(
        folder / "kick.wav", duration_sec=12.0, bpm=_BEAT_BPM, first_beat_sec=_FIRST_BEAT
    )
    out = folder / "beat.mp4"
    cmd = [
        ensure_ffmpeg_available(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=gray:s=160x284:r=30:d=12", "-i", str(wav),
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, timeout=120, shell=False)
    return out


def test_music_phase_true_grid_is_within_15_ms(beat_clip: Path) -> None:
    stats = measure_music_phase(beat_clip, _BEAT_BPM, _FIRST_BEAT)
    assert isinstance(stats, MusicPhaseStats)
    assert len(stats.offsets_ms) == len(stats.coherences) == 3
    assert all(abs(offset) <= 15.0 for offset in stats.offsets_ms)
    assert all(0.25 <= c <= 1.0 for c in stats.coherences)
    assert stats.worst_abs_ms == max(abs(offset) for offset in stats.offsets_ms)
    assert stats.worst_abs_ms <= 15.0
    assert stats.spread_ms <= 5.0


def test_music_phase_any_beat_of_the_grid_is_a_valid_reference(beat_clip: Path) -> None:
    first = measure_music_phase(beat_clip, _BEAT_BPM, _FIRST_BEAT)
    later = measure_music_phase(beat_clip, _BEAT_BPM, _FIRST_BEAT + 9 * _BEAT_PERIOD)
    assert first is not None and later is not None
    assert later.offsets_ms == pytest.approx(first.offsets_ms, abs=0.01)


def test_music_phase_quarter_beat_shift_reads_as_a_large_offset(beat_clip: Path) -> None:
    quarter_ms = _BEAT_PERIOD * 250.0
    stats = measure_music_phase(beat_clip, _BEAT_BPM, _FIRST_BEAT + _BEAT_PERIOD / 4.0)
    assert stats is not None
    # The plan expects the beat a quarter later than it is heard: every window reads early.
    assert all(offset == pytest.approx(-quarter_ms, abs=15.0) for offset in stats.offsets_ms)
    assert stats.worst_abs_ms > 90.0
    assert stats.spread_ms <= 5.0  # a constant shift, not a drift


def test_music_phase_half_beat_shift_does_not_fake_a_spread(beat_clip: Path) -> None:
    stats = measure_music_phase(beat_clip, _BEAT_BPM, _FIRST_BEAT + _BEAT_PERIOD / 2.0)
    assert stats is not None
    # Offsets sit at the wrap point (+-period/2) and may carry either sign.
    assert stats.worst_abs_ms > _BEAT_PERIOD * 500.0 - 15.0
    assert stats.spread_ms <= 5.0


@pytest.mark.parametrize("factor", [1.02, 0.98])
def test_music_phase_wrong_tempo_drifts_between_windows(beat_clip: Path, factor: float) -> None:
    stats = measure_music_phase(beat_clip, _BEAT_BPM * factor, _FIRST_BEAT)
    assert stats is None or stats.spread_ms > 30.0


def test_music_phase_unmeasurable_inputs_return_none(
    beat_clip: Path, white_clip: Path, tmp_path: Path
) -> None:
    assert measure_music_phase(white_clip, _BEAT_BPM, 0.0) is None  # no audio stream
    assert measure_music_phase(tmp_path / "missing.mp4", _BEAT_BPM, 0.0) is None
    assert measure_music_phase(beat_clip, 0.0, 0.0) is None
    assert measure_music_phase(beat_clip, math.nan, 0.0) is None
    assert measure_music_phase(beat_clip, _BEAT_BPM, math.inf) is None
    assert measure_music_phase(beat_clip, _BEAT_BPM, 0.0, windows=0) is None
    # 1 s windows hold two beats: too short to tell a grid from a single hit.
    assert measure_music_phase(beat_clip, _BEAT_BPM, _FIRST_BEAT, windows=12) is None
    # No window reaches the bar: unmeasured, never a pass.
    assert measure_music_phase(beat_clip, _BEAT_BPM, _FIRST_BEAT, min_coherence=1.01) is None
    assert measure_music_phase(beat_clip, _BEAT_BPM, 0.0, ffmpeg_path="no-such-ffmpeg") is None


def test_music_phase_skips_silent_window_and_keeps_timeline_times(
    beat_clip: Path, tmp_path: Path
) -> None:
    out = tmp_path / "late_music.mp4"
    cmd = [
        ensure_ffmpeg_available(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(beat_clip), "-c:v", "copy",
        "-af", "volume=enable='lt(t,4)':volume=0", "-c:a", "aac", "-b:a", "192k", str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, timeout=120, shell=False)
    stats = measure_music_phase(out, _BEAT_BPM, _FIRST_BEAT)
    assert stats is not None
    assert len(stats.offsets_ms) == 2  # the muted first third carries no beat
    assert stats.worst_abs_ms <= 15.0


def test_music_phase_is_read_on_the_timeline_when_audio_starts_late(
    beat_clip: Path, tmp_path: Path
) -> None:
    out = tmp_path / "audio_late.mp4"
    cmd = [
        ensure_ffmpeg_available(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(beat_clip), "-itsoffset", "0.1", "-i", str(beat_clip),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-t", "12", str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, timeout=120, shell=False)
    # The kicks now land 0.1 s later on the timeline, whatever the stream's own start time.
    moved = measure_music_phase(out, _BEAT_BPM, _FIRST_BEAT + 0.1)
    assert moved is not None and moved.worst_abs_ms <= 15.0
    stale = measure_music_phase(out, _BEAT_BPM, _FIRST_BEAT)
    assert stale is not None
    assert all(offset == pytest.approx(100.0, abs=15.0) for offset in stale.offsets_ms)


def test_match_planned_cuts_counts_matches_and_leftover_detections() -> None:
    result = match_planned_cuts(
        detected=[1.01, 2.5, 2.98, 7.0], planned=[1.0, 2.0, 3.0, 4.0], tolerance_sec=0.05
    )
    assert result == CutMatch(
        planned=4, matched=2, unmatched_detections=2, mean_offset_ms=pytest.approx(15.0)
    )


def test_match_planned_cuts_empty_lists() -> None:
    assert match_planned_cuts([], [], 0.05) == CutMatch(0, 0, 0, 0.0)
    assert match_planned_cuts([], [1.0, 2.0], 0.05) == CutMatch(2, 0, 0, 0.0)
    # Detections without a plan are reported, and nothing is scored from them.
    assert match_planned_cuts([0.4, 1.7, 3.3], [], 0.05) == CutMatch(0, 0, 3, 0.0)


def test_match_planned_cuts_uses_each_detection_once_and_prefers_the_nearest() -> None:
    # One detection between two planned cuts serves only the closer one.
    shared = match_planned_cuts(detected=[1.03], planned=[1.0, 1.04], tolerance_sec=0.05)
    assert shared == CutMatch(2, 1, 0, pytest.approx(10.0))
    # Two detections near one planned cut: the nearer is the match, the other is left over.
    double = match_planned_cuts(detected=[2.04, 1.99], planned=[2.0], tolerance_sec=0.05)
    assert double == CutMatch(1, 1, 1, pytest.approx(10.0))


def test_match_planned_cuts_respects_tolerance_and_input_order() -> None:
    assert match_planned_cuts([1.05], [1.0], 0.05).matched == 1  # the edge counts
    assert match_planned_cuts([1.051], [1.0], 0.05) == CutMatch(1, 0, 1, 0.0)
    unsorted = match_planned_cuts(
        detected=[5.02, 0.99, 3.0], planned=[3.0, 1.0, 5.0], tolerance_sec=0.05
    )
    assert unsorted == CutMatch(3, 3, 0, pytest.approx(10.0))


def test_match_planned_cuts_on_a_rendered_file(clip: Path) -> None:
    detected = detect_cut_times(clip)
    assert detected is not None
    result = match_planned_cuts(detected, [1.0], tolerance_sec=1.5 / 30.0)
    assert result.planned == 1
    assert result.matched + result.unmatched_detections == len(detected)


def _fake_probe(
    monkeypatch: pytest.MonkeyPatch, window_sec: float, readings: list[tuple[float, float]]
) -> list[tuple[int, int, float]]:
    """Feed measure_music_phase silent windows and scripted (phase, coherence) readings."""
    calls: list[tuple[int, int, float]] = []
    total = round(window_sec * 22050) * len(readings)
    monkeypatch.setattr(measured_qc, "_decode_mono", lambda path, ffmpeg: np.zeros(total))

    def beat_phase(samples: np.ndarray, sr: int, bpm: float) -> tuple[float, float]:
        calls.append((len(samples), sr, bpm))
        return readings[len(calls) - 1]

    monkeypatch.setattr(tempo, "beat_phase", beat_phase, raising=False)
    return calls


def test_music_phase_window_arithmetic_with_scripted_probe(
    clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 120 BPM, beats at 0.1 + 0.5 k on the timeline; windows start at 0, 3.3 and 6.6 s, so the
    # same grid is heard 0.1, 0.3 and 0.0 s into each window.  The middle one is incoherent.
    calls = _fake_probe(monkeypatch, 3.3, [(0.1, 0.9), (0.3, 0.2), (0.0, 0.5)])
    stats = measure_music_phase(clip, 120.0, 0.1, ffmpeg_path="ffmpeg")
    assert calls == [(72765, 22050, 120.0)] * 3
    assert stats is not None
    assert stats.offsets_ms == pytest.approx((0.0, 0.0), abs=1e-6)
    assert stats.coherences == (0.9, 0.5)
    assert stats.worst_abs_ms == pytest.approx(0.0, abs=1e-6)
    assert stats.spread_ms == pytest.approx(0.0, abs=1e-6)


def test_music_phase_spread_is_measured_around_the_beat_circle(
    clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # +240 ms and -240 ms at a 500 ms period are 20 ms apart, not 480.
    _fake_probe(monkeypatch, 3.3, [(0.34, 0.9), (0.06, 0.9)])
    stats = measure_music_phase(clip, 120.0, 0.1, windows=2, ffmpeg_path="ffmpeg")
    assert stats is not None
    assert stats.offsets_ms == pytest.approx((240.0, -240.0), abs=1e-6)
    assert stats.worst_abs_ms == pytest.approx(240.0, abs=1e-6)
    assert stats.spread_ms == pytest.approx(20.0, abs=1e-6)


def test_music_phase_ignores_unusable_probe_readings(
    clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_probe(monkeypatch, 3.3, [(math.nan, 0.9), (0.3, math.nan), (0.0, 1.2)])
    stats = measure_music_phase(clip, 120.0, 0.1, ffmpeg_path="ffmpeg")
    assert stats is not None
    assert stats.offsets_ms == pytest.approx((0.0,), abs=1e-6)
    assert stats.coherences == (1.0,)
    assert stats.spread_ms == 0.0


def test_no_beat_in_the_sound_is_told_apart_from_sound_that_was_never_examined(
    beat_clip: Path, white_clip: Path, tmp_path: Path
) -> None:
    from engine.quality_control.measured import find_music_phase

    stats, examined = find_music_phase(beat_clip, _BEAT_BPM, _FIRST_BEAT)
    assert examined and stats is not None and stats.worst_abs_ms <= 12.0
    # The sound is there, but nothing in it beats at this tempo (the wrong track, or none).
    stats, examined = find_music_phase(beat_clip, 96.0, _FIRST_BEAT)
    assert stats is None and examined
    # Nothing to examine: that is no statement about the reel.
    assert find_music_phase(white_clip, _BEAT_BPM, 0.0) == (None, False)  # no audio stream
    assert find_music_phase(tmp_path / "missing.mp4", _BEAT_BPM, 0.0) == (None, False)
    assert find_music_phase(beat_clip, 0.0, 0.0) == (None, False)
    assert find_music_phase(beat_clip, _BEAT_BPM, _FIRST_BEAT, windows=200) == (None, False)
