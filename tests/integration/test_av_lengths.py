"""A rendered reel's sound must be exactly as long as its picture, clip by clip and overall."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app.config.settings import AppSettings
from app.models.common import PlatformTarget
from app.models.plan import EditDecisionPlan, SpeedRampPoint, TimelineSegmentPlan
from engine.ingestion.scanner import scan_footage_folder
from engine.media_intelligence.probe import probe_media_asset
from engine.rendering.renderer import render_reel
from tests.fixtures.media_factory import create_test_video


def _audio_seconds(path: Path) -> float:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "s16le", "-ac", "1",
         "-ar", "48000", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return len(raw) / 96000.0


def _video_frames(path: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return int(out.strip().strip(","))


@pytest.mark.integration
def test_clip_and_reel_audio_match_picture_length(tmp_path: Path) -> None:
    footage = tmp_path / "footage"
    settings = AppSettings(workspace_root=tmp_path / "ws")
    settings.ensure_runtime_dirs()
    for name, mode in (("a.mp4", "testsrc"), ("b.mp4", "smptebars")):
        create_test_video(
            footage / name, duration_sec=6.0, width=1280, height=720,
            visual_mode=mode, audio_mode="tone",
        )  # fmt: skip
    assets = [probe_media_asset(a) for a in scan_footage_folder("p_len", footage)]
    ids = [a.asset_id for a in assets]
    # Awkward, non-frame-aligned lengths and a speed ramp: the cases that used to lose audio.
    spans = [(0.31, 1.247, 1.0), (1.0, 2.871, 1.0), (0.5, 2.44, 0.5), (2.0, 3.113, 1.0)]
    segments = [
        TimelineSegmentPlan(
            asset_id=ids[i % 2],
            source_in=a,
            source_out=b,
            speed=sp,
            rationale="length test",
            speed_ramp=[SpeedRampPoint(source_sec=a + 0.4, speed=1.0)] if sp != 1.0 else [],
        )
        for i, (a, b, sp) in enumerate(spans)
    ]
    plan = EditDecisionPlan(
        reel_id="len_reel", project_id="p_len", title="lengths",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS], target_duration_sec=6.0,
        genre="sports", style_preset="test", hook_rationale="length test",
        timeline_segments=segments,
    )  # fmt: skip
    result = render_reel(plan, assets, settings, encoder="libx264")

    seg_files = sorted((settings.processing_dir / "segments" / "p_len").glob("seg_*.mkv"))
    assert len(seg_files) == len(segments)
    for seg_file in seg_files:
        picture = _video_frames(seg_file) / 30.0
        assert abs(_audio_seconds(seg_file) - picture) <= 0.002, seg_file.name

    picture = _video_frames(result.video_path) / 30.0
    assert abs(picture - result.expected_duration_sec) <= 1e-6
    # AAC adds/removes a few milliseconds of priming; anything larger is real drift.
    assert abs(_audio_seconds(result.video_path) - picture) <= 0.03


def _click_times(path: Path, expected: list[float], window: float = 0.09) -> list[float]:
    """Offset (seconds) of the loudest sample near each expected click time."""
    import numpy as np

    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-ac", "1",
         "-ar", "48000", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    y = np.abs(np.frombuffer(raw, dtype="<f4"))
    offsets = []
    for t in expected:
        a, b = max(0, int((t - window) * 48000)), min(len(y), int((t + window) * 48000))
        offsets.append((a + int(np.argmax(y[a:b]))) / 48000.0 - t)
    return offsets


def _write_click_clip(path: Path, clicks: list[float], duration: float = 6.0) -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    audio = (rng.standard_normal(int(48000 * duration)) * 0.004).astype("<f4")
    for t in clicks:
        k = int(t * 48000)
        audio[k : k + 40] += (np.hanning(40) * 0.9).astype("<f4") * np.where(
            np.arange(40) % 2 == 0, 1.0, -1.0
        ).astype("<f4")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         f"testsrc=size=640x360:rate=60:duration={duration}", "-f", "f32le", "-ar", "48000",
         "-ac", "1", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a", "pcm_s16le", "-shortest", str(path)],
        input=audio.tobytes(), capture_output=True, check=True,
    )  # fmt: skip


@pytest.mark.integration
def test_sound_stays_on_the_picture_through_a_speed_ramp(tmp_path: Path) -> None:
    from engine.rendering.assemble import plan_layout
    from engine.rendering.segments import render_segment

    clicks = [1.5, 2.25, 2.75, 3.2, 3.7]
    footage = tmp_path / "footage"
    _write_click_clip(footage / "clicks.mov", clicks)
    asset = next(probe_media_asset(a) for a in scan_footage_folder("p_sync", footage))

    def render(advance: float) -> Path:
        segment = TimelineSegmentPlan(
            asset_id=asset.asset_id,
            source_in=1.0,
            source_out=4.0,
            rationale="ramp sync test",
            audio_advance_sec=advance,
            speed_ramp=[
                SpeedRampPoint(source_sec=2.0, speed=0.5),
                SpeedRampPoint(source_sec=3.0, speed=1.0),
            ],
        )
        plan = EditDecisionPlan(
            reel_id="sync_reel", project_id="p_sync", title="sync",
            platform_targets=[PlatformTarget.INSTAGRAM_REELS], target_duration_sec=4.0,
            genre="sports", style_preset="test", hook_rationale="sync test",
            timeline_segments=[segment],
        )  # fmt: skip
        job = plan_layout(plan, {asset.asset_id: asset}).jobs[0]
        out, _ = render_segment(job, tmp_path / "cache", "libx264", "ffmpeg", use_hwaccel=False)
        return out

    # Real time until 2.0 s, half speed until 3.0 s, real time after: source -> clip time.
    expected = [0.5, 1.5, 2.5, 3.2, 3.7]
    offsets = _click_times(render(0.0), expected)
    assert max(abs(o) for o in offsets) <= 0.015, offsets

    # A 50 ms sound-delay correction pulls every click 50 ms of *source* time earlier.
    shifted = [0.45, 1.4, 2.4, 3.15, 3.65]
    offsets = _click_times(render(0.05), shifted)
    assert max(abs(o) for o in offsets) <= 0.015, offsets


@pytest.mark.integration
def test_motion_blur_renders_on_hdr_footage(tmp_path: Path) -> None:
    """A blurred HLG clip must tone-map; it used to fail with 'no path between colorspaces'."""
    from engine.rendering.assemble import plan_layout
    from engine.rendering.segments import render_segment

    clip = tmp_path / "footage" / "hlg.mov"
    clip.parent.mkdir(parents=True)
    made = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=size=540x960:rate=60:duration=3", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=3", "-c:v", "libx265", "-preset",
         "ultrafast", "-pix_fmt", "yuv420p10le", "-color_primaries", "bt2020", "-color_trc",
         "arib-std-b67", "-colorspace", "bt2020nc", "-x265-params",
         "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:log-level=error",
         "-tag:v", "hvc1", "-c:a", "pcm_s16le", str(clip)],
        capture_output=True, text=True,
    )  # fmt: skip
    if made.returncode != 0:
        pytest.skip("this FFmpeg build cannot write a 10-bit HEVC test clip")
    asset = next(probe_media_asset(a) for a in scan_footage_folder("p_hdr", clip.parent))
    assert asset.color_transfer == "arib-std-b67"

    segment = TimelineSegmentPlan(
        asset_id=asset.asset_id,
        source_in=0.5,
        source_out=2.0,
        rationale="hdr blur test",
        motion_blur=True,
    )
    plan = EditDecisionPlan(
        reel_id="hdr_reel", project_id="p_hdr", title="hdr",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS], target_duration_sec=1.5,
        genre="sports", style_preset="test", hook_rationale="hdr test",
        timeline_segments=[segment],
    )  # fmt: skip
    job = plan_layout(plan, {asset.asset_id: asset}).jobs[0]
    out, _ = render_segment(job, tmp_path / "cache", "libx264", "ffmpeg", use_hwaccel=False)
    assert _video_frames(out) == job.frame_count
