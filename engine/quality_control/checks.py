"""Automated 12-point Quality Control verification on rendered Reels."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from app.models.common import PlatformTarget
from app.models.media import MediaAsset
from app.models.plan import EditDecisionPlan
from app.models.qc import QCCheckResult, QCReport
from engine.graphics.safe_zones import validate_box_in_safe_zone
from engine.quality_control.measured import (
    measure_loudness,
    measure_picture,
    read_color_tags,
)
from engine.rendering.filtergraph import OverlayPlacement
from engine.rendering.renderer import RenderResult

_BLACK_RE = re.compile(r"black_duration:([0-9.]+)")
_FREEZE_START_RE = re.compile(r"lavfi\.freezedetect\.freeze_start:\s*([0-9.]+)")
_FREEZE_END_RE = re.compile(r"lavfi\.freezedetect\.freeze_end:\s*([0-9.]+)")
_FREEZE_WINDOW_MARGIN_SEC = 0.5
_SILENCE_RE = re.compile(r"silence_duration:\s*([0-9.]+)")
_MAX_LEVEL_RE = re.compile(r"Peak level dB:\s*(-?[0-9.]+|inf|-inf)")


def _ffprobe_json(video_path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe executable not found")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, shell=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr}")
    return dict(json.loads(proc.stdout))


def _run_ffmpeg_inspect(video_path: Path, vf_or_af_args: list[str]) -> tuple[int, str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable not found")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(video_path),
        *vf_or_af_args,
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, f"ffmpeg inspect failed: {exc}"
    return proc.returncode, proc.stderr


def _stderr_tail(stderr: str, limit: int = 200) -> str:
    return " ".join(stderr.strip().splitlines()[-3:])[-limit:]


def _planned_freeze_windows(plan: EditDecisionPlan) -> list[tuple[float, float]]:
    """Output-timeline windows where a segment deliberately holds its last frame."""
    windows: list[tuple[float, float]] = []
    cursor = 0.0
    for seg in plan.timeline_segments:
        seg_end = cursor + seg.output_duration_sec
        if seg.freeze_at_end_sec > 0.0:
            windows.append(
                (
                    seg_end - seg.freeze_at_end_sec - _FREEZE_WINDOW_MARGIN_SEC,
                    seg_end + _FREEZE_WINDOW_MARGIN_SEC,
                )
            )
        cursor = seg_end
    return windows


def _parse_freezes(stderr: str, total_dur: float) -> list[tuple[float, float]]:
    """(start, end) of every freezedetect hit; an unterminated freeze runs to the end."""
    starts = [float(m) for m in _FREEZE_START_RE.findall(stderr)]
    ends = [float(m) for m in _FREEZE_END_RE.findall(stderr)]
    return [
        (start, ends[i] if i < len(ends) else max(total_dur, start))
        for i, start in enumerate(starts)
    ]


def check_plan_safe_zones(
    plan: EditDecisionPlan,
    placements: list[OverlayPlacement],
) -> QCCheckResult:
    """Check 8: Ensure caption margins and overlay boxes clear IG/YT UI overlays."""
    if plan.captions.enabled and plan.captions.safe_margin_bottom_px < 400:
        return QCCheckResult(
            name="text_safe_zones",
            passed=False,
            detail=(
                f"Caption MarginV={plan.captions.safe_margin_bottom_px}px overlaps bottom UI zone"
            ),
        )
    for pl in placements:
        ok, reason = validate_box_in_safe_zone(
            pl.x,
            pl.y,
            pl.width,
            pl.height,
            plan.platform_targets,
        )
        if not ok:
            return QCCheckResult(name="text_safe_zones", passed=False, detail=reason)
    return QCCheckResult(
        name="text_safe_zones",
        passed=True,
        detail=f"Captions and {len(placements)} overlay(s) clear UI safe zones",
    )


def check_cross_reel_duplication(
    plan: EditDecisionPlan,
    all_plans: list[EditDecisionPlan],
    allow_clip_reuse: bool = False,
) -> QCCheckResult:
    """Check 9: Prevent repeated primary footage across separate Reels in a project."""
    if allow_clip_reuse:
        return QCCheckResult(
            name="cross_reel_duplication",
            passed=True,
            detail="Clip reuse explicitly enabled by user",
        )
    my_spans = [
        (s.asset_id, s.source_in, s.source_out) for s in plan.timeline_segments
    ]
    for other in all_plans:
        if other.reel_id == plan.reel_id:
            continue
        for o_seg in other.timeline_segments:
            for m_aid, m_in, m_out in my_spans:
                if o_seg.asset_id != m_aid:
                    continue
                overlap = min(m_out, o_seg.source_out) - max(m_in, o_seg.source_in)
                if overlap > 0.5:
                    return QCCheckResult(
                        name="cross_reel_duplication",
                        passed=False,
                        detail=(
                            f"Overlaps {overlap:.2f}s of {m_aid} with {other.reel_id}"
                        ),
                    )
    return QCCheckResult(
        name="cross_reel_duplication",
        passed=True,
        detail="No overlapping primary footage across project Reels",
    )


def run_quality_control(
    plan: EditDecisionPlan,
    all_plans: list[EditDecisionPlan],
    assets: list[MediaAsset],
    render_result: RenderResult,
    allow_clip_reuse: bool = False,
) -> QCReport:
    """Run all 12 automated checks against the rendered video, ASS captions, and thumbnail."""
    checks: list[QCCheckResult] = []
    video_path = render_result.video_path
    asset_map = {a.asset_id: a for a in assets}

    if not video_path.exists() or video_path.stat().st_size == 0:
        checks.append(
            QCCheckResult(
                name="container_and_thumbnail_integrity",
                passed=False,
                detail="Rendered video file missing or empty",
            )
        )
        return QCReport(
            reel_id=plan.reel_id,
            output_path=str(video_path),
            passed=False,
            checks=checks,
            errors_count=1,
        )

    probe = _ffprobe_json(video_path)
    streams = probe.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = probe.get("format") or {}
    total_dur = float(fmt.get("duration") or 0.0)

    # 1. Resolution & aspect ratio
    w = int(v_stream.get("width") or 0) if v_stream else 0
    h = int(v_stream.get("height") or 0) if v_stream else 0
    res_ok = w == 1080 and h == 1920
    checks.append(
        QCCheckResult(
            name="resolution_and_aspect",
            passed=res_ok,
            detail=f"Output dimensions {w}x{h} (expected 1080x1920)",
            measured_value=f"{w}x{h}",
        )
    )

    # 2. A/V sync & duration limits
    v_dur = float(v_stream.get("duration") or total_dur) if v_stream else 0.0
    a_dur = float(a_stream.get("duration") or total_dur) if a_stream else 0.0
    drift = abs(v_dur - a_dur)
    max_limit = 180.0
    if PlatformTarget.YOUTUBE_SHORTS in plan.platform_targets and total_dur > 60.0:
        max_limit = 180.0
    sync_ok = (v_stream is not None) and (a_stream is not None) and drift <= 0.45 and (
        0.5 <= total_dur <= max_limit
    )
    checks.append(
        QCCheckResult(
            name="av_sync_and_duration",
            passed=sync_ok,
            detail=f"Duration {total_dur:.2f}s, A/V drift {drift:.3f}s",
            measured_value=f"{total_dur:.2f}s",
        )
    )

    # 3. Caption accuracy & timing bounds
    if plan.captions.enabled and plan.captions.lines:
        ass_ok = (
            render_result.ass_path is not None
            and render_result.ass_path.exists()
            and "Dialogue:" in render_result.ass_path.read_text(encoding="utf-8")
            and all(line.end_sec <= total_dur + 0.6 for line in plan.captions.lines)
        )
        checks.append(
            QCCheckResult(
                name="caption_integrity",
                passed=ass_ok,
                detail=f"Verified {len(plan.captions.lines)} timed caption lines",
            )
        )
    else:
        checks.append(
            QCCheckResult(
                name="caption_integrity",
                passed=True,
                detail="No spoken captions required for this Reel",
            )
        )

    # 4. Black frames detection
    black_rc, black_err = _run_ffmpeg_inspect(
        video_path,
        ["-vf", "blackdetect=d=0.10:pix_th=0.10", "-an"],
    )
    black_hits = [float(m) for m in _BLACK_RE.findall(black_err)]
    if black_rc != 0:
        black_detail = f"Black-frame inspection failed (rc={black_rc}): {_stderr_tail(black_err)}"
    elif black_hits:
        black_detail = f"Detected {len(black_hits)} black segment(s): {black_hits}"
    else:
        black_detail = "No black frame segments detected"
    checks.append(
        QCCheckResult(
            name="black_frames",
            passed=black_rc == 0 and not black_hits,
            detail=black_detail,
        )
    )

    # 5. Frozen frames detection (only freezes inside a planned hold window are ignored)
    freeze_rc, freeze_err = _run_ffmpeg_inspect(
        video_path,
        ["-vf", "freezedetect=n=0.002:d=0.35", "-an"],
    )
    windows = _planned_freeze_windows(plan)
    unplanned = [
        (round(start, 2), round(end, 2))
        for start, end in _parse_freezes(freeze_err, total_dur)
        if not any(start < w_end and end > w_start for w_start, w_end in windows)
    ]
    if freeze_rc != 0:
        freeze_detail = f"Freeze inspection failed (rc={freeze_rc}): {_stderr_tail(freeze_err)}"
    elif unplanned:
        freeze_detail = f"Detected unplanned frozen segment(s) (start, end): {unplanned}"
    else:
        freeze_detail = "No unintended frozen frames detected"
    checks.append(
        QCCheckResult(
            name="frozen_frames",
            passed=freeze_rc == 0 and not unplanned,
            detail=freeze_detail,
        )
    )

    # 6. Unintended silence and audio clipping
    audio_rc, audio_err = _run_ffmpeg_inspect(
        video_path,
        ["-vn", "-af", "silencedetect=n=-50dB:d=1.8,astats=reset=0"],
    )
    silence_hits = [float(m) for m in _SILENCE_RE.findall(audio_err)]
    max_levels = _MAX_LEVEL_RE.findall(audio_err)
    peak_db = -99.0
    if max_levels:
        try:
            peak_db = float(max_levels[-1]) if max_levels[-1] != "-inf" else -99.0
        except ValueError:
            peak_db = -99.0
    audio_ok = audio_rc == 0 and (len(silence_hits) == 0) and (peak_db <= -0.1)
    checks.append(
        QCCheckResult(
            name="silence_and_clipping",
            passed=audio_ok,
            detail=(
                f"Silence bursts={len(silence_hits)}, Peak={peak_db:.2f} dBFS"
                if audio_rc == 0
                else f"Audio inspection failed (rc={audio_rc}): {_stderr_tail(audio_err)}"
            ),
            measured_value=f"{peak_db:.2f} dBFS" if audio_rc == 0 else None,
        )
    )

    # 7. Transition & timeline bounds continuity
    cont_ok = True
    cont_detail = f"Verified {len(plan.timeline_segments)} contiguous timeline segments"
    for seg in plan.timeline_segments:
        src_asset = asset_map.get(seg.asset_id)
        if src_asset is None or seg.source_out > src_asset.duration_sec + 0.25:
            cont_ok = False
            cont_detail = f"Segment out-of-bounds for asset {seg.asset_id}"
            break
    checks.append(QCCheckResult(name="transition_continuity", passed=cont_ok, detail=cont_detail))

    # 8. Text safe zones
    checks.append(check_plan_safe_zones(plan, render_result.overlay_placements))

    # 9. Cross-reel duplicate footage
    checks.append(check_cross_reel_duplication(plan, all_plans, allow_clip_reuse=allow_clip_reuse))

    # 10. Full stream decode + thumbnail integrity + no stray temp files
    dec_rc, dec_err = _run_ffmpeg_inspect(video_path, [])
    thumb_ok = False
    if render_result.thumbnail_path.exists():
        try:
            with Image.open(render_result.thumbnail_path) as img:
                img.verify()
            thumb_ok = True
        except Exception:
            thumb_ok = False
    tmp_leftover = video_path.with_suffix(".tmp.mp4").exists()
    integrity_ok = (dec_rc == 0) and thumb_ok and not tmp_leftover
    checks.append(
        QCCheckResult(
            name="container_and_thumbnail_integrity",
            passed=integrity_ok,
            detail=(
                "Full decode and thumbnail verification passed"
                if integrity_ok
                else f"Decode rc={dec_rc}, thumb_ok={thumb_ok}, err={dec_err[:120]}"
            ),
        )
    )

    # 11. Programme loudness and true peak (EBU R128, measured on the rendered file)
    loud = measure_loudness(video_path)
    if loud is None:
        checks.append(
            QCCheckResult(name="loudness_and_true_peak", passed=False, detail="unmeasured")
        )
    else:
        loud_ok = -17.0 <= loud.integrated_lufs <= -11.0 and loud.true_peak_dbtp <= -0.8
        checks.append(
            QCCheckResult(
                name="loudness_and_true_peak",
                passed=loud_ok,
                detail=(
                    f"Integrated {loud.integrated_lufs:.1f} LUFS (target -17..-11), "
                    f"true peak {loud.true_peak_dbtp:.1f} dBTP (max -0.8), "
                    f"LRA {loud.loudness_range_lu:.1f} LU"
                ),
                measured_value=f"{loud.integrated_lufs:.1f} LUFS",
            )
        )

    # 12. Exposure and colour tagging (measured on decoded frames + stream tags)
    picture = measure_picture(video_path)
    tags = read_color_tags(video_path)
    if picture is None or tags is None:
        checks.append(QCCheckResult(name="exposure_and_colour", passed=False, detail="unmeasured"))
    else:
        # Hard failures are unusable pictures or wrong colour tagging; a dark or bright but
        # watchable grade (night footage, deliberately moody looks) is only a warning.
        problems: list[str] = []
        advisories: list[str] = []
        if picture.clipped_high_pct > 12.0:
            problems.append(f"clipped highlights {picture.clipped_high_pct:.1f}% > 12%")
        elif picture.clipped_high_pct > 6.0:
            advisories.append(f"clipped highlights {picture.clipped_high_pct:.1f}% > 6%")
        if picture.mean_luma < 20.0 or picture.mean_luma > 215.0:
            problems.append(f"mean luma {picture.mean_luma:.0f} outside 20..215")
        elif picture.mean_luma < 35.0 or picture.mean_luma > 200.0:
            advisories.append(f"mean luma {picture.mean_luma:.0f} outside 35..200")
        if tags.pix_fmt != "yuv420p":
            problems.append(f"pix_fmt {tags.pix_fmt} is not yuv420p")
        for label, value in (
            ("color_space", tags.color_space),
            ("color_transfer", tags.color_transfer),
            ("color_primaries", tags.color_primaries),
        ):
            if value and value != "bt709":
                problems.append(f"{label} {value} is not bt709")
        checks.append(
            QCCheckResult(
                name="exposure_and_colour",
                passed=not problems and not advisories,
                severity="error" if problems else "warning",
                detail=(
                    "; ".join(problems + advisories)
                    if problems or advisories
                    else (
                        f"Mean luma {picture.mean_luma:.0f}, clipped "
                        f"{picture.clipped_high_pct:.1f}%, crushed {picture.crushed_low_pct:.1f}%, "
                        f"{tags.pix_fmt}/{tags.color_space or 'untagged'}"
                    )
                ),
                measured_value=f"luma {picture.mean_luma:.0f}",
            )
        )

    errors_count = sum(1 for c in checks if not c.passed and c.severity == "error")
    warnings_count = sum(1 for c in checks if not c.passed and c.severity == "warning")
    return QCReport(
        reel_id=plan.reel_id,
        output_path=str(video_path),
        passed=errors_count == 0,
        checks=checks,
        warnings_count=warnings_count,
        errors_count=errors_count,
    )
