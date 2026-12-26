"""Atomic FFmpeg Reel renderer, NVENC/CPU fallback, and thumbnail generator."""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from app.config.settings import AppSettings
from app.models.common import PlatformTarget
from app.models.media import MediaAsset
from app.models.plan import EditDecisionPlan, GraphicOverlaySpec
from app.security.paths import validate_contained_path
from engine.graphics.captions import generate_ass_subtitles
from engine.graphics.overlays import ensure_local_sfx_pack, render_overlay_png
from engine.rendering.filtergraph import OverlayPlacement
from engine.rendering.two_stage import render_two_stage

if TYPE_CHECKING:
    from engine.audio_intelligence.sfx_synth import DesignedSound
    from engine.graphics.kinetic import KineticClip

logger = logging.getLogger("reel_studio.renderer")


class RenderError(RuntimeError):
    """Raised when FFmpeg rendering fails across primary and fallback encoders."""


@dataclass(frozen=True)
class RenderResult:
    """Output paths and encoder telemetry from rendering a single Reel."""

    reel_id: str
    video_path: Path
    secondary_paths: dict[PlatformTarget, Path]
    thumbnail_path: Path
    ass_path: Path | None
    overlay_placements: list[OverlayPlacement]
    encoder_used: str
    expected_duration_sec: float
    preview_path: Path | None = None
    storyboard_path: Path | None = None
    cut_times: list[float] = field(default_factory=list)


def _run_ffmpeg_render(
    ffmpeg_bin: str,
    input_args: list[str],
    filter_script: str,
    video_label: str,
    audio_label: str,
    encoder: str,
    target_tmp: Path,
) -> tuple[bool, str]:
    v_codec_args = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "22", "-pix_fmt", "yuv420p"]
        if encoder == "h264_nvenc"
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"]
    )
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        *input_args,
        "-filter_complex",
        filter_script,
        "-map",
        video_label,
        "-map",
        audio_label,
        *v_codec_args,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(target_tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, shell=False)
    return proc.returncode == 0, proc.stderr.strip()


def _extract_thumbnail(
    ffmpeg_bin: str,
    video_path: Path,
    thumb_path: Path,
    seek_sec: float,
) -> Path:
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_thumb = thumb_path.with_suffix(".tmp.jpg")
    tmp_thumb.unlink(missing_ok=True)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.1, seek_sec):.2f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(tmp_thumb),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, shell=False)
    if proc.returncode != 0 or not tmp_thumb.exists():
        # Retry at t=0.05s in case clip is short
        cmd[6] = "0.05"
        proc2 = subprocess.run(cmd, capture_output=True, text=True, timeout=30, shell=False)
        if proc2.returncode != 0 or not tmp_thumb.exists():
            raise RenderError(f"Thumbnail extraction failed: {proc2.stderr.strip()}")
    tmp_thumb.replace(thumb_path)
    return thumb_path


def extract_storyboard(
    video_path: Path,
    storyboard_path: Path,
    sample_interval_sec: float = 3.0,
    ffmpeg_path: str | None = None,
) -> Path | None:
    """Extract evenly spaced representative frames tiled into a compact storyboard strip."""
    ffmpeg_bin = ffmpeg_path or shutil.which("ffmpeg")
    if not ffmpeg_bin or not video_path.exists():
        return None
    storyboard_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = storyboard_path.parent / f"_frames_{storyboard_path.stem}"
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    tmp_board = storyboard_path.with_suffix(".tmp.jpg")
    tmp_board.unlink(missing_ok=True)
    try:
        fps_expr = f"fps=1/{max(1.2, sample_interval_sec):.2f},scale=270:-2"
        extract_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            fps_expr,
            str(frames_dir / "f_%03d.jpg"),
        ]
        p1 = subprocess.run(extract_cmd, capture_output=True, text=True, timeout=60, shell=False)
        frame_files = sorted(frames_dir.glob("f_*.jpg"))
        if p1.returncode != 0 or not frame_files:
            return None
        n = len(frame_files)
        cols = min(4, max(1, n))
        rows = (n + cols - 1) // cols
        tile_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(frames_dir / "f_%03d.jpg"),
            "-vf",
            f"tile={cols}x{rows}:padding=4:margin=4:color=black",
            str(tmp_board),
        ]
        p2 = subprocess.run(tile_cmd, capture_output=True, text=True, timeout=60, shell=False)
        if p2.returncode == 0 and tmp_board.exists():
            tmp_board.replace(storyboard_path)
            return storyboard_path
        tmp_board.unlink(missing_ok=True)
        return None
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)


def _animated_placement(
    spec: GraphicOverlaySpec, plan: EditDecisionPlan, out_dir: Path, ffmpeg_bin: str
) -> OverlayPlacement | None:
    """The card as an animated clip, or None when it has no animation or cannot be animated."""
    if not spec.animation:
        return None
    from engine.graphics.kinetic import render_title_clip

    try:
        clip = render_title_clip(
            spec, plan.brand, plan.platform_targets, plan.export_fps, out_dir, ffmpeg_bin
        )
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("Title %s falls back to a still card: %s", spec.overlay_id, exc)
        return None
    x, y, w, h = clip.ink_box
    return OverlayPlacement(
        spec=spec, png_path=clip.still_path, x=x, y=y, width=w, height=h, clip=clip
    )


def _animated_captions(
    plan: EditDecisionPlan, out_dir: Path, ffmpeg_bin: str
) -> list[KineticClip] | None:
    """Animated caption clips, or None when the plan wants (or needs) plain subtitles."""
    caps = plan.captions
    if not (caps.enabled and caps.lines and caps.animation):
        return None
    from engine.graphics.kinetic import render_caption_clips

    try:
        return render_caption_clips(
            caps, plan.brand, plan.platform_targets, plan.export_fps, out_dir, ffmpeg_bin
        )
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("Captions of %s fall back to plain subtitles: %s", plan.reel_id, exc)
        return None


def render_reel(
    plan: EditDecisionPlan,
    assets: list[MediaAsset],
    settings: AppSettings,
    encoder: str = "libx264",
    cancel_check: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> RenderResult:
    """Render overlays, captions, video export, platform copies, and thumbnail atomically."""
    if cancel_check and cancel_check():
        raise RenderError("Render cancelled before starting")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RenderError("ffmpeg binary not found on PATH")

    settings.ensure_runtime_dirs()
    settings.ensure_project_export_dirs(plan.project_id)
    asset_map = {a.asset_id: a for a in assets}

    ov_dir = validate_contained_path(
        f"{plan.project_id}/{plan.reel_id}",
        settings.overlays_dir,
    )
    placements: list[OverlayPlacement] = []
    for ov in plan.graphics:
        animated = _animated_placement(ov, plan, ov_dir, ffmpeg_bin)
        if animated is not None:
            placements.append(animated)
            continue
        png_path, sx, sy, w, h = render_overlay_png(
            spec=ov,
            brand=plan.brand,
            out_dir=ov_dir,
            platforms=plan.platform_targets,
        )
        placements.append(
            OverlayPlacement(spec=ov, png_path=png_path, x=sx, y=sy, width=w, height=h)
        )

    tmp_proj_dir = validate_contained_path(plan.project_id, settings.tmp_dir)
    tmp_proj_dir.mkdir(parents=True, exist_ok=True)
    ass_path: Path | None = None
    caption_clips = _animated_captions(plan, ov_dir, ffmpeg_bin)
    if plan.captions.enabled and plan.captions.lines and caption_clips is None:
        ass_path = generate_ass_subtitles(
            spec=plan.captions,
            output_path=tmp_proj_dir / f"{plan.reel_id}_rev{plan.revision}.ass",
            brand=plan.brand,
        )

    sfx_dir = settings.assets_dir / "sfx"
    sfx_paths = ensure_local_sfx_pack(sfx_dir, include_v2=True)
    designed_sounds: dict[str, DesignedSound] | None = None
    if plan.sound_design.designed_sfx:
        from engine.audio_intelligence.sfx_synth import ensure_designed_sfx

        designed_sounds = ensure_designed_sfx(sfx_dir)

    primary_target = plan.platform_targets[0]
    out_dir = (
        settings.project_shorts_dir(plan.project_id)
        if primary_target == PlatformTarget.YOUTUBE_SHORTS
        else settings.project_reels_dir(plan.project_id)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    final_video = out_dir / f"{plan.reel_id}_rev{plan.revision}.mp4"
    tmp_video = final_video.with_suffix(".tmp.mp4")
    tmp_video.unlink(missing_ok=True)

    if cancel_check and cancel_check():
        raise RenderError("Render cancelled prior to FFmpeg execution")

    segment_cache = validate_contained_path(plan.project_id, settings.processing_dir / "segments")
    try:
        staged = render_two_stage(
            plan=plan,
            asset_map=asset_map,
            placements=placements,
            ass_path=ass_path,
            sfx_paths=sfx_paths,
            cache_dir=segment_cache,
            work_dir=tmp_proj_dir,
            final_tmp=tmp_video,
            encoder=encoder,
            ffmpeg_bin=ffmpeg_bin,
            cancel_check=cancel_check,
            progress=progress,
            caption_clips=caption_clips,
            designed_sounds=designed_sounds,
        )
    except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        tmp_video.unlink(missing_ok=True)
        raise RenderError(f"FFmpeg render failed for {plan.reel_id}: {exc}") from exc
    used_encoder = staged.encoder_used
    logger.info(
        "Rendered %s: %.2fs, %d segment(s) rendered, %d cached, mix %s LUFS, gain %+.1f dB",
        plan.reel_id,
        staged.duration_sec,
        staged.segments_rendered,
        staged.segments_cached,
        staged.measured_lufs,
        staged.applied_gain_db,
    )
    tmp_video.replace(final_video)

    # Mirror clean export copy if both Instagram Reels and YouTube Shorts requested
    secondary_paths: dict[PlatformTarget, Path] = {primary_target: final_video}
    for plat in plan.platform_targets[1:]:
        plat_dir = (
            settings.project_shorts_dir(plan.project_id)
            if plat == PlatformTarget.YOUTUBE_SHORTS
            else settings.project_reels_dir(plan.project_id)
        )
        plat_dir.mkdir(parents=True, exist_ok=True)
        dest = plat_dir / final_video.name
        shutil.copy2(final_video, dest)
        secondary_paths[plat] = dest

    thumb_dir = settings.project_thumbnails_dir(plan.project_id)
    thumb_path = _extract_thumbnail(
        ffmpeg_bin=ffmpeg_bin,
        video_path=final_video,
        thumb_path=thumb_dir / f"{plan.reel_id}_rev{plan.revision}.jpg",
        seek_sec=min(1.0, staged.duration_sec * 0.25),
    )

    preview_dir = settings.project_previews_dir(plan.project_id)
    preview_dir.mkdir(parents=True, exist_ok=True)
    candidate_preview = preview_dir / f"{plan.reel_id}_rev{plan.revision}_preview.mp4"
    tmp_preview = candidate_preview.with_suffix(".tmp.mp4")
    tmp_preview.unlink(missing_ok=True)
    prev_cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(final_video),
        "-vf",
        "scale=540:960",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-movflags",
        "+faststart",
        str(tmp_preview),
    ]
    resolved_preview: Path | None = None
    try:
        prev_ok = (
            subprocess.run(
                prev_cmd, capture_output=True, text=True, timeout=180, shell=False
            ).returncode
            == 0
        )
    except subprocess.TimeoutExpired:
        prev_ok = False  # the reel itself is finished: a missing preview must not fail it
        logger.warning("Preview of %s took too long and was skipped", plan.reel_id)
    if prev_ok and tmp_preview.exists():
        tmp_preview.replace(candidate_preview)
        resolved_preview = candidate_preview
    else:
        tmp_preview.unlink(missing_ok=True)

    rev_dir = settings.project_revisions_dir(plan.project_id) / f"rev_{plan.revision}"
    storyboard_path = extract_storyboard(
        video_path=final_video,
        storyboard_path=rev_dir / f"{plan.reel_id}_rev{plan.revision}_storyboard.jpg",
        ffmpeg_path=ffmpeg_bin,
    )

    return RenderResult(
        reel_id=plan.reel_id,
        video_path=final_video,
        secondary_paths=secondary_paths,
        thumbnail_path=thumb_path,
        ass_path=ass_path,
        overlay_placements=placements,
        encoder_used=used_encoder,
        expected_duration_sec=staged.duration_sec,
        preview_path=resolved_preview,
        storyboard_path=storyboard_path,
        cut_times=staged.cut_times,
    )
