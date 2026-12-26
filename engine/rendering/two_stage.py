"""Two-stage reel renderer: cached per-clip intermediates, then assembly, then loudness finish."""

from __future__ import annotations

import logging
import math
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from app.models.media import MediaAsset
from app.models.plan import EditDecisionPlan, SoundDesignSpec
from app.security.paths import escape_ffmpeg_filter_path
from engine.quality_control.measured import LoudnessStats, measure_loudness
from engine.rendering.assemble import (
    TimelineLayout,
    build_audio_mix_filters,
    build_finish_filters,
    build_overlay_filters,
    build_timeline_filters,
    loudness_gain_db,
    measure_integrated_lufs,
    plan_layout,
)
from engine.rendering.color import ToneMapSettings, output_color_args
from engine.rendering.filtergraph import OverlayPlacement
from engine.rendering.segments import prune_segment_cache, render_segment

if TYPE_CHECKING:
    from engine.audio_intelligence.sfx_synth import DesignedSound
    from engine.graphics.kinetic import KineticClip

logger = logging.getLogger("reel_studio.renderer")


@dataclass(frozen=True)
class TwoStageResult:
    """Telemetry from a finished two-stage render."""

    duration_sec: float
    encoder_used: str
    segments_rendered: int
    segments_cached: int
    measured_lufs: float | None
    applied_gain_db: float
    cut_times: list[float]


def _final_video_args(encoder: str, fps: int) -> list[str]:
    if encoder == "h264_nvenc":
        codec = [
            "-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "23",
            "-b:v", "0", "-maxrate", "12M", "-bufsize", "24M", "-spatial-aq", "1",
            "-temporal-aq", "1", "-rc-lookahead", "20", "-bf", "2",
        ]
    else:
        codec = [
            "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-maxrate", "12M", "-bufsize", "24M",
        ]
    return [*codec, "-profile:v", "high", "-g", str(fps * 2), "-pix_fmt", "yuv420p",
            *output_color_args()]


def _music_gain_db(plan: EditDecisionPlan) -> float:
    sd = plan.sound_design
    if sd.music_gain_db is not None:
        return sd.music_gain_db
    linear = max(0.05, min(0.85, sd.music_intensity * 0.72))
    return 20.0 * math.log10(linear)


def _music_enabled(plan: EditDecisionPlan) -> bool:
    sd = plan.sound_design
    return bool(
        sd.music_output_mode == "licensed_music_mix"
        and sd.music_license_verified
        and sd.music_track_path
        and Path(sd.music_track_path).exists()
        and (sd.music_gain_db is not None or sd.music_intensity > 0.01)
    )


def render_all_segments(
    layout: TimelineLayout,
    cache_dir: Path,
    encoder: str,
    ffmpeg_bin: str,
    cancel_check: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[Path], int]:
    """Render (or fetch from cache) every clip sequentially. Returns (paths, cache_hits)."""
    paths: list[Path] = []
    hits = 0
    for n, job in enumerate(layout.jobs):
        if cancel_check and cancel_check():
            raise RuntimeError("Render cancelled while pre-rendering segments")
        path, hit = render_segment(job, cache_dir, encoder, ffmpeg_bin)
        hits += int(hit)
        paths.append(path)
        if progress:
            progress(n + 1, len(layout.jobs))
    return paths, hits


def _run(cmd: list[str], timeout: int) -> tuple[bool, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, shell=False)
    except subprocess.TimeoutExpired:
        # A failure like any other: the caller tries its fallback and cleans up after itself.
        return False, f"timed out after {timeout} s"
    return proc.returncode == 0, proc.stderr.strip()[-800:]


_SILENT_LUFS = -69.0  # at or under this the meter read silence: there is nothing to correct


def _mix_error(heard: LoudnessStats, sd: SoundDesignSpec) -> tuple[float, float]:
    """(dB over the true-peak limit, LU away from the loudness target); smaller is better.

    The peak comes first: a file over its limit fails delivery however right its loudness is.
    """
    over = max(0.0, heard.true_peak_dbtp - sd.true_peak_limit_db)
    return round(over, 2), round(abs(sd.normalize_lufs - heard.integrated_lufs), 2)


def _finish_loudness(
    plan: EditDecisionPlan, stage_a: Path, final_tmp: Path, ffmpeg_bin: str
) -> tuple[float | None, float]:
    """Write ``final_tmp`` from the assembly at the plan's loudness; (mix LUFS, gain applied)."""
    sd = plan.sound_design
    measured = measure_integrated_lufs(stage_a, ffmpeg_bin)
    gain = loudness_gain_db(measured, sd.normalize_lufs)
    vui = "colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"

    def finish(gain_db: float, ceiling_db: float, out: Path) -> str | None:
        """None when ``out`` was written, otherwise what went wrong."""
        # Limit at 4x the sample rate so peaks between samples are caught as well.  latency=1
        # makes the limiter give back its 5 ms look-ahead, so the sound stays on the picture.
        limit = 10.0 ** (ceiling_db / 20.0)
        chain = (
            f"volume={gain_db:.2f}dB,aresample=192000,"
            f"alimiter=limit={limit:.4f}:level=disabled:attack=5:release=60:latency=1,"
            "aresample=48000"
        )
        cmd = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y", "-i", str(stage_a),
            "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy",
            "-bsf:v", f"h264_metadata={vui}:video_full_range_flag=0",
            "-af", chain,
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart",
            str(out),
        ]  # fmt: skip
        ok, err = _run(cmd, 300)
        return None if ok and out.exists() else (err or "no output file")

    # Ceiling 1 dB under the true-peak target: lossy encoding overshoots a little.
    ceiling = sd.true_peak_limit_db - 1.0
    failed = finish(gain, ceiling, final_tmp)
    if failed is not None:
        raise RuntimeError(f"Loudness finish failed for {plan.reel_id}: {failed}")
    # Sharp, sparse sounds (a bat on a ball over a quiet bed) get limited hard: the result can
    # land under the loudness target or overshoot the peak target. Correct once, from the file.
    heard = measure_loudness(final_tmp, ffmpeg_bin)
    if heard is None or heard.integrated_lufs <= _SILENT_LUFS:
        return measured, gain
    over = heard.true_peak_dbtp - sd.true_peak_limit_db
    short = sd.normalize_lufs - heard.integrated_lufs
    if over <= 0.0 and abs(short) <= 1.0:
        return measured, gain
    # The second pass goes to a file of its own and is kept only when it measures better:
    # more gain into the limiter can leave a mix quieter, or over its peak limit, and a
    # failed second pass must not cost the good first one.
    second = final_tmp.with_suffix(".corr.mp4")
    try:
        corrected = max(-15.0, min(20.0, gain + short))
        lower = ceiling - max(0.0, over) - (0.3 if over > 0.0 else 0.0)
        failed = finish(corrected, lower, second)
        again = measure_loudness(second, ffmpeg_bin) if failed is None else None
        if again is not None and _mix_error(again, sd) < _mix_error(heard, sd):
            second.replace(final_tmp)
            gain = corrected
        else:
            logger.info(
                "Loudness correction for %s not kept (%s)",
                plan.reel_id,
                failed or ("no better than the first pass" if again else "not measurable"),
            )
    finally:
        second.unlink(missing_ok=True)
    return measured, gain


def render_two_stage(
    plan: EditDecisionPlan,
    asset_map: dict[str, MediaAsset],
    placements: list[OverlayPlacement],
    ass_path: Path | None,
    sfx_paths: dict[str, Path],
    cache_dir: Path,
    work_dir: Path,
    final_tmp: Path,
    encoder: str,
    ffmpeg_bin: str,
    cancel_check: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
    caption_clips: list[KineticClip] | None = None,
    designed_sounds: dict[str, DesignedSound] | None = None,
) -> TwoStageResult:
    """Render `plan` to `final_tmp` (mp4). Raises RuntimeError when FFmpeg fails.

    ``caption_clips`` are animated captions laid over the picture instead of the ASS file;
    ``designed_sounds`` are the sounds a plan with ``designed_sfx`` names in its cues.
    """
    sd = plan.sound_design
    if not sd.preserve_original_audio and sd.music_output_mode == "licensed_music_mix":
        muted = [s.model_copy(update={"mute_audio": True}) for s in plan.timeline_segments]
        plan = plan.model_copy(update={"timeline_segments": muted})
    tone = ToneMapSettings(plan.tone_map_operator, plan.tone_map_peak_nits)
    layout = plan_layout(plan, asset_map, tone)
    seg_paths, hits = render_all_segments(
        layout, cache_dir, encoder, ffmpeg_bin, cancel_check, progress
    )
    total = layout.total_duration

    inputs: list[str] = []
    for path in seg_paths:
        inputs += ["-i", str(path)]
    n_in = len(seg_paths)
    filters, cur_v, cur_a = build_timeline_filters(layout)

    fin_filters, cur_v = build_finish_filters(cur_v, list(plan.visual_effects))
    filters += fin_filters

    still = [pl for pl in placements if pl.clip is None and pl.png_path.exists()]
    moving = [pl.clip for pl in placements if pl.clip is not None]
    overlay_specs: list[tuple[int, float, float, int, int, float, float]] = []
    for pl in still:
        spec = pl.spec
        inputs += ["-loop", "1", "-t", f"{total + 0.5:.3f}", "-i", str(pl.png_path)]
        overlay_specs.append(
            (n_in, spec.start_sec, spec.end_sec, pl.x, pl.y, spec.fade_in_sec, spec.fade_out_sec)
        )
        n_in += 1
    motions = [pl.spec.motion for pl in still]
    ov_filters, cur_v = build_overlay_filters(cur_v, overlay_specs, total, motions)
    filters += ov_filters
    type_clips = [*moving, *(caption_clips or [])]
    if type_clips:
        indexed: list[tuple[int, KineticClip]] = []
        for clip in type_clips:
            inputs += ["-i", str(clip.path)]
            indexed.append((n_in, clip))
            n_in += 1
        from engine.graphics.kinetic import clip_overlay_filters

        clip_filters, cur_v = clip_overlay_filters(cur_v, indexed, layout.fps)
        filters += clip_filters
    if plan.captions.enabled and ass_path is not None and ass_path.exists():
        filters.append(f"[{cur_v}]ass='{escape_ffmpeg_filter_path(ass_path)}'[vcap]")
        cur_v = "vcap"
    # Stamp BT.709 on the frames themselves: encoders take colour tags from the frames, so
    # output flags alone can leave primaries/transfer blank.
    filters.append(
        f"[{cur_v}]trim=end_frame={layout.total_frames},format=yuv420p,"
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[v_out]"
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    sfx_specs: list[tuple[int, float, float]] = []
    stem: Path | None = None
    designed = bool(getattr(sd, "designed_sfx", False))
    if designed and sd.sfx_cues and designed_sounds:
        from engine.audio_intelligence.cue_sheet import render_cue_stem

        # One ready-made stereo track: every sound sits to the sample, and a reel with thirty
        # cues still needs one input only.
        stem = render_cue_stem(
            list(sd.sfx_cues),
            designed_sounds,
            total,
            work_dir / f"{plan.reel_id}_rev{plan.revision}_sfx.wav",
        )
        inputs += ["-i", str(stem)]
        sfx_specs.append((n_in, 0.0, 0.0))
        n_in += 1
    for cue in [] if designed else sd.sfx_cues:
        cue_path = sfx_paths.get(str(cue.get("cue", "")))
        if cue_path is None or not cue_path.exists():
            continue
        gain = max(-30.0, min(6.0, float(cue.get("gain_db", -9.0))))
        inputs += ["-i", str(cue_path)]
        sfx_specs.append((n_in, float(cue.get("time_sec", 0.0)), gain))
        n_in += 1
    music_index: int | None = None
    if _music_enabled(plan):
        inputs += ["-stream_loop", "-1", "-i", str(sd.music_track_path)]
        music_index = n_in
        n_in += 1
    ducks = list(sd.dialogue_duck_windows) if sd.duck_ambient_during_speech else []
    points = list(getattr(sd, "music_curve", None) or [])
    curve: str | None = None
    if points and music_index is not None:
        from engine.audio_intelligence.cue_sheet import music_curve_filter

        curve = music_curve_filter(points)
    mix_filters, cur_a = build_audio_mix_filters(
        cur_a, sfx_specs, music_index, _music_gain_db(plan),
        (sd.music_fade_in_sec, sd.music_fade_out_sec), ducks, total, sd.music_start_sec,
        **({"music_curve": curve} if curve else {}),
    )
    filters += mix_filters
    filters.append(f"[{cur_a}]atrim=duration={total:.4f},asetpts=PTS-STARTPTS[a_pre]")

    stage_a = work_dir / f"{plan.reel_id}_rev{plan.revision}_assembly.mkv"
    script = work_dir / f"{plan.reel_id}_rev{plan.revision}_assembly_filter.txt"
    graph = ";\n".join(filters)
    script.write_text(graph, encoding="utf-8")  # kept for debugging / inspection
    timeout = int(max(300.0, total * 40.0))
    used = encoder
    try:
        for attempt in [encoder, "libx264"] if encoder != "libx264" else ["libx264"]:
            used = attempt
            # Float audio: the summed mix may pass full scale here, and 16-bit would clip it
            # before the finish below has measured or limited anything.
            cmd = [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y", *inputs,
                "-filter_complex", graph, "-map", "[v_out]", "-map", "[a_pre]",
                *_final_video_args(attempt, layout.fps),
                "-c:a", "pcm_f32le", str(stage_a),
            ]  # fmt: skip
            ok, err = _run(cmd, timeout)
            if ok and stage_a.exists():
                break
            logger.warning("Assembly with %s failed: %s", attempt, err)
        else:
            raise RuntimeError(f"Assembly failed for {plan.reel_id}: {err}")
        measured, gain = _finish_loudness(plan, stage_a, final_tmp, ffmpeg_bin)
    finally:
        stage_a.unlink(missing_ok=True)  # also after a failure or a timeout
        if stem is not None:
            stem.unlink(missing_ok=True)
    prune_segment_cache(cache_dir, set(seg_paths))
    return TwoStageResult(
        duration_sec=total, encoder_used=used, segments_rendered=len(seg_paths) - hits,
        segments_cached=hits, measured_lufs=measured, applied_gain_db=gain,
        cut_times=layout.cut_times,
    )
