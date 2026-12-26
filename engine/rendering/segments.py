"""Per-segment pre-rendering: one cached, colour-correct 1080x1920 intermediate per timeline clip.

Rendering every timeline clip on its own (fast input seek, one decoder at a time) keeps memory flat
on 4K 10-bit sources, makes HDR tone mapping affordable (it runs at working resolution, not 4K),
and lets revisions re-use every clip that did not change.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.models.media import MediaAsset
from app.models.plan import TimelineSegmentPlan, speed_pieces
from engine.rendering.color import ToneMapSettings, build_sdr_filters, resolve_look

SEGMENT_CACHE_VERSION = 5
OUT_W, OUT_H = 1080, 1920
AUDIO_RATE = 48000


@dataclass(frozen=True)
class SpeedPiece:
    """Constant-speed span of source time, relative to the (handle-extended) segment start."""

    rel_start: float
    rel_end: float
    speed: float

    @property
    def output_duration(self) -> float:
        return (self.rel_end - self.rel_start) / self.speed


@dataclass(frozen=True)
class SegmentJob:
    """Fully resolved render instructions for one timeline clip."""

    index: int
    segment: TimelineSegmentPlan
    asset: MediaAsset
    source_in: float
    source_out: float
    pieces: tuple[SpeedPiece, ...]
    freeze_sec: float
    fps: int
    look: str | None
    tone: ToneMapSettings
    frames_override: int | None = None

    @property
    def output_duration(self) -> float:
        return sum(p.output_duration for p in self.pieces) + self.freeze_sec

    @property
    def frame_count(self) -> int:
        """Exact output frames; the layout pins this so cut points never drift off the beat."""
        if self.frames_override is not None:
            return max(1, self.frames_override)
        return max(1, round(self.output_duration * self.fps))


def build_speed_pieces(
    segment: TimelineSegmentPlan, source_in: float, source_out: float
) -> tuple[SpeedPiece, ...]:
    """Split [source_in, source_out] into constant-speed pieces following the speed ramp.

    The split itself lives next to the plan model (``speed_pieces``) so the planner's durations
    and the renderer's can never disagree; here it is only made relative to ``source_in``.
    """
    return tuple(
        SpeedPiece(start - source_in, end - source_in, speed)
        for start, end, speed in speed_pieces(segment, source_in, source_out)
    )


def _motion_cache_part(segment: TimelineSegmentPlan) -> dict[str, object]:
    """Every motion field that changes pixels or samples (the story role does not)."""
    from engine.motion.grade import LUT_VERSION
    from engine.motion.shot_renderer import MOTION_RENDER_VERSION

    fields = {
        "velocity", "camera", "punches", "join_in", "join_out", "match", "sound_anchor", "shutter",
    }  # fmt: skip
    return {
        "renderer": MOTION_RENDER_VERSION,
        "grade": LUT_VERSION,
        **segment.model_dump(mode="json", include=fields),
    }


def segment_cache_key(job: SegmentJob) -> str:
    """Stable hash of everything that changes the pixels or samples of a rendered segment."""
    seg = job.segment
    payload = {
        "v": SEGMENT_CACHE_VERSION,
        "asset": [job.asset.sha256_prefix, job.asset.file_size_bytes, job.asset.color_transfer],
        "in": round(job.source_in, 4),
        "out": round(job.source_out, 4),
        "pieces": [[round(p.rel_start, 4), round(p.rel_end, 4), p.speed] for p in job.pieces],
        "freeze": job.freeze_sec,
        "fps": job.fps,
        "frames": job.frame_count,
        "crop": [seg.crop_center_x, seg.crop_center_y],
        "zoom": [seg.zoom_effect, seg.zoom_from, seg.zoom_to],
        "look": job.look,
        "ev": seg.exposure_ev,
        "blur": seg.motion_blur,
        "gain": seg.audio_gain_db,
        "mute": seg.mute_audio,
        "tone": [job.tone.operator, job.tone.nominal_peak_nits, job.tone.desaturation],
    }
    if seg.audio_advance_sec > 0:  # only when used, so existing cached clips stay valid
        payload["sound_advance"] = round(seg.audio_advance_sec, 4)
    if any(abs(p.speed - 1.0) >= 1e-3 for p in job.pieces):
        payload["retime_sync"] = 2  # retimed sound is re-aligned to the picture
    if seg.uses_motion:  # only then, so clips cached without motion stay valid
        payload["motion"] = _motion_cache_part(seg)
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob, usedforsecurity=False).hexdigest()[:16]


def color_tag_filters(asset: MediaAsset) -> list[str]:
    """Re-attach the source's colour tags after a filter that forgets them (``tmix`` does).

    Without them the tone mapper cannot tell an HDR frame from an SDR one and refuses to run.
    """
    tags = {
        "color_primaries": asset.color_primaries,
        "color_trc": asset.color_transfer,
        "colorspace": asset.color_space,
    }
    known = [
        f"{name}={value}"
        for name, value in tags.items()
        if value and value.lower() not in {"unknown", "unspecified"}
    ]
    return [f"setparams={':'.join(known)}"] if known else []


def _zoom_expression(segment: TimelineSegmentPlan, frame_count: int, fps: int) -> str | None:
    """zoompan `z` expression (per output frame `on`) or None when the clip has no zoom."""
    last = max(1, frame_count - 1)
    progress = f"min(1,on/{last})"
    eased = f"({progress}*{progress}*(3-2*{progress}))"
    if segment.zoom_from is not None or segment.zoom_to is not None:
        z0 = segment.zoom_from if segment.zoom_from is not None else 1.0
        z1 = segment.zoom_to if segment.zoom_to is not None else 1.0
        if abs(z0 - 1.0) < 1e-4 and abs(z1 - 1.0) < 1e-4:
            return None
        return f"{z0:.4f}+({z1 - z0:.4f})*{eased}"
    effect = segment.zoom_effect
    if effect == "gentle_push_in" and frame_count >= fps:
        return f"1+0.05*{eased}"
    if effect == "punch_in" and frame_count >= fps:
        return f"1+0.08*{eased}"
    if effect == "snap_punch_out" and frame_count >= int(fps * 0.8):
        snap_frames = max(2, round(fps * 0.26))
        return f"1+0.10*pow(max(0,1-on/{snap_frames}),2)"
    return None


def build_segment_filtergraph(job: SegmentJob) -> str:
    """filter_complex for one clip: retime, 9:16 crop, SDR tone map, zoom, look -> [vout][aout]."""
    seg, asset, fps = job.segment, job.asset, job.fps
    parts: list[str] = []
    pieces = job.pieces
    if len(pieces) == 1:
        parts.append(f"[0:v]setpts=(PTS-STARTPTS)/{pieces[0].speed:.4f}[vr]")
    else:
        labels = "".join(f"[vp{i}]" for i in range(len(pieces)))
        parts.append(f"[0:v]split={len(pieces)}{labels}")
        for i, p in enumerate(pieces):
            parts.append(
                f"[vp{i}]trim=start={p.rel_start:.4f}:end={p.rel_end:.4f},"
                f"setpts=(PTS-STARTPTS)/{p.speed:.4f}[vq{i}]"
            )
        joined = "".join(f"[vq{i}]" for i in range(len(pieces)))
        parts.append(f"{joined}concat=n={len(pieces)}:v=1:a=0[vr]")

    zoom = _zoom_expression(seg, job.frame_count, fps)
    # Supersample before an animated zoom so sub-pixel motion stays smooth (no 2 px stair-steps).
    scale_factor = 1.5 if zoom and min(asset.width, asset.height) >= 1600 else 1.0
    work_w = int(OUT_W * scale_factor) // 2 * 2
    work_h = int(OUT_H * scale_factor) // 2 * 2
    chain: list[str] = []
    mean_speed = (job.source_out - job.source_in) / max(1e-6, job.output_duration - job.freeze_sec)
    if seg.motion_blur and asset.fps * mean_speed >= fps * 1.8:
        chain.append("tmix=frames=2:weights='1 1'")  # blend adjacent source frames: natural shutter
        chain.extend(color_tag_filters(asset))
    chain.append(f"fps={fps}")
    chain.append(f"scale={work_w}:{work_h}:force_original_aspect_ratio=increase:flags=bicubic")
    chain.append(
        f"crop={work_w}:{work_h}:'(iw-{work_w})*{seg.crop_center_x:.3f}'"
        f":'(ih-{work_h})*{seg.crop_center_y:.3f}'"
    )
    chain.extend(build_sdr_filters(asset, job.tone, seg.exposure_ev))
    if zoom:
        # The zoom window is steered by the crop centre, so a punch-in can reframe on the subject.
        chain.append(
            f"zoompan=z='{zoom}':x='(iw-iw/zoom)*{seg.crop_center_x:.3f}'"
            f":y='(ih-ih/zoom)*{seg.crop_center_y:.3f}':d=1:s={OUT_W}x{OUT_H}:fps={fps}"
        )
    look_chain = resolve_look(job.look)
    if look_chain:
        chain.append(look_chain)
    # Always allow a short clone tail so the pinned frame count is met even at the end of a file.
    chain.append(f"tpad=stop_mode=clone:stop_duration={job.freeze_sec + 0.2:.3f}")
    # End the picture inside the graph (not with -frames:v): stopping the muxer on a frame
    # count drops whatever audio is still queued, which shortens the clip's sound by ~20 ms.
    chain.append(f"trim=end_frame={job.frame_count}")
    chain.extend(["setsar=1", "format=yuv420p"])
    parts.append(f"[vr]{','.join(chain)}[vout]")
    parts.extend(_audio_filters(job))
    return ";\n".join(parts)


def atempo_chain(speed: float) -> str:
    """Pitch-preserving audio retime; chains atempo to stay inside its 0.5-2.0 sweet spot."""
    if abs(speed - 1.0) < 1e-3:
        return "anull"
    factors: list[float] = []
    rem = speed
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    factors.append(rem)
    return ",".join(f"atempo={f:.4f}" for f in factors)


# Measured on FFmpeg's atempo: each slow-down stage hands its output over about 23 ms early
# (and that much short), so sound after a slow-motion stretch would run ahead of the picture.
ATEMPO_LEAD_SEC = 0.023
PIECE_PREROLL_SEC = 0.06
PIECE_GUARD_SEC = 0.08


def atempo_lead_sec(speed: float) -> float:
    """How far ahead of the picture ``atempo_chain(speed)`` puts its sound."""
    if abs(speed - 1.0) < 1e-3:
        return 0.0
    stages = 0
    rem = speed
    while rem < 0.5:
        stages += 1
        rem /= 0.5
    if rem < 1.0 - 1e-3:
        stages += 1
    return ATEMPO_LEAD_SEC * stages


def _retimed_piece(rel_start: float, rel_end: float, speed: float, out_dur: float) -> str:
    """Filter chain for one constant-speed stretch of sound, exactly ``out_dur`` long."""
    exact = f"apad=whole_dur={out_dur:.4f},atrim=duration={out_dur:.4f},asetpts=PTS-STARTPTS"
    if abs(speed - 1.0) < 1e-3:
        return f"atrim=start={rel_start:.4f}:end={rel_end:.4f},asetpts=PTS-STARTPTS,{exact}"
    # Give the stretcher a little sound before and after the piece, then cut its output so
    # the piece starts where the picture does (cancelling the stretcher's lead).
    pre = min(PIECE_PREROLL_SEC, rel_start)
    head = pre / speed - atempo_lead_sec(speed)
    chain = (
        f"atrim=start={rel_start - pre:.4f}:end={rel_end + PIECE_GUARD_SEC:.4f},"
        f"asetpts=PTS-STARTPTS,{atempo_chain(speed)}"
    )
    if head > 1e-4:
        chain += f",atrim=start={head:.4f},asetpts=PTS-STARTPTS"
    elif head < -1e-4:
        chain += f",adelay={-head * 1000.0:.1f}:all=1"
    return f"{chain},{exact}"


def _audio_filters(job: SegmentJob) -> list[str]:
    dur = job.frame_count / job.fps
    silent = (
        f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_RATE},"
        f"atrim=duration={dur:.4f},asetpts=PTS-STARTPTS[aout]"
    )
    if not job.asset.has_audio or job.segment.mute_audio:
        return [silent]
    parts: list[str] = []
    pieces = job.pieces
    # Sound-delay correction: start the sound a little later in the source so it plays earlier
    # against the picture. Done in source time, before retiming, so it holds at any speed.
    advance = job.segment.audio_advance_sec
    head = f"[0:a]atrim=start={advance:.4f},asetpts=PTS-STARTPTS," if advance > 0 else "[0:a]"
    if len(pieces) == 1:
        lead_ms = atempo_lead_sec(pieces[0].speed) * 1000.0
        resync = f",adelay={lead_ms:.1f}:all=1" if lead_ms > 0 else ""
        parts.append(f"{head}asetpts=PTS-STARTPTS,{atempo_chain(pieces[0].speed)}{resync}[ar]")
    else:
        labels = "".join(f"[ap{i}]" for i in range(len(pieces)))
        parts.append(f"{head}asplit={len(pieces)}{labels}")
        for i, p in enumerate(pieces):
            chain = _retimed_piece(p.rel_start, p.rel_end, p.speed, p.output_duration)
            parts.append(f"[ap{i}]{chain}[aq{i}]")
        joined = "".join(f"[aq{i}]" for i in range(len(pieces)))
        parts.append(f"{joined}concat=n={len(pieces)}:v=0:a=1[ar]")
    fade_out_start = max(0.0, dur - 0.010)
    parts.append(
        f"[ar]volume={job.segment.audio_gain_db:.2f}dB,aresample={AUDIO_RATE},"
        f"aformat=sample_fmts=fltp:channel_layouts=stereo,apad=whole_dur={dur:.4f},"
        f"atrim=duration={dur:.4f},afade=t=in:st=0:d=0.008,"
        f"afade=t=out:st={fade_out_start:.4f}:d=0.010[aout]"
    )
    return parts


def _intermediate_codec_args(encoder: str) -> list[str]:
    if encoder == "h264_nvenc":
        video = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", "15", "-bf", "0"]
    else:
        video = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "12"]
    return [*video, "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le"]


def render_segment(
    job: SegmentJob,
    cache_dir: Path,
    encoder: str,
    ffmpeg_bin: str,
    use_hwaccel: bool = True,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[Path, bool]:
    """Render one clip to a cached near-lossless intermediate. Returns (path, was_cache_hit).

    Shots with motion fields are drawn frame by frame by ``engine.motion.shot_renderer``; only
    that path looks at ``cancel_check``.
    """
    from engine.rendering.color import output_color_args

    if job.segment.uses_motion:
        from engine.motion.shot_renderer import render_motion_segment

        return render_motion_segment(job, cache_dir, encoder, ffmpeg_bin, use_hwaccel, cancel_check)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"seg_{segment_cache_key(job)}.mkv"
    if out_path.exists() and out_path.stat().st_size > 1024:
        os.utime(out_path)  # mark as recently used so pruning keeps it
        return out_path, True
    tmp_path = out_path.with_suffix(".tmp.mkv")
    span = job.source_out - job.source_in
    graph = build_segment_filtergraph(job)
    timeout = int(max(180.0, 30.0 * job.output_duration + 60.0))
    attempts = [(use_hwaccel, encoder)]
    if use_hwaccel:
        attempts.append((False, encoder))
    if encoder != "libx264":
        attempts.append((False, "libx264"))
    last_err = ""
    for hw, enc in attempts:
        tmp_path.unlink(missing_ok=True)
        cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y"]
        if hw:
            cmd += ["-hwaccel", "cuda"]
        cmd += [
            "-ss", f"{job.source_in:.4f}", "-t", f"{span + 0.4:.4f}", "-i", job.asset.source_path,
            "-filter_complex", graph, "-map", "[vout]", "-map", "[aout]",
            *_intermediate_codec_args(enc),
            *output_color_args(), str(tmp_path),
        ]  # fmt: skip
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, shell=False)
        if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 1024:
            tmp_path.replace(out_path)
            return out_path, False
        last_err = proc.stderr.strip()[-600:]
    tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Segment {job.index} render failed: {last_err}")


def prune_segment_cache(cache_dir: Path, keep: set[Path], max_age_days: float = 3.0) -> int:
    """Delete cached clips not used by the current render and untouched for ``max_age_days``."""
    if not cache_dir.is_dir():
        return 0
    cutoff = time.time() - max_age_days * 86400.0
    removed = 0
    for path in cache_dir.glob("seg_*.mkv"):
        if path in keep:
            continue
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed
