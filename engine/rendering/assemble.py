"""Timeline layout and final assembly of pre-rendered segments into the finished reel.

Cut points are pinned to exact output frames computed from the cumulative planned durations, and
transitions are centred on those cut points using source handles, so a transition never shifts
later cuts off the music's beat grid.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from app.models.media import MediaAsset
from app.models.plan import EditDecisionPlan, TimelineSegmentPlan, TransitionType
from engine.rendering.color import ToneMapSettings
from engine.rendering.segments import SegmentJob, build_speed_pieces

XFADE_NAMES: dict[TransitionType, str] = {
    TransitionType.CROSS_DISSOLVE: "fade",
    TransitionType.WHIP_PAN: "hblur",
    TransitionType.FLASH_CUT: "fadewhite",
    TransitionType.ZOOM_PUNCH: "zoomin",
    TransitionType.DIP_TO_BLACK: "fadeblack",
}
MIN_TRANSITION_SEC = 0.08


@dataclass(frozen=True)
class TimelineLayout:
    """Resolved segment jobs plus frame-exact cut points and centred transitions."""

    jobs: list[SegmentJob]
    cut_frames: list[int]  # timeline frame at which each segment nominally starts
    transitions: list[tuple[str | None, int]]  # per segment: (xfade name, duration in frames)
    total_frames: int
    fps: int

    @property
    def total_duration(self) -> float:
        return self.total_frames / self.fps

    @property
    def cut_times(self) -> list[float]:
        return [f / self.fps for f in self.cut_frames]


def _speed_at(segment: TimelineSegmentPlan, source_sec: float) -> float:
    speed = segment.speed
    for point in sorted(segment.speed_ramp, key=lambda q: q.source_sec):
        if point.source_sec <= source_sec:
            speed = point.speed
    return speed


def _planned_duration(segment: TimelineSegmentPlan) -> float:
    pieces = build_speed_pieces(segment, segment.source_in, segment.source_out)
    freeze = max(0.0, min(3.0, segment.freeze_at_end_sec))
    return sum(p.output_duration for p in pieces) + freeze


def plan_layout(
    plan: EditDecisionPlan,
    asset_map: dict[str, MediaAsset],
    tone: ToneMapSettings | None = None,
) -> TimelineLayout:
    """Resolve every timeline clip into a SegmentJob with handles and frame-exact timing."""
    fps = plan.export_fps
    tone_settings = (tone or ToneMapSettings()).validated()
    segments = plan.timeline_segments
    for seg in segments:
        if seg.asset_id not in asset_map:
            raise ValueError(f"Timeline references unknown asset_id: {seg.asset_id}")

    # Frame-exact cut points from cumulative planned time (no per-clip rounding drift).
    cut_frames: list[int] = []
    elapsed = 0.0
    for seg in segments:
        cut_frames.append(round(elapsed * fps))
        elapsed += _planned_duration(seg)
    total_frames = max(1, round(elapsed * fps))
    nominal = [
        (cut_frames[i + 1] if i + 1 < len(segments) else total_frames) - cut_frames[i]
        for i in range(len(segments))
    ]

    # Centred transitions: half the duration comes from each neighbour's source handle.
    head_frames = [0] * len(segments)
    tail_frames = [0] * len(segments)
    transitions: list[tuple[str | None, int]] = [(None, 0)]
    for i in range(1, len(segments)):
        seg, prev = segments[i], segments[i - 1]
        name = XFADE_NAMES.get(seg.transition_in)
        half = round(seg.transition_duration_sec * fps / 2)
        if name is None or half < 1:
            transitions.append((None, 0))
            continue
        prev_asset = asset_map[prev.asset_id]
        head_avail = seg.source_in / max(0.1, _speed_at(seg, seg.source_in))
        tail_room = max(0.0, prev_asset.duration_sec - prev.source_out - 0.05)
        tail_avail = tail_room / max(0.1, _speed_at(prev, prev.source_out))
        if prev.freeze_at_end_sec > 0.0:
            tail_avail = 10.0  # a frozen tail can always be held longer
        half = min(half, int(head_avail * fps), int(tail_avail * fps), nominal[i] // 3,
                   nominal[i - 1] // 3)
        if half * 2 / fps < MIN_TRANSITION_SEC:
            transitions.append((None, 0))
            continue
        head_frames[i] = half
        tail_frames[i - 1] = half
        transitions.append((name, half * 2))

    jobs: list[SegmentJob] = []
    for i, seg in enumerate(segments):
        asset = asset_map[seg.asset_id]
        src_in = max(0.0, seg.source_in - head_frames[i] / fps * _speed_at(seg, seg.source_in))
        freeze = max(0.0, min(3.0, seg.freeze_at_end_sec))
        src_out = seg.source_out
        if tail_frames[i] and freeze <= 0.0:
            src_out = seg.source_out + tail_frames[i] / fps * _speed_at(seg, seg.source_out)
        elif tail_frames[i]:
            freeze += tail_frames[i] / fps
        job = SegmentJob(
            index=i,
            segment=seg,
            asset=asset,
            source_in=src_in,
            source_out=src_out,
            pieces=build_speed_pieces(seg, src_in, src_out),
            freeze_sec=freeze,
            fps=fps,
            look=seg.color_grade_preset or plan.color_grade,
            tone=tone_settings,
        )
        frames = nominal[i] + head_frames[i] + tail_frames[i]
        jobs.append(replace(job, frames_override=frames))
    return TimelineLayout(jobs, cut_frames, transitions, total_frames, fps)


def build_timeline_filters(layout: TimelineLayout) -> tuple[list[str], str, str]:
    """Join segment inputs 0..N-1 (hard cuts via concat, transitions via xfade/acrossfade).

    Returns (filters, video_label, audio_label) without brackets on the labels.
    """
    fps = layout.fps
    filters: list[str] = []
    runs: list[list[int]] = [[0]]
    joins: list[tuple[str, int]] = []
    for i in range(1, len(layout.jobs)):
        name, frames = layout.transitions[i]
        if name is None:
            runs[-1].append(i)
        else:
            runs.append([i])
            joins.append((name, frames))

    # Force every clip's sound to exactly its picture length (to the sample): concatenated
    # audio that is even slightly short would pull all later camera sound ahead of the picture.
    for i, job in enumerate(layout.jobs):
        clip_sec = job.frame_count / fps
        filters.append(
            f"[{i}:a]apad=whole_dur={clip_sec:.6f},atrim=duration={clip_sec:.6f},"
            f"asetpts=PTS-STARTPTS[sa{i}]"
        )

    streams: list[tuple[str, str, int]] = []
    for r_idx, run in enumerate(runs):
        frames = sum(layout.jobs[i].frame_count for i in run)
        v_lbl, a_lbl = f"rv{r_idx}", f"ra{r_idx}"
        if len(run) == 1:
            filters.append(f"[{run[0]}:v]settb=AVTB,setpts=PTS-STARTPTS[{v_lbl}]")
            filters.append(f"[sa{run[0]}]anull[{a_lbl}]")
        else:
            v_in = "".join(f"[{i}:v]" for i in run)
            a_in = "".join(f"[sa{i}]" for i in run)
            filters.append(f"{v_in}concat=n={len(run)}:v=1:a=0,settb=AVTB,setpts=PTS-STARTPTS[{v_lbl}]")
            filters.append(f"{a_in}concat=n={len(run)}:v=0:a=1,asetpts=PTS-STARTPTS[{a_lbl}]")
        streams.append((v_lbl, a_lbl, frames))

    cur_v, cur_a, cur_frames = streams[0]
    for j, (name, d_frames) in enumerate(joins):
        nxt_v, nxt_a, nxt_frames = streams[j + 1]
        dur = d_frames / fps
        offset = cur_frames / fps - dur
        out_v, out_a = f"xv{j}", f"xa{j}"
        filters.append(
            f"[{cur_v}][{nxt_v}]xfade=transition={name}:duration={dur:.4f}:offset={offset:.4f},"
            f"settb=AVTB[{out_v}]"
        )
        filters.append(f"[{cur_a}][{nxt_a}]acrossfade=d={dur:.4f}:c1=tri:c2=tri[{out_a}]")
        cur_v, cur_a, cur_frames = out_v, out_a, cur_frames + nxt_frames - d_frames
    if cur_frames != layout.total_frames:
        raise ValueError(
            f"Assembled timeline is {cur_frames} frames but the plan needs {layout.total_frames}"
        )
    return filters, cur_v, cur_a


def build_finish_filters(cur_v: str, effects: list[str]) -> tuple[list[str], str]:
    """Whole-timeline finishing effects applied under the titles (bloom, vignette, grain)."""
    filters: list[str] = []
    wanted = set(effects)
    if "subtle_glow" in wanted or "bloom" in wanted:
        filters.append(f"[{cur_v}]split[fg_a][fg_b]")
        filters.append("[fg_b]gblur=sigma=22,eq=brightness=-0.12:contrast=1.25[fg_c]")
        filters.append("[fg_a][fg_c]blend=all_mode=screen:all_opacity=0.22[v_glow]")
        cur_v = "v_glow"
    chain: list[str] = []
    if "light_leak" in wanted or "vignette" in wanted:
        chain.append("vignette=PI/5.5")
    if "film_grain" in wanted:
        chain.append("noise=c0s=5:c0f=t+u")
    if chain:
        filters.append(f"[{cur_v}]{','.join(chain)}[v_fin]")
        cur_v = "v_fin"
    return filters, cur_v


def build_overlay_filters(
    cur_v: str,
    overlays: list[tuple[int, float, float, int, int, float, float]],
    total_duration: float,
    motions: list[str] | None = None,
) -> tuple[list[str], str]:
    """Composite looped RGBA overlay inputs with alpha fades and an optional eased entrance.

    Each overlay is (input_index, start_sec, end_sec, x, y, fade_in_sec, fade_out_sec).
    """
    filters: list[str] = []
    for n, (in_idx, start, end, x, y, fade_in, fade_out) in enumerate(overlays):
        start = max(0.0, start)
        end = min(total_duration, max(start + 0.1, end))
        dur = end - start
        fade_in = min(fade_in, dur / 2)
        fade_out = min(fade_out, dur / 2)
        chain = ["format=rgba"]
        if fade_in > 0.01:
            chain.append(f"fade=t=in:st=0:d={fade_in:.3f}:alpha=1")
        if fade_out > 0.01:
            chain.append(f"fade=t=out:st={dur - fade_out:.3f}:d={fade_out:.3f}:alpha=1")
        chain.append(f"setpts=PTS-STARTPTS+{start:.3f}/TB")
        filters.append(f"[{in_idx}:v]{','.join(chain)}[ovl{n}]")
        nxt = f"vov{n}"
        y_expr = str(y)
        travel = {"rise": 46, "drop": -46}.get(motions[n] if motions else "none", 0)
        if travel:
            ease_sec = max(0.12, fade_in if fade_in > 0.01 else 0.3)
            y_expr = f"'{y}+{travel}*pow(1-min(1,max(0,t-{start:.3f})/{ease_sec:.3f}),3)'"
        filters.append(
            f"[{cur_v}][ovl{n}]overlay=x={x}:y={y_expr}:eof_action=pass:"
            f"enable='between(t,{start:.3f},{end:.3f})'[{nxt}]"
        )
        cur_v = nxt
    return filters, cur_v


def build_audio_mix_filters(
    cur_a: str,
    sfx: list[tuple[int, float, float]],
    music_index: int | None,
    music_gain_db: float,
    music_fades: tuple[float, float],
    duck_windows: list[tuple[float, float]],
    total_duration: float,
    music_start_sec: float = 0.0,
    music_curve: str | None = None,
) -> tuple[list[str], str]:
    """Mix camera audio with SFX cues (input, time_sec, gain_db) and an optional music bed.

    The music in-point is cut with ``atrim`` on the decoded stream (sample accurate) rather than
    by seeking the input: MP3 seeks are only estimates and would knock every cut off the beat.
    ``music_curve`` is a ready volume filter that rides the music's level over the reel.
    """
    filters: list[str] = []
    extra: list[str] = []
    for n, (in_idx, time_sec, gain_db) in enumerate(sfx):
        delay_ms = max(0, round(time_sec * 1000.0))
        filters.append(
            f"[{in_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={gain_db:.1f}dB,adelay={delay_ms}:all=1[sfx{n}]"
        )
        extra.append(f"sfx{n}")
    if music_index is not None:
        fade_in, fade_out = music_fades
        fade_out = min(fade_out, total_duration * 0.5)
        parts = [
            "aresample=48000",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"atrim=start={max(0.0, music_start_sec):.4f}:duration={total_duration:.4f}",
            "asetpts=PTS-STARTPTS",
            f"volume={music_gain_db:.2f}dB",
        ]
        if music_curve:
            parts.append(music_curve)
        ducks = [
            f"between(t,{max(0.0, a):.3f},{min(total_duration, b):.3f})"
            for a, b in duck_windows
            if b > a and a < total_duration
        ]
        if ducks:
            parts.append(f"volume='if({'+'.join(ducks)},0.30,1.0)':eval=frame")
        if fade_in > 0.005:
            parts.append(f"afade=t=in:st=0:d={fade_in:.3f}")
        if fade_out > 0.005:
            parts.append(f"afade=t=out:st={total_duration - fade_out:.3f}:d={fade_out:.3f}")
        filters.append(f"[{music_index}:a]{','.join(parts)}[music]")
        extra.append("music")
    if not extra:
        return filters, cur_a
    inputs = f"[{cur_a}]" + "".join(f"[{lbl}]" for lbl in extra)
    mix_opts = f"inputs={1 + len(extra)}:duration=first:dropout_transition=0:normalize=0"
    filters.append(f"{inputs}amix={mix_opts}[amix]")
    return filters, "amix"


_LUFS_RE = re.compile(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS")


def measure_integrated_lufs(media_path: Path, ffmpeg_bin: str) -> float | None:
    """Integrated programme loudness (EBU R128) of a file's first audio stream, or None."""
    cmd = [
        ffmpeg_bin, "-hide_banner", "-nostats", "-i", str(media_path),
        "-map", "0:a:0", "-af", "ebur128", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, shell=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    matches = _LUFS_RE.findall(proc.stderr)
    if not matches:
        return None
    value = float(matches[-1])
    return value if value > -69.0 else None


def loudness_gain_db(measured_lufs: float | None, target_lufs: float) -> float:
    """Linear gain that moves the mix to the target loudness (bounded to a sane range)."""
    if measured_lufs is None:
        return 0.0
    return max(-15.0, min(15.0, target_lufs - measured_lufs))
