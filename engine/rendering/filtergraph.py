"""Deterministic FFmpeg filtergraph compiler from validated EditDecisionPlan."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from app.models.media import MediaAsset
from app.models.plan import EditDecisionPlan, GraphicOverlaySpec, TransitionType
from app.security.paths import escape_ffmpeg_filter_path

if TYPE_CHECKING:
    from engine.graphics.kinetic import KineticClip

_COLOR_PRESETS: dict[str, str] = {
    "natural_balanced": "eq=contrast=1.02:saturation=1.03",
    "cinematic_warm": (
        "eq=contrast=1.06:saturation=1.07:brightness=0.01,colorbalance=rs=0.03:bs=-0.03"
    ),
    "vibrant_clean": "eq=contrast=1.07:saturation=1.16:brightness=0.015",
    "moody_contrast": "eq=contrast=1.12:saturation=0.92:brightness=-0.015",
    "sports_cinema": (
        "eq=contrast=1.10:saturation=1.14:brightness=0.012:gamma=0.98,"
        "colorbalance=rs=0.015:gs=0.025:bs=-0.02"
    ),
    "per_clip_match": "null",
}

_SEGMENT_GRADES: dict[str, str] = {
    "cricket_hot_recover": (
        "curves=all='0/0 0.22/0.16 0.50/0.41 0.78/0.69 1/0.89',"
        "eq=contrast=1.10:saturation=0.90:gamma=0.90,"
        "colorbalance=rs=0.025:gs=-0.04:bm=0.02:rh=0.015:gh=-0.02:bh=-0.01"
    ),
    "cricket_turf_natural": (
        "curves=all='0/0 0.20/0.15 0.50/0.43 0.80/0.74 1/0.91',"
        "eq=contrast=1.08:saturation=0.88:gamma=0.93,"
        "colorbalance=rm=0.025:gm=-0.06:gs=-0.035:bh=0.02"
    ),
    "cricket_dusk_prep": (
        "curves=all='0/0 0.18/0.14 0.50/0.46 0.82/0.77 1/0.92',"
        "eq=contrast=1.08:saturation=0.96:gamma=0.95,"
        "colorbalance=rs=0.02:gm=-0.02:bs=-0.015"
    ),
    "cricket_floodlight_drama": (
        "curves=all='0/0 0.16/0.10 0.48/0.44 0.80/0.75 1/0.91',"
        "eq=contrast=1.12:saturation=0.95:gamma=0.93,"
        "colorbalance=rs=-0.015:bs=0.035:rm=0.025:gm=-0.03:bm=-0.01,"
        "unsharp=5:5:0.35,vignette=PI/7"
    ),
}

_XFADE_MAP: dict[TransitionType, str] = {
    TransitionType.CROSS_DISSOLVE: "fade",
    TransitionType.WHIP_PAN: "slideleft",
    TransitionType.FLASH_CUT: "fadewhite",
    TransitionType.ZOOM_PUNCH: "smoothup",
}


@dataclass(frozen=True)
class OverlayPlacement:
    """Resolved RGBA PNG overlay asset and safe coordinates."""

    spec: GraphicOverlaySpec
    png_path: Path
    x: int
    y: int
    width: int
    height: int
    # Animated version of the card (engine.graphics.kinetic.KineticClip).  x, y, width, height
    # and png_path then describe the settled frame, which is what the quality checks look at.
    clip: KineticClip | None = None


@dataclass(frozen=True)
class CompiledFiltergraph:
    """Compiled FFmpeg inputs, filtergraph script, and output stream labels."""

    input_args: list[str]
    filter_script: str
    video_label: str
    audio_label: str
    expected_duration_sec: float


def _build_atempo_chain(speed: float) -> str:
    """Chain atempo filters safely within FFmpeg's [0.5, 2.0] per-filter limit."""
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


def build_ffmpeg_filtergraph(
    plan: EditDecisionPlan,
    asset_map: dict[str, MediaAsset],
    overlay_placements: list[OverlayPlacement],
    ass_path: Path | None,
    sfx_paths: dict[str, Path],
) -> CompiledFiltergraph:
    """Compile a validated EditDecisionPlan into deterministic FFmpeg filter syntax."""
    input_args: list[str] = []
    filters: list[str] = []
    fps = plan.export_fps

    seg_durations: list[float] = []
    seg_v_labels: list[str] = []
    seg_a_labels: list[str] = []

    # Track actual input stream count separately from len(input_args) since -stream_loop adds flags
    input_stream_count = 0

    for idx, seg in enumerate(plan.timeline_segments):
        asset = asset_map.get(seg.asset_id)
        if asset is None:
            raise ValueError(f"Timeline references unknown asset_id: {seg.asset_id}")

        input_idx = input_stream_count
        input_args.extend(["-i", asset.source_path])
        input_stream_count += 1

        raw_dur = max(0.2, seg.source_out - seg.source_in)
        freeze_dur = round(max(0.0, min(2.5, seg.freeze_at_end_sec)), 3)
        out_dur = (raw_dur / seg.speed) + freeze_dur
        seg_durations.append(out_dur)

        v_parts = [
            f"trim=start={seg.source_in:.3f}:end={seg.source_out:.3f}",
            f"setpts=(PTS-STARTPTS)/{seg.speed:.4f}",
            "scale=1080:1920:force_original_aspect_ratio=increase",
            (
                f"crop=1080:1920:'(iw-1080)*{seg.crop_center_x:.3f}'"
                f":'(ih-1920)*{seg.crop_center_y:.3f}'"
            ),
        ]
        play_dur = raw_dur / seg.speed
        if seg.zoom_effect in {"gentle_push_in", "punch_in"} and play_dur >= 1.2:
            amp = 0.08 if seg.zoom_effect == "punch_in" else 0.05
            v_parts.append(
                f"scale=w='trunc(1080*(1+{amp:.3f}*min(1,t/{play_dur:.3f}))/2)*2'"
                f":h='trunc(1920*(1+{amp:.3f}*min(1,t/{play_dur:.3f}))/2)*2':eval=frame"
            )
            v_parts.append("crop=1080:1920:'(iw-1080)/2':'(ih-1920)/2'")
        elif seg.zoom_effect == "snap_punch_out" and play_dur >= 0.8:
            v_parts.append(
                "scale=w='trunc(1080*(1+0.09*max(0,1-t/0.26))/2)*2'"
                ":h='trunc(1920*(1+0.09*max(0,1-t/0.26))/2)*2':eval=frame"
            )
            v_parts.append("crop=1080:1920:'(iw-1080)/2':'(ih-1920)/2'")

        if seg.color_grade_preset and seg.color_grade_preset in _SEGMENT_GRADES:
            v_parts.append(_SEGMENT_GRADES[seg.color_grade_preset])

        if seg.motion_blur and seg.speed >= 0.9:
            v_parts.append("tmix=frames=2:weights='3 1'")

        if freeze_dur > 0.0:
            v_parts.append(f"tpad=stop_mode=clone:stop_duration={freeze_dur:.3f}")

        v_parts.extend([f"fps={fps}", "settb=AVTB", "setsar=1", "format=yuv420p"])
        v_lbl = f"sv{idx}"
        filters.append(f"[{input_idx}:v]{','.join(v_parts)}[{v_lbl}]")
        seg_v_labels.append(v_lbl)

        mute_orig = (
            not plan.sound_design.preserve_original_audio
            and plan.sound_design.music_output_mode == "licensed_music_mix"
        )
        a_lbl = f"sa{idx}"
        if asset.has_audio and not mute_orig:
            atempo = _build_atempo_chain(seg.speed)
            a_chain = [
                f"atrim=start={seg.source_in:.3f}:end={seg.source_out:.3f}",
                "asetpts=PTS-STARTPTS",
                atempo,
                f"volume={seg.audio_gain_db:.2f}dB",
                "aformat=sample_rates=44100:channel_layouts=stereo",
            ]
            if freeze_dur > 0.0:
                a_chain.append(f"apad=pad_dur={freeze_dur:.3f}")
                a_chain.append(f"atrim=duration={out_dur:.3f}")
            filters.append(f"[{input_idx}:a]{','.join(a_chain)}[{a_lbl}]")
        else:
            filters.append(
                f"anullsrc=channel_layout=stereo:sample_rate=44100,"
                f"atrim=duration={out_dur:.3f},asetpts=PTS-STARTPTS[{a_lbl}]"
            )
        seg_a_labels.append(a_lbl)

    # Sequential concatenation / xfade transitions
    cur_v = seg_v_labels[0]
    cur_a = seg_a_labels[0]
    cur_dur = seg_durations[0]

    for idx in range(1, len(seg_v_labels)):
        nxt_v = seg_v_labels[idx]
        nxt_a = seg_a_labels[idx]
        nxt_dur = seg_durations[idx]
        trans = plan.timeline_segments[idx].transition_in
        xfade_name = _XFADE_MAP.get(trans)

        if xfade_name and cur_dur >= 1.1 and nxt_dur >= 1.1:
            t_dur = 0.25
            offset = max(0.05, cur_dur - t_dur)
            out_v = f"xv{idx}"
            out_a = f"xa{idx}"
            filters.append(
                f"[{cur_v}][{nxt_v}]xfade=transition={xfade_name}:"
                f"duration={t_dur:.2f}:offset={offset:.3f},settb=AVTB[{out_v}]"
            )
            filters.append(f"[{cur_a}][{nxt_a}]acrossfade=d={t_dur:.2f}[{out_a}]")
            cur_dur = cur_dur + nxt_dur - t_dur
            cur_v, cur_a = out_v, out_a
        else:
            out_v = f"cv{idx}"
            out_a = f"ca{idx}"
            filters.append(f"[{cur_v}][{nxt_v}]concat=n=2:v=1:a=0,settb=AVTB[{out_v}]")
            filters.append(f"[{cur_a}][{nxt_a}]concat=n=2:v=0:a=1[{out_a}]")
            cur_dur = cur_dur + nxt_dur
            cur_v, cur_a = out_v, out_a

    # Color grade + optional motivated visual effects
    grade_filter = _COLOR_PRESETS.get(plan.color_grade, _COLOR_PRESETS["natural_balanced"])
    polish_parts = [grade_filter]
    if "subtle_glow" in plan.visual_effects:
        polish_parts.append("unsharp=5:5:0.35")
    if "film_grain" in plan.visual_effects:
        polish_parts.append("noise=alls=3:allf=t+u")
    if "light_leak" in plan.visual_effects:
        polish_parts.append("vignette=PI/6")
    graded_v = "v_graded"
    filters.append(f"[{cur_v}]{','.join(polish_parts)}[{graded_v}]")
    cur_v = graded_v

    # Graphic overlays
    for ov_idx, placement in enumerate(overlay_placements):
        if not placement.png_path.exists():
            continue
        in_idx = input_stream_count
        input_args.extend(["-i", str(placement.png_path)])
        input_stream_count += 1
        nxt_v = f"v_ov{ov_idx}"
        s_t = max(0.0, placement.spec.start_sec)
        e_t = min(cur_dur, max(s_t + 0.2, placement.spec.end_sec))
        filters.append(
            f"[{cur_v}][{in_idx}:v]overlay=x={placement.x}:y={placement.y}:"
            f"eof_action=repeat:enable='between(t,{s_t:.3f},{e_t:.3f})'[{nxt_v}]"
        )
        cur_v = nxt_v

    # ASS caption burn-in
    if plan.captions.enabled and ass_path is not None and ass_path.exists():
        escaped_ass = escape_ffmpeg_filter_path(ass_path)
        cap_v = "v_cap"
        filters.append(f"[{cur_v}]ass='{escaped_ass}'[{cap_v}]")
        cur_v = cap_v

    # Final yuv420p safety
    final_v = "v_out"
    filters.append(f"[{cur_v}]format=yuv420p[{final_v}]")

    # Mix optional local SFX cues + optional verified licensed music bed with speech ducking
    extra_audio_labels: list[str] = []
    for s_idx, cue in enumerate(plan.sound_design.sfx_cues):
        cue_name = str(cue.get("cue", ""))
        cue_path = sfx_paths.get(cue_name)
        if cue_path is None or not cue_path.exists():
            continue
        delay_ms = max(0, int(float(cue.get("time_sec", 0.0)) * 1000.0))
        gain_db = max(-24.0, min(0.0, float(cue.get("gain_db", -9.0))))
        in_idx = input_stream_count
        input_args.extend(["-i", str(cue_path)])
        input_stream_count += 1
        s_lbl = f"sfx{s_idx}"
        filters.append(
            f"[{in_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"volume={gain_db:.1f}dB,adelay={delay_ms}|{delay_ms}[{s_lbl}]"
        )
        extra_audio_labels.append(s_lbl)

    sd = plan.sound_design
    if (
        sd.music_output_mode == "licensed_music_mix"
        and sd.music_license_verified
        and sd.music_track_path
        and Path(sd.music_track_path).exists()
        and sd.music_intensity > 0.01
    ):
        m_idx = input_stream_count
        input_args.extend(["-stream_loop", "-1", "-i", sd.music_track_path])
        input_stream_count += 1
        m_lbl = "music_bed"
        base_vol = max(0.05, min(0.85, sd.music_intensity * 0.72))
        fade_out_st = max(0.05, cur_dur - 0.55)
        fade_out_d = min(0.55, cur_dur * 0.4)
        m_parts = [
            "aformat=sample_rates=44100:channel_layouts=stereo",
            f"atrim=duration={cur_dur:.3f}",
            "asetpts=PTS-STARTPTS",
            f"volume={base_vol:.3f}",
        ]
        # Speech-aware dynamic ducking (-11 dB during dialogue intervals)
        duck_exprs = [
            f"between(t,{max(0.0, w0):.3f},{min(cur_dur, w1):.3f})"
            for w0, w1 in sd.dialogue_duck_windows
            if w1 > w0 and w0 < cur_dur
        ]
        if sd.duck_ambient_during_speech and duck_exprs:
            cond = "+".join(duck_exprs)
            m_parts.append(f"volume='if({cond},0.28,1.0)':eval=frame")
        fade_in_d = 0.04 if sd.music_output_mode == "licensed_music_mix" else 0.20
        m_parts.append(
            f"afade=t=in:st=0:d={fade_in_d:.2f},afade=t=out:st={fade_out_st:.3f}:d={fade_out_d:.3f}"
        )
        filters.append(f"[{m_idx}:a]{','.join(m_parts)}[{m_lbl}]")
        extra_audio_labels.append(m_lbl)

    if extra_audio_labels:
        mixed_a = "a_mix"
        inputs_str = f"[{cur_a}]" + "".join(f"[{lbl}]" for lbl in extra_audio_labels)
        n_mix = 1 + len(extra_audio_labels)
        filters.append(
            f"{inputs_str}amix=inputs={n_mix}:duration=first:dropout_transition=0:normalize=0"
            f"[{mixed_a}]"
        )
        cur_a = mixed_a

    final_a = "a_out"
    target_lufs = plan.sound_design.normalize_lufs
    # Safe gain trim + brickwall peak limiter (-1.5 dBFS); avoids loudnorm NaN on silence
    gain_offset = max(-6.0, min(6.0, target_lufs + 14.0))
    filters.append(
        f"[{cur_a}]volume={gain_offset:.2f}dB,"
        "alimiter=limit=0.80:level=disabled:attack=3:release=50,"
        f"aformat=sample_rates=44100:channel_layouts=stereo[{final_a}]"
    )

    return CompiledFiltergraph(
        input_args=input_args,
        filter_script=";\n".join(filters),
        video_label=f"[{final_v}]",
        audio_label=f"[{final_a}]",
        expected_duration_sec=round(cur_dur, 3),
    )
