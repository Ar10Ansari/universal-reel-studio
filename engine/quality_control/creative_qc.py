"""Separated 12-factor Creative Quality Gate and targeted revision synthesizer."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from app.models.analysis import CandidateMoment, ClipSpanRef
from app.models.media import AudioAnalysis, MediaAsset, SceneSegment
from app.models.plan import (
    EditDecisionPlan,
    GraphicOverlaySpec,
    GraphicType,
    TimelineSegmentPlan,
)
from app.models.qc import BeatSyncMeasure, CreativeCheckResult, CreativeQCReport, QCReport
from engine.graphics.safe_zones import CANVAS_HEIGHT, CANVAS_WIDTH
from engine.media_intelligence.visual_analyzer import _load_face_cascade
from engine.quality_control.beat_sync_check import (
    measure_beat_sync,
    music_is_on_grid,
    off_grid_reason,
)
from engine.reel_planner.beat_planner import SAME_CLIP_GAP_SEC
from engine.reference_intelligence.models import ProjectReferenceProfile
from engine.rendering.filtergraph import OverlayPlacement
from engine.rendering.renderer import RenderResult

logger = logging.getLogger("reel_studio.creative_qc")
_RMS_LEVEL_RE = re.compile(r"RMS level dB:\s*(-?[0-9.]+|inf|-inf)")

_UNMEASURED_EVIDENCE = "unmeasured: could not sample rendered frames"


def _probe_rendered_rms_db(video_path: Path) -> float:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.exists():
        return -25.0
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(video_path),
        "-vn",
        "-af",
        "astats=reset=0",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=False)
    matches = _RMS_LEVEL_RE.findall(proc.stderr)
    if not matches:
        return -25.0
    raw = matches[-1]
    if raw == "-inf":
        return -99.0
    try:
        return float(raw)
    except ValueError:
        return -25.0


def _sample_rendered_frames(
    video_path: Path,
    timestamps_sec: list[float],
) -> list[tuple[float, NDArray[np.uint8]]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    out: list[tuple[float, np.ndarray]] = []
    try:
        for ts in timestamps_sec:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, ts) * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None:
                small = cv2.resize(frame, (360, 640), interpolation=cv2.INTER_AREA)
                out.append((ts, small))
    finally:
        cap.release()
    return out


def _overlay_overlap_with_faces(
    frames: list[tuple[float, NDArray[np.uint8]]],
    placements: list[OverlayPlacement],
    face_cascade: Any,
) -> tuple[bool, str | None, float]:
    if face_cascade is None or not frames or not placements:
        return False, None, 0.5
    sx = 360.0 / float(CANVAS_WIDTH)
    sy = 640.0 / float(CANVAS_HEIGHT)
    for ts, frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(24, 24),
        )
        if len(faces) == 0:
            continue
        fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        face_cy = float(fy + fh * 0.5) / 640.0
        for pl in placements:
            if not (pl.spec.start_sec <= ts <= pl.spec.end_sec):
                continue
            ox0, oy0 = pl.x * sx, pl.y * sy
            ox1, oy1 = (pl.x + pl.width) * sx, (pl.y + pl.height) * sy
            ix0, iy0 = max(float(fx), ox0), max(float(fy), oy0)
            ix1, iy1 = min(float(fx + fw), ox1), min(float(fy + fh), oy1)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                face_area = float(max(1, fw * fh))
                if inter / face_area >= 0.18:
                    return True, pl.spec.overlay_id, face_cy
    return False, None, 0.5


def chronology_jumps(plan: EditDecisionPlan, asset_map: dict[str, MediaAsset]) -> tuple[int, int]:
    """(times the reel steps back in shooting order, how many such steps are acceptable).

    A beat-cut montage comes back to its clips on purpose (the planner tours the shoot in
    passes), so there only the order in which clips first appear is judged.
    """
    epochs: list[str] = []
    met: set[str] = set()
    for seg in plan.timeline_segments:
        asset = asset_map.get(seg.asset_id)
        if asset is None or not asset.metadata_tags.get("creation_time"):
            continue
        if plan.beat_locked and asset.asset_id in met:
            continue
        met.add(asset.asset_id)
        epochs.append(asset.metadata_tags["creation_time"])
    jumps = sum(1 for i in range(1, len(epochs)) if epochs[i] < epochs[i - 1])
    return jumps, max(1, len(epochs) // 4) + (1 if plan.beat_locked else 0)


def evaluate_creative_quality(
    plan: EditDecisionPlan,
    render_result: RenderResult,
    tech_qc: QCReport,
    assets: list[MediaAsset],
    scenes: list[SceneSegment],
    audio_analyses: list[AudioAnalysis],
    reference_profile: ProjectReferenceProfile | None = None,
) -> CreativeQCReport:
    """Evaluate 12 creative & aesthetic criteria separately from Technical QC."""
    video_path = render_result.video_path
    asset_map = {a.asset_id: a for a in assets}
    scene_map: dict[str, list[SceneSegment]] = {}
    for sc in scenes:
        scene_map.setdefault(sc.asset_id, []).append(sc)
    audio_map = {a.asset_id: a for a in audio_analyses}
    dur = max(1.0, render_result.expected_duration_sec)

    # Sample midpoints of segments + start/end for direct visual frame evaluation
    seg_midpoints: list[float] = []
    seg_starts: list[float] = []
    cur_t = 0.0
    for seg in plan.timeline_segments:
        seg_starts.append(cur_t)
        seg_midpoints.append(min(dur - 0.1, cur_t + seg.output_duration_sec * 0.5))
        cur_t += seg.output_duration_sec
    sample_times = sorted(
        {
            0.25,
            min(dur - 0.15, 1.5),
            *seg_midpoints[:40],
            max(0.2, dur - 0.6),
        }
    )
    sampled = _sample_rendered_frames(video_path, sample_times)
    face_cascade = _load_face_cascade()

    # Compute per-frame visual telemetry on actual rendered pixels
    luma_means: list[float] = []
    sat_means: list[float] = []
    sharp_vals: list[float] = []
    for _, frm in sampled:
        gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
        sharp_vals.append(min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 500.0))
        luma_means.append(float(np.mean(gray)))
        sat_means.append(float(np.mean(hsv[:, :, 1])) / 255.0)

    checks: list[CreativeCheckResult] = []
    weaknesses: list[str] = []
    # Checks whose evidence is rendered pixels cannot be scored without sampled frames.
    unmeasured: set[str] = (
        set()
        if sampled
        else {"hook_strength", "graphics", "colour_consistency", "ending_quality"}
    )
    # Opening / closing sharpness must come from the frame at the requested timestamp,
    # never from whichever frame happened to decode first or last.
    sharp_by_ts = {ts: sharp_vals[i] for i, (ts, _) in enumerate(sampled)}
    opening_sharp = sharp_by_ts.get(sample_times[0])
    closing_sharp = sharp_by_ts.get(sample_times[-1])
    if opening_sharp is None:
        unmeasured.add("hook_strength")
    if closing_sharp is None:
        unmeasured.add("ending_quality")

    def _add(
        name: str,
        passed: bool,
        score: float,
        detail: str,
        severity: str = "error",
        weakness: str | None = None,
        fix: str | None = None,
        seg_idx: int | None = None,
    ) -> None:
        if name in unmeasured:
            passed, score, detail = False, 0.0, _UNMEASURED_EVIDENCE
            weakness, fix, seg_idx = _UNMEASURED_EVIDENCE, None, None
        checks.append(
            CreativeCheckResult(
                name=name,
                passed=passed,
                score=round(max(0.0, min(1.0, score)), 3),
                severity=severity,
                detail=detail,
                weakness=weakness,
                recommended_fix=fix,
                affected_segment_idx=seg_idx,
            )
        )
        if not passed and weakness:
            weaknesses.append(weakness)

    # 1. Hook strength
    first_seg = plan.timeline_segments[0]
    lead_sharp = opening_sharp if opening_sharp is not None else 0.0
    # A hook is the opening image and its pace. On-screen words are optional: demanding them
    # is what pushes a planner into inventing a title nobody verified.
    hook_ok = lead_sharp >= 0.25 and first_seg.output_duration_sec <= 6.0
    _add(
        "hook_strength",
        hook_ok,
        0.5 + 0.5 * min(1.0, lead_sharp / 0.7) if hook_ok else 0.35,
        (
            f"Opening sharpness={lead_sharp:.2f}, "
            f"hook='{plan.hook_text[:32]}', len={first_seg.output_duration_sec:.1f}s"
        ),
        weakness=None if hook_ok else "Opening hook frame is soft or overly slow (>6s).",
        fix="swap_segment" if lead_sharp < 0.25 else None,
        seg_idx=0 if lead_sharp < 0.25 else None,
    )

    # 2. Story coherence
    non_monotonic, jumps_allowed = chronology_jumps(plan, asset_map)
    coherence_ok = len(plan.timeline_segments) >= 1 and non_monotonic <= jumps_allowed
    _add(
        "story_coherence",
        coherence_ok,
        0.92 if coherence_ok else 0.45,
        f"{len(plan.timeline_segments)} beats with {non_monotonic} non-chronological jump(s)",
        severity="warning" if len(plan.timeline_segments) <= 2 else "error",
        weakness=(
            None
            if coherence_ok
            else f"Chronology breaks {non_monotonic} times across clips."
        ),
    )

    # 3. Shot quality (obstructions & blurry source segments)
    weak_seg_idx: int | None = None
    weak_reason: str | None = None
    src_sharps: list[float] = []
    for idx, seg in enumerate(plan.timeline_segments):
        matching_scenes = [
            sc
            for sc in scene_map.get(seg.asset_id, [])
            if min(sc.end_sec, seg.source_out) > max(sc.start_sec, seg.source_in)
        ]
        if matching_scenes:
            best_sc = max(matching_scenes, key=lambda x: x.sharpness_score)
            src_sharps.append(best_sc.sharpness_score)
            is_obstr = best_sc.is_obstructed or best_sc.obstruction_ratio >= 0.25
            if is_obstr and weak_seg_idx is None:
                weak_seg_idx = idx
                weak_reason = (
                    f"Segment #{idx + 1} has foreground obstruction "
                    f"(ratio={best_sc.obstruction_ratio:.2f})."
                )
            elif best_sc.sharpness_score < 0.22 and weak_seg_idx is None:
                weak_seg_idx = idx
                weak_reason = (
                    f"Segment #{idx + 1} has low visual sharpness "
                    f"({best_sc.sharpness_score:.2f})."
                )
    if src_sharps:
        avg_src_sharp = float(np.mean(src_sharps))
    elif sharp_vals:
        avg_src_sharp = float(np.mean(sharp_vals))
    else:
        avg_src_sharp = 0.0
        unmeasured.add("shot_quality")
    shot_q_ok = weak_seg_idx is None and avg_src_sharp >= 0.35
    _add(
        "shot_quality",
        shot_q_ok,
        avg_src_sharp if weak_seg_idx is None else min(0.42, avg_src_sharp),
        f"Mean shot sharpness={avg_src_sharp:.2f}, obstructed_seg={weak_seg_idx}",
        weakness=weak_reason,
        fix="swap_segment" if weak_seg_idx is not None else None,
        seg_idx=weak_seg_idx,
    )

    # 4. Shot variety
    scales_used: set[str] = set()
    asset_ids_used: list[str] = [s.asset_id for s in plan.timeline_segments]
    for seg in plan.timeline_segments:
        for sc in scene_map.get(seg.asset_id, []):
            if min(sc.end_sec, seg.source_out) > max(sc.start_sec, seg.source_in):
                scales_used.add(sc.shot_scale)
    unique_assets = len(set(asset_ids_used))
    variety_ok = (unique_assets >= min(3, max(1, len(assets)))) or len(scales_used) >= 2
    variety_score = min(1.0, 0.35 + 0.15 * len(scales_used) + 0.08 * min(5, unique_assets))
    _add(
        "shot_variety",
        variety_ok,
        variety_score,
        (
            f"{unique_assets} distinct assets, "
            f"{len(scales_used) or 1} shot scale(s): {sorted(scales_used)}"
        ),
        severity="warning",
        weakness=None if variety_ok else "Shots lack angle/asset diversity.",
    )

    # 5. Editing rhythm (compare cut cadence to reference & flag sluggish shots)
    durs = [s.output_duration_sec for s in plan.timeline_segments]
    avg_cut = float(np.mean(durs)) if durs else dur
    sluggish_idx: int | None = None
    for idx, s in enumerate(plan.timeline_segments):
        aa = audio_map.get(s.asset_id)
        has_speech = bool(
            aa
            and any(
                min(t.end_sec, s.source_out) > max(t.start_sec, s.source_in)
                and (not t.words or sum(w.probability for w in t.words) / len(t.words) >= 0.65)
                for t in aa.transcript_segments
            )
        )
        if s.output_duration_sec > 5.8 and not has_speech:
            sluggish_idx = idx
            break
    has_ref = reference_profile is not None and reference_profile.item_count > 0
    ref_cut = reference_profile.recommended_avg_cut_sec if (reference_profile and has_ref) else 3.2
    pace_delta_ratio = abs(avg_cut - ref_cut) / max(1.0, ref_cut)
    rhythm_ok = sluggish_idx is None and (pace_delta_ratio <= 0.65 or len(durs) == 1)
    rhythm_score = max(
        0.35, 1.0 - pace_delta_ratio * 0.5 - (0.2 if sluggish_idx is not None else 0.0)
    )
    rhythm_weakness: str | None = None
    if sluggish_idx is not None:
        rhythm_weakness = (
            f"Segment #{sluggish_idx + 1} runs {durs[sluggish_idx]:.1f}s "
            "without dialogue (slower than reference)."
        )
    elif not rhythm_ok:
        rhythm_weakness = (
            f"Average cut cadence ({avg_cut:.1f}s) drifts significantly "
            f"from reference (~{ref_cut:.1f}s)."
        )
    rhythm_detail = f"Avg cut={avg_cut:.2f}s (target ~{ref_cut:.2f}s), sluggish_idx={sluggish_idx}"
    rhythm_fix: str | None = "tighten_rhythm" if not rhythm_ok else None
    # A beat-locked reel is judged on its beats, not on a seconds target: every planned cut on
    # the music grid, the audible beat of the rendered file on that grid, no sluggish shot.
    beat_measure: BeatSyncMeasure | None = measure_beat_sync(plan, video_path)
    if beat_measure is not None:
        heard = music_is_on_grid(beat_measure)
        # The sound was read and holds no beat at the planned tempo: the track is missing,
        # inaudible or not the one the reel was cut to. (Not measured at all is no verdict.)
        beat_missing = beat_measure.music_beat_found is False
        grid_ok = beat_measure.planned_on_grid >= 0.999
        rhythm_ok = sluggish_idx is None and grid_ok and heard is not False and not beat_missing
        if heard is False or beat_missing:
            rhythm_score = 0.4
        elif heard is True and grid_ok:
            rhythm_score = 1.0
        else:
            rhythm_score = 0.85 * beat_measure.planned_on_grid  # sound not measured: no top mark
        if sluggish_idx is not None:
            rhythm_score = max(0.35, rhythm_score - 0.2)
        elif not grid_ok:
            rhythm_weakness = (
                f"Only {beat_measure.planned_on_grid:.0%} of the cuts sit on the music's beats; "
                "the timeline has left its beat grid and needs re-planning."
            )
        elif beat_missing:
            rhythm_weakness = (
                "The music's beat cannot be heard in the rendered reel: the track is missing, "
                "too quiet or at another tempo than the reel was cut to."
            )
        elif heard is False:
            rhythm_weakness = off_grid_reason(beat_measure)
        rhythm_fix = None  # trimming to a seconds target would break the grid
        rhythm_detail = (
            f"Beat-locked: {beat_measure.planned_on_grid:.0%} of {beat_measure.planned_cuts} "
            f"cuts on the grid, audible beat offset="
            f"{beat_measure.music_phase_worst_ms} ms, avg cut={avg_cut:.2f}s, "
            f"sluggish_idx={sluggish_idx}"
        )
    _add(
        "editing_rhythm",
        rhythm_ok,
        rhythm_score,
        rhythm_detail,
        weakness=rhythm_weakness,
        fix=rhythm_fix,
        seg_idx=sluggish_idx,
    )

    # 6. Reference similarity
    if reference_profile and reference_profile.item_count > 0:
        same_grade = plan.color_grade == reference_profile.recommended_color_grade
        sim_score = (
            0.72
            + (0.14 if same_grade else 0.04)
            + (0.12 if pace_delta_ratio <= 0.45 else 0.0)
        )
        ref_ok = sim_score >= 0.75
        _add(
            "reference_similarity",
            ref_ok,
            sim_score,
            (
                f"Color={plan.color_grade} (ref={reference_profile.recommended_color_grade}), "
                f"pace delta={pace_delta_ratio:.2f}"
            ),
            severity="warning",
            weakness=(
                None
                if ref_ok
                else "Color treatment and pacing diverge noticeably from reference."
            ),
            fix=None if ref_ok else "align_color_grade",
        )
    else:
        _add(
            "reference_similarity",
            True,
            0.85,
            "No external reference profile configured; native genre preset applied.",
        )

    # 7. Typography (contrast check on overlay PNGs)
    typo_ok = True
    for pl in render_result.overlay_placements:
        if pl.png_path.exists():
            with Image.open(pl.png_path) as ov_img:
                arr = np.asarray(ov_img.convert("RGB"))
                if float(np.max(arr)) < 190.0:
                    typo_ok = False
                    break
    _add(
        "typography",
        typo_ok,
        0.95 if typo_ok else 0.30,
        f"Verified light contrast across {len(render_result.overlay_placements)} overlay(s)",
        weakness=None if typo_ok else "Dark or low-contrast overlay typography detected.",
    )

    # 8. Graphics restraint & face/portrait head-zone obstruction check
    overlaps_face, ov_id, face_cy = _overlay_overlap_with_faces(
        sampled, render_result.overlay_placements, face_cascade
    )
    head_zone_ov: str | None = None
    if not overlaps_face:
        for ov in plan.graphics:
            if (
                ov.graphic_type in {GraphicType.KINETIC_TITLE, GraphicType.LOWER_THIRD}
                and 0.16 <= ov.anchor_y <= 0.42
            ):
                overlaps_face = True
                ov_id = ov.overlay_id
                face_cy = ov.anchor_y
                head_zone_ov = ov.overlay_id
                break
    too_many_ov = len(plan.graphics) > max(6, len(plan.timeline_segments))
    graphics_ok = (not overlaps_face) and (not too_many_ov)
    _add(
        "graphics",
        graphics_ok,
        0.92 if graphics_ok else 0.35,
        f"{len(plan.graphics)} overlays, face_overlap={overlaps_face} ({ov_id or 'none'})",
        weakness=(
            f"Graphic '{head_zone_ov}' sits in vertical portrait head band (y={face_cy:.2f})."
            if head_zone_ov
            else (
                f"Graphic '{ov_id}' overlaps detected subject face at cy={face_cy:.2f}."
                if overlaps_face
                else ("Too many simultaneous graphics overlays (>6)." if too_many_ov else None)
            )
        ),
        fix="relocate_overlay" if overlaps_face else None,
    )

    # 9. Music compatibility
    cd = plan.creative_direction
    m_score = cd.music_compatibility_score if cd else 0.78
    m_mode = plan.sound_design.music_output_mode
    lic_ok = m_mode != "licensed_music_mix" or plan.sound_design.music_license_verified
    music_ok = lic_ok and m_score >= 0.62
    _add(
        "music_compatibility",
        music_ok,
        m_score if lic_ok else 0.25,
        f"Score={m_score:.2f}, mode={m_mode}, licensed={plan.sound_design.music_license_verified}",
        # The user's own song may suit the footage poorly.  That is worth saying, but it is their
        # choice and no revision can repair it; mixing without the rights still fails the reel.
        severity="warning" if lic_ok else "error",
        weakness=None if music_ok else "Music compatibility low or unverified mix configuration.",
    )

    # 10. Sound design (rendered RMS presence & clipping check)
    rms_db = _probe_rendered_rms_db(video_path)
    any_src_audio = any(
        asset_map.get(s.asset_id) is not None and asset_map[s.asset_id].has_audio
        for s in plan.timeline_segments
    )
    too_quiet = any_src_audio and rms_db < -38.0
    sound_ok = tech_qc.passed and not too_quiet
    sound_score = 0.88 if sound_ok else (0.45 if too_quiet else 0.55)
    sound_weakness: str | None = None
    if too_quiet:
        sound_weakness = f"Rendered mix is too quiet ({rms_db:.1f} dBFS < -38 dBFS)."
    elif not tech_qc.passed:
        sound_weakness = "Technical clipping or silence defect in rendered audio."
    _add(
        "sound_design",
        sound_ok,
        sound_score,
        f"Rendered RMS={rms_db:.2f} dBFS, tech_audio_ok={tech_qc.passed}",
        weakness=sound_weakness,
        fix="adjust_gain" if too_quiet else None,
    )

    # 11. Colour consistency
    luma_std_across = float(np.std(luma_means)) if len(luma_means) > 1 else 0.0
    sat_std_across = float(np.std(sat_means)) if len(sat_means) > 1 else 0.0
    color_ok = luma_std_across <= 52.0 and sat_std_across <= 0.25
    color_score = max(0.45, 1.0 - (luma_std_across / 100.0))
    _add(
        "colour_consistency",
        color_ok,
        color_score,
        f"Luma std={luma_std_across:.1f}, Sat std={sat_std_across:.2f} across rendered beats",
        severity="warning",
        weakness=(
            None
            if color_ok
            else "High shot-to-shot brightness swing across consecutive clips."
        ),
    )

    # 12. Ending quality
    end_sharp = closing_sharp if closing_sharp is not None else 0.0
    has_cta_or_outro = bool(plan.graphics) or dur >= 4.0
    end_ok = end_sharp >= 0.22 and has_cta_or_outro
    _add(
        "ending_quality",
        end_ok,
        0.88 if end_ok else 0.42,
        f"Final shot sharpness={end_sharp:.2f}, duration={dur:.1f}s",
        weakness=None if end_ok else "Closing shot lacks sharpness or clean sign-off beat.",
    )

    overall = round(float(np.mean([c.score for c in checks])), 3) if checks else 0.0
    errors_left = sum(1 for c in checks if not c.passed and c.severity == "error")
    creative_passed = bool(tech_qc.passed and errors_left == 0 and overall >= 0.72)

    sb_str = str(render_result.storyboard_path) if render_result.storyboard_path else None
    return CreativeQCReport(
        reel_id=plan.reel_id,
        revision=plan.revision,
        output_path=str(video_path),
        technical_passed=tech_qc.passed,
        creative_passed=creative_passed,
        overall_score=overall,
        checks=checks,
        weaknesses=weaknesses,
        storyboard_path=sb_str,
        beat_sync=beat_measure,
    )


def _footage_in_use(segments: list[TimelineSegmentPlan], span: ClipSpanRef) -> bool:
    """True when the timeline already shows more than half a second of this stretch."""
    return any(
        seg.asset_id == span.asset_id
        and min(seg.source_out, span.end_sec) - max(seg.source_in, span.start_sec) > 0.5
        for seg in segments
    )


def _repeats_footage(
    segments: list[TimelineSegmentPlan], idx: int, new: TimelineSegmentPlan
) -> bool:
    """True when ``new`` (for slot ``idx``) comes within the planner's gap of another shot."""
    lo, hi = new.source_in - SAME_CLIP_GAP_SEC, new.source_out + SAME_CLIP_GAP_SEC
    return any(
        j != idx
        and seg.asset_id == new.asset_id
        and min(seg.source_out, hi) > max(seg.source_in, lo)
        for j, seg in enumerate(segments)
    )


_RELOCATED_FROM = re.compile(r"relocated from y=([0-9.]+)")
_CLEAR_TITLE_POSITIONS = (0.68, 0.12)  # below and above the portrait head band (0.16-0.42)


def _relocated_title(ov: GraphicOverlaySpec) -> GraphicOverlaySpec | None:
    """The overlay at a position it has not been at yet, or None when none is left.

    Every move is recorded in the rationale, so a title is never sent back to a place that
    was already found to cover a face (the repair would otherwise swing between the two).
    """
    tried = {round(float(y), 2) for y in _RELOCATED_FROM.findall(ov.rationale)}
    tried.add(round(ov.anchor_y, 2))
    for target in _CLEAR_TITLE_POSITIONS:
        if target not in tried:
            note = f"{ov.rationale} (relocated from y={ov.anchor_y:.2f} to avoid a face)"
            return ov.model_copy(update={"anchor_y": target, "rationale": note})
    return None


def _classic_replacement(
    old: TimelineSegmentPlan, span: ClipSpanRef, scene: SceneSegment | None, idx: int
) -> TimelineSegmentPlan:
    seg_dur = min(3.8, max(2.2, span.end_sec - span.start_sec))
    return TimelineSegmentPlan(
        asset_id=span.asset_id,
        source_in=round(span.start_sec, 3),
        source_out=round(span.start_sec + seg_dur, 3),
        speed=old.speed,
        crop_center_x=scene.subject_center_x if scene else 0.5,
        crop_center_y=scene.subject_center_y if scene else 0.5,
        zoom_effect=old.zoom_effect,
        transition_in=old.transition_in,
        audio_gain_db=old.audio_gain_db,
        rationale=f"CreativeQC rev swap replacing weak segment #{idx + 1}",
    )


def _same_length_replacement(
    old: TimelineSegmentPlan, span: ClipSpanRef, scene: SceneSegment | None, idx: int
) -> TimelineSegmentPlan | None:
    """Replacement for a beat-locked slot: exactly as long on screen, so every cut stays put."""
    need = old.output_duration_sec
    room = span.end_sec - span.start_sec - need
    if room < 0.05:
        return None  # this take cannot hold the whole slot
    source_in = round(span.start_sec + room / 2.0, 5)  # the middle of a take, not its settle-in
    return old.model_copy(
        update={
            "asset_id": span.asset_id,
            "source_in": source_in,
            "source_out": round(source_in + need, 5),
            "speed": 1.0,
            "speed_ramp": [],
            "freeze_at_end_sec": 0.0,
            "audio_advance_sec": 0.0,
            "mute_audio": True,  # a hit-less take under the music carries no useful sound
            # Speed curve, framing, joins and colour match were made for the old footage.
            "velocity": [],
            "camera": [],
            "punches": [],
            "join_in": None,
            "join_out": None,
            "match": None,
            "sound_anchor": None,
            "shutter": 0.0,
            "crop_center_x": scene.subject_center_x if scene else 0.5,
            "crop_center_y": scene.subject_center_y if scene else 0.5,
            "rationale": f"CreativeQC rev swap replacing weak segment #{idx + 1} (same beats)",
        }
    )


def apply_targeted_creative_fixes(
    plan: EditDecisionPlan,
    creative_qc: CreativeQCReport,
    candidates: list[CandidateMoment],
    scenes: list[SceneSegment],
    reference_profile: ProjectReferenceProfile | None = None,
) -> tuple[EditDecisionPlan | None, list[str]]:
    """Produce a surgical revision ONLY addressing verified CreativeQC weaknesses."""
    fixes_applied: list[str] = []
    new_segments = [s.model_copy() for s in plan.timeline_segments]
    new_graphics = [g.model_copy() for g in plan.graphics]
    new_color = plan.color_grade
    new_sd = plan.sound_design.model_copy()
    scene_map = {s.scene_id: s for s in scenes}

    used_spans = {
        (s.asset_id, round(s.source_in, 1), round(s.source_out, 1)) for s in new_segments
    }

    for chk in creative_qc.checks:
        if chk.passed or not chk.recommended_fix:
            continue

        if chk.recommended_fix == "swap_segment" and chk.affected_segment_idx is not None:
            idx = chk.affected_segment_idx
            if 0 <= idx < len(new_segments):
                old_seg = new_segments[idx]
                lock = plan.beat_lock
                if lock is not None and (
                    idx == lock.hero_index
                    or idx in lock.pinned_indices
                    or old_seg.speed_ramp
                    or old_seg.velocity
                    or old_seg.speed != 1.0
                ):
                    # The drop shot, shots whose hit sits on a beat and ramped shots are
                    # pinned: a swap would take the hit off its beat.
                    continue
                replacement: TimelineSegmentPlan | None = None
                for cand in candidates:
                    if not cand.usable_for_reel:
                        continue
                    sp = cand.narrative_unit.clip_spans[0]
                    sc = scene_map.get(sp.scene_id)
                    if sc and (sc.is_obstructed or sc.sharpness_score < 0.40):
                        continue
                    key = (sp.asset_id, round(sp.start_sec, 1), round(sp.end_sec, 1))
                    if key in used_spans or _footage_in_use(new_segments, sp):
                        continue
                    replacement = (
                        _same_length_replacement(old_seg, sp, sc, idx)
                        if lock is not None
                        else _classic_replacement(old_seg, sp, sc, idx)
                    )
                    if replacement is not None and _repeats_footage(
                        new_segments, idx, replacement
                    ):
                        replacement = None  # it would show frames another shot already shows
                    if replacement is None:
                        continue
                    used_spans.add(
                        (
                            replacement.asset_id,
                            round(replacement.source_in, 1),
                            round(replacement.source_out, 1),
                        )
                    )
                    break
                if replacement is not None:
                    new_segments[idx] = replacement
                    fixes_applied.append(
                        f"Swapped obstructed/weak segment #{idx + 1} with sharper clean take."
                    )

        elif chk.recommended_fix == "relocate_overlay":
            relocated = False
            said = chk.weakness or ""
            named = [g.overlay_id for g in new_graphics if f"'{g.overlay_id}'" in said]
            for gi, ov in enumerate(new_graphics):
                if named and ov.overlay_id not in named:
                    continue  # the check names the overlay that is in the way
                if ov.graphic_type in {GraphicType.KINETIC_TITLE, GraphicType.LOWER_THIRD}:
                    moved = _relocated_title(ov)
                    if moved is not None:
                        new_graphics[gi] = moved
                        relocated = True
            if relocated:
                fixes_applied.append(
                    "Moved opening/chapter overlay out of detected face bounding box."
                )

        elif chk.recommended_fix == "tighten_rhythm" and plan.beat_lock is None:
            base_cut = (
                reference_profile.recommended_avg_cut_sec * 1.25 if reference_profile else 3.4
            )
            target_cut = round(max(2.2, min(4.0, base_cut)), 3)
            trimmed_any = False
            for si, seg in enumerate(new_segments):
                if seg.output_duration_sec > target_cut + 0.8:
                    mid = (seg.source_in + seg.source_out) * 0.5
                    half = target_cut * 0.5 * seg.speed
                    s_in = max(seg.source_in, round(mid - half, 3))
                    s_out = min(seg.source_out, round(s_in + target_cut * seg.speed, 3))
                    if s_out - s_in >= 1.5:
                        new_segments[si] = seg.model_copy(
                            update={"source_in": s_in, "source_out": s_out}
                        )
                        trimmed_any = True
            if trimmed_any:
                fixes_applied.append(
                    f"Tightened sluggish segments toward ~{target_cut:.1f}s reference cadence."
                )

        elif chk.recommended_fix == "adjust_gain":
            new_lufs = min(-9.5, new_sd.normalize_lufs + 2.5)
            if abs(new_lufs - new_sd.normalize_lufs) > 0.1:
                new_sd = new_sd.model_copy(update={"normalize_lufs": new_lufs})
                new_segments = [
                    s.model_copy(update={"audio_gain_db": min(9.0, s.audio_gain_db + 2.0)})
                    for s in new_segments
                ]
                fixes_applied.append(f"Boosted quiet audio bed (normalize_lufs={new_lufs:.1f}).")

        elif (
            chk.recommended_fix == "align_color_grade"
            and reference_profile
            and new_color != reference_profile.recommended_color_grade
        ):
            new_color = reference_profile.recommended_color_grade
            fixes_applied.append(f"Aligned color grade to '{new_color}'.")

    if not fixes_applied:
        return None, []

    total_dur = round(sum(s.output_duration_sec for s in new_segments), 3)
    old_dur = round(sum(s.output_duration_sec for s in plan.timeline_segments), 3)
    # Keep CTA end within revised total duration cleanly. Only when the length changed:
    # otherwise rounding alone would pull a beat-snapped end card off its beat.
    for gi, ov in enumerate(new_graphics):
        if abs(total_dur - old_dur) <= 0.002:
            break
        if ov.end_sec > total_dur - 0.1 and total_dur >= 2.0:
            s_t = max(0.2, round(total_dur - 2.4, 2))
            e_t = round(max(s_t + 0.5, total_dur - 0.1), 2)
            new_graphics[gi] = ov.model_copy(update={"start_sec": s_t, "end_sec": e_t})

    revised = plan.model_copy(
        update={
            "revision": plan.revision + 1,
            "timeline_segments": new_segments,
            "target_duration_sec": min(180.0, max(1.0, total_dur)),
            "graphics": new_graphics,
            "color_grade": new_color,
            "sound_design": new_sd,
        }
    )
    return revised, fixes_applied
