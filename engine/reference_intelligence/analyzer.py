"""Non-destructive reference media analyzer for videos, stills, typography, and color."""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from app.models.media import MediaAsset, MediaType
from app.security.paths import (
    SUPPORTED_VIDEO_EXTENSIONS,
    validate_contained_path,
)
from engine.audio_intelligence.acoustics import analyze_wav_acoustics
from engine.media_intelligence.probe import probe_media_asset
from engine.media_intelligence.scenes import detect_scenes
from engine.media_intelligence.visual_analyzer import (
    _classify_camera_motion,
    _estimate_subject_center,
    _load_face_cascade,
)
from engine.reference_intelligence.models import ProjectReferenceProfile, ReferenceItemAnalysis

SUPPORTED_REFERENCE_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
logger = logging.getLogger(__name__)


def _analyze_frame_look(
    bgr: np.ndarray,
) -> tuple[list[str], str, float, float, float, Literal["upper", "middle", "lower_safe"], str]:
    """Extract palette, color look, and edge zones ignoring outer watermark borders."""
    h, w = bgr.shape[:2]
    # Trim 12% outer border to reduce channel watermarks / corner logos
    y0, y1 = int(h * 0.12), max(int(h * 0.88), int(h * 0.12) + 16)
    x0, x1 = int(w * 0.12), max(int(w * 0.88), int(w * 0.12) + 16)
    core = bgr[y0:y1, x0:x1] if h >= 40 and w >= 40 else bgr

    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)

    saturation = float(np.mean(hsv[:, :, 1])) / 255.0
    contrast = min(1.0, float(np.std(gray)) / 72.0)

    b_mean = float(np.mean(core[:, :, 0])) / 255.0
    g_mean = float(np.mean(core[:, :, 1])) / 255.0
    r_mean = float(np.mean(core[:, :, 2])) / 255.0
    warmth = max(-1.0, min(1.0, (r_mean - b_mean) * 2.2))

    # Map color look cleanly to built-in grading presets
    if contrast >= 0.58 and saturation < 0.40:
        preset = "moody_contrast"
    elif warmth >= 0.16 and g_mean >= b_mean:
        preset = "cinematic_warm"
    elif saturation >= 0.48:
        preset = "vibrant_clean"
    else:
        preset = "natural_balanced"

    # Quantized palette extraction (top 3 representative colors)
    small = cv2.resize(core, (48, 48), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    quant = ((rgb // 32) * 32 + 16).clip(0, 255)
    counts = Counter(map(tuple, quant.tolist()))
    palette = [f"#{r:02x}{g:02x}{b:02x}" for (r, g, b), _ in counts.most_common(3)]

    # Edge-band concentration for safe caption placement estimation
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    band_h = max(1, mag.shape[0] // 3)
    upper_e = float(np.mean(mag[:band_h, :]))
    mid_e = float(np.mean(mag[band_h : band_h * 2, :]))
    lower_e = float(np.mean(mag[band_h * 2 :, :]))

    caption_zone: Literal["upper", "middle", "lower_safe"]
    if mid_e >= upper_e * 1.15 and mid_e >= lower_e * 1.15:
        caption_zone = "middle"
    elif upper_e > lower_e * 1.15:
        caption_zone = "upper"
    else:
        caption_zone = "lower_safe"

    typo_style = (
        "kinetic_impact"
        if contrast > 0.55 and saturation > 0.45
        else ("clean_subtle" if saturation < 0.32 else "bold_highlight")
    )

    return (
        palette,
        preset,
        round(saturation, 3),
        round(contrast, 3),
        round(warmth, 3),
        caption_zone,
        typo_style,
    )


def _analyze_reference_image(
    path: Path,
    base_dir: Path,
) -> ReferenceItemAnalysis:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Unable to read reference image: {path.name}")
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = _load_face_cascade()
    cx, cy, _ = _estimate_subject_center(gray, face_cascade)
    palette, preset, sat, contrast, warmth, cap_zone, typo = _analyze_frame_look(bgr)

    rel = path.relative_to(base_dir)
    subfolder = rel.parts[0] if len(rel.parts) > 1 else "root"
    ref_id = f"ref_{hashlib.sha256(str(path.resolve()).encode('utf-8')).hexdigest()[:10]}"
    intensity: Literal["minimal", "balanced", "dynamic"] = (
        "dynamic" if sat > 0.58 and contrast > 0.5 else ("minimal" if sat < 0.28 else "balanced")
    )

    return ReferenceItemAnalysis(
        reference_id=ref_id,
        source_path=str(path),
        filename=path.name,
        subfolder=subfolder,
        media_kind="image",
        width=w,
        height=h,
        dominant_transitions=["hard_cut", "cross_dissolve"],
        color_grade_preset=preset,
        dominant_palette_hex=palette,
        saturation_score=sat,
        contrast_score=contrast,
        warmth_score=warmth,
        caption_zone=cap_zone,
        typography_style=typo,
        graphics_intensity_hint=intensity,
        camera_motion_style="smooth_pan",
        composition_focus=(round(cx, 3), round(cy, 3)),
        summary_notes=(
            f"Still reference ({preset}, palette={','.join(palette)}, "
            f"typo={typo}, zone={cap_zone})."
        ),
    )


def _extract_temp_audio_stats(
    video_path: Path,
    tmp_root: Path | None,
) -> tuple[float | None, float]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None, 0.0
    base_tmp = str(tmp_root) if tmp_root is not None else None
    if tmp_root is not None:
        tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base_tmp, prefix="ref_aud_") as td:
        wav_path = Path(td) / "ref_audio.wav"
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-t",
            "25",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
            str(wav_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, shell=False)
        if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size <= 44:
            return None, 0.0
        acoustics = analyze_wav_acoustics("ref_tmp", wav_path)
        energy_norm = max(0.0, min(1.0, (acoustics.rms_db + 36.0) / 30.0))
        return acoustics.bpm_estimate, round(energy_norm, 3)


def _analyze_reference_video(
    path: Path,
    base_dir: Path,
    tmp_root: Path | None,
) -> ReferenceItemAnalysis:
    rel = path.relative_to(base_dir)
    subfolder = rel.parts[0] if len(rel.parts) > 1 else "root"
    ref_id = f"ref_{hashlib.sha256(str(path.resolve()).encode('utf-8')).hexdigest()[:10]}"

    dummy_asset = MediaAsset(
        asset_id=ref_id,
        project_id="reference_scan",
        source_path=str(path),
        filename=path.name,
        sha256_prefix=ref_id[-8:],
        file_size_bytes=path.stat().st_size,
        media_type=MediaType.VIDEO,
    )
    probed = probe_media_asset(dummy_asset)
    scene_spans = detect_scenes(probed, threshold=25.0, min_scene_len_sec=0.6)
    shot_count = max(1, len(scene_spans))
    dur = max(0.5, probed.duration_sec)
    avg_shot = round(dur / float(shot_count), 3)
    cuts_per_min = round((shot_count / dur) * 60.0, 1)

    cap = cv2.VideoCapture(str(path))
    diffs: list[float] = []
    frame_looks: list[
        tuple[list[str], str, float, float, float, Literal["upper", "middle", "lower_safe"], str]
    ] = []
    centers: list[tuple[float, float]] = []
    face_cascade = _load_face_cascade()
    prev_gray: np.ndarray | None = None

    sample_count = min(14, max(4, shot_count * 2))
    sample_times = np.linspace(0.1, max(0.2, dur - 0.15), num=sample_count)
    try:
        for t_sec in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t_sec * 1000.0))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            small = cv2.resize(frame, (360, 640), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diffs.append(float(np.mean(cv2.absdiff(prev_gray, gray))))
            prev_gray = gray
            frame_looks.append(_analyze_frame_look(small))
            cx, cy, _ = _estimate_subject_center(gray, face_cascade)
            centers.append((cx, cy))
    finally:
        cap.release()

    motion_score, motion_type = _classify_camera_motion(diffs)
    if frame_looks:
        presets = Counter(x[1] for x in frame_looks)
        preset = presets.most_common(1)[0][0]
        palettes = [hex_c for x in frame_looks for hex_c in x[0]]
        palette = [c for c, _ in Counter(palettes).most_common(3)]
        sat = round(float(np.mean([x[2] for x in frame_looks])), 3)
        contrast = round(float(np.mean([x[3] for x in frame_looks])), 3)
        warmth = round(float(np.mean([x[4] for x in frame_looks])), 3)
        zones = Counter(x[5] for x in frame_looks)
        cap_zone = zones.most_common(1)[0][0]
        typos = Counter(x[6] for x in frame_looks)
        typo = typos.most_common(1)[0][0]
    else:
        palette = ["#1e293b", "#f59e0b", "#ffffff"]
        preset = "natural_balanced"
        sat = 0.5
        contrast = 0.5
        warmth = 0.0
        cap_zone = "lower_safe"
        typo = "bold_highlight"

    transitions: list[str]
    if avg_shot <= 1.8 and motion_score > 0.3:
        transitions = ["whip_pan", "flash_cut", "hard_cut"]
    elif avg_shot >= 3.2:
        transitions = ["cross_dissolve", "hard_cut"]
    else:
        transitions = ["hard_cut", "zoom_punch"]

    intensity: Literal["minimal", "balanced", "dynamic"] = (
        "dynamic"
        if (avg_shot <= 2.2 or motion_score > 0.45)
        else ("minimal" if avg_shot >= 4.2 and motion_score < 0.15 else "balanced")
    )

    ref_bpm, audio_energy = (
        _extract_temp_audio_stats(path, tmp_root=tmp_root) if probed.has_audio else (None, 0.0)
    )
    avg_cx = round(float(np.mean([c[0] for c in centers])), 3) if centers else 0.5
    avg_cy = round(float(np.mean([c[1] for c in centers])), 3) if centers else 0.5

    return ReferenceItemAnalysis(
        reference_id=ref_id,
        source_path=str(path),
        filename=path.name,
        subfolder=subfolder,
        media_kind="video",
        duration_sec=round(dur, 2),
        width=probed.width,
        height=probed.height,
        shot_count=shot_count,
        avg_shot_duration_sec=avg_shot,
        cuts_per_minute=cuts_per_min,
        dominant_transitions=transitions,
        color_grade_preset=preset,
        dominant_palette_hex=palette,
        saturation_score=sat,
        contrast_score=contrast,
        warmth_score=warmth,
        caption_zone=cap_zone,
        typography_style=typo,
        graphics_intensity_hint=intensity,
        camera_motion_style=motion_type.value,
        composition_focus=(avg_cx, avg_cy),
        reference_bpm=ref_bpm,
        audio_energy=audio_energy,
        summary_notes=(
            f"Video reference ({shot_count} shots, avg {avg_shot:.1f}s/shot, {preset}, "
            f"motion={motion_type.value}, bpm={ref_bpm or 'N/A'})."
        ),
    )


def scan_and_analyze_references(
    references_dir: Path,
    subfolder: str | None = None,
    tmp_root: Path | None = None,
) -> ProjectReferenceProfile:
    """Scan references/ read-only and extract style/pacing/color/typography blueprint."""
    base = references_dir.resolve()
    if not base.exists() or not base.is_dir():
        return ProjectReferenceProfile(references_dir=str(base), subfolder_filter=subfolder)

    scan_root = base
    if subfolder and subfolder.strip():
        scan_root = validate_contained_path(subfolder.strip().replace("\\", "/"), base)
        if not scan_root.exists() or not scan_root.is_dir():
            return ProjectReferenceProfile(
                references_dir=str(base),
                subfolder_filter=subfolder,
                inspiration_summary=f"Reference subfolder '{subfolder}' not found.",
            )

    items: list[ReferenceItemAnalysis] = []
    for p in sorted(scan_root.rglob("*")):
        if not p.is_file():
            continue
        validate_contained_path(p, base)
        ext = p.suffix.lower()
        try:
            if ext in SUPPORTED_REFERENCE_IMAGE_EXTENSIONS:
                items.append(_analyze_reference_image(p, base))
            elif ext in SUPPORTED_VIDEO_EXTENSIONS:
                items.append(_analyze_reference_video(p, base, tmp_root=tmp_root))
        except Exception as exc:
            logger.warning("Skipping unreadable reference file %s: %s", p.name, exc)

    if not items:
        return ProjectReferenceProfile(
            references_dir=str(base),
            subfolder_filter=subfolder,
            inspiration_summary="No supported reference videos or images found in references/.",
        )

    subfolders = sorted({i.subfolder for i in items})
    video_items = [i for i in items if i.media_kind == "video"]
    image_items = [i for i in items if i.media_kind == "image"]

    shot_durs = [
        i.avg_shot_duration_sec for i in video_items if i.avg_shot_duration_sec is not None
    ]
    avg_cut = round(float(np.mean(shot_durs)), 2) if shot_durs else 2.5
    cuts_per_min = round(60.0 / max(0.8, avg_cut), 1)
    pace_cat: Literal["fast_kinetic", "dynamic", "measured", "cinematic_slow"]
    if avg_cut < 1.6:
        pace_cat = "fast_kinetic"
    elif avg_cut <= 2.8:
        pace_cat = "dynamic"
    elif avg_cut <= 4.2:
        pace_cat = "measured"
    else:
        pace_cat = "cinematic_slow"

    trans_counts = Counter(t for i in items for t in i.dominant_transitions)
    pref_trans = [t for t, _ in trans_counts.most_common(3)] or ["hard_cut"]

    grade = Counter(i.color_grade_preset for i in items).most_common(1)[0][0]
    palette = [
        c for c, _ in Counter(h for i in items for h in i.dominant_palette_hex).most_common(3)
    ]
    typo = Counter(i.typography_style for i in items).most_common(1)[0][0]
    zone = Counter(i.caption_zone for i in items).most_common(1)[0][0]
    intensity = Counter(i.graphics_intensity_hint for i in items).most_common(1)[0][0]
    cam_style = Counter(i.camera_motion_style for i in items).most_common(1)[0][0]

    bpm_vals = [i.reference_bpm for i in video_items if i.reference_bpm is not None]
    avg_bpm = round(float(np.mean(bpm_vals)), 1) if bpm_vals else None
    avg_aud_e = float(np.mean([i.audio_energy for i in video_items])) if video_items else 0.0
    sd_hint = (
        "Punchy beat-synced SFX & clear headroom matching reference cadence (no cloned audio)."
        if avg_aud_e >= 0.55 or pace_cat in {"fast_kinetic", "dynamic"}
        else "Subtle spatial sound bed leaving clear voice clarity (no cloned audio)."
    )

    summary = (
        f"Analyzed {len(items)} reference(s) ({len(video_items)} video, {len(image_items)} image) "
        f"across {len(subfolders)} folder(s): pace={pace_cat} (~{avg_cut:.1f}s/cut), "
        f"grade={grade}, transitions={','.join(pref_trans)}, caption_style={typo} ({zone}). "
        "Used strictly as style inspiration—zero watermarks, logos, or audio cloned."
    )

    return ProjectReferenceProfile(
        references_dir=str(base),
        subfolder_filter=subfolder,
        item_count=len(items),
        video_count=len(video_items),
        image_count=len(image_items),
        subfolders=subfolders,
        items=items,
        pace_category=pace_cat,
        recommended_avg_cut_sec=avg_cut,
        cuts_per_minute=cuts_per_min,
        preferred_transitions=pref_trans,
        recommended_color_grade=grade,
        palette_hex=palette,
        recommended_caption_style=typo,
        recommended_caption_zone=zone,
        recommended_graphics_intensity=intensity,
        camera_motion_style=cam_style,
        reference_bpm=avg_bpm,
        sound_design_hint=sd_hint,
        inspiration_summary=summary,
    )
