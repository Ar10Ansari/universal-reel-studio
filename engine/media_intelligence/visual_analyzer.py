"""OpenCV visual quality, camera motion, saliency crop center, and dHash analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from app.models.common import CameraMotionType
from app.models.media import MediaAsset, MediaType, SceneSegment

logger = logging.getLogger(__name__)
_reported_problems: set[str] = set()  # each missing-detector problem is logged once per process

SAMPLES_PER_SECOND = 4.0
MIN_SAMPLES_PER_SCENE = 4
MAX_SAMPLES_PER_SCENE = 48


def _sample_count(span_dur: float, max_samples: int = MAX_SAMPLES_PER_SCENE) -> int:
    """Fixed-rate sampling: 4 frames per second of scene, clamped to [4, max_samples]."""
    upper = max(MIN_SAMPLES_PER_SCENE, min(MAX_SAMPLES_PER_SCENE, max_samples))
    wanted = round(span_dur * SAMPLES_PER_SECOND)
    return min(upper, max(MIN_SAMPLES_PER_SCENE, wanted))


def _load_face_cascade(name: str = "haarcascade_frontalface_default.xml") -> Any:
    """OpenCV's face detector, or None with one warning in the log when it is not there.

    Everything still runs without it, only worse: framing no longer knows where faces are.  That
    must not go unnoticed, so the first miss says what is wrong and how to repair it.
    """
    cv2_data = getattr(cv2, "data", None)
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cv2_data is None or cascade_cls is None:
        problem = f"OpenCV {cv2.__version__} has no CascadeClassifier"
    else:
        cascade_path = Path(cv2_data.haarcascades) / name
        if cascade_path.exists():
            cascade = cascade_cls(str(cascade_path))
            if not cascade.empty():
                return cascade
        problem = f"OpenCV cannot load {cascade_path}"
    if problem not in _reported_problems:
        _reported_problems.add(problem)
        logger.warning(
            "Face detection is OFF: %s. Framing and quality checks will not know where faces are. "
            "Reinstall opencv-python-headless 4.x (version 5 dropped this detector).",
            problem,
        )
    return None


def _compute_dhash(gray_frame: np.ndarray) -> str:
    resized = cv2.resize(gray_frame, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def _estimate_subject_center(
    gray_frame: np.ndarray,
    face_cascade: Any,
) -> tuple[float, float, bool]:
    h, w = gray_frame.shape[:2]
    if h == 0 or w == 0:
        return 0.5, 0.5, False

    if face_cascade is not None:
        faces = face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(24, 24),
        )
        if len(faces) > 0:
            # Track largest face for 9:16 portrait reframe
            x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            cx = float(x + fw * 0.5) / float(w)
            cy = float(y + fh * 0.45) / float(h)
            return min(max(cx, 0.15), 0.85), min(max(cy, 0.15), 0.85), True

    # Saliency fallback using Sobel gradient energy centroid
    gx = cv2.Sobel(gray_frame, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_frame, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    total = float(np.sum(mag))
    if total < 1e-3:
        return 0.5, 0.5, False
    ys, xs = np.indices(mag.shape)
    cx = float(np.sum(xs * mag) / total) / float(w)
    cy = float(np.sum(ys * mag) / total) / float(h)
    return min(max(cx, 0.2), 0.8), min(max(cy, 0.2), 0.8), False


def _estimate_shot_scale(
    gray_frame: np.ndarray,
    faces: Any,
    edge_density: float,
) -> Literal["wide", "medium", "close_up", "detail"]:
    h, w = gray_frame.shape[:2]
    area = float(max(1, h * w))
    if len(faces) > 0:
        _, _, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        face_ratio = float(fw * fh) / area
        if face_ratio >= 0.045:
            return "close_up"
        if face_ratio >= 0.014:
            return "medium"
        return "wide"

    # Measure center vs periphery gradient concentration when faces are not detected
    gx = cv2.Sobel(gray_frame, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_frame, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    tot = float(np.sum(mag))
    if tot < 1e-3:
        return "wide"
    cy0, cy1 = int(h * 0.25), int(h * 0.75)
    cx0, cx1 = int(w * 0.25), int(w * 0.75)
    center_share = float(np.sum(mag[cy0:cy1, cx0:cx1])) / tot
    if center_share >= 0.52 and edge_density >= 0.04:
        return "detail"
    if center_share >= 0.36:
        return "medium"
    return "wide"


# One-frame (~33 ms) luma diffs are ~4x smaller than the old sample-to-sample diffs.
_PAIR_DIFF_FULL_SCALE = 10.0
_PAIR_JITTER_SHAKY = 2.0


def _classify_camera_motion(diffs: list[float]) -> tuple[float, CameraMotionType]:
    if not diffs:
        return 0.0, CameraMotionType.STATIC
    # diffs are mean abs luma differences of CONSECUTIVE frames; use the 90th percentile
    peak_diff = float(np.percentile(diffs, 90)) / _PAIR_DIFF_FULL_SCALE
    motion_score = min(1.0, max(0.0, peak_diff))
    jitter = float(np.std(diffs))
    if motion_score < 0.04:
        return round(motion_score, 4), CameraMotionType.STATIC
    if jitter > _PAIR_JITTER_SHAKY and motion_score > 0.35:
        return round(motion_score, 4), CameraMotionType.SHAKY_HANDHELD
    if motion_score > 0.28:
        return round(motion_score, 4), CameraMotionType.DYNAMIC_ACTION
    return round(motion_score, 4), CameraMotionType.SMOOTH_PAN


def analyze_visual_scenes(
    asset: MediaAsset,
    scene_spans: list[tuple[float, float]],
    max_samples_per_scene: int = MAX_SAMPLES_PER_SCENE,
) -> list[SceneSegment]:
    """Sample proxy frames per scene and compute quality, motion, framing, and tags."""
    if asset.media_type != MediaType.VIDEO or not scene_spans:
        return []

    target = Path(asset.proxy_path) if asset.proxy_path else Path(asset.source_path)
    if not target.exists():
        target = Path(asset.source_path)

    cap = cv2.VideoCapture(str(target))
    if not cap.isOpened():
        return []

    face_cascade = _load_face_cascade()
    segments: list[SceneSegment] = []

    try:
        for idx, (start_sec, end_sec) in enumerate(scene_spans):
            span_dur = max(0.1, end_sec - start_sec)
            n_samples = _sample_count(span_dur, max_samples_per_scene)
            sample_times = np.linspace(
                start_sec + 0.04,
                max(start_sec + 0.05, end_sec - 0.04),
                n_samples,
            )

            sharpness_vals: list[float] = []
            exposure_vals: list[float] = []
            luma_stds: list[float] = []
            luma_means: list[float] = []
            edge_densities: list[float] = []
            saturations: list[float] = []
            diffs: list[float] = []
            pair_diffs: list[float] = []
            centers_x: list[float] = []
            centers_y: list[float] = []
            shot_scales: list[Literal["wide", "medium", "close_up", "detail"]] = []
            obstructed_hits = 0
            has_face = False
            prev_gray: np.ndarray | None = None
            mid_hash = ""

            for s_idx, ts in enumerate(sample_times):
                cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Motion: the very next frame (~33 ms later), not the next sample
                ok_next, next_frame = cap.read()
                if ok_next and next_frame is not None:
                    next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)
                    pair_diffs.append(float(np.mean(cv2.absdiff(gray, next_gray))))
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

                lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                sample_sharp = min(1.0, lap_var / 500.0)
                sharpness_vals.append(sample_sharp)

                mean_luma = float(np.mean(gray))
                std_luma = float(np.std(gray))
                luma_means.append(mean_luma)
                luma_stds.append(std_luma)

                # Optimal exposure centered near 128; penalize crushed darks or clipped highlights
                exp = max(0.0, 1.0 - abs(mean_luma - 128.0) / 128.0)
                exposure_vals.append(exp)
                saturations.append(float(np.mean(hsv[:, :, 1])) / 255.0)

                edges = cv2.Canny(gray, 80, 180)
                edge_dens = float(np.mean(edges > 0))
                edge_densities.append(edge_dens)

                faces_found: Any = []
                if face_cascade is not None:
                    faces_found = face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.15,
                        minNeighbors=4,
                        minSize=(24, 24),
                    )
                cx, cy, face_found = _estimate_subject_center(gray, face_cascade)
                centers_x.append(cx)
                centers_y.append(cy)
                has_face = has_face or face_found
                shot_scales.append(_estimate_shot_scale(gray, faces_found, edge_dens))

                if s_idx == len(sample_times) // 2 or not mid_hash:
                    mid_hash = _compute_dhash(gray)

                if prev_gray is not None:
                    diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
                    diffs.append(diff)
                    # Obstruction heuristic: lens blocked by blurry walk-by object
                    if sample_sharp < 0.22 and (diff > 45.0 or std_luma < 22.0):
                        obstructed_hits += 1
                prev_gray = gray

            if not luma_means:
                continue

            sharpness = round(float(np.mean(sharpness_vals)), 3)
            exposure = round(float(np.mean(exposure_vals)), 3)
            motion_score, cam_motion = _classify_camera_motion(pair_diffs)
            avg_luma = float(np.mean(luma_means))
            avg_luma_std = float(np.mean(luma_stds))
            avg_sat = float(np.mean(saturations))
            avg_edge = float(np.mean(edge_densities))

            is_black = avg_luma < 12.0 and avg_luma_std < 6.0
            is_frozen = (len(diffs) >= 2 and max(diffs) < 0.8 and avg_luma_std < 35.0) or (
                len(diffs) >= 2 and float(np.mean(diffs)) < 0.05
            )
            obs_ratio = round(obstructed_hits / float(max(1, len(sample_times))), 3)
            is_obstructed = (not is_black and not is_frozen) and obs_ratio >= 0.25
            dom_scale: Literal["wide", "medium", "close_up", "detail"] = (
                max(set(shot_scales), key=shot_scales.count) if shot_scales else "medium"
            )

            tags: list[str] = [f"scale_{dom_scale}"]
            if is_obstructed:
                tags.append("obstructed_frame")
            if is_black:
                tags.append("black_frame")
            if is_frozen:
                tags.append("frozen_frame")
            if has_face:
                tags.append("face_present")
            if motion_score >= 0.28:
                tags.append("high_motion")
            if avg_luma >= 115.0 and avg_sat >= 0.25:
                tags.append("bright_outdoor")
            elif avg_luma < 65.0:
                tags.append("low_light")
            if sharpness >= 0.45:
                tags.append("high_sharpness")
            if avg_edge >= 0.09 and motion_score < 0.12:
                tags.append("high_detail_graphic_or_slide")

            segments.append(
                SceneSegment(
                    scene_id=f"{asset.asset_id}_s{idx:03d}",
                    asset_id=asset.asset_id,
                    start_sec=round(start_sec, 3),
                    end_sec=round(end_sec, 3),
                    sharpness_score=sharpness,
                    exposure_score=exposure,
                    motion_score=motion_score,
                    camera_motion_type=cam_motion,
                    subject_center_x=round(float(np.mean(centers_x)), 3),
                    subject_center_y=round(float(np.mean(centers_y)), 3),
                    has_face=has_face,
                    visual_tags=tags,
                    perceptual_hash=mid_hash,
                    is_black_or_blank=is_black,
                    is_frozen=is_frozen,
                    shot_scale=dom_scale,
                    is_obstructed=is_obstructed,
                    obstruction_ratio=obs_ratio,
                )
            )
    finally:
        cap.release()

    return segments
