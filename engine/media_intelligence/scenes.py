"""Scene boundary detection with PySceneDetect and long-take beat segmentation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scenedetect import ContentDetector, SceneManager, open_video

from app.models.media import MediaAsset, MediaType

_CURVE_FPS = 4.0
_MIN_CHUNK_SEC = 3.0
_MAX_CHUNK_SEC = 8.0


def _split_long_span(
    start_sec: float,
    end_sec: float,
    max_span_sec: float = 12.0,
    chunk_sec: float = 8.0,
    min_tail_sec: float = 2.0,
) -> list[tuple[float, float]]:
    duration = end_sec - start_sec
    if duration <= max_span_sec:
        return [(round(start_sec, 3), round(end_sec, 3))]

    parts: list[tuple[float, float]] = []
    cursor = start_sec
    while cursor < end_sec:
        nxt = min(cursor + chunk_sec, end_sec)
        if end_sec - nxt < min_tail_sec:
            nxt = end_sec
        parts.append((round(cursor, 3), round(nxt, 3)))
        cursor = nxt
    return parts


def _motion_curve(
    target: Path, start_sec: float, end_sec: float
) -> tuple[np.ndarray, float] | None:
    """Return (curve, sample_hz): mean abs diff of ~4 Hz grey frames, smoothed over 1 s."""
    cap = cv2.VideoCapture(str(target))
    if not cap.isOpened():
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 480.0:
            return None
        stride = max(1, round(fps / _CURVE_FPS))
        sample_hz = fps / stride
        wanted = int((end_sec - start_sec) * sample_hz)
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
        values: list[float] = []
        prev: np.ndarray | None = None
        while len(values) < wanted:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            values.append(0.0 if prev is None else float(np.mean(cv2.absdiff(gray, prev))))
            prev = gray
            if any(not cap.grab() for _ in range(stride - 1)):
                break
    except Exception:
        return None
    finally:
        cap.release()
    if len(values) < int(_MIN_CHUNK_SEC * 2 * sample_hz):
        return None
    if len(values) > 1:
        values[0] = values[1]
    width = max(1, round(sample_hz))
    kernel = np.ones(width) / width
    smoothed: np.ndarray = np.convolve(np.asarray(values), kernel, mode="same")
    return smoothed, sample_hz


def _split_at_motion_minima(
    start_sec: float,
    end_sec: float,
    curve: np.ndarray,
    sample_hz: float = _CURVE_FPS,
) -> list[tuple[float, float]]:
    """Cut a continuous take at the calmest moment inside each 3-8 s window."""
    parts: list[tuple[float, float]] = []
    cursor = start_sec
    while end_sec - cursor > _MAX_CHUNK_SEC:
        lo = cursor + _MIN_CHUNK_SEC
        hi = min(cursor + _MAX_CHUNK_SEC, end_sec - _MIN_CHUNK_SEC)
        i0 = int(np.ceil((lo - start_sec) * sample_hz - 1e-9))
        i1 = min(len(curve), int((hi - start_sec) * sample_hz + 1e-9) + 1)
        if hi <= lo or i1 <= i0:
            cut = max(hi, lo)  # curve too short here: fixed cut that keeps a >=3 s tail
        else:
            cut = start_sec + (i0 + int(np.argmin(curve[i0:i1]))) / sample_hz
        parts.append((round(cursor, 3), round(cut, 3)))
        cursor = cut
    if end_sec - cursor > 1e-3:
        parts.append((round(cursor, 3), round(end_sec, 3)))
    return parts


def _split_take(
    target: Path, start_sec: float, end_sec: float, max_span_sec: float = 12.0
) -> list[tuple[float, float]]:
    if end_sec - start_sec <= max_span_sec:
        return [(round(start_sec, 3), round(end_sec, 3))]
    sampled = _motion_curve(target, start_sec, end_sec)
    if sampled is None:
        return _split_long_span(start_sec, end_sec, max_span_sec=max_span_sec)
    return _split_at_motion_minima(start_sec, end_sec, *sampled)


def detect_scenes(
    asset: MediaAsset,
    threshold: float = 27.0,
    min_scene_len_sec: float = 0.8,
) -> list[tuple[float, float]]:
    """Detect shot boundaries on proxy (preferred) or source video."""
    if asset.media_type != MediaType.VIDEO or asset.duration_sec <= 0.0:
        return []

    target = Path(asset.proxy_path) if asset.proxy_path else Path(asset.source_path)
    if not target.exists():
        target = Path(asset.source_path)

    raw_spans: list[tuple[float, float]] = []
    try:
        video = open_video(str(target))
        fps = max(float(video.frame_rate or asset.fps or 30.0), 1.0)
        scene_manager = SceneManager()
        scene_manager.add_detector(
            ContentDetector(threshold=threshold, min_scene_len=max(1, int(min_scene_len_sec * fps)))
        )
        scene_manager.detect_scenes(video=video, show_progress=False)
        scene_list = scene_manager.get_scene_list()
        for start_tc, end_tc in scene_list:
            s_sec = max(0.0, float(start_tc.get_seconds()))
            e_sec = min(asset.duration_sec, float(end_tc.get_seconds()))
            if e_sec - s_sec >= 0.4:
                raw_spans.append((s_sec, e_sec))
    except Exception:
        raw_spans = []

    if not raw_spans:
        raw_spans = [(0.0, asset.duration_sec)]

    final_spans: list[tuple[float, float]] = []
    for s_sec, e_sec in raw_spans:
        final_spans.extend(_split_take(target, s_sec, e_sec))
    return final_spans
