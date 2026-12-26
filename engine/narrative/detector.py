"""Narrative segmentation, story arc assignment, chronology preservation, and deduplication."""

from __future__ import annotations

import re
from datetime import datetime

from app.models.analysis import ClipSpanRef, NarrativeUnit
from app.models.common import StoryRole
from app.models.media import AudioAnalysis, MediaAsset, SceneSegment

_HOOK_KEYWORDS = {
    "wait",
    "watch",
    "secret",
    "mistake",
    "never",
    "why",
    "how",
    "look",
    "stop",
    "crazy",
    "unbelievable",
    "listen",
}
_PAYOFF_KEYWORDS = {
    "finally",
    "result",
    "done",
    "worked",
    "worth",
    "lesson",
    "learned",
    "finish",
    "made",
    "top",
    "view",
}


def _parse_creation_epoch(asset: MediaAsset, fallback_index: int) -> float:
    raw = asset.metadata_tags.get("creation_time")
    if raw:
        try:
            normalized = raw.replace("Z", "+00:00")
            return datetime.fromisoformat(normalized).timestamp()
        except ValueError:
            pass
    return float(fallback_index * 1000)


def _hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    if not hex_a or not hex_b or len(hex_a) != len(hex_b):
        return 64
    try:
        xor = int(hex_a, 16) ^ int(hex_b, 16)
        return xor.bit_count()
    except ValueError:
        return 64


def _token_jaccard(text_a: str, text_b: str) -> float:
    tok_a = set(re.findall(r"[a-z0-9]+", text_a.lower()))
    tok_b = set(re.findall(r"[a-z0-9]+", text_b.lower()))
    if not tok_a or not tok_b:
        return 0.0
    return len(tok_a & tok_b) / float(len(tok_a | tok_b))


def _scene_transcript(
    audio: AudioAnalysis | None,
    start_sec: float,
    end_sec: float,
) -> str:
    if audio is None:
        return ""
    lines = [
        seg.text.strip()
        for seg in audio.transcript_segments
        if seg.end_sec > start_sec and seg.start_sec < end_sec
    ]
    return " ".join(lines).strip()


def _assign_story_role(
    scene: SceneSegment,
    transcript: str,
    audio: AudioAnalysis | None,
    relative_pos: float,
) -> tuple[StoryRole, list[float]]:
    tokens = set(re.findall(r"[a-z0-9]+", transcript.lower()))
    peaks: list[float] = []
    high_energy = False
    if audio:
        for evt in audio.acoustic_events:
            if (
                evt.end_sec > scene.start_sec
                and evt.start_sec < scene.end_sec
                and evt.event_type in {"high_energy", "laughter", "engine_sound"}
            ):
                high_energy = True
                peaks.append(round((evt.start_sec + evt.end_sec) * 0.5, 2))

    if (tokens & _HOOK_KEYWORDS or "?" in transcript) and relative_pos <= 0.45:
        return StoryRole.HOOK, peaks
    if scene.motion_score >= 0.50 or (high_energy and relative_pos >= 0.35):
        return StoryRole.CLIMAX, peaks
    if tokens & _PAYOFF_KEYWORDS and relative_pos >= 0.65:
        return StoryRole.PAYOFF, peaks
    if relative_pos < 0.25:
        return StoryRole.CONTEXT, peaks
    if relative_pos > 0.75:
        return StoryRole.PAYOFF, peaks
    return StoryRole.DEVELOPMENT, peaks


def detect_narrative_units(
    assets: list[MediaAsset],
    scenes: list[SceneSegment],
    audio_analyses: list[AudioAnalysis],
) -> list[NarrativeUnit]:
    """Identify narrative units, chronology order, story roles, and duplicate clusters."""
    audio_by_asset = {a.asset_id: a for a in audio_analyses}
    sorted_assets = sorted(assets, key=lambda a: (a.filename.lower(), a.asset_id))
    asset_epochs = {
        a.asset_id: _parse_creation_epoch(a, idx) for idx, a in enumerate(sorted_assets)
    }

    ordered_scenes = sorted(
        scenes,
        key=lambda sc: (asset_epochs.get(sc.asset_id, 0.0), sc.start_sec),
    )

    units: list[NarrativeUnit] = []
    total = max(1, len(ordered_scenes))

    # Simple clustering state for near-duplicate scenes
    cluster_reps: list[tuple[str, str, str]] = []  # (group_id, phash, transcript)
    cluster_counter = 0

    for idx, sc in enumerate(ordered_scenes):
        aud = audio_by_asset.get(sc.asset_id)
        transcript = _scene_transcript(aud, sc.start_sec, sc.end_sec)
        rel_pos = idx / float(max(1, total - 1)) if total > 1 else 0.0
        role, peaks = _assign_story_role(sc, transcript, aud, rel_pos)

        # Duplicate / retake detection via dHash proximity or near-identical speech
        dup_group: str | None = None
        for grp_id, rep_hash, rep_text in cluster_reps:
            hamming = _hamming_distance_hex(sc.perceptual_hash, rep_hash)
            text_sim = _token_jaccard(transcript, rep_text)
            if hamming <= 8 or (transcript and rep_text and text_sim >= 0.72):
                dup_group = grp_id
                break

        if dup_group is None:
            cluster_counter += 1
            dup_group = f"dup_{cluster_counter:03d}"
            cluster_reps.append((dup_group, sc.perceptual_hash, transcript))

        snippet = transcript[:55].strip() if transcript else f"{sc.scene_id} ({role.value})"
        epoch_base = asset_epochs.get(sc.asset_id, 0.0) + sc.start_sec
        units.append(
            NarrativeUnit(
                unit_id=f"unit_{idx + 1:03d}",
                title=snippet,
                story_role=role,
                chronology_group="main_timeline",
                chronology_order=idx,
                requires_chronology=True,
                clip_spans=[
                    ClipSpanRef(
                        asset_id=sc.asset_id,
                        scene_id=sc.scene_id,
                        start_sec=sc.start_sec,
                        end_sec=sc.end_sec,
                        chronology_timestamp=epoch_base,
                    )
                ],
                transcript_summary=transcript,
                duplicate_group_id=dup_group,
                emotional_peaks=peaks,
            )
        )

    return units
