"""Transparent, calibratable 6-factor scoring engine for candidate moments."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from app.models.analysis import CandidateMoment, NarrativeUnit, ScoreBreakdown
from app.models.common import CameraMotionType, StoryRole
from app.models.media import AudioAnalysis, SceneSegment


class ScoringWeights(BaseModel):
    """Calibratable criterion weights (always normalized to sum to 1.0)."""

    storytelling_potential: float = Field(default=0.22, ge=0.01, le=1.0)
    visual_interest: float = Field(default=0.20, ge=0.01, le=1.0)
    audio_quality: float = Field(default=0.16, ge=0.01, le=1.0)
    emotional_impact: float = Field(default=0.16, ge=0.01, le=1.0)
    hook_potential: float = Field(default=0.16, ge=0.01, le=1.0)
    editing_suitability: float = Field(default=0.10, ge=0.01, le=1.0)

    @classmethod
    def load_from_yaml(
        cls,
        yaml_path: Path,
        overrides: dict[str, float] | None = None,
    ) -> ScoringWeights:
        raw: dict[str, float] = {}
        if yaml_path.exists():
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            raw = {str(k): float(v) for k, v in (data.get("weights") or {}).items()}
        if overrides:
            for key, val in overrides.items():
                if key in cls.model_fields:
                    raw[key] = max(0.01, min(1.0, float(val)))
        return cls(**raw)

    def normalized(self) -> dict[str, float]:
        raw = self.model_dump()
        total = sum(raw.values()) or 1.0
        return {k: round(v / total, 4) for k, v in raw.items()}


def score_narrative_candidates(
    units: list[NarrativeUnit],
    scenes: list[SceneSegment],
    audio_analyses: list[AudioAnalysis],
    weights: ScoringWeights,
) -> list[CandidateMoment]:
    """Score every NarrativeUnit across 6 inspectable criteria and filter unusable spans."""
    scene_map = {s.scene_id: s for s in scenes}
    audio_map = {a.asset_id: a for a in audio_analyses}
    norm_weights = weights.normalized()

    candidates: list[CandidateMoment] = []
    for idx, unit in enumerate(units):
        span = unit.clip_spans[0]
        scene = scene_map.get(span.scene_id)
        audio = audio_map.get(span.asset_id)
        dur = max(0.0, span.end_sec - span.start_sec)

        usable = True
        exclusion: str | None = None
        if scene and scene.is_black_or_blank:
            usable = False
            exclusion = "Excluded black or blank frame segment"
        elif scene and scene.is_frozen:
            usable = False
            exclusion = "Excluded frozen/static duplicate frame segment"
        elif dur < 1.2:
            usable = False
            exclusion = f"Clip span too short ({dur:.2f}s < 1.2s)"

        role_bonus = {
            StoryRole.HOOK: 0.88,
            StoryRole.CLIMAX: 0.90,
            StoryRole.PAYOFF: 0.82,
            StoryRole.DEVELOPMENT: 0.68,
            StoryRole.CONTEXT: 0.60,
            StoryRole.STANDALONE: 0.65,
        }[unit.story_role]
        has_speech = bool(unit.transcript_summary.strip())
        storytelling = min(1.0, role_bonus * (1.0 if has_speech else 0.82))

        if scene:
            motion_fit = (
                0.75
                if scene.camera_motion_type
                in {CameraMotionType.SMOOTH_PAN, CameraMotionType.DYNAMIC_ACTION}
                else 0.55
            )
            if scene.camera_motion_type == CameraMotionType.SHAKY_HANDHELD:
                motion_fit = 0.48
            face_bonus = 0.12 if scene.has_face else 0.0
            variety_bonus = 0.05 if scene.shot_scale in {"close_up", "detail"} else 0.0
            visual = min(
                1.0,
                0.45 * scene.sharpness_score
                + 0.30 * scene.exposure_score
                + 0.25 * motion_fit
                + face_bonus
                + variety_bonus,
            )
            if scene.is_obstructed or scene.obstruction_ratio >= 0.25:
                visual *= max(0.25, 1.0 - scene.obstruction_ratio * 1.4)
        else:
            visual = 0.45

        if audio:
            audio_score = audio.audio_quality_score
            if audio.silence_ratio >= 0.92:
                audio_score = max(0.35, audio_score)  # B-roll silent clip still usable with music
        else:
            audio_score = 0.50

        emotional = min(
            1.0,
            0.40
            + 0.25 * min(1.0, len(unit.emotional_peaks) * 0.5)
            + 0.35 * (scene.motion_score if scene else 0.3),
        )
        hook_pot = min(
            1.0,
            (0.85 if unit.story_role == StoryRole.HOOK else 0.45)
            + (0.15 if (scene and scene.motion_score >= 0.3) else 0.0),
        )
        dur_fit = 1.0 if 2.5 <= dur <= 14.0 else 0.65
        edit_suit = min(1.0, 0.6 * dur_fit + 0.4 * (scene.exposure_score if scene else 0.6))
        if not usable:
            visual = 0.0
            edit_suit = 0.0

        composite = (
            norm_weights["storytelling_potential"] * storytelling
            + norm_weights["visual_interest"] * visual
            + norm_weights["audio_quality"] * audio_score
            + norm_weights["emotional_impact"] * emotional
            + norm_weights["hook_potential"] * hook_pot
            + norm_weights["editing_suitability"] * edit_suit
        )

        breakdown = ScoreBreakdown(
            storytelling_potential=round(storytelling, 3),
            visual_interest=round(visual, 3),
            audio_quality=round(audio_score, 3),
            emotional_impact=round(emotional, 3),
            hook_potential=round(hook_pot, 3),
            editing_suitability=round(edit_suit, 3),
            composite_score=round(min(1.0, max(0.0, composite)), 3),
            weights_used=norm_weights,
        )
        candidates.append(
            CandidateMoment(
                candidate_id=f"cand_{idx + 1:03d}",
                narrative_unit=unit,
                score=breakdown,
                estimated_duration_sec=round(dur, 3),
                usable_for_reel=usable,
                exclusion_reason=exclusion,
            )
        )

    candidates.sort(key=lambda c: c.score.composite_score, reverse=True)
    return candidates
