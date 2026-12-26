"""Creator preference calibration from approvals, rejections, and revisions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.db.repositories import PreferenceRepository
from app.models.common import ApprovalStatus
from app.models.plan import EditDecisionPlan, RevisionRequest
from engine.clip_selection.scorer import ScoringWeights


class PreferenceCalibrator:
    """Transparently adjusts user preferences & scoring priors from manual review feedback."""

    def __init__(self, repo: PreferenceRepository, defaults_yaml: Path) -> None:
        self.repo = repo
        self.defaults_yaml = defaults_yaml

    def get_effective_preferences(self) -> dict[str, Any]:
        return self.repo.get_preferences()

    def get_effective_weights(self) -> ScoringWeights:
        overrides = self.repo.get_scoring_weights()
        return ScoringWeights.load_from_yaml(self.defaults_yaml, overrides=overrides)

    def record_approval(self, plan: EditDecisionPlan) -> dict[str, Any]:
        """Reinforce preferred style, caption style, and positive scoring signals."""
        prefs = self.repo.get_preferences()
        approved_styles: dict[str, int] = dict(prefs.get("approved_style_counts") or {})
        approved_styles[plan.style_preset] = approved_styles.get(plan.style_preset, 0) + 1
        prefs["approved_style_counts"] = approved_styles
        prefs["preferred_caption_style"] = plan.captions.style
        prefs["total_approved"] = int(prefs.get("total_approved", 0)) + 1
        self.repo.set_preferences(prefs)

        weights = self.get_effective_weights().normalized()
        # Slightly nudge storytelling & hook priors upward within safe bounds when approved
        weights["storytelling_potential"] = min(0.35, weights["storytelling_potential"] + 0.01)
        weights["hook_potential"] = min(0.30, weights["hook_potential"] + 0.01)
        self.repo.set_scoring_weights(weights)
        return prefs

    def record_rejection(self, plan: EditDecisionPlan, reason: str = "") -> dict[str, Any]:
        """Record rejected styles/pacing without claiming foundation model retraining."""
        prefs = self.repo.get_preferences()
        rejected_styles: dict[str, int] = dict(prefs.get("rejected_style_counts") or {})
        rejected_styles[plan.style_preset] = rejected_styles.get(plan.style_preset, 0) + 1
        prefs["rejected_style_counts"] = rejected_styles
        prefs["total_rejected"] = int(prefs.get("total_rejected", 0)) + 1
        if reason:
            notes = list(prefs.get("recent_feedback_notes") or [])
            notes.append(f"[rejected] {reason[:160]}")
            prefs["recent_feedback_notes"] = notes[-10:]
        self.repo.set_preferences(prefs)
        return prefs

    def record_revision(
        self,
        plan: EditDecisionPlan,
        revision: RevisionRequest,
    ) -> dict[str, Any]:
        """Persist explicit pacing, caption, and graphics intensity preferences."""
        prefs = self.repo.get_preferences()
        if revision.pacing_delta in {"slower", "faster"}:
            prefs["pacing_bias"] = "relaxed" if revision.pacing_delta == "slower" else "snappy"
        if revision.graphics_intensity in {"minimal", "balanced", "dynamic"}:
            prefs["preferred_graphics_intensity"] = revision.graphics_intensity
        if revision.caption_enabled is not None:
            prefs["captions_enabled_default"] = revision.caption_enabled
        if revision.style_override:
            prefs["preferred_style_override"] = revision.style_override

        notes = list(prefs.get("recent_feedback_notes") or [])
        notes.append(f"[revision:{plan.reel_id}] {revision.feedback_text[:160]}")
        prefs["recent_feedback_notes"] = notes[-10:]
        prefs["total_revisions"] = int(prefs.get("total_revisions", 0)) + 1
        self.repo.set_preferences(prefs)
        return prefs

    def apply_review_feedback(
        self,
        plan: EditDecisionPlan,
        status: ApprovalStatus,
        feedback_text: str = "",
        revision: RevisionRequest | None = None,
    ) -> dict[str, Any]:
        if status == ApprovalStatus.APPROVED:
            return self.record_approval(plan)
        if status == ApprovalStatus.REJECTED:
            return self.record_rejection(plan, reason=feedback_text)
        if status == ApprovalStatus.REVISION_REQUESTED and revision is not None:
            return self.record_revision(plan, revision)
        return self.get_effective_preferences()
