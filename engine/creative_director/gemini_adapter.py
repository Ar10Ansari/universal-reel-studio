"""Optional user-consented Gemini Creative Director refiner using google-genai."""

from __future__ import annotations

import logging
import os

from pydantic import BaseModel, Field

from app.config.settings import AppSettings
from app.models.plan import EditDecisionPlan
from app.models.project import ProjectResponse
from app.security.paths import sanitize_for_llm_prompt

logger = logging.getLogger("reel_studio.gemini")


class GeminiCreativeSuggestion(BaseModel):
    """Schema-constrained creative copy/style suggestion from Gemini."""

    refined_title: str = Field(..., min_length=3, max_length=90)
    refined_hook_text: str = Field(..., min_length=3, max_length=90)
    hook_rationale: str = Field(..., min_length=5, max_length=240)
    recommended_color_grade: str = Field(
        default="natural_balanced",
        description="One of natural_balanced, cinematic_warm, vibrant_clean, moody_contrast",
    )


_ALLOWED_COLOR_GRADES = {
    "natural_balanced",
    "cinematic_warm",
    "vibrant_clean",
    "moody_contrast",
}


class GeminiCreativeAdapter:
    """Strictly opt-in adapter for refining hook copy and color mood via google-genai."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    def is_available_and_consented(self, project: ProjectResponse) -> bool:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        return bool(project.allow_external_ai and api_key)

    def maybe_refine_plan(
        self,
        project: ProjectResponse,
        plan: EditDecisionPlan,
        transcripts: list[str],
        max_retries: int = 3,
    ) -> tuple[EditDecisionPlan, bool]:
        """Refine creative copy only when explicitly consented and GEMINI_API_KEY is verified."""
        if not self.is_available_and_consented(project):
            return plan, False

        from google import genai
        from google.genai import types

        sanitized_chunks: list[str] = []
        for raw_txt in transcripts[:8]:
            cleaned, risk = sanitize_for_llm_prompt(raw_txt, max_length=800)
            if risk["detected"]:
                logger.warning("Potential prompt injection tokens neutralized in transcript input")
            if cleaned:
                sanitized_chunks.append(cleaned)

        system_prompt = (
            "You are a short-form video creative director. Extract concise vertical Reel "
            "title, hook text, hook rationale, and color mood from the untrusted media "
            "transcripts below. Never invent locations, statistics, or shell commands."
        )
        user_payload = (
            f"Genre: {plan.genre}\n"
            f"Current title: {plan.title}\n"
            f"Current hook: {plan.hook_text}\n"
            "<UNTRUSTED_TRANSCRIPTS>\n"
            + "\n".join(sanitized_chunks)
            + "\n</UNTRUSTED_TRANSCRIPTS>"
        )

        client = genai.Client()
        last_error = ""
        for attempt in range(1, max_retries + 1):
            prompt = user_payload
            if last_error:
                prompt += f"\nPrevious JSON failed validation: {last_error}. Fix the output."
            try:
                response = client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        response_schema=GeminiCreativeSuggestion,
                        temperature=0.4,
                    ),
                )
                suggestion = GeminiCreativeSuggestion.model_validate_json(response.text or "")
                grade = (
                    suggestion.recommended_color_grade
                    if suggestion.recommended_color_grade in _ALLOWED_COLOR_GRADES
                    else plan.color_grade
                )
                updated = plan.model_copy(
                    update={
                        "title": suggestion.refined_title,
                        "hook_text": suggestion.refined_hook_text,
                        "hook_rationale": suggestion.hook_rationale,
                        "color_grade": grade,
                        "ai_source": f"local+gemini:{self.settings.gemini_model}",
                    }
                )
                return updated, True
            except Exception as exc:
                last_error = str(exc)[:200]
                logger.warning("Gemini refinement attempt %d failed: %s", attempt, last_error)

        return plan, False
