"""Project and per-Reel Creative Decision report generation (JSON + Markdown)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config.settings import AppSettings
from app.models.analysis import FeasibilityReport, GenrePrediction
from app.models.common import utc_now_iso
from app.models.media import MediaAsset
from app.models.plan import EditDecisionPlan
from app.models.qc import CreativeQCReport, QCReport


def write_reel_creative_report(
    plan: EditDecisionPlan,
    project: object,
    settings: AppSettings,
    qc: QCReport | None = None,
    trend_details: list[dict[str, Any]] | None = None,
    creative_qc: CreativeQCReport | None = None,
) -> tuple[Path, Path]:
    """Write detailed Creative Decision & Evaluation Report (JSON + Markdown) for a Reel."""
    project_id = getattr(project, "project_id", plan.project_id)
    cd = plan.creative_direction
    mr = plan.sound_design.music_recommendation

    proj_cr_dir = settings.project_creative_reports_dir(str(project_id))
    proj_cr_dir.mkdir(parents=True, exist_ok=True)
    json_path = proj_cr_dir / f"{plan.reel_id}_creative_report.json"
    md_path = proj_cr_dir / f"{plan.reel_id}_creative_report.md"

    payload: dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "project_id": project_id,
        "reel_id": plan.reel_id,
        "revision": plan.revision,
        "title": plan.title,
        "suggested_title": cd.suggested_title if cd else plan.title,
        "detected_genre": plan.genre,
        "detected_mood": cd.detected_mood if cd else (mr.mood if mr else "versatile"),
        "secondary_mood": cd.secondary_mood if cd else None,
        "story_summary": cd.story_structure if cd else plan.hook_rationale,
        "emotional_arc_summary": cd.emotional_arc_summary if cd else "",
        "story_format": cd.story_format if cd else "story_progression",
        "hook_strategy": cd.hook_strategy if cd else plan.hook_rationale,
        "editing_approach": {
            "style_preset": plan.style_preset,
            "editing_style": cd.editing_style if cd else plan.style_preset,
            "color_grade": plan.color_grade,
            "pacing_bpm_sync": plan.pacing_bpm_sync,
            "target_duration_sec": plan.target_duration_sec,
            "cover_thumbnail_concept": cd.cover_thumbnail_concept if cd else "",
        },
        "music": {
            "recommendation": mr.model_dump() if mr else None,
            "bpm": cd.music_bpm if cd else None,
            "mood": cd.detected_mood if cd else (mr.mood if mr else None),
            "energy": cd.music_energy if cd else None,
            "compatibility_score": cd.music_compatibility_score if cd else None,
            "selection_evidence": cd.music_selection_reasoning if cd else "",
            "output_mode": plan.sound_design.music_output_mode,
            "license_verified": plan.sound_design.music_license_verified,
            "license_terms": plan.sound_design.music_license_terms,
            "preserve_original_audio": plan.sound_design.preserve_original_audio,
            "music_intensity": plan.sound_design.music_intensity,
        },
        "beat_lock": plan.beat_lock.model_dump() if plan.beat_lock else None,
        "beat_note": plan.beat_note,
        "beat_sync_decisions": (
            [d.model_dump() for d in cd.beat_sync_decisions] if cd else []
        ),
        "sound_effects_used": plan.sound_design.sfx_cues,
        "sound_design_profile": plan.sound_design.sound_design_profile,
        "sound_design_notes": plan.sound_design.sound_design_notes,
        "reference_inspiration_summary": cd.reference_inspiration_summary if cd else "",
        "reference_palette_hex": cd.reference_palette_hex if cd else [],
        "caption_decisions": {
            "enabled": plan.captions.enabled,
            "style": plan.captions.style,
            "line_count": len(plan.captions.lines),
            "strategy": cd.caption_strategy if cd else "",
        },
        "transition_decisions": {
            "plan_summary": cd.transition_plan if cd else "",
            "segment_transitions": [s.transition_in.value for s in plan.timeline_segments],
        },
        "graphics_plan": cd.graphics_plan if cd else "",
        "trend_references": plan.trend_references,
        "trend_details": trend_details or [],
        "creative_reasoning": cd.creative_reasoning if cd else plan.hook_rationale,
        "qc_passed": qc.passed if qc else None,
        "creative_qc": creative_qc.model_dump() if creative_qc else None,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    thumb_concept = payload["editing_approach"]["cover_thumbnail_concept"]
    music_label = cd.music_direction_title if cd else (mr.reference_style if mr else "N/A")
    sfx_names = [c.get("cue") for c in plan.sound_design.sfx_cues]

    md_lines = [
        f"# Creative Decision Report — {plan.title} (`{plan.reel_id}` rev {plan.revision})",
        "",
        f"- **Detected Genre:** `{payload['detected_genre']}`",
        f"- **Detected Mood:** `{payload['detected_mood']}`"
        + (f" / `{payload['secondary_mood']}`" if payload["secondary_mood"] else ""),
        f"- **Story Format:** `{payload['story_format']}`",
        f"- **Suggested Title:** {payload['suggested_title']}",
        f"- **Cover / Thumbnail Concept:** {thumb_concept}",
        "",
        "## Story Summary & Emotional Arc",
        f"- **Summary:** {payload['story_summary']}",
        f"- **Emotional Arc:** {payload['emotional_arc_summary'] or 'Chronological highlights'}",
        f"- **Hook Strategy:** {payload['hook_strategy']}",
        "",
        "## Editing Approach & Transitions",
        f"- **Editing Style:** `{plan.style_preset}` | **Color Grade:** `{plan.color_grade}` "
        f"| **Duration:** {plan.target_duration_sec:.2f}s",
        f"- **Transition Plan:** {payload['transition_decisions']['plan_summary']}",
        f"- **Caption Decisions:** {payload['caption_decisions']['strategy']} "
        f"(`{plan.captions.style}`, {len(plan.captions.lines)} cues)",
        f"- **Graphics Plan:** {payload['graphics_plan']}",
        "",
        "## Music & Sound Design",
        f"- **Output Mode:** `{plan.sound_design.music_output_mode}` "
        f"| **License Verified:** `{plan.sound_design.music_license_verified}`",
        f"- **Music Direction / Track:** {music_label}",
        f"- **BPM / Compatibility:** {payload['music']['bpm'] or 'Range'} | "
        f"score={payload['music']['compatibility_score']}",
        f"- **Selection Evidence:** {payload['music']['selection_evidence']}",
        f"- **Sound Design ({plan.sound_design.sound_design_profile}):** "
        f"{plan.sound_design.sound_design_notes}",
        f"- **SFX Cues:** {len(plan.sound_design.sfx_cues)} ({sfx_names})",
        "",
        "## Beat-Sync Decisions",
    ]
    if plan.beat_note:
        md_lines.append(f"- **Beat cut:** {plan.beat_note}")
    sync = creative_qc.beat_sync if creative_qc is not None else None
    if sync is not None:
        # The share of cuts on a beat comes from the plan itself; only the lines after it
        # were measured on the rendered file.
        md_lines.append(
            f"- **Planned:** {sync.planned_on_grid:.0%} of {sync.planned_cuts} cuts on a beat"
        )
        if sync.music_phase_worst_ms is not None:
            heard = f"audible beat within {sync.music_phase_worst_ms:.0f} ms of the planned beats"
            if sync.music_phase_spread_ms is not None:
                heard += f" (wanders {sync.music_phase_spread_ms:.0f} ms over the reel)"
        elif sync.music_beat_found is False:
            heard = "the music's beat was not found in the sound"
        else:
            heard = "audible beat not measured"
        if sync.picture_cuts_found is not None:
            heard += (
                f"; {sync.picture_cuts_found} of {sync.planned_cuts} planned cuts seen "
                "in the picture"
            )
        md_lines.append(f"- **Measured on the render:** {heard}")
    for dec in payload["beat_sync_decisions"]:
        md_lines.append(
            f"- `{dec['timestamp_sec']:.2f}s` [{dec['decision_type']}] "
            f"(dialogue_guarded={dec['dialogue_guarded']}): {dec['rationale']}"
        )
    if not payload["beat_sync_decisions"]:
        md_lines.append("- Continuous story pacing without forced beat cuts.")

    md_lines.extend(["", "## Trend References & Creative Reasoning"])
    for tref in plan.trend_references:
        md_lines.append(f"- Trend: {tref}")
    if not plan.trend_references:
        md_lines.append("- None referenced (driven by footage pacing alone).")
    md_lines.extend(["", f"**Creative Reasoning:** {payload['creative_reasoning']}", ""])
    if creative_qc is not None:
        gate = "PASS" if creative_qc.creative_passed else "NEEDS IMPROVEMENT"
        md_lines.extend(
            [
                "## Creative Quality Gate",
                f"- **Verdict:** `{gate}` (Score: `{creative_qc.overall_score:.2f}` / "
                f"Tech QC: `{creative_qc.technical_passed}`)",
                "",
            ]
        )
        for chk in creative_qc.checks:
            mark = "PASS" if chk.passed else "WEAK"
            md_lines.append(
                f"- [{mark}] **{chk.name}** (`{chk.score:.2f}`): {chk.detail}"
            )
        if creative_qc.weaknesses:
            md_lines.extend(["", "### Identified Weaknesses"])
            for w in creative_qc.weaknesses:
                md_lines.append(f"- {w}")
        md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return json_path, md_path


def write_project_report(
    project: object,
    assets: list[MediaAsset],
    genre_prediction: GenrePrediction,
    feasibility: FeasibilityReport,
    plans: list[EditDecisionPlan],
    qc_reports: list[QCReport],
    settings: AppSettings,
    creative_qc_reports: list[CreativeQCReport] | None = None,
) -> tuple[Path, Path]:
    """Write structured JSON, Markdown project report, and per-Reel Creative Reports."""
    project_id = getattr(project, "project_id", "unknown")
    proj_rep_dir = settings.project_reports_dir(str(project_id))
    proj_rep_dir.mkdir(parents=True, exist_ok=True)
    project_name = getattr(project, "name", project_id)

    qc_by_reel = {r.reel_id: r for r in qc_reports}
    cqc_by_reel = {r.reel_id: r for r in (creative_qc_reports or [])}

    json_path = proj_rep_dir / f"{project_id}_report.json"
    md_path = proj_rep_dir / f"{project_id}_report.md"

    creative_reports: dict[str, tuple[Path, Path]] = {}
    for p in plans:
        creative_reports[p.reel_id] = write_reel_creative_report(
            plan=p,
            project=project,
            settings=settings,
            qc=qc_by_reel.get(p.reel_id),
            creative_qc=cqc_by_reel.get(p.reel_id),
        )

    report_data = {
        "generated_at": utc_now_iso(),
        "project_id": project_id,
        "project_name": project_name,
        "asset_count": len(assets),
        "genre_prediction": genre_prediction.model_dump(),
        "feasibility": feasibility.model_dump(),
        "reels": [
            {
                "reel_id": p.reel_id,
                "revision": p.revision,
                "title": p.title,
                "genre": p.genre,
                "style_preset": p.style_preset,
                "duration_sec": p.target_duration_sec,
                "hook_text": p.hook_text,
                "hook_rationale": p.hook_rationale,
                "creative_direction": (
                    p.creative_direction.model_dump() if p.creative_direction else None
                ),
                "creative_report_json": str(creative_reports[p.reel_id][0]),
                "creative_report_md": str(creative_reports[p.reel_id][1]),
                "music_cue": (
                    p.sound_design.music_recommendation.model_dump()
                    if p.sound_design.music_recommendation
                    else None
                ),
                "qc": qc_by_reel[p.reel_id].model_dump() if p.reel_id in qc_by_reel else None,
                "creative_qc": (
                    cqc_by_reel[p.reel_id].model_dump() if p.reel_id in cqc_by_reel else None
                ),
            }
            for p in plans
        ],
    }
    json_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    lines = [
        f"# Universal AI Reel Studio Report — {project_name}",
        "",
        f"- **Project ID:** `{project_id}`",
        f"- **Generated:** {report_data['generated_at']}",
        f"- **Source Files Analyzed:** {len(assets)}",
        f"- **Effective Genre:** `{genre_prediction.effective_genre}`",
        f"- **Feasibility:** Requested `{feasibility.requested_reels}`, "
        f"Recommended `{feasibility.recommended_reels}` ({feasibility.feasibility_status})",
        "",
        "## Feasibility Notes",
    ]
    for reason in feasibility.reasons:
        lines.append(f"- {reason}")
    lines.extend(["", "## Generated Reels"])
    for p in plans:
        qc = qc_by_reel.get(p.reel_id)
        cqc = cqc_by_reel.get(p.reel_id)
        qc_badge = "PASS" if (qc and qc.passed) else "FAIL / PENDING"
        cqc_badge = (
            f" | **Creative QC:** {'PASS' if cqc.creative_passed else 'NEEDS WORK'} "
            f"({cqc.overall_score:.2f})"
            if cqc
            else ""
        )
        lines.extend(
            [
                f"### {p.title} (`{p.reel_id}` rev {p.revision})",
                f"- **Duration:** {p.target_duration_sec:.2f}s | **Style:** `{p.style_preset}` "
                f"| **Color:** `{p.color_grade}` | **Tech QC:** {qc_badge}{cqc_badge}",
                f"- **Hook:** {p.hook_text} ({p.hook_rationale})",
            ]
        )
        if p.sound_design.music_recommendation:
            mr = p.sound_design.music_recommendation
            lines.append(
                f"- **Platform Music Cue (License-Safe):** {mr.reference_style} — {mr.note}"
            )
        lines.append(f"- **Creative Report:** `{creative_reports[p.reel_id][1].name}`")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
