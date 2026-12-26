"""Unit tests for Pydantic domain schemas and EditDecisionPlan validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models.common import GraphicsIntensity, PlatformTarget
from app.models.plan import (
    CaptionSpec,
    EditDecisionPlan,
    GraphicOverlaySpec,
    GraphicType,
    TimelineSegmentPlan,
)
from app.models.project import BrandConfig, ProjectCreate


def test_project_create_defaults() -> None:
    proj = ProjectCreate(name="Roadtrip", source_folder="D:/footage/trip")
    assert proj.requested_reels == 1
    assert proj.editing_approach == "creative_director"
    assert proj.reference_mode == "reference_driven"
    assert proj.max_revision_cycles == 3
    assert proj.manual_approval_required is True
    assert proj.platforms == [PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS]
    assert proj.graphics_intensity == GraphicsIntensity.BALANCED
    assert proj.allow_external_ai is False


def test_timeline_segment_rejects_inverted_timestamps() -> None:
    with pytest.raises(ValidationError):
        TimelineSegmentPlan(
            asset_id="asset-1",
            source_in=10.0,
            source_out=5.0,
            rationale="Invalid negative span",
        )


def test_scoreboard_and_location_require_verified_data() -> None:
    with pytest.raises(ValidationError):
        GraphicOverlaySpec(
            overlay_id="ov-1",
            graphic_type=GraphicType.SCOREBOARD,
            start_sec=1.0,
            end_sec=4.0,
            title="Match Score",
            verified_data=False,
            rationale="Unverified stat must fail",
        )

    with pytest.raises(ValidationError):
        GraphicOverlaySpec(
            overlay_id="ov-2",
            graphic_type=GraphicType.LOCATION_CARD,
            start_sec=0.5,
            end_sec=3.0,
            title="Tokyo",
            verified_data=False,
            rationale="Unverified location must fail",
        )

    valid_loc = GraphicOverlaySpec(
        overlay_id="ov-3",
        graphic_type=GraphicType.LOCATION_CARD,
        start_sec=0.5,
        end_sec=3.0,
        title="Ladakh Pass",
        verified_data=True,
        data_source="EXIF GPS metadata",
        rationale="Anchors travel opening shot to verified EXIF coordinates",
    )
    assert valid_loc.verified_data is True


def test_edit_decision_plan_roundtrip_json() -> None:
    plan = EditDecisionPlan(
        reel_id="reel-01",
        project_id="proj-01",
        title="Mountain Twisties Hook",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS],
        target_duration_sec=28.5,
        genre="motovlogging",
        style_preset="kinetic_adrenaline",
        color_grade="vibrant_clean",
        hook_text="Wait for the hairpin at 0:04",
        hook_rationale="Strong engine transient and lean angle right at clip start",
        timeline_segments=[
            TimelineSegmentPlan(
                asset_id="asset-1",
                source_in=1.0,
                source_out=15.5,
                speed=1.0,
                crop_center_x=0.5,
                crop_center_y=0.5,
                transition_in="hard_cut",
                rationale="Opening throttle pull establishes momentum",
            )
        ],
        captions=CaptionSpec(enabled=True, style="bold_highlight"),
        graphics=[],
        brand=BrandConfig(creator_name="RiderX"),
    )
    raw = plan.model_dump_json()
    restored = EditDecisionPlan.model_validate_json(raw)
    assert restored.reel_id == "reel-01"
    assert restored.export_width == 1080
    assert restored.export_height == 1920
