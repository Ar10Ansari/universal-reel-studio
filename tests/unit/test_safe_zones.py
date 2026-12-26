"""Unit tests for 1080x1920 platform UI safe-zone geometry enforcement."""

from __future__ import annotations

from app.models.common import PlatformTarget
from engine.graphics.safe_zones import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    clamp_box_to_safe_zone,
    validate_box_in_safe_zone,
)


def test_safe_zone_rejects_top_bottom_and_right_ui_overlap() -> None:
    platforms = [PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS]

    # Top bar collision
    ok_top, reason_top = validate_box_in_safe_zone(100, 40, 400, 100, platforms)
    assert ok_top is False
    assert "top" in reason_top.lower()

    # Bottom caption/handle collision
    ok_bot, reason_bot = validate_box_in_safe_zone(100, 1650, 500, 120, platforms)
    assert ok_bot is False
    assert "bottom" in reason_bot.lower()

    # Right action rail collision (like/comment/share buttons)
    ok_right, reason_right = validate_box_in_safe_zone(820, 1100, 220, 140, platforms)
    assert ok_right is False
    assert "right" in reason_right.lower()

    # Clean centered upper-mid placement passes
    ok_mid, _ = validate_box_in_safe_zone(90, 280, 760, 140, platforms)
    assert ok_mid is True


def test_clamp_box_moves_overlapping_overlay_into_safe_bounds() -> None:
    platforms = [PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS]
    x, y = clamp_box_to_safe_zone(900, 1780, 300, 100, platforms)
    ok, _ = validate_box_in_safe_zone(x, y, 300, 100, platforms)
    assert ok is True
    assert 0 <= x <= CANVAS_WIDTH - 300
    assert 0 <= y <= CANVAS_HEIGHT - 100
