"""Platform UI safe-zone geometry for Instagram Reels and YouTube Shorts (1080x1920)."""

from __future__ import annotations

from dataclasses import dataclass

from app.models.common import PlatformTarget

CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1920


@dataclass(frozen=True)
class SafeBounds:
    """Safe rectangular bounds excluding top bar, bottom captions, and right action rail."""

    min_x: int
    max_x: int
    min_y: int
    max_y: int
    right_rail_x: int
    right_rail_y: int


def get_effective_safe_bounds(platforms: list[PlatformTarget]) -> SafeBounds:
    """Return conservative union safe bounds across target vertical platforms."""
    # Instagram Reels & YouTube Shorts share bottom ~420px UI, top ~210px header,
    # and right-side ~170px action stack starting near y=860.
    min_y = 210
    max_y = 1490
    if PlatformTarget.YOUTUBE_SHORTS in platforms:
        min_y = max(min_y, 220)
        max_y = min(max_y, 1460)
    return SafeBounds(
        min_x=54,
        max_x=960,
        min_y=min_y,
        max_y=max_y,
        right_rail_x=895,
        right_rail_y=860,
    )


def validate_box_in_safe_zone(
    x: int,
    y: int,
    width: int,
    height: int,
    platforms: list[PlatformTarget],
) -> tuple[bool, str]:
    """Validate that a pixel bounding box stays clear of platform UI chrome."""
    bounds = get_effective_safe_bounds(platforms)
    right = x + width
    bottom = y + height

    if x < bounds.min_x:
        return False, f"Left edge {x}px intrudes inside left safe margin ({bounds.min_x}px)"
    if right > bounds.max_x:
        return False, f"Right edge {right}px exceeds safe width ({bounds.max_x}px)"
    if y < bounds.min_y:
        return False, f"Top edge {y}px overlaps top UI bar (< {bounds.min_y}px)"
    if bottom > bounds.max_y:
        return False, f"Bottom edge {bottom}px overlaps bottom caption/nav UI (> {bounds.max_y}px)"
    if right > bounds.right_rail_x and bottom > bounds.right_rail_y:
        return (
            False,
            f"Box ({x},{y},{right},{bottom}) overlaps right-side engagement buttons",
        )
    return True, "ok"


def clamp_box_to_safe_zone(
    x: int,
    y: int,
    width: int,
    height: int,
    platforms: list[PlatformTarget],
) -> tuple[int, int]:
    """Adjust (x, y) so a box of size (width, height) sits safely within platform bounds."""
    bounds = get_effective_safe_bounds(platforms)
    clamped_y = max(bounds.min_y, min(y, bounds.max_y - height))
    max_allowed_x = (
        bounds.right_rail_x - width
        if (clamped_y + height) > bounds.right_rail_y
        else bounds.max_x - width
    )
    max_allowed_x = max(bounds.min_x, max_allowed_x)
    clamped_x = max(bounds.min_x, min(x, max_allowed_x))
    return clamped_x, clamped_y
