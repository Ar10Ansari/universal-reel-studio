"""Designed title cards: condensed display type, tracking, outline and tag styles (RGBA PNGs).

Used when a GraphicOverlaySpec sets ``style`` to something other than ``default``.  Every style
renders on a transparent canvas sized to the text, so the compositor can fade and move it.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

_FONTS = Path("C:/Windows/Fonts")
_DISPLAY_FONTS = [_FONTS / "bahnschrift.ttf", _FONTS / "impact.ttf", _FONTS / "arialbd.ttf"]
_TEXT_FONTS = [_FONTS / "bahnschrift.ttf", _FONTS / "seguisb.ttf", _FONTS / "arialbd.ttf"]
MAX_CARD_WIDTH = 900


@dataclass(frozen=True)
class TitleStyle:
    """Typography recipe for one title style."""

    size: int
    sub_size: int
    tracking: int  # extra pixels between title letters
    sub_tracking: int
    weight: int  # variable-font weight axis (Bahnschrift 300-700)
    width: int  # variable-font width axis (Bahnschrift 75-100)
    outline_only: bool = False
    accent_bar: bool = False
    sub_above: bool = False
    line_gap: int = 6


TITLE_STYLES: dict[str, TitleStyle] = {
    "impact": TitleStyle(size=150, sub_size=38, tracking=2, sub_tracking=14, weight=700, width=75),
    "outline": TitleStyle(
        size=150, sub_size=38, tracking=4, sub_tracking=14, weight=700, width=75, outline_only=True
    ),
    "minimal": TitleStyle(size=46, sub_size=30, tracking=16, sub_tracking=10, weight=600, width=90),
    "tag": TitleStyle(
        size=60, sub_size=30, tracking=5, sub_tracking=10, weight=700, width=80, accent_bar=True,
        sub_above=True,
    ),
    "stamp": TitleStyle(size=104, sub_size=34, tracking=3, sub_tracking=12, weight=700, width=75),
}


def _font(
    candidates: list[Path], size: int, weight: int, width: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if not path.exists():
            continue
        try:
            font = ImageFont.truetype(str(path), size=size)
        except OSError:
            continue
        with contextlib.suppress(OSError, ValueError, AttributeError):
            font.set_variation_by_axes([weight, width])  # static fonts raise; keep them as-is
        return font
    return ImageFont.load_default()


def _line_width(draw: ImageDraw.ImageDraw, text: str, font: object, tracking: int) -> int:
    total = 0
    for ch in text:
        total += round(draw.textlength(ch, font=font)) + tracking  # type: ignore[arg-type]
    return max(1, total - tracking)


def _draw_tracked(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: object,
    tracking: int,
    fill: tuple[int, int, int, int],
    stroke_width: int = 0,
    stroke_fill: tuple[int, int, int, int] | None = None,
) -> None:
    x, y = xy
    for ch in text:
        draw.text(
            (x, y), ch, font=font, fill=fill,  # type: ignore[arg-type]
            stroke_width=stroke_width, stroke_fill=stroke_fill,
        )
        x += round(draw.textlength(ch, font=font)) + tracking  # type: ignore[arg-type]


def render_title_card(
    title: str,
    subtitle: str,
    style_key: str,
    text_rgba: tuple[int, int, int, int],
    accent_rgba: tuple[int, int, int, int],
) -> Image.Image:
    """Render a transparent title card for ``style_key`` (falls back to ``impact``)."""
    style = TITLE_STYLES.get(style_key, TITLE_STYLES["impact"])
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    lines = [ln.strip().upper() for ln in title.split("|") if ln.strip()] or [title.upper()]
    sub = subtitle.strip().upper()

    size = style.size
    while True:  # shrink until the widest line fits the safe card width
        font = _font(_DISPLAY_FONTS, size, style.weight, style.width)
        widths = [_line_width(probe, ln, font, style.tracking) for ln in lines]
        if max(widths) <= MAX_CARD_WIDTH or size <= 28:
            break
        size = int(size * 0.92)
    sub_font = _font(_TEXT_FONTS, style.sub_size, 600, 90)
    sub_w = _line_width(probe, sub, sub_font, style.sub_tracking) if sub else 0

    ascent, descent = font.getmetrics() if hasattr(font, "getmetrics") else (size, size // 4)
    line_h = int(ascent * 0.86) + style.line_gap  # tight leading for all-caps display type
    sub_h = int(style.sub_size * 1.35) if sub else 0
    bar_w = 12 if style.accent_bar else 0
    pad = 28
    text_w = max([*widths, sub_w])
    card_w = text_w + pad * 2 + (bar_w + 22 if bar_w else 0)
    card_h = line_h * len(lines) + sub_h + pad * 2 + int(descent * 0.3)
    img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    left = pad + (bar_w + 22 if bar_w else 0)
    centred = not style.accent_bar

    def line_x(width: int) -> int:
        return left + (text_w - width) // 2 if centred else left

    y0 = pad + (sub_h if style.sub_above else 0)
    y_trim = int(ascent * 0.16)  # caps sit below the ascender line; pull them up to the box
    shadow = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow)
    for i, ln in enumerate(lines):
        _draw_tracked(
            s_draw, (line_x(widths[i]) + 2, y0 + i * line_h - y_trim + 5), ln, font,
            style.tracking, (0, 0, 0, 150 if style.outline_only else 205),
        )
    img = Image.alpha_composite(img, shadow.filter(ImageFilter.GaussianBlur(radius=9)))
    draw = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        pos = (line_x(widths[i]), y0 + i * line_h - y_trim)
        if style.outline_only:
            _draw_tracked(draw, pos, ln, font, style.tracking, (0, 0, 0, 0), 3, text_rgba)
        else:
            _draw_tracked(draw, pos, ln, font, style.tracking, text_rgba)
    if sub:
        sub_y = pad if style.sub_above else y0 + line_h * len(lines) + int(descent * 0.3)
        _draw_tracked(
            draw, (line_x(sub_w), sub_y), sub, sub_font, style.sub_tracking, accent_rgba, 2,
            (0, 0, 0, 120),
        )
    if bar_w:
        bar_box = [(pad, pad), (pad + bar_w, card_h - pad)]
        draw.rounded_rectangle(bar_box, radius=4, fill=accent_rgba)
    return img
