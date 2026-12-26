"""Reusable Pillow + SVG-aware motion graphics overlay library and local SFX pack."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.models.common import PlatformTarget
from app.models.plan import GraphicOverlaySpec, GraphicType
from app.models.project import BrandConfig
from engine.graphics.safe_zones import CANVAS_HEIGHT, CANVAS_WIDTH, clamp_box_to_safe_zone
from engine.graphics.titles import render_title_card

_FONT_CANDIDATES_BOLD = [
    Path("C:/Windows/Fonts/segoeuib.ttf"),
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/calibrib.ttf"),
]
_FONT_CANDIDATES_REG = [
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/calibri.ttf"),
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REG
    for font_path in candidates:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        return (245, 158, 11, alpha)
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
        alpha,
    )


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines[:3]


def build_svg_badge(label: str, accent_hex: str) -> str:
    """Return a clean standalone SVG badge representation for inspection/templates."""
    safe_label = label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="520" height="96" viewBox="0 0 520 96">'
        '<rect x="2" y="2" width="516" height="92" rx="18" fill="#111827" fill-opacity="0.88" '
        f'stroke="{accent_hex}" stroke-width="3"/>'
        f'<text x="28" y="58" fill="#FFFFFF" font-family="Segoe UI, Arial" '
        f'font-size="30" font-weight="700">{safe_label}</text>'
        "</svg>"
    )


def render_overlay_png(
    spec: GraphicOverlaySpec,
    brand: BrandConfig,
    out_dir: Path,
    platforms: list[PlatformTarget],
) -> tuple[Path, int, int, int, int]:
    """Render an RGBA transparent overlay PNG and return (path, safe_x, safe_y, w, h)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    accent = _hex_to_rgba(brand.accent_color, 255)
    primary_raw = _hex_to_rgba(brand.primary_color, 255)
    # Enforce >= 4.5:1 text contrast on dark card_bg (15, 23, 42)
    lum = 0.299 * primary_raw[0] + 0.587 * primary_raw[1] + 0.114 * primary_raw[2]
    primary = primary_raw if lum >= 165.0 else (248, 250, 252, 255)
    card_bg = (15, 23, 42, 215)

    if spec.style != "default":
        # Designed display typography (engine.graphics.titles) instead of the stock cards.
        card = render_title_card(spec.title, spec.subtitle, spec.style, primary, accent)
        t_x = int(spec.anchor_x * CANVAS_WIDTH - card.width / 2)
        t_y = int(spec.anchor_y * CANVAS_HEIGHT - card.height / 2)
        t_x, t_y = clamp_box_to_safe_zone(t_x, t_y, card.width, card.height, platforms)
        styled_path = out_dir / f"{spec.overlay_id}.png"
        card.save(styled_path, format="PNG")
        return styled_path, t_x, t_y, card.width, card.height

    if spec.graphic_type == GraphicType.KINETIC_TITLE:
        card_w, card_h = 840, 210
    elif spec.graphic_type == GraphicType.LOWER_THIRD and not spec.stats_items:
        card_w, card_h = 560, 102
    elif spec.graphic_type in {GraphicType.SCOREBOARD, GraphicType.DATA_CARD}:
        card_w, card_h = 760, 240
    elif spec.graphic_type == GraphicType.CTA_CARD:
        card_w, card_h = 740, 175
    else:
        card_w, card_h = 720, 155

    # Sleek transparent kinetic sports typography (no clunky opaque slate box)
    use_clean_kinetic = spec.graphic_type in {
        GraphicType.KINETIC_TITLE,
        GraphicType.CALLOUT,
    } and not spec.stats_items
    use_minimal_lower_third = (
        spec.graphic_type == GraphicType.LOWER_THIRD and not spec.stats_items
    )

    img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if use_clean_kinetic:
        disp_text = spec.title.strip().upper()
        title_font = _load_font(
            64 if spec.graphic_type == GraphicType.KINETIC_TITLE else 54, bold=True
        )
        sub_font = _load_font(24, bold=True)
        lines = _wrap_text(draw, disp_text, title_font, card_w - 60)[:2]

        # Soft blurred drop shadow layer for high readability over bright turf/floodlights
        shadow_layer = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        s_draw = ImageDraw.Draw(shadow_layer)
        y_cur = 24
        max_lw = 120.0
        for line in lines:
            bb = s_draw.textbbox((0, 0), line, font=title_font)
            lw = bb[2] - bb[0]
            max_lw = max(max_lw, float(lw))
            lx = max(20, int(card_w - lw) // 2)
            s_draw.text((lx + 3, y_cur + 4), line, font=title_font, fill=(0, 0, 0, 235))
            y_cur += 68
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=4))
        img = Image.alpha_composite(img, shadow_layer)
        draw = ImageDraw.Draw(img)

        y_cur = 24
        for line in lines:
            bb = draw.textbbox((0, 0), line, font=title_font)
            lw = bb[2] - bb[0]
            lx = max(20, int(card_w - lw) // 2)
            draw.text(
                (lx, y_cur),
                line,
                font=title_font,
                fill=primary,
                stroke_width=3,
                stroke_fill=(10, 14, 22, 240),
            )
            y_cur += 68

        # Crisp accent bar + optional subtitle pill
        bar_w = min(card_w - 140, max(160, int(max_lw * 0.55)))
        bx0 = (card_w - bar_w) // 2
        draw.rounded_rectangle([(bx0, y_cur + 2), (bx0 + bar_w, y_cur + 9)], radius=4, fill=accent)
        if spec.subtitle:
            sub_txt = spec.subtitle.strip().upper()
            sbb = draw.textbbox((0, 0), sub_txt, font=sub_font)
            slx = max(20, (card_w - (sbb[2] - sbb[0])) // 2)
            draw.text(
                (slx, y_cur + 16),
                sub_txt,
                font=sub_font,
                fill=accent,
                stroke_width=2,
                stroke_fill=(10, 14, 22, 230),
            )
    elif use_minimal_lower_third:
        # Compact translucent architectural sports strap (broadcast HUD style)
        strap_bg = (11, 15, 24, 172)
        draw.rounded_rectangle(
            [(0, 0), (card_w - 1, card_h - 1)],
            radius=14,
            fill=strap_bg,
            outline=(255, 255, 255, 42),
            width=1,
        )
        draw.rounded_rectangle([(12, 16), (18, card_h - 16)], radius=3, fill=accent)
        title_font = _load_font(31, bold=True)
        sub_font = _load_font(21, bold=False)
        title_txt = spec.title.strip().upper()[:42]
        y_t = 18 if spec.subtitle else 32
        draw.text((34, y_t), title_txt, font=title_font, fill=primary)
        if spec.subtitle:
            sub_txt = spec.subtitle.strip().upper()[:54]
            draw.text((34, y_t + 40), sub_txt, font=sub_font, fill=accent)
    else:
        # Card container with crisp border + left accent bar for structured telemetry/CTAs
        draw.rounded_rectangle(
            [(0, 0), (card_w - 1, card_h - 1)],
            radius=22,
            fill=card_bg,
            outline=accent,
            width=3,
        )
        draw.rounded_rectangle([(14, 18), (26, card_h - 18)], radius=6, fill=accent)

        title_font = _load_font(34, bold=True)
        sub_font = _load_font(25, bold=False)

        tag_label = {
            GraphicType.KINETIC_TITLE: "",
            GraphicType.LOWER_THIRD: "CREATOR",
            GraphicType.CALLOUT: "HIGHLIGHT",
            GraphicType.LOCATION_CARD: "VERIFIED LOCATION",
            GraphicType.SCOREBOARD: "VERIFIED STATS",
            GraphicType.DATA_CARD: "KEY INSIGHT",
            GraphicType.PRODUCT_CALLOUT: "FEATURE",
            GraphicType.CTA_CARD: brand.handle or "FOLLOW",
        }[spec.graphic_type]

        y_cursor = 22
        if tag_label:
            tag_font = _load_font(19, bold=True)
            draw.text((44, y_cursor), tag_label, font=tag_font, fill=accent)
            y_cursor += 28

        for line in _wrap_text(draw, spec.title, title_font, card_w - 84):
            draw.text((44, y_cursor), line, font=title_font, fill=primary)
            y_cursor += 46

        if spec.subtitle:
            for line in _wrap_text(draw, spec.subtitle, sub_font, card_w - 84)[:2]:
                draw.text((44, y_cursor + 4), line, font=sub_font, fill=(210, 220, 235, 245))
                y_cursor += 32

        if spec.stats_items:
            stat_text = "  |  ".join(f"{k}: {v}" for k, v in list(spec.stats_items.items())[:3])
            draw.text((44, card_h - 46), stat_text[:68], font=sub_font, fill=accent)

    # Position inside platform UI safe zone
    desired_x = int(spec.anchor_x * CANVAS_WIDTH - card_w / 2)
    desired_y = int(spec.anchor_y * CANVAS_HEIGHT - card_h / 2)
    safe_x, safe_y = clamp_box_to_safe_zone(desired_x, desired_y, card_w, card_h, platforms)

    png_path = out_dir / f"{spec.overlay_id}.png"
    img.save(png_path, format="PNG")
    # Also persist SVG companion badge when useful for vector preview inspection
    svg_path = out_dir / f"{spec.overlay_id}.svg"
    svg_path.write_text(build_svg_badge(spec.title, brand.accent_color), encoding="utf-8")

    return png_path, safe_x, safe_y, card_w, card_h


def _write_mono_wav(path: Path, samples: np.ndarray, sr: int = 44100) -> Path:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def ensure_local_sfx_pack(sfx_dir: Path, include_v2: bool = False) -> dict[str, Path]:
    """Synthesize royalty-free local transition SFX WAV assets offline."""
    sfx_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    rng = np.random.default_rng(42)
    out: dict[str, Path] = {}

    whoosh_path = sfx_dir / "whoosh.wav"
    if not whoosh_path.exists():
        t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False)
        env = np.sin(np.pi * (t / 0.35)) ** 2
        noise = rng.normal(0.0, 0.25, size=len(t))
        # Smooth low-pass moving average for soft airy sweep
        kernel = np.ones(24) / 24.0
        filtered = np.convolve(noise, kernel, mode="same")
        _write_mono_wav(whoosh_path, filtered * env * 0.65, sr)
    out["whoosh"] = whoosh_path

    riser_path = sfx_dir / "riser.wav"
    if not riser_path.exists():
        t = np.linspace(0, 0.60, int(sr * 0.60), endpoint=False)
        freq = 180.0 + 420.0 * (t / 0.60) ** 2
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        env = (t / 0.60) * np.exp(-1.5 * np.maximum(0.0, t - 0.50))
        _write_mono_wav(riser_path, np.sin(phase) * env * 0.30, sr)
    out["riser"] = riser_path

    pop_path = sfx_dir / "pop.wav"
    if not pop_path.exists():
        t = np.linspace(0, 0.12, int(sr * 0.12), endpoint=False)
        freq = 680.0 * np.exp(-18.0 * t) + 180.0
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-26.0 * t)
        _write_mono_wav(pop_path, np.sin(phase) * env * 0.35, sr)
    out["pop"] = pop_path

    if not include_v2:
        return out

    impact_path = sfx_dir / "impact.wav"
    if not impact_path.exists():
        t = np.linspace(0, 0.28, int(sr * 0.28), endpoint=False)
        freq = 125.0 * np.exp(-14.0 * t) + 42.0
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-9.0 * t)
        noise = rng.normal(0.0, 0.20, size=len(t)) * np.exp(-24.0 * t)
        _write_mono_wav(impact_path, (np.sin(phase) * 0.72 + noise) * env * 0.65, sr)
    out["impact"] = impact_path

    drop_path = sfx_dir / "bass_drop.wav"
    if not drop_path.exists():
        t = np.linspace(0, 0.55, int(sr * 0.55), endpoint=False)
        freq = 150.0 * np.exp(-8.5 * t) + 44.0
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        env = np.sin(np.pi * np.minimum(1.0, t / 0.04) * 0.5) * np.exp(-4.5 * t)
        _write_mono_wav(drop_path, np.sin(phase) * env * 0.58, sr)
    out["bass_drop"] = drop_path

    shutter_path = sfx_dir / "shutter_click.wav"
    if not shutter_path.exists():
        t = np.linspace(0, 0.09, int(sr * 0.09), endpoint=False)
        env = np.exp(-95.0 * t) + 0.65 * np.exp(-95.0 * np.maximum(0.0, t - 0.032)) * (t >= 0.032)
        clicks = rng.normal(0.0, 0.6, size=len(t)) * env
        _write_mono_wav(shutter_path, clicks * 0.55, sr)
    out["shutter_click"] = shutter_path

    chime_path = sfx_dir / "chime_cue.wav"
    if not chime_path.exists():
        t = np.linspace(0, 0.42, int(sr * 0.42), endpoint=False)
        env = np.sin(np.pi * np.minimum(1.0, t / 0.015) * 0.5) * np.exp(-6.5 * t)
        bell = 0.65 * np.sin(2.0 * np.pi * 660.0 * t) + 0.35 * np.sin(2.0 * np.pi * 990.0 * t)
        _write_mono_wav(chime_path, bell * env * 0.36, sr)
    out["chime_cue"] = chime_path

    return out
