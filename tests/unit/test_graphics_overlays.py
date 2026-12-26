"""Unit tests for Pillow/SVG overlay cards, ASS captions, and local SFX generation."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.models.common import PlatformTarget
from app.models.plan import CaptionLine, CaptionSpec, GraphicOverlaySpec, GraphicType
from app.models.project import BrandConfig
from engine.graphics.captions import generate_ass_subtitles
from engine.graphics.overlays import ensure_local_sfx_pack, render_overlay_png


def test_render_all_overlay_types_produce_valid_rgba_pngs(tmp_path: Path) -> None:
    brand = BrandConfig(
        creator_name="Alex Moto",
        handle="@alexmoto",
        primary_color="#FFFFFF",
        accent_color="#F59E0B",
        cta_text="Follow @alexmoto",
    )
    specs = [
        GraphicOverlaySpec(
            overlay_id="ov1",
            graphic_type=GraphicType.KINETIC_TITLE,
            start_sec=0.0,
            end_sec=2.5,
            title="WAIT FOR THE APEX",
            subtitle="Canyon Run",
            rationale="Hook framing",
        ),
        GraphicOverlaySpec(
            overlay_id="ov2",
            graphic_type=GraphicType.LOWER_THIRD,
            start_sec=2.5,
            end_sec=5.0,
            title="Alex Moto",
            subtitle="POV Test Ride",
            rationale="Creator intro",
        ),
        GraphicOverlaySpec(
            overlay_id="ov3",
            graphic_type=GraphicType.LOCATION_CARD,
            start_sec=1.0,
            end_sec=3.5,
            title="Spiti Valley",
            subtitle="32.24N, 78.03E",
            verified_data=True,
            data_source="EXIF GPS",
            rationale="Verified ride location",
        ),
        GraphicOverlaySpec(
            overlay_id="ov4",
            graphic_type=GraphicType.SCOREBOARD,
            start_sec=3.0,
            end_sec=5.5,
            title="Lap Split",
            verified_data=True,
            data_source="User Verified Stats",
            stats_items={"Lap": "1:42.8", "Delta": "-0.6s"},
            rationale="Verified telemetry",
        ),
        GraphicOverlaySpec(
            overlay_id="ov5",
            graphic_type=GraphicType.DATA_CARD,
            start_sec=4.0,
            end_sec=6.0,
            title="3-Step Focus",
            stats_items={"Step 1": "Breathing", "Step 2": "Posture"},
            rationale="Educational breakdown",
        ),
        GraphicOverlaySpec(
            overlay_id="ov6",
            graphic_type=GraphicType.PRODUCT_CALLOUT,
            start_sec=5.0,
            end_sec=7.0,
            title="Carbon Shell",
            subtitle="1,250g ECE 22.06",
            rationale="Product spec callout",
        ),
        GraphicOverlaySpec(
            overlay_id="ov7",
            graphic_type=GraphicType.CTA_CARD,
            start_sec=7.0,
            end_sec=9.0,
            title="Follow @alexmoto",
            subtitle="More mountain rides weekly",
            rationale="Creator branding outro",
        ),
    ]

    for spec in specs:
        out_png, x, y, w, h = render_overlay_png(
            spec=spec,
            brand=brand,
            out_dir=tmp_path,
            platforms=[PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS],
        )
        assert out_png.exists()
        with Image.open(out_png) as img:
            assert img.mode == "RGBA"
            assert img.size == (w, h)
        assert x >= 0 and y >= 0


def test_generate_ass_subtitles_and_sfx_pack(tmp_path: Path) -> None:
    spec = CaptionSpec(
        enabled=True,
        style="bold_highlight",
        lines=[
            CaptionLine(
                start_sec=0.2,
                end_sec=2.4,
                text="Wait until you hear this engine",
                highlight_word="engine",
            )
        ],
    )
    ass_path = generate_ass_subtitles(spec, tmp_path / "captions.ass", BrandConfig())
    content = ass_path.read_text(encoding="utf-8")
    assert "[Script Info]" in content
    assert "PlayResX: 1080" in content
    assert "PlayResY: 1920" in content
    assert "engine" in content

    sfx = ensure_local_sfx_pack(tmp_path / "sfx")
    assert set(sfx.keys()) == {"whoosh", "riser", "pop"}
    assert all(p.exists() and p.stat().st_size > 100 for p in sfx.values())


def test_dark_primary_color_auto_contrasts_on_dark_card(tmp_path: Path) -> None:
    dark_brand = BrandConfig(primary_color="#0F172A", accent_color="#F59E0B")
    spec = GraphicOverlaySpec(
        overlay_id="contrast_ov",
        graphic_type=GraphicType.KINETIC_TITLE,
        start_sec=0.0,
        end_sec=2.0,
        title="CONTRAST CHECK",
        rationale="Contrast verification",
    )
    out_png, _, _, _, _ = render_overlay_png(
        spec=spec,
        brand=dark_brand,
        out_dir=tmp_path,
        platforms=[PlatformTarget.INSTAGRAM_REELS],
    )
    with Image.open(out_png) as img:
        pixels = list(img.getdata())
    # Title glyphs must contain bright white pixels, not navy #0F172A text
    assert any(r > 230 and g > 230 and b > 230 for r, g, b, _ in pixels)
