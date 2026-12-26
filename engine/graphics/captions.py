"""ASS animated subtitle generator aligned to safe zones and highlight styling."""

from __future__ import annotations

from pathlib import Path

from app.models.plan import CaptionSpec
from app.models.project import BrandConfig


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, round(seconds * 100.0))
    cs = total_cs % 100
    total_sec = total_cs // 100
    s = total_sec % 60
    total_min = total_sec // 60
    m = total_min % 60
    h = total_min // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _hex_to_ass_bgr(hex_color: str) -> str:
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        return "&H00FFFFFF"
    rr, gg, bb = cleaned[0:2], cleaned[2:4], cleaned[4:6]
    return f"&H00{bb}{gg}{rr}".upper()


def generate_ass_subtitles(
    spec: CaptionSpec,
    output_path: Path,
    brand: BrandConfig,
) -> Path:
    """Write a safe-zone-compliant 1080x1920 ASS subtitle script."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    primary_ass = _hex_to_ass_bgr(brand.primary_color)
    accent_ass = _hex_to_ass_bgr(brand.accent_color)
    margin_v = max(440, min(680, spec.safe_margin_bottom_px))
    font_size = spec.font_size if spec.style != "clean_subtle" else max(38, spec.font_size - 10)
    bold_flag = (
        -1
        if spec.style in {"bold_highlight", "kinetic_impact", "keyword_highlight", "sports_kinetic"}
        else 0
    )
    outline_px = 5 if spec.style == "sports_kinetic" else 4
    shadow_px = 3 if spec.style == "sports_kinetic" else 2

    header = (
        "[Script Info]\n"
        "Title: Universal AI Reel Studio Captions\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
        "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
        "MarginV, Encoding\n"
        f"Style: Default,{brand.font_family},{font_size},{primary_ass},{accent_ass},"
        f"&H00121212,&H64000000,{bold_flag},0,0,0,100,100,0,0,1,{outline_px},{shadow_px},2,100,180,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    lines_out: list[str] = [header]
    if spec.enabled:
        for cue in spec.lines:
            start_ts = _format_ass_time(cue.start_sec)
            end_ts = _format_ass_time(cue.end_sec)
            raw_text = cue.text.replace("\n", " ").replace("{", "").replace("}", "").strip()
            if not raw_text:
                continue
            if cue.highlight_word and cue.highlight_word.lower() in raw_text.lower():
                hw = cue.highlight_word
                idx = raw_text.lower().find(hw.lower())
                matched = raw_text[idx : idx + len(hw)]
                b_val = 1 if bold_flag else 0
                styled_text = (
                    f"{raw_text[:idx]}"
                    f"{{\\c{accent_ass}\\b1}}{matched}"
                    f"{{\\c{primary_ass}\\b{b_val}}}"
                    f"{raw_text[idx + len(hw) :]}"
                )
            else:
                styled_text = raw_text
            if spec.style == "sports_kinetic":
                pop_tag = (
                    r"{\fad(120,140)\blur2.5\t(0,130,\blur0)"
                    r"\fscx106\fscy106\t(0,130,\fscx100\fscy100)}"
                )
                styled_text = f"{pop_tag}{styled_text}"
            elif spec.style in {"kinetic_impact", "bold_highlight"}:
                pop_tag = r"{\fad(90,90)\fscx108\fscy108\t(0,120,\fscx100\fscy100)}"
                styled_text = f"{pop_tag}{styled_text}"
            lines_out.append(f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,{styled_text}\n")

    output_path.write_text("".join(lines_out), encoding="utf-8")
    return output_path
