"""Colour science for rendering: HDR (HLG/PQ) to SDR BT.709 tone mapping and creative looks.

iPhone and modern mirrorless footage is commonly 10-bit HLG / BT.2020.  Converting it to
8-bit BT.709 without tone mapping yields washed-out, desaturated frames with clipped
highlights, so every HDR source is tone mapped in linear light before any creative grade.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.models.media import MediaAsset

HDR_TRANSFERS: frozenset[str] = frozenset({"arib-std-b67", "smpte2084"})
TONEMAP_OPERATORS: frozenset[str] = frozenset({"hable", "mobius", "reinhard", "bt2390", "clip"})


@dataclass(frozen=True)
class ToneMapSettings:
    """Tunable HDR to SDR conversion parameters (defaults verified on iPhone HLG footage)."""

    operator: str = "hable"
    nominal_peak_nits: int = 100
    desaturation: float = 0.0

    def validated(self) -> ToneMapSettings:
        operator = self.operator if self.operator in TONEMAP_OPERATORS else "hable"
        peak = int(max(50, min(1000, self.nominal_peak_nits)))
        desat = float(max(0.0, min(4.0, self.desaturation)))
        return ToneMapSettings(operator=operator, nominal_peak_nits=peak, desaturation=desat)


def is_hdr_transfer(color_transfer: str | None) -> bool:
    """Return True when the transfer characteristic is HLG or PQ."""
    return (color_transfer or "").strip().lower() in HDR_TRANSFERS


def build_sdr_filters(
    asset: MediaAsset,
    settings: ToneMapSettings | None = None,
    exposure_ev: float = 0.0,
) -> list[str]:
    """Filters converting one source to BT.709 SDR yuv420p, with optional exposure trim.

    Must run AFTER scaling to the working resolution: the float RGB linear-light stage is
    expensive at 4K but cheap at 1080x1920.  Exposure is applied in linear light for HDR
    sources (photographically correct) and as a gamma trim for SDR sources.
    """
    ev = float(max(-2.0, min(2.0, exposure_ev)))
    if is_hdr_transfer(asset.color_transfer):
        tm = (settings or ToneMapSettings()).validated()
        chain = [f"zscale=t=linear:npl={tm.nominal_peak_nits}", "format=gbrpf32le"]
        if abs(ev) > 1e-3:
            chain.append(f"exposure=exposure={ev:.3f}")
        chain.extend(
            [
                "zscale=p=bt709",
                f"tonemap=tonemap={tm.operator}:desat={tm.desaturation:.2f}",
                "zscale=t=bt709:m=bt709:r=tv",
                "format=yuv420p",
            ]
        )
        return chain
    chain = ["format=yuv420p"]
    if abs(ev) > 1e-3:
        chain.append(f"eq=gamma={2.0 ** (ev * 0.6):.4f}")
    return chain


# Creative looks designed for correctly tone-mapped BT.709 footage (applied after SDR conversion).
LOOKS: dict[str, str] = {
    "none": "null",
    "clean": "eq=contrast=1.04:saturation=1.04",
    "night_arena": (
        "curves=all='0/0 0.10/0.065 0.50/0.50 0.85/0.88 1/1',"
        "colorbalance=rs=-0.03:bs=0.05:rh=0.03:bh=-0.03,"
        "eq=saturation=1.08"
    ),
    "dusk_warm": (
        "curves=all='0/0 0.12/0.09 0.50/0.51 1/1',"
        "colorbalance=rm=0.04:bm=-0.04:rh=0.03:bh=-0.05,"
        "eq=saturation=1.06"
    ),
    "punch": (
        "curves=all='0/0 0.12/0.07 0.50/0.50 0.80/0.86 1/1',"
        "eq=saturation=1.14,unsharp=5:5:0.4"
    ),
    "mono_ink": "hue=s=0,curves=all='0/0 0.15/0.07 0.50/0.50 0.82/0.92 1/1'",
}


LOOKS.update(
    {
        "vibrant": "eq=contrast=1.05:saturation=1.12",
        "moody": "curves=all='0/0 0.14/0.09 0.50/0.49 1/1',eq=saturation=0.94",
        "night_drama": (
            "curves=all='0/0 0.12/0.065 0.45/0.43 0.80/0.84 1/1',"
            "colorbalance=rs=-0.04:bs=0.07:rm=0.01:bm=-0.01:rh=0.04:bh=-0.04,"
            "eq=saturation=1.10,unsharp=5:5:0.3,vignette=PI/5.5"
        ),
    }
)

# Looks of the edit styles (config/styles).  Only filters that treat every pixel by itself, so they
# can be baked into one LUT, and none that works in 8-bit YUV only: ``eq`` also shifts neutral
# greys towards green by about one step.  Each one is a contrast curve, then hue-selective moves
# (greens and yellows first, then skin, which lives in the reds), then a tint of the shadows.
LOOKS.update(
    {
        # LED-lit sport at night: deep blacks with detail, turf calmer and of one green from clip
        # to clip, faces lifted out of the darker mid-tones, whites left neutral.
        "night_sport": (
            "curves=interp=pchip:"
            "all='0/0 0.10/0.045 0.25/0.168 0.50/0.450 0.75/0.752 0.90/0.915 1/1',"
            "huesaturation=hue=-18:saturation=-0.05:intensity=-0.18:colors=g:strength=4,"
            "selectivecolor=yellows=0.15 0 -0.13 0,"
            "huesaturation=hue=3:saturation=-0.18:intensity=0.12:colors=r:strength=2,"
            "colorbalance=rs=-0.02:bs=0.03"
        ),
        # Daylight travel: warm light, soft shoulder, skies keep their blue.
        "travel_warm": (
            "curves=interp=pchip:"
            "m='0/0.008 0.12/0.095 0.30/0.285 0.50/0.512 0.75/0.780 0.92/0.940 1/1':"
            "r='0/0 0.25/0.254 0.50/0.516 0.85/0.866 1/1':"
            "b='0/0.010 0.25/0.246 0.50/0.478 0.85/0.818 1/0.980',"
            "huesaturation=hue=-8:saturation=-0.08:colors=g:strength=3,"
            "huesaturation=saturation=-0.12:colors=r+y:strength=1.5,"
            "huesaturation=saturation=0.10:colors=b+c:strength=2"
        ),
        # Product and education: open mid-tones, true whites, colours as they are.
        "clean_bright": (
            "curves=interp=pchip:"
            "all='0/0 0.10/0.095 0.25/0.268 0.50/0.550 0.75/0.805 0.90/0.933 1/1',"
            "huesaturation=saturation=-0.05:colors=r:strength=2,"
            "huesaturation=saturation=0.08:colors=b+c+g:strength=2"
        ),
        # Music video: soft highlight roll-off below white, gently teal shadows, honest skin.
        "film_moody": (
            "curves=interp=pchip:"
            "all='0/0.018 0.10/0.062 0.25/0.185 0.50/0.450 0.75/0.715 0.90/0.865 1/0.965',"
            "huesaturation=hue=6:saturation=-0.22:intensity=-0.05:colors=g:strength=4,"
            "huesaturation=saturation=-0.12:colors=r+b:strength=2,"
            "colorbalance=rs=-0.05:gs=0.005:bs=0.035:rh=0.012:bh=-0.015"
        ),
        # Road by day: teal shadows and sky against warm light, quiet greens at the roadside.
        "moto_teal": (
            "curves=interp=pchip:"
            "all='0/0 0.10/0.058 0.25/0.205 0.50/0.495 0.75/0.785 0.90/0.930 1/1',"
            "huesaturation=hue=-7:colors=b:strength=2,"
            "huesaturation=hue=8:saturation=-0.22:colors=g:strength=4,"
            "huesaturation=saturation=-0.12:colors=r:strength=2,"
            "colorbalance=rs=-0.06:gs=0.008:bs=0.045:rh=0.012:bh=-0.018"
        ),
        # Black and white with a light red filter: bright skin, dark blues, firm contrast.
        "mono_punch": (
            "colorchannelmixer=rr=0.42:rg=0.48:rb=0.10:gr=0.42:gg=0.48:gb=0.10"
            ":br=0.42:bg=0.48:bb=0.10,"
            "curves=interp=pchip:"
            "all='0/0 0.10/0.045 0.25/0.170 0.50/0.480 0.75/0.795 0.90/0.940 1/1'"
        ),
    }
)

# Grade names emitted by older plans / the director.  They were tuned to rescue washed-out
# un-tone-mapped footage; now that sources are tone mapped they map onto the gentler looks.
LOOK_ALIASES: dict[str, str] = {
    "natural_balanced": "clean",
    "per_clip_match": "none",
    "cinematic_warm": "dusk_warm",
    "vibrant_clean": "vibrant",
    "moody_contrast": "moody",
    "sports_cinema": "punch",
    "cricket_hot_recover": "clean",
    "cricket_turf_natural": "clean",
    "cricket_dusk_prep": "dusk_warm",
    "cricket_floodlight_drama": "night_arena",
}


def resolve_look(name: str | None) -> str | None:
    """Return the filter chain for a look name, or None when it is unknown or a no-op."""
    if not name:
        return None
    name = LOOK_ALIASES.get(name, name)
    chain = LOOKS.get(name)
    if chain is None or chain == "null":
        return None
    return chain


# Filters that change a pixel by looking at that pixel alone; anything else (sharpening,
# vignette, grain) depends on place or time and cannot be stored in a colour table.
PIXEL_FILTERS: frozenset[str] = frozenset(
    {
        "colorbalance", "colorchannelmixer", "colorcontrast", "colorcorrect", "colorlevels",
        "colortemperature", "curves", "eq", "exposure", "hue", "huesaturation", "lutrgb",
        "lutyuv", "monochrome", "null", "selectivecolor", "vibrance",
    }
)  # fmt: skip


def split_filters(chain: str) -> list[str]:
    """Split a filter chain at its commas, leaving commas inside quotes alone."""
    parts, quoted, current = [], False, ""
    for char in chain:
        if char == "'":
            quoted = not quoted
        if char == "," and not quoted:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    parts.append(current.strip())
    return [part for part in parts if part]


def split_look(name: str | None) -> tuple[str | None, list[str]]:
    """A look as (pure colour part, filters that need neighbouring pixels or time).

    The order of the filters is kept: everything from the first non-colour filter on is in the
    second part, so running both one after the other is exactly the look.
    """
    chain = resolve_look(name)
    if chain is None:
        return None, []
    filters = split_filters(chain)
    cut = next(
        (i for i, f in enumerate(filters) if f.split("=", 1)[0].strip() not in PIXEL_FILTERS),
        len(filters),
    )
    return ",".join(filters[:cut]) or None, filters[cut:]


# Finishing effects (names of ``assemble.build_finish_filters``) that suit a look.  Grain only: the
# engine's vignette is strong enough to turn lamps near the edge of a night shot into grey patches.
LOOK_EFFECTS: dict[str, list[str]] = {
    "film_moody": ["film_grain"],
    "mono_punch": ["film_grain"],
}


def look_effects(look: str | None) -> list[str]:
    """Optional finishing effects for a look, to be merged into the plan's visual effects."""
    name = look or "none"
    return list(LOOK_EFFECTS.get(LOOK_ALIASES.get(name, name), []))


def output_color_args() -> list[str]:
    """Encoder flags tagging the export as BT.709 limited range so players decode it correctly."""
    return [
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
    ]
