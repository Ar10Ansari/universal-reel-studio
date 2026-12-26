"""Animated type: titles and word-timed captions as short picture sequences with alpha.

A title or a run of captions becomes one small video file (FFV1, ``yuva420p``, BT.709, straight
alpha) at exactly the reel's frame rate, only as large as the area it needs.  FFmpeg lays it over
the picture from an exact frame on, and the main video keeps its length.

How a frame is made: every word (or letter) is drawn once with Pillow at four times the final
size, kerned with the pairs stored in the font and reduced to a coverage mask at twice the final
size.  A pose function says where each mask is at a moment.  Fast moves are drawn several times
within the shutter time and averaged, which is real motion blur.  The soft shadow is computed from
the finished coverage, so it always moves with the letters.

The clip is written in the colour format of the reel instead of RGB: FFmpeg then has nothing to
convert, the accent colour arrives exactly, and the colour of half-covered edge pixels is averaged
by their coverage, so no dark or light fringe can appear.

Units: seconds from the start of the clip, pixels of the 1080x1920 picture.  "Cap" is the height
of a capital letter; type sizes are given as cap heights because that is what a viewer sees.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import math
import re
import struct
import subprocess
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFont

from app.models.common import PlatformTarget
from app.models.motion import CaptionWord
from app.models.plan import CaptionLine, CaptionSpec, GraphicOverlaySpec
from app.models.project import BrandConfig
from app.security.paths import escape_ffmpeg_filter_path
from engine.graphics.safe_zones import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    clamp_box_to_safe_zone,
    get_effective_safe_bounds,
    validate_box_in_safe_zone,
)

FloatImage = npt.NDArray[np.float32]
ByteImage = npt.NDArray[np.uint8]
Box = tuple[float, float, float, float]  # x0, y0, x1, y1
Rgb = tuple[int, int, int]

FONT_DIR = Path("C:/Windows/Fonts")
RASTER = 4  # letters are drawn at this multiple of the final size ...
STAGE = 2  # ... and composed at this one


class UnsupportedTextError(ValueError):
    """No installed font can draw the text; showing it would print empty boxes."""


@dataclass(frozen=True)
class KineticClip:
    """One rendered piece of animated type and where it belongs in the reel."""

    path: Path
    start_frame: int
    frames: int
    x: int  # top left corner of the clip in the picture; always even, as is the size
    y: int
    width: int
    height: int
    still_path: Path  # the settled frame, cut to its ink box
    ink_box: tuple[int, int, int, int]  # x, y, width, height of the settled letters


# --- fonts -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Face:
    """A font file, the values of its variable axes and its place in a collection."""

    file: str
    axes: tuple[int, ...] = ()
    index: int = 0


BOLD_CONDENSED = Face("bahnschrift.ttf", (700, 75))
BOLD_SEMI = Face("bahnschrift.ttf", (700, 87))
BOLD_WIDE = Face("bahnschrift.ttf", (700, 100))
MEDIUM_WIDE = Face("bahnschrift.ttf", (600, 100))
IMPACT = Face("impact.ttf")
BLACK_ITALIC = Face("seguibli.ttf")
# Tried in this order, word by word, when the chosen face lacks a letter.
_FALLBACKS = (
    Face("seguibl.ttf"),
    Face("segoeuib.ttf"),
    Face("arialbd.ttf"),
    Face("malgunbd.ttf"),
    Face("msyhbd.ttc"),
    Face("YuGothB.ttc"),
    Face("seguisym.ttf"),
)
# Fonts for scripts whose letters join or reorder: (family name for libass, file to check).
_SHAPED_FONTS = (
    ("Nirmala UI", Face("Nirmala.ttc", index=1)),
    ("Segoe UI", Face("segoeuib.ttf")),
    ("Leelawadee UI", Face("LeelaUIb.ttf")),
    ("Arial", Face("arialbd.ttf")),
)
_SHAPED_RANGES = (
    (0x0590, 0x08FF),  # Hebrew, Arabic, Syriac
    (0x0900, 0x0DFF),  # Devanagari to Sinhala
    (0x0E00, 0x109F),  # Thai, Lao, Tibetan, Myanmar
    (0x1780, 0x17FF),  # Khmer
    (0xA8E0, 0xA8FF),  # Devanagari extended
    (0xFB1D, 0xFEFC),  # Hebrew and Arabic presentation forms
)


class _FontTables:
    """The two things Pillow does not tell: which letters a font has, and how pairs are kerned.

    Pillow's basic layout reads only the old ``kern`` table, and most of today's fonts (among
    them Bahnschrift) keep their pairs in ``GPOS``.
    """

    def __init__(self, path: Path, index: int = 0) -> None:
        self._data = path.read_bytes()
        start = 0
        if self._data[:4] == b"ttcf":
            fonts = self._u32(8)
            start = self._u32(12 + 4 * min(index, fonts - 1))
        self._tables: dict[str, int] = {}
        for i in range(self._u16(start + 4)):
            at = start + 12 + 16 * i
            self._tables[self._data[at : at + 4].decode("latin-1")] = self._u32(at + 8)
        self.units_per_em = self._u16(self._tables["head"] + 18)
        self.glyphs = self._read_cmap()
        self._pair_tables = self._read_gpos()
        self._old_pairs = {} if self._pair_tables else self._read_kern()

    def _u16(self, at: int) -> int:
        return int(struct.unpack_from(">H", self._data, at)[0])

    def _s16(self, at: int) -> int:
        return int(struct.unpack_from(">h", self._data, at)[0])

    def _u32(self, at: int) -> int:
        return int(struct.unpack_from(">I", self._data, at)[0])

    def _read_cmap(self) -> dict[int, int]:
        base = self._tables["cmap"]
        found: dict[tuple[int, int], int] = {}
        for i in range(self._u16(base + 2)):
            at = base + 4 + 8 * i
            found[(self._u16(at), self._u16(at + 2))] = base + self._u32(at + 4)
        for key in ((3, 10), (0, 6), (0, 4), (3, 1), (0, 3), (3, 0)):
            if key in found:
                return self._read_cmap_table(found[key])
        return {}

    def _read_cmap_table(self, at: int) -> dict[int, int]:
        out: dict[int, int] = {}
        kind = self._u16(at)
        if kind == 12:
            for i in range(self._u32(at + 12)):
                first, last, glyph = struct.unpack_from(">III", self._data, at + 16 + 12 * i)
                out.update({c: glyph + c - first for c in range(first, last + 1)})
        elif kind == 4:
            n = self._u16(at + 6) // 2
            for i in range(n):
                last = self._u16(at + 14 + 2 * i)
                first = self._u16(at + 16 + 2 * n + 2 * i)
                delta = self._u16(at + 16 + 4 * n + 2 * i)
                offset_at = at + 16 + 6 * n + 2 * i
                offset = self._u16(offset_at)
                for code in range(first, min(last, 0xFFFE) + 1):
                    at_code = offset_at + offset + 2 * (code - first)
                    glyph = self._u16(at_code) if offset else code
                    if glyph:
                        out[code] = (glyph + delta) & 0xFFFF
        return {code: glyph for code, glyph in out.items() if glyph}

    def _read_kern(self) -> dict[tuple[int, int], int]:
        base = self._tables.get("kern")
        pairs: dict[tuple[int, int], int] = {}
        if base is None or self._u16(base) != 0:
            return pairs
        at = base + 4
        for _ in range(self._u16(base + 2)):
            length, coverage, n = self._u16(at + 2), self._u16(at + 4), self._u16(at + 6)
            if coverage >> 8 == 0 and coverage & 1:
                for i in range(n):
                    left, right, value = struct.unpack_from(">HHh", self._data, at + 14 + 6 * i)
                    pairs[(left, right)] = value
            at += length
        return pairs

    def _read_gpos(self) -> list[list[int]]:
        """Subtable offsets of every pair-adjustment lookup that the ``kern`` feature uses."""
        base = self._tables.get("GPOS")
        if base is None:
            return []
        scripts, features, lookups = (base + self._u16(base + at) for at in (4, 6, 8))
        by_tag = {}
        for i in range(self._u16(scripts)):
            at = scripts + 2 + 6 * i
            by_tag[self._data[at : at + 4]] = scripts + self._u16(at + 4)
        script = by_tag.get(b"latn", by_tag.get(b"DFLT"))
        if script is None or self._u16(script) == 0:
            return []
        language = script + self._u16(script)
        out: list[list[int]] = []
        for i in range(self._u16(language + 4)):
            at = features + 2 + 6 * self._u16(language + 6 + 2 * i)
            if self._data[at : at + 4] != b"kern":
                continue
            feature = features + self._u16(at + 4)
            for j in range(self._u16(feature + 2)):
                lookup = lookups + self._u16(lookups + 2 + 2 * self._u16(feature + 4 + 2 * j))
                kind = self._u16(lookup)
                subs = [
                    lookup + self._u16(lookup + 6 + 2 * k) for k in range(self._u16(lookup + 4))
                ]
                if kind == 9 and subs:  # an extension only says where the real table is
                    kind = self._u16(subs[0] + 2)
                    subs = [s + self._u32(s + 4) for s in subs]
                if kind == 2:
                    out.append(subs)
        return out

    def _covered(self, at: int, glyph: int) -> int | None:
        n = self._u16(at + 2)
        if self._u16(at) == 1:
            for i in range(n):
                if self._u16(at + 4 + 2 * i) == glyph:
                    return i
            return None
        for i in range(n):
            first, last, index = struct.unpack_from(">HHH", self._data, at + 4 + 6 * i)
            if first <= glyph <= last:
                return int(index + glyph - first)
        return None

    def _glyph_class(self, at: int, glyph: int) -> int:
        if self._u16(at) == 1:
            first, n = self._u16(at + 2), self._u16(at + 4)
            return self._u16(at + 6 + 2 * (glyph - first)) if first <= glyph < first + n else 0
        for i in range(self._u16(at + 2)):
            first, last, value = struct.unpack_from(">HHH", self._data, at + 4 + 6 * i)
            if first <= glyph <= last:
                return int(value)
        return 0

    def _pair_value(self, at: int, left: int, right: int) -> int | None:
        """Extra advance of ``left`` before ``right``; None when this table does not decide."""
        row = self._covered(at + self._u16(at + 2), left)
        if row is None:
            return None
        first, second = self._u16(at + 4), self._u16(at + 6)
        if not first & 4:
            return None
        advance_at = 2 * (first & 3).bit_count()
        size = 2 * (first.bit_count() + second.bit_count())
        if self._u16(at) == 1:
            pairs = at + self._u16(at + 10 + 2 * row)
            for i in range(self._u16(pairs)):
                record = pairs + 2 + i * (2 + size)
                if self._u16(record) == right:
                    return self._s16(record + 2 + advance_at)
            return None
        columns = self._u16(at + 14)
        cell = self._glyph_class(at + self._u16(at + 8), left) * columns + self._glyph_class(
            at + self._u16(at + 10), right
        )
        return self._s16(at + 16 + cell * size + advance_at)

    def kern(self, left: str, right: str) -> float:
        """Kerning between two letters as a share of the em."""
        a, b = self.glyphs.get(ord(left), 0), self.glyphs.get(ord(right), 0)
        if not a or not b:
            return 0.0
        if not self._pair_tables:
            return self._old_pairs.get((a, b), 0) / self.units_per_em
        total = 0
        for subtables in self._pair_tables:
            for at in subtables:
                value = self._pair_value(at, a, b)
                if value is not None:
                    total += value
                    break
        return total / self.units_per_em


@lru_cache(maxsize=64)
def _tables(file: str, index: int) -> _FontTables:
    return _FontTables(FONT_DIR / file, index)


@lru_cache(maxsize=256)
def _font(face: Face, size: int) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(
        str(FONT_DIR / face.file), size=size, index=face.index,
        layout_engine=ImageFont.Layout.BASIC,
    )
    if face.axes:
        with contextlib.suppress(OSError):  # a static build of the font keeps its only weight
            font.set_variation_by_axes(list(face.axes))
    return font


def _has(face: Face, text: str) -> bool:
    """Whether the font exists here and has a picture for every letter."""
    if not (FONT_DIR / face.file).exists():
        return False
    if any(unicodedata.category(ch) in {"Co", "Cn"} for ch in text):
        return False  # private-use codes mean something else in every font
    glyphs = _tables(face.file, face.index).glyphs
    return all(ord(ch) in glyphs for ch in text if not ch.isspace())


_EM = 1000  # letters are measured at this size, where whole-pixel advances are 0.1 % exact


@lru_cache(maxsize=4096)
def _letter(face: Face, ch: str) -> tuple[float, Box]:
    """Advance and ink box (y down, 0 = baseline) of a letter as shares of the em."""
    font = _font(face, _EM)
    # Not getbbox(): sideways that is the pen travel, not the ink, and lines would sit off centre.
    mask, (dx, dy) = font.getmask2(ch, mode="L", anchor="ls")
    x0, y0, x1, y1 = mask.getbbox() or (0, 0, 0, 0)
    ink = ((x0 + dx) / _EM, (y0 + dy) / _EM, (x1 + dx) / _EM, (y1 + dy) / _EM)
    return font.getlength(ch) / _EM, ink


@lru_cache(maxsize=4096)
def _kern(face: Face, left: str, right: str) -> float:
    return _tables(face.file, face.index).kern(left, right)


@lru_cache(maxsize=64)
def _cap_share(face: Face) -> float:
    """Height of a capital H as a share of the em."""
    return -_letter(face, "H")[1][1]


# --- text --------------------------------------------------------------------------------------

_PLACEHOLDER_NAME = str(BrandConfig.model_fields["creator_name"].default).casefold()
# Emoji and their joiners are decoration that no text font draws well; the words stay.
_EMOJI = re.compile(
    "(?:[\U0001f000-\U0001faff\u2600-\u27bf\u2b00-\u2bff][\ufe0e\ufe0f\u200d\u20e3]*)+"
)
_FILLERS = (
    "a an and are as at be but by for from has have i if in into is it its my of on or our so "
    "that the their this to was we were with you your ka ke ki ko hai mein se aur"
)
_WEAK_WORDS = frozenset(_FILLERS.split())


_RTL = re.compile("[\u0590-\u08ff\ufb1d-\ufefc]")


def _needs_shaping(text: str) -> bool:
    return any(lo <= ord(ch) <= hi for ch in text for lo, hi in _SHAPED_RANGES)


def _keeps(ch: str) -> bool:
    """Control and format characters go; codes no font can know stay, so that they are refused."""
    if ch in "\u200c\u200d":
        return True
    if ch in "\ufe0e\ufe0f\u20e3":  # left over from an emoji
        return False
    return ch.isprintable() or unicodedata.category(ch) in {"Co", "Cn"}


def _clean(text: str, upper: bool) -> str:
    """Typographer's punctuation, one space between words, no emoji; optionally capitals."""
    text = _EMOJI.sub(" ", unicodedata.normalize("NFC", text))
    text = "".join(" " if ch.isspace() else ch for ch in text if ch.isspace() or _keeps(ch))
    text = text.replace("...", "\u2026")
    text = re.sub(r"(?<=\w)'(?=\w)|(?<=\w)'(?!\w)|'(?=\d\ds?\b)", "\u2019", text)
    text = re.sub(r"(?<!\S)'", "\u2018", text)
    text = re.sub(r'(?<!\S)"', "\u201c", text).replace('"', "\u201d")
    text = re.sub(r"\s-{1,2}\s", " \u2013 ", text)
    # Joiners choose the letter shapes of Devanagari or Arabic and mean nothing elsewhere.
    words = [w if _needs_shaping(w) else re.sub("[\u200c\u200d]", "", w) for w in text.split()]
    text = " ".join(w for w in words if w)
    return text.upper() if upper else text


@dataclass(frozen=True)
class _Word:
    """A word ready to be set.  Sizes are in cap heights, so faces can be mixed on a line."""

    text: str
    face: Face | None  # None: drawn by libass, see _ShapedWord
    advance: float
    ink: Box
    letters: tuple[float, ...] = ()  # where each letter starts
    picture: ByteImage | None = None  # shaped words: the mask ...
    picture_cap: float = 0.0  # ... and its cap height in mask pixels
    space: float = 0.3


def _measure(text: str, face: Face, tracking: float) -> _Word:
    """Set one word: advances, kerning pairs and tracking (share of the em)."""
    em = 1.0 / _cap_share(face)
    x = 0.0
    starts: list[float] = []
    x0, y0, x1, y1 = math.inf, math.inf, -math.inf, -math.inf
    for i, ch in enumerate(text):
        if i:
            x += _kern(face, text[i - 1], ch) + tracking
        starts.append(x * em)
        advance, ink = _letter(face, ch)
        x0, y0 = min(x0, x + ink[0]), min(y0, ink[1])
        x1, y1 = max(x1, x + ink[2]), max(y1, ink[3])
        x += advance
    # Letter-spaced words need a wider gap, or the line reads as one long word.
    space = _letter(face, " ")[0] * 0.92 + (3.0 if tracking > 0 else 1.0) * tracking
    return _Word(
        text=text, face=face, advance=x * em, ink=(x0 * em, y0 * em, x1 * em, y1 * em),
        letters=tuple(starts), space=space * em,
    )


_SHAPED_CAP = 300  # cap height at which shaped words are drawn; larger than any title at STAGE
_SHAPED_FRAME = (6000, 1500)


def _shaped_font(text: str) -> str:
    for family, face in _SHAPED_FONTS:
        if _has(face, text.replace("\u200c", "").replace("\u200d", "")):
            return family
    raise UnsupportedTextError(f"No installed font can draw {text!a}")


def _shape_words(
    texts: Sequence[str], out_dir: Path, ffmpeg_bin: str, tracking: float = 0.0
) -> dict[str, _Word]:
    """Draw words whose letters join or reorder with libass (HarfBuzz), one word per frame.

    The first frame is a capital H in the same font: its foot is the baseline and its height the
    scale, so no guess about font metrics is needed.
    """
    wanted = list(dict.fromkeys(texts))
    if not wanted:
        return {}
    width, height = _SHAPED_FRAME
    base = height * 2 // 3
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\nWrapStyle: 2\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
    )
    out: dict[str, _Word] = {}
    by_family: dict[str, list[str]] = {}
    for text in wanted:
        by_family.setdefault(_shaped_font(text), []).append(text)
    for family, words in by_family.items():
        size = round(_SHAPED_CAP * 1.9)  # libass sizes by line height; close to the cap wanted
        style = (
            f"Style: D,{family},{size},&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,"
            "100,100,0,0,1,0,0,1,0,0,0,1\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )
        events = []
        for i, text in enumerate(["H", *words]):
            safe = text.replace("\\", "").replace("{", "").replace("}", "")
            clock = [f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}.00" for s in (i, i + 1)]
            events.append(
                f"Dialogue: 0,{clock[0]},{clock[1]},D,,0,0,0,,{{\\an1\\pos(200,{base})}}{safe}\n"
            )
        key = hashlib.sha1("".join(words).encode(), usedforsecurity=False).hexdigest()[:10]
        script = out_dir / f"_shape_{key}.ass"
        script.write_text(head + style + "".join(events), encoding="utf-8")
        try:
            run = subprocess.run(
                [
                    ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-threads", "2",
                    "-f", "lavfi", "-i",
                    f"color=black:s={width}x{height}:r=1:d={len(words) + 1},format=gray",
                    "-vf", f"ass='{escape_ffmpeg_filter_path(script)}'",
                    "-f", "rawvideo", "-pix_fmt", "gray", "-",
                ],
                capture_output=True, stdin=subprocess.DEVNULL, timeout=120, shell=False,
            )
        finally:
            script.unlink(missing_ok=True)
        if run.returncode != 0 or len(run.stdout) != width * height * (len(words) + 1):
            raise RuntimeError(f"libass could not draw text: {run.stderr.decode()[-300:]}")
        frames = np.frombuffer(run.stdout, np.uint8).reshape(-1, height, width)
        _, cap_top, _, foot = _ink_of(frames[0])
        cap = float(foot - cap_top)
        # The filter paints in video range, where full white is 235; coverage needs all of 0..255.
        black, white = float(frames[0].min()), float(frames[0].max())
        full = 255.0 / max(1.0, white - black)
        for text, picture in zip(words, frames[1:], strict=True):
            x0, y0, x1, y1 = _ink_of(picture)
            if x1 >= width - 2:
                raise UnsupportedTextError(f"The word {text!a} is too long to set")
            ink = (0.0, (y0 - foot) / cap, (x1 - x0) / cap, (y1 - foot) / cap)
            out[text] = _Word(
                text=text, face=None, advance=ink[2] + tracking, ink=ink,
                picture=_byte(picture[y0:y1, x0:x1].astype(np.float32) - black, full),
                picture_cap=cap, space=0.42,
            )
    return out


def _ink_of(picture: npt.NDArray[Any], floor: float = 24) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of everything brighter than ``floor``."""
    rows = np.flatnonzero(picture.max(axis=1) > floor)
    columns = np.flatnonzero(picture.max(axis=0) > floor)
    if not len(rows) or not len(columns):
        raise UnsupportedTextError("The text has nothing to draw")
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


class _Setter:
    """Turns words into measured words, choosing for each one a font that has its letters."""

    def __init__(self, out_dir: Path, ffmpeg_bin: str) -> None:
        self._out_dir = out_dir
        self._ffmpeg = ffmpeg_bin
        self._shaped: dict[str, _Word] = {}

    def prepare(self, texts: Iterable[str]) -> None:
        """Draw all joined-script words in one go (one FFmpeg call instead of one per word)."""
        new = [t for t in texts if _needs_shaping(t) and t not in self._shaped]
        self._shaped.update(_shape_words(new, self._out_dir, self._ffmpeg))

    def word(self, text: str, face: Face, tracking: float) -> _Word:
        if _needs_shaping(text):
            self.prepare([text])
            return self._shaped[text]
        for candidate in (face, *_FALLBACKS):
            if _has(candidate, text):
                return _measure(text, candidate, tracking)
        raise UnsupportedTextError(f"No installed font can draw {text!a}")


# --- layout ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Type:
    """How a piece of text is set."""

    face: Face
    cap: float  # wanted cap height ...
    cap_min: float  # ... and the smallest one before more lines are allowed
    tracking: float = 0.0  # share of the em at 100 px caps; larger type is set tighter
    lead: float = 0.17  # clear space between two lines, in cap heights
    lines: int = 3
    height: float = 520.0  # most the block may take of the picture


@dataclass(frozen=True)
class _Placed:
    """A word at its final place; x is the pen position, y the baseline."""

    word: _Word
    x: float
    y: float
    cap: float
    line: int

    @property
    def ink(self) -> Box:
        x0, y0, x1, y1 = self.word.ink
        return (
            self.x + x0 * self.cap, self.y + y0 * self.cap,
            self.x + x1 * self.cap, self.y + y1 * self.cap,
        )


@dataclass(frozen=True)
class _Block:
    """Placed words and the box around their ink."""

    words: tuple[_Placed, ...]
    cap: float

    @property
    def ink(self) -> Box:
        return _union(p.ink for p in self.words)

    def line_ink(self, line: int) -> Box:
        return _union(p.ink for p in self.words if p.line == line)

    @property
    def line_count(self) -> int:
        return max(p.line for p in self.words) + 1

    def moved(self, dx: float, dy: float) -> _Block:
        return replace(
            self, words=tuple(replace(p, x=p.x + dx, y=p.y + dy) for p in self.words)
        )


def _union(boxes: Iterable[Box]) -> Box:
    x0, y0, x1, y1 = zip(*boxes, strict=True)
    return min(x0), min(y0), max(x1), max(y1)


def _optical_tracking(kind: _Type, cap: float) -> float:
    """Small type needs air between the letters, large type must be pulled together."""
    return kind.tracking + 0.014 * math.log2(100.0 / max(20.0, cap))


def _breaks(count: int, lines: int) -> Iterable[tuple[tuple[int, int], ...]]:
    """Every way to split ``count`` words into ``lines`` runs."""
    for cuts in itertools.combinations(range(1, count), lines - 1):
        edges = (0, *cuts, count)
        yield tuple(itertools.pairwise(edges))


def _line_width(words: Sequence[_Word]) -> float:
    """Ink width of a line in cap heights."""
    pen = sum(w.advance + w.space for w in words[:-1])
    return pen + words[-1].ink[2] - words[0].ink[0]


def _choose_lines(
    words: Sequence[_Word], texts: Sequence[str], kind: _Type, width: float,
    fixed: Sequence[int] | None,
) -> tuple[tuple[tuple[int, int], ...], float]:
    """Line breaks and cap height: as large as possible, balanced, no line ending on "the"."""
    best: tuple[float, tuple[tuple[int, int], ...], float] | None = None
    if fixed:
        options: list[tuple[tuple[int, int], ...]] = [tuple(itertools.pairwise(fixed))]
    else:
        most = min(kind.lines, len(words))
        options = [o for n in range(1, most + 1) for o in _breaks(len(words), n)]
    for option in options:
        widths = [_line_width(words[a:b]) for a, b in option]
        tall = len(option) + (len(option) - 1) * kind.lead
        cap = min(kind.cap, width / max(widths), kind.height / tall)
        weak = sum(
            texts[b - 1].casefold() in _WEAK_WORDS or texts[b][0] in "\u2013-&+"
            for _, b in option[:-1]
        )
        ragged = 1.0 - min(widths) / max(widths)
        score = cap * (1.0 - 0.18 * ragged) * (1.0 - 0.14 * weak)
        score *= math.pow(0.83, len(option) - 1)  # a tall stack hides the picture
        if best is None or score > best[0]:
            best = (score, option, cap)
    if best is None:
        raise UnsupportedTextError("There is no text to set")
    return best[1], best[2]


def _set_block(text: str, kind: _Type, width: float, setter: _Setter) -> _Block:
    """Set ``text`` as a block that is at most ``width`` wide, top of the first capitals at 0.

    ``|`` forces a line break.  Lines are centred on their ink, not on their advances, and x = 0
    is the middle of the block.
    """
    parts = [p.split() for p in text.split("|") if p.strip()]
    texts = [w for part in parts for w in part]
    if not texts:
        raise UnsupportedTextError("There is no text to set")
    fixed = [0, *itertools.accumulate(len(p) for p in parts)] if len(parts) > 1 else None
    setter.prepare(texts)
    cap = kind.cap
    for _ in range(3):  # tracking depends on the size and the size on the width
        words = [setter.word(t, kind.face, _optical_tracking(kind, cap)) for t in texts]
        lines, fitted = _choose_lines(words, texts, kind, width, fixed)
        if fitted < kind.cap_min and not fixed and kind.lines < 4:
            lines, fitted = _choose_lines(words, texts, replace(kind, lines=4), width, None)
        cap = fitted
    cap = float(max(8, math.floor(cap)))  # whole pixels: crisp top and foot
    placed: list[_Placed] = []
    foot = 0.0
    previous_bottom = 0.0
    for n, (a, b) in enumerate(lines):
        row = words[a:b]
        top = max(1.0, *(-w.ink[1] for w in row)) * cap
        if n == 0:
            foot = cap
        else:
            # Capitals sit one lead apart; marks and tails push the lines further apart.
            clear = previous_bottom + 0.6 * kind.lead * cap + top
            foot = float(round(max(foot + cap * (1.0 + kind.lead), clear)))
        previous_bottom = foot + max(0.0, *(w.ink[3] for w in row)) * cap
        # Right-to-left scripts are read from the right, so their words are placed backwards.
        order = range(b - a)[::-1] if any(_RTL.search(t) for t in texts[a:b]) else range(b - a)
        shown = [row[i] for i in order]
        pen = -shown[0].ink[0] * cap - _line_width(shown) * cap / 2.0
        at: dict[int, _Placed] = {}
        for i, word in zip(order, shown, strict=True):
            at[i] = _Placed(word, pen, foot, cap, n)
            pen += (word.advance + word.space) * cap
        placed += [at[i] for i in range(b - a)]
    block = _Block(tuple(placed), cap)
    tall = block.ink[3] - block.ink[1]
    if tall > 1.05 * kind.height:  # marks above and below the letters made it taller than planned
        smaller = replace(kind, cap=cap * kind.height / tall, cap_min=0.0)
        return _set_block(text, smaller, width, setter)
    return block


def _room(anchor_x: float, bottom: float, platforms: list[PlatformTarget]) -> float:
    """Widest block that stays centred on the anchor and clear of the platform's buttons."""
    bounds = get_effective_safe_bounds(platforms)
    right = bounds.right_rail_x if bottom > bounds.right_rail_y else bounds.max_x
    centre = anchor_x * CANVAS_WIDTH
    if abs(anchor_x - 0.5) > 0.06:  # placed to one side on purpose: it may use the whole width
        return float(right - bounds.min_x)
    return 2.0 * min(centre - bounds.min_x, right - centre) - 2.0


# --- sprites -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Sprite:
    """A coverage mask at STAGE scale and the place of its top left corner in the picture."""

    mask: ByteImage
    x: float
    y: float

    @property
    def box(self) -> Box:
        h, w = self.mask.shape
        return self.x, self.y, self.x + w / STAGE, self.y + h / STAGE

    @property
    def centre(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def _draw_word(placed: _Placed, only: int | None = None) -> _Sprite:
    """Draw a placed word (or one letter of it) as a mask on the picture's half-pixel grid."""
    x0, y0, x1, y1 = placed.ink
    left, top = math.floor(x0) - 2, math.floor(y0) - 2
    width, height = math.ceil(x1) + 2 - left, math.ceil(y1) + 2 - top
    word = placed.word
    if word.picture is not None:
        scale = placed.cap * STAGE / word.picture_cap
        size = (
            max(1, round(word.picture.shape[1] * scale)),
            max(1, round(word.picture.shape[0] * scale)),
        )
        small = cv2.resize(word.picture, size, interpolation=cv2.INTER_AREA)
        mask = np.zeros((height * STAGE, width * STAGE), np.uint8)
        at_x, at_y = round((x0 - left) * STAGE), round((y0 - top) * STAGE)
        part = small[: mask.shape[0] - at_y, : mask.shape[1] - at_x]
        mask[at_y : at_y + part.shape[0], at_x : at_x + part.shape[1]] = part
        return _Sprite(mask, left, top)
    assert word.face is not None
    font = _font(word.face, round(placed.cap / _cap_share(word.face) * RASTER))
    canvas = Image.new("L", (width * RASTER, height * RASTER))
    draw = ImageDraw.Draw(canvas)
    foot = (placed.y - top) * RASTER
    for i, (ch, at) in enumerate(zip(word.text, word.letters, strict=True)):
        if only is None or i == only:
            pen = (placed.x + at * placed.cap - left) * RASTER
            draw.text((pen, foot), ch, font=font, fill=255, anchor="ls")
    drawn: ByteImage = np.asarray(canvas, np.uint8)
    size = (width * STAGE, height * STAGE)
    mask = np.asarray(cv2.resize(drawn, size, interpolation=cv2.INTER_AREA), np.uint8)
    if only is None:
        return _Sprite(mask, left, top)
    ink = _ink_of(mask, 0) if mask.any() else (0, 0, 2, 2)
    cut = [v // STAGE * STAGE for v in ink[:2]] + [-(-v // STAGE) * STAGE for v in ink[2:]]
    part = mask[cut[1] : cut[3], cut[0] : cut[2]].copy()
    return _Sprite(part, left + cut[0] / STAGE, top + cut[1] / STAGE)


def _solid(box: Box) -> _Sprite:
    """A plain rectangle on whole pixels."""
    x0, y0, x1, y1 = (round(v) for v in box)
    shape = (max(1, y1 - y0) * STAGE, max(1, x1 - x0) * STAGE)
    return _Sprite(np.full(shape, 255, np.uint8), x0, y0)


def _outline(sprite: _Sprite, width: float) -> _Sprite:
    """The inner rim of a mask, so an outlined word is exactly as large as the filled one."""
    up = cv2.resize(sprite.mask, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(up, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inside = cv2.distanceTransform((padded > 127).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    core = np.clip(inside - width * STAGE * 2 + 0.5, 0.0, 1.0)
    h, w = sprite.mask.shape
    core = cv2.resize(core, (w, h), interpolation=cv2.INTER_AREA)
    rim = sprite.mask.astype(np.float32) * (1.0 - core)
    return replace(sprite, mask=np.asarray(np.rint(rim), np.uint8))


# --- motion ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Pose:
    """Where and how a sprite shows at one moment.  ``clip`` is a window in picture pixels."""

    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    alpha: float = 1.0
    accent: float = 0.0  # share of the accent colour
    clip: Box | None = None


@dataclass(frozen=True)
class _View:
    """Movement of the whole piece: a scale about ``centre`` and an offset."""

    centre: tuple[float, float] = (0.0, 0.0)
    scale: float = 1.0
    dx: float = 0.0
    dy: float = 0.0


@dataclass(frozen=True)
class _Actor:
    """A sprite and its performance; ``pose`` returns None while it is not on stage."""

    sprite: _Sprite
    pose: Callable[[float], _Pose | None]
    pivot: tuple[float, float] | None = None


@dataclass(frozen=True)
class _Scene:
    """Everything needed to draw a clip."""

    actors: tuple[_Actor, ...]
    view: Callable[[float], _View]
    settled_at: float  # a moment at which everything stands at its final place


@dataclass(frozen=True)
class _Clock:
    """Length of the clip and the moments (seconds from its start) it reacts to."""

    frames: int
    fps: float
    hits: tuple[float, ...] = ()

    @property
    def sec(self) -> float:
        return self.frames / self.fps

    def snap(self, t: float) -> float:
        """Nearest frame start, so a landing is seen on the frame of the beat."""
        return round(t * self.fps) / self.fps


def _unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def _ease_out(u: float) -> float:
    """Fast start, long soft landing (exponential, exact at both ends)."""
    u = _unit(u)
    return (1.0 - math.pow(2.0, -9.0 * u)) / (1.0 - math.pow(2.0, -9.0))


def _ease_in(u: float) -> float:
    return _unit(u) ** 3


def _ease_both(u: float) -> float:
    u = _unit(u)
    return 4.0 * u * u * u if u < 0.5 else 1.0 - 4.0 * (1.0 - u) ** 3


def _decay(since: float, tau: float) -> float:
    """1 at the hit, falling exponentially and exactly 0 after six ``tau``: truly at rest."""
    end = math.exp(-6.0)
    return max(0.0, (math.exp(-max(0.0, since) / tau) - end) / (1.0 - end))


def _still_view(_t: float) -> _View:
    return _View()


_Affine = tuple[float, float, float]  # scale, x offset, y offset: picture = scale * p + offset


def _place(actor: _Actor, pose: _Pose, view: _View) -> _Affine:
    px, py = actor.pivot or actor.sprite.centre
    cx, cy = view.centre
    scale = pose.scale * view.scale
    x = view.scale * (px * (1.0 - pose.scale) + pose.dx - cx) + cx + view.dx
    y = view.scale * (py * (1.0 - pose.scale) + pose.dy - cy) + cy + view.dy
    return scale, x, y


def _seen(box: Box, place: _Affine, clip: Box | None, view: _View) -> Box | None:
    """The part of the picture a sprite covers, or None when its window hides all of it."""
    s, tx, ty = place
    x0, y0, x1, y1 = box[0] * s + tx, box[1] * s + ty, box[2] * s + tx, box[3] * s + ty
    if clip is not None:
        c0, c1, c2, c3 = _clip_on_picture(clip, view)
        x0, y0, x1, y1 = max(x0, c0), max(y0, c1), min(x1, c2), min(y1, c3)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _clip_on_picture(clip: Box, view: _View) -> Box:
    (cx, cy), s = view.centre, view.scale
    return (
        (clip[0] - cx) * s + cx + view.dx, (clip[1] - cy) * s + cy + view.dy,
        (clip[2] - cx) * s + cx + view.dx, (clip[3] - cy) * s + cy + view.dy,
    )


def _window(first: float, last: float, start: int, count: int) -> FloatImage:
    """Coverage of ``count`` pixels from ``start`` by the interval first..last."""
    edges = np.arange(start, start + count + 1, dtype=np.float32)
    inside = np.minimum(edges[1:], last) - np.maximum(edges[:-1], first)
    return np.asarray(np.clip(inside, 0.0, 1.0), np.float32)


class _Stage:
    """Adds up the coverage of the text colour and of the accent colour at STAGE scale."""

    def __init__(self, x: int, y: int, width: int, height: int) -> None:
        self.x, self.y, self.width, self.height = x, y, width, height
        shape = (height * STAGE, width * STAGE)
        self._layers = [np.zeros(shape, np.float32), np.zeros(shape, np.float32)]
        self._used = [False, False]

    def clear(self) -> None:
        for layer, used in zip(self._layers, self._used, strict=True):
            if used:
                layer.fill(0.0)
        self._used = [False, False]

    def draw(self, sprite: _Sprite, place: _Affine, pose: _Pose, view: _View, share: float) -> None:
        seen = _seen(sprite.box, place, pose.clip, view)
        amount = _unit(pose.alpha) * share
        if seen is None or amount <= 0.0:
            return
        rows, columns = self._layers[0].shape
        x0 = max(0, math.floor((seen[0] - self.x) * STAGE) - 1)
        y0 = max(0, math.floor((seen[1] - self.y) * STAGE) - 1)
        x1 = min(columns, math.ceil((seen[2] - self.x) * STAGE) + 1)
        y1 = min(rows, math.ceil((seen[3] - self.y) * STAGE) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        s, tx, ty = place
        left = (s * sprite.x + tx - self.x) * STAGE - x0
        top = (s * sprite.y + ty - self.y) * STAGE - y0
        drawn = self._sample(sprite.mask, s, left, top, x1 - x0, y1 - y0)
        if pose.clip is not None:
            clip = _clip_on_picture(pose.clip, view)
            across = _window(
                (clip[0] - self.x) * STAGE, (clip[2] - self.x) * STAGE, x0, x1 - x0
            )
            down = _window((clip[1] - self.y) * STAGE, (clip[3] - self.y) * STAGE, y0, y1 - y0)
            drawn *= across[None, :]
            drawn *= down[:, None]
        for layer, part in ((0, 1.0 - _unit(pose.accent)), (1, _unit(pose.accent))):
            if part > 0.0:
                self._used[layer] = True
                target = self._layers[layer][y0:y1, x0:x1]
                cv2.addWeighted(target, 1.0, drawn, amount * part / 255.0, 0.0, dst=target)

    @staticmethod
    def _sample(
        mask: ByteImage, scale: float, left: float, top: float, width: int, height: int
    ) -> FloatImage:
        """The mask moved to (left, top); untouched when it only moves by whole pixels."""
        whole = abs(left - round(left)) < 0.02 and abs(top - round(top)) < 0.02
        if abs(scale - 1.0) < 1e-6 and whole:
            out = np.zeros((height, width), np.float32)
            at_x, at_y = round(left), round(top)
            sx, sy = max(0, -at_x), max(0, -at_y)
            dx, dy = max(0, at_x), max(0, at_y)
            w = min(width - dx, mask.shape[1] - sx)
            h = min(height - dy, mask.shape[0] - sy)
            if w > 0 and h > 0:
                out[dy : dy + h, dx : dx + w] = mask[sy : sy + h, sx : sx + w]
            return out
        half = 0.5 * scale - 0.5  # masks and stage both count from pixel edges, OpenCV from centres
        move = np.array([[scale, 0.0, left + half], [0.0, scale, top + half]], np.float64)
        moved = cv2.warpAffine(mask, move, (width, height), flags=cv2.INTER_LINEAR)
        return np.asarray(moved, np.float32)

    def coverage(self) -> tuple[FloatImage, FloatImage]:
        """Coverage (0..1) of the text and accent colours at the final size."""
        size = (self.width, self.height)
        text, accent = (
            np.asarray(cv2.resize(layer, size, interpolation=cv2.INTER_AREA), np.float32)
            if used
            else np.zeros((self.height, self.width), np.float32)
            for layer, used in zip(self._layers, self._used, strict=True)
        )
        total = cv2.add(text, accent)
        if cv2.minMaxLoc(total)[1] > 1.0:  # neighbouring letters may share an edge pixel
            np.maximum(total, 1.0, out=total)
            text, accent = text / total, accent / total
        return text, accent


# --- colour ------------------------------------------------------------------------------------

_WHITE: Rgb = (255, 255, 255)
_INK: Rgb = (17, 20, 24)


@dataclass(frozen=True)
class _Paint:
    """Colours of a piece of type and how much shadow it needs on this background."""

    text: Rgb
    accent: Rgb
    shade: Rgb = (0, 0, 0)
    contact: float = 0.42  # dark rim right at the letters
    ambient: float = 0.34  # wide soft shadow
    rim: float = 1.7  # how far the dark rim reaches before it fades
    knock: float = 1.0  # >1 keeps the shadow out from under see-through letters


def _parse_hex(value: str) -> Rgb:
    raw = value.lstrip("#")
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def _luma(rgb: Rgb) -> float:
    return (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255.0


def choose_text_color(background_luma: float | None, preferred: str = "#FFFFFF") -> Rgb:
    """Text colour for a background brightness of 0..1 (None = unknown).

    White with a soft shadow reads on almost any footage, so it stays until the background is
    close to white (snow, a white wall, blown-out sky); then dark ink takes over.  A brand colour
    is kept when it is light enough to stand on footage.
    """
    if background_luma is not None and background_luma > 0.80:
        return _INK
    wanted = _parse_hex(preferred)
    return wanted if _luma(wanted) >= 0.62 else _WHITE


def measure_background_luma(frame: npt.NDArray[Any], ink_box: tuple[int, int, int, int]) -> float:
    """Brightness 0..1 behind a box of a BGR (or grey) picture of any 9:16 size.

    The brighter part of the area counts, because that is where white type gets lost.
    """
    h, w = frame.shape[:2]
    x, y, bw, bh = ink_box
    cut = frame[
        max(0, y * h // CANVAS_HEIGHT) : max(1, (y + bh) * h // CANVAS_HEIGHT),
        max(0, x * w // CANVAS_WIDTH) : max(1, (x + bw) * w // CANVAS_WIDTH),
    ]
    if cut.size == 0:
        return 0.5
    grey = cut if cut.ndim == 2 else cut[..., :3] @ np.array([0.0722, 0.7152, 0.2126])
    return float((np.mean(grey) + np.percentile(grey, 75)) / 2.0 / 255.0)


def _paint(brand: BrandConfig, luma: float | None) -> _Paint:
    text = choose_text_color(luma, brand.primary_color)
    accent = _parse_hex(brand.accent_color)
    if text == _INK:
        return _Paint(text, accent, shade=_WHITE, contact=0.30, ambient=0.35)
    need = _unit(((0.5 if luma is None else luma) - 0.25) / 0.5)  # darker footage needs less
    return _Paint(text, accent, contact=0.26 + 0.24 * need, ambient=0.20 + 0.22 * need)


def _caption_paint(brand: BrandConfig, luma: float | None) -> _Paint:
    """Small type over anything that may come by: a firmer rim, close to a thin outline."""
    base = _paint(brand, luma)
    return replace(
        base, contact=min(0.8, base.contact + 0.30), ambient=base.ambient + 0.10, rim=2.6
    )


SHADOW_REACH = 64  # pixels around the letters that the shadow may use


def _shadow(coverage: FloatImage, paint: _Paint, cap: float) -> FloatImage:
    """Soft rim at the letters plus a wide shadow a little below them."""
    size = max(0.6, min(1.5, cap / 100.0))
    h, w = coverage.shape
    half = cv2.resize(coverage, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    rim = cv2.GaussianBlur(half, (0, 0), 2.6 * size / 2.0)
    rim = np.minimum(cv2.resize(rim, (w, h), interpolation=cv2.INTER_LINEAR) * paint.rim, 1.0)
    small = cv2.resize(half, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    wide = cv2.GaussianBlur(small, (0, 0), 13.0 * size / 4.0)
    drop = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 7.0 * size / 4.0]])
    wide = cv2.warpAffine(wide, drop, (wide.shape[1], wide.shape[0]))
    wide = cv2.resize(wide, (w, h), interpolation=cv2.INTER_LINEAR)
    # 1 - (1 - rim) * (1 - wide), and nothing at all where it would be less than one step
    out = rim * paint.contact + wide * paint.ambient
    out -= (paint.contact * paint.ambient) * rim * wide
    return np.asarray(cv2.threshold(out, 1.0 / 255.0, 0.0, cv2.THRESH_TOZERO)[1], np.float32)


def _yuv(rgb: Rgb) -> tuple[float, float, float]:
    """BT.709 limited-range values of a colour, not rounded."""
    r, g, b = (c / 255.0 for c in rgb)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return 16.0 + 219.0 * y, 128.0 + 224.0 * (b - y) / 1.8556, 128.0 + 224.0 * (r - y) / 1.5748


def _under(letters: FloatImage, shadow: FloatImage, paint: _Paint) -> FloatImage:
    """What the shadow adds where the letters leave room for it."""
    return np.asarray(shadow * (1.0 - np.minimum(letters * paint.knock, 1.0)), np.float32)


def _byte(plane: npt.NDArray[Any], scale: float = 1.0) -> ByteImage:
    """Rounded and clipped to 0..255."""
    return np.asarray(cv2.convertScaleAbs(plane, alpha=scale), np.uint8)


def _to_yuva(text: FloatImage, accent: FloatImage, shadow: FloatImage, paint: _Paint) -> bytes:
    """One yuva420p frame with straight alpha.

    Chroma is averaged over 2x2 pixels weighted by coverage.  A plain average would pull in the
    colour of fully transparent pixels, which is what makes fringes.
    """
    under = _under(text + accent, shadow, paint)
    alpha = np.asarray(text + accent + under, np.float32)
    small = (alpha.shape[1] // 2, alpha.shape[0] // 2)
    layers = [
        (cover, _yuv(colour))
        for cover, colour in ((text, paint.text), (accent, paint.accent), (under, paint.shade))
    ]
    planes: list[ByteImage] = []
    for channel, neutral in enumerate((0.0, 128.0, 128.0)):
        weight = cv2.resize(alpha, small, interpolation=cv2.INTER_AREA) if channel else alpha
        mixed = np.zeros(weight.shape, np.float32)
        for cover, colour in layers:
            tint = colour[channel] - neutral
            if abs(tint) > 1e-6:  # white, black and grey have no chroma to mix
                part = cv2.resize(cover, small, interpolation=cv2.INTER_AREA) if channel else cover
                cv2.scaleAdd(part, tint, mixed, dst=mixed)
        value = cv2.divide(mixed, np.maximum(weight, 1e-4)) + neutral
        if channel == 0:
            np.maximum(value, 16.0, out=value)
        planes.append(_byte(value))
    planes.append(_byte(alpha, 255.0))
    return b"".join(p.tobytes() for p in planes)


def _to_rgba(
    text: FloatImage, accent: FloatImage, shadow: FloatImage, paint: _Paint
) -> Image.Image:
    """The same frame as an RGBA picture for previews and quality checks."""
    under = _under(text + accent, shadow, paint)
    alpha = text + accent + under
    mixed = sum(
        cover[..., None] * np.array(colour, np.float32)
        for cover, colour in ((text, paint.text), (accent, paint.accent), (under, paint.shade))
    )
    rgb = np.where(alpha[..., None] > 1e-4, mixed / np.maximum(alpha, 1e-4)[..., None], 0.0)
    return Image.fromarray(np.dstack([_byte(rgb), _byte(alpha, 255.0)]))


# --- drawing a scene ---------------------------------------------------------------------------

SHUTTER = 0.5  # share of the frame time the picture is "exposed" (a 180 degree shutter)
_BLUR_STEP = 2.0  # sub-frames are at most this many pixels apart ...
_MOST_SAMPLES = 24  # ... up to this many


def _corners(box: Box, place: _Affine) -> tuple[float, float, float, float]:
    s, tx, ty = place
    return box[0] * s + tx, box[1] * s + ty, box[2] * s + tx, box[3] * s + ty


def _travel(scene: _Scene, t0: float, t1: float) -> float:
    """Longest way any visible edge moves between two moments, in pixels."""
    far = 0.0
    views = scene.view(t0), scene.view(t1)
    for actor in scene.actors:
        poses = actor.pose(t0), actor.pose(t1)
        if poses[0] is None or poses[1] is None:
            continue
        a, b = (
            _corners(actor.sprite.box, _place(actor, p, v))
            for p, v in zip(poses, views, strict=True)
            if p is not None
        )
        far = max(far, *(abs(p - q) for p, q in zip(a, b, strict=True)))
        if poses[0].clip is not None and poses[1].clip is not None:
            far = max(
                far, *(abs(p - q) for p, q in zip(poses[0].clip, poses[1].clip, strict=True))
            )
    return far


def _exposure_times(scene: _Scene, frame: int, fps: float) -> list[float]:
    """Moments to average for one frame: one at rest, many in a fast move."""
    middle = (frame + 0.5) / fps
    half = SHUTTER / fps / 2.0
    count = math.ceil(_travel(scene, middle - half, middle + half) / _BLUR_STEP)
    count = min(_MOST_SAMPLES, max(1, count))
    if count == 1:
        return [middle]
    return [middle - half + 2.0 * half * (i + 0.5) / count for i in range(count)]


def _scene_box(scene: _Scene, clock: _Clock) -> tuple[int, int, int, int]:
    """Even-sized area of the picture that the whole performance needs, shadow included."""
    boxes: list[Box] = []
    for frame in range(clock.frames):
        for t in (frame / clock.fps, (frame + 0.5) / clock.fps, (frame + 1) / clock.fps):
            view = scene.view(t)
            for actor in scene.actors:
                pose = actor.pose(t)
                if pose is None or pose.alpha <= 0.0:
                    continue
                box = _seen(actor.sprite.box, _place(actor, pose, view), pose.clip, view)
                if box is not None:
                    boxes.append(box)
    if not boxes:
        raise UnsupportedTextError("The animation never shows anything")
    x0, y0, x1, y1 = _union(boxes)
    left = max(0, math.floor(x0 - SHADOW_REACH) // 2 * 2)
    top = max(0, math.floor(y0 - SHADOW_REACH) // 2 * 2)
    right = min(CANVAS_WIDTH, -(-math.ceil(x1 + SHADOW_REACH) // 2) * 2)
    bottom = min(CANVAS_HEIGHT, -(-math.ceil(y1 + SHADOW_REACH) // 2) * 2)
    return left, top, right - left, bottom - top


def _draw_at(stage: _Stage, scene: _Scene, times: Sequence[float]) -> bool:
    """Draw the average of several moments; False when nothing is visible."""
    stage.clear()
    seen = False
    for t in times:
        view = scene.view(t)
        for actor in scene.actors:
            pose = actor.pose(t)
            if pose is not None and pose.alpha > 0.0:
                stage.draw(actor.sprite, _place(actor, pose, view), pose, view, 1.0 / len(times))
                seen = True
    return seen


def _signature(scene: _Scene, times: Sequence[float]) -> tuple[object, ...]:
    """Two frames with the same signature look the same, so the second needs no drawing."""
    return tuple(
        (scene.view(t), *(actor.pose(t) for actor in scene.actors)) for t in times
    )


def _write_clip(
    scene: _Scene, clock: _Clock, paint: _Paint, cap: float, path: Path, ffmpeg_bin: str
) -> _Stage:
    """Draw every frame and store them; returns the stage for the still."""
    x, y, width, height = _scene_box(scene, clock)
    stage = _Stage(x, y, width, height)
    rate = _rate(clock.fps)
    draft = path.with_suffix(".tmp.mkv")
    colour = ["-colorspace", "bt709", "-color_range", "tv"]
    command = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuva420p", *colour,
        "-s", f"{width}x{height}", "-r", str(rate), "-i", "-",
        "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "4", "-threads", "2",
        "-pix_fmt", "yuva420p", *colour, "-color_primaries", "bt709", "-color_trc", "bt709",
        "-f", "matroska", str(draft),
    ]
    blank = _to_yuva(*(np.zeros((height, width), np.float32),) * 3, paint)
    last_key: tuple[object, ...] | None = None
    last = blank
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL
    ) as writer:
        assert writer.stdin is not None and writer.stderr is not None
        try:
            for frame in range(clock.frames):
                times = _exposure_times(scene, frame, clock.fps)
                key = _signature(scene, times)
                if key != last_key:
                    last = blank
                    if _draw_at(stage, scene, times):
                        text, accent = stage.coverage()
                        last = _to_yuva(text, accent, _shadow(text + accent, paint, cap), paint)
                    last_key = key
                writer.stdin.write(last)
            writer.stdin.close()
        except OSError:  # the writer died; its own message says why
            pass
        message = writer.stderr.read().decode(errors="replace")
        code = writer.wait()
    if code != 0 or not draft.exists():
        draft.unlink(missing_ok=True)
        raise RuntimeError(f"Animated type could not be written: {message[-400:]}")
    draft.replace(path)
    return stage


def _save_still(
    stage: _Stage, scene: _Scene, paint: _Paint, cap: float,
    ink: tuple[int, int, int, int], path: Path,
) -> None:
    """The settled frame, cut to the ink box."""
    _draw_at(stage, scene, [scene.settled_at])
    text, accent = stage.coverage()
    picture = _to_rgba(text, accent, _shadow(text + accent, paint, cap), paint)
    x, y, w, h = ink
    left, top = x - stage.x, y - stage.y
    picture.crop((left, top, left + w, top + h)).save(path, format="PNG")


def _rate(fps: float) -> Fraction:
    """Frame rate as FFmpeg writes it (29.97 becomes 30000/1001)."""
    if abs(fps - round(fps)) < 1e-6:
        return Fraction(round(fps))
    ntsc = Fraction(round(fps * 1.001) * 1000, 1001)
    return ntsc if abs(float(ntsc) - fps) < 1e-3 else Fraction(fps).limit_denominator(1001)


def _whole_box(box: Box) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])
    return x0, y0, x1 - x0, y1 - y0


def _file_stem(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("._") or "type"


# --- title performances ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Card:
    """A title that is set and placed: main lines, optional small line, and the ink box."""

    title: _Block
    sub: _Block | None
    ink: tuple[int, int, int, int]

    @property
    def centre(self) -> tuple[float, float]:
        x, y, w, h = self.ink
        return x + w / 2.0, y + h / 2.0


def _exit_at(clock: _Clock, length: float) -> float:
    return clock.sec - min(length, clock.sec * 0.3)


def _drift(card: _Card, until: float, amount: float = 0.010) -> Callable[[float], _View]:
    """A slow push of about one percent that ends at the final size: alive, but at rest."""

    def view(t: float) -> _View:
        return _View(card.centre, 1.0 - amount * (1.0 - _unit(t / max(until, 0.1))))

    return view


def _word_sprites(block: _Block) -> list[tuple[_Placed, _Sprite]]:
    return [(p, _draw_word(p)) for p in block.words]


def _fade_actors(
    block: _Block | None, start: float, leave: float, sec: float, rise: float = 12.0
) -> list[_Actor]:
    """Quiet entrance of secondary text: a short rise with a fade, and a fade at the end."""
    if block is None:
        return []

    def pose(t: float) -> _Pose | None:
        into = (t - start) / 0.27
        out = (t - leave) / max(0.05, sec - leave)
        if into <= 0.0 or out >= 1.0:
            return None
        return _Pose(
            dy=rise * (1.0 - _ease_out(into)), alpha=_unit(into * 1.4) * (1.0 - _unit(out))
        )

    return [_Actor(sprite, pose) for _, sprite in _word_sprites(block)]


def _perform_rise(card: _Card, clock: _Clock) -> _Scene:
    """Lines come up from behind an edge one after the other, and leave the same way."""
    pace = min(1.0, clock.sec / 1.2)
    into, step, out = 0.36 * pace, 0.08 * pace, 0.17
    leave = _exit_at(clock, out + 0.03 * (card.title.line_count - 1))
    margin = 0.06 * card.title.cap
    actors: list[_Actor] = []
    for placed, sprite in _word_sprites(card.title):
        x0, y0, x1, y1 = card.title.line_ink(placed.line)
        window = (x0 - 40.0, y0 - margin, x1 + 40.0, y1 + margin)
        travel = window[3] - window[1]

        def pose(
            t: float, line: int = placed.line, window: Box = window, travel: float = travel
        ) -> _Pose | None:
            enter = (t - step * line) / into
            gone = (t - leave - 0.03 * line) / out
            if enter <= 0.0 or gone >= 1.0:
                return None
            return _Pose(dy=travel * (1.0 - _ease_out(enter) - _ease_in(gone)), clip=window)

        actors.append(_Actor(sprite, pose))
    settled = into + step * (card.title.line_count - 1)
    actors += _fade_actors(card.sub, settled * 0.6, leave, clock.sec)
    return _Scene(tuple(actors), _drift(card, leave), min(settled + 0.3, leave))


def _perform_slam(card: _Card, clock: _Clock) -> _Scene:
    """Falls towards the picture, hits it on the beat, gives a little and stands."""
    land = clock.hits[0]
    x, y, w, h = card.ink
    cx, cy = card.centre
    # The largest start at which the letters are still inside the picture.
    fits = min(
        cx / (cx - x), (CANVAS_WIDTH - cx) / (x + w - cx),
        cy / (cy - y), (CANVAS_HEIGHT - cy) / (y + h - cy),
    )
    start = max(1.12, min(1.62, fits))
    out = 0.11
    leave = _exit_at(clock, out)

    def view(t: float) -> _View:
        if t < land:
            fall = _unit(t / land)
            return _View((cx, cy), 1.0 + (start - 1.0) * (1.0 - fall**2.2))
        since = t - land
        give = 0.095 * math.sin(math.tau * since / 0.30) * _decay(since, 0.065)
        jolt = _decay(since, 0.055)
        scale = 1.0 - give
        for hit in clock.hits[1:]:
            if t >= hit:
                scale += 0.028 * _decay(t - hit, 0.07)
        gone = _ease_in((t - leave) / out)
        return _View(
            (cx, cy), scale + 0.16 * gone,
            dx=1.4 * jolt * math.sin(since * 95.0), dy=2.4 * jolt * math.cos(since * 80.0),
        )

    def pose(t: float) -> _Pose | None:
        gone = (t - leave) / out
        if gone >= 1.0:
            return None
        return _Pose(alpha=_unit(0.25 + 1.6 * t / land) * (1.0 - _unit(gone)))

    actors = [_Actor(sprite, pose) for _, sprite in _word_sprites(card.title)]
    actors += _fade_actors(card.sub, land + 0.14, leave, clock.sec)
    return _Scene(tuple(actors), view, min(land + 0.5, leave))


def _perform_track_in(card: _Card, clock: _Clock) -> _Scene:
    """Wide-set letters close up to their final spacing while they appear."""
    pace = min(1.0, clock.sec / 1.4)
    into, out = 0.62 * pace, 0.17
    leave = _exit_at(clock, out)
    cx = card.centre[0]
    half = max(cx - card.ink[0], card.ink[0] + card.ink[2] - cx)
    spread = max(0.05, min(0.34, (min(cx, CANVAS_WIDTH - cx) - 6.0) / half - 1.0))
    actors: list[_Actor] = []
    for placed in card.title.words:
        letters = range(len(placed.word.text)) if placed.word.face is not None else [None]
        for index in letters:
            sprite = _draw_word(placed, index)
            away = sprite.centre[0] - cx

            def pose(t: float, away: float = away) -> _Pose | None:
                gone = (t - leave) / out
                if t <= 0.0 or gone >= 1.0:
                    return None
                wide = spread * (1.0 - _ease_out(t / into)) + 0.05 * _ease_in(gone)
                return _Pose(dx=away * wide, alpha=_unit(t / 0.18) * (1.0 - _unit(gone)))

            actors.append(_Actor(sprite, pose))
    actors += _fade_actors(card.sub, into * 0.55, leave, clock.sec, rise=0.0)
    return _Scene(tuple(actors), _drift(card, leave), min(into + 0.3, leave))


def _perform_wipe(card: _Card, clock: _Clock) -> _Scene:
    """A block of the accent colour crosses each line and leaves the words behind it."""
    pace = min(1.0, clock.sec / 1.2)
    grow, lag, step, out = 0.20 * pace, 0.13 * pace, 0.07 * pace, 0.12
    leave = _exit_at(clock, out + 0.06 + 0.03 * (card.title.line_count - 1))
    pad_x, pad_y = 0.10 * card.title.cap, 0.078 * card.title.cap
    actors: list[_Actor] = []
    for line in range(card.title.line_count):
        x0, y0, x1, y1 = card.title.line_ink(line)
        bar = (x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y)

        def edges(t: float, line: int = line, bar: Box = bar) -> tuple[float, float]:
            """Front and rear edge of the block; between them everything is accent."""
            width = bar[2] - bar[0]
            if t < leave:
                since = t - step * line
                front, rear = _ease_both(since / grow), _ease_both((since - lag) / (grow * 1.25))
            else:
                since = t - leave - 0.03 * line
                front, rear = _ease_both(since / out), _ease_both((since - 0.06) / out)
            return bar[0] + width * front, bar[0] + width * rear

        def block_pose(
            t: float, edges: Callable[[float], tuple[float, float]] = edges, bar: Box = bar
        ) -> _Pose | None:
            front, rear = edges(t)
            if front - rear < 0.05:
                return None
            return _Pose(accent=1.0, clip=(rear, bar[1], front, bar[3]))

        def text_pose(
            t: float, edges: Callable[[float], tuple[float, float]] = edges, bar: Box = bar
        ) -> _Pose | None:
            front, rear = edges(t)
            window = (bar[0], rear) if t < leave else (front, bar[2])
            if window[1] <= window[0]:
                return None
            return _Pose(clip=(window[0], bar[1], window[1], bar[3]))

        actors.append(_Actor(_solid(bar), block_pose))
        actors += [
            _Actor(sprite, text_pose)
            for placed, sprite in _word_sprites(card.title)
            if placed.line == line
        ]
    settled = lag + 1.25 * grow + step * (card.title.line_count - 1)
    actors += _fade_actors(card.sub, settled * 0.8, leave, clock.sec)
    return _Scene(tuple(actors), _still_view, min(settled + 0.2, leave))


def _key_word(block: _Block) -> int:
    """The word that carries the line: the last one that is not a filler."""
    strong = [
        i for i, p in enumerate(block.words)
        if p.word.text.strip("\u201c\u201d\u2019\u2018.,!?\u2026").casefold() not in _WEAK_WORDS
    ]
    return strong[-1] if strong else len(block.words) - 1


def _perform_type_on(card: _Card, clock: _Clock) -> _Scene:
    """Word by word, quick enough to be read by the end of the first second."""
    words = card.title.words
    count = len(words)
    out = 0.14
    leave = _exit_at(clock, out)
    step = min(0.15, 0.78 / count, 0.4 * leave / count)
    if len(clock.hits) >= count and clock.hits[count - 1] < leave - 0.3:
        starts = list(clock.hits[:count])  # one beat per word
    else:
        starts = [clock.snap(step * i) for i in range(count)]
    key = _key_word(card.title) if count > 1 else -1
    lit = [h for h in clock.hits if starts[-1] < h < leave - 0.2]
    glow = lit[0] if lit and len(clock.hits) < count else starts[key]
    actors: list[_Actor] = []
    for i, (placed, sprite) in enumerate(_word_sprites(card.title)):

        def pose(
            t: float, start: float = starts[i], key_word: bool = i == key,
            travel: float = 0.26 * placed.cap,
        ) -> _Pose | None:
            into, gone = t - start, (t - leave) / out
            if into <= 0.0 or gone >= 1.0:
                return None
            accent = _unit((t - glow) / 0.07 + 0.5) if key_word and t >= glow else 0.0
            pulse = 0.05 * _decay(t - glow, 0.08) if key_word and t >= glow else 0.0
            return _Pose(
                dy=travel * (1.0 - _ease_out(into / 0.24)) - 14.0 * _ease_in(gone),
                scale=1.0 + pulse, accent=accent,
                alpha=_unit(0.2 + into / 0.05) * (1.0 - _unit(gone)),
            )

        actors.append(_Actor(sprite, pose))
    settled = max(starts[-1], glow) + 0.3
    actors += _fade_actors(card.sub, starts[-1] + 0.12, leave, clock.sec)
    return _Scene(tuple(actors), _still_view, min(settled + 0.2, leave))


def _perform_outline_fill(card: _Card, clock: _Clock) -> _Scene:
    """The words stand as outlines first; colour rises through them on the beat."""
    pace = min(1.0, clock.sec / 1.4)
    out, fill = 0.15, 0.17
    leave = _exit_at(clock, out)
    later = [h for h in clock.hits if 0.2 <= h <= leave - 0.35]
    # The fill is full on the beat: it starts a moment before it.
    full = later[0] if later else clock.snap(0.72 * pace)
    width = max(3.0, 0.034 * card.title.cap)
    actors: list[_Actor] = []
    for placed, sprite in _word_sprites(card.title):
        x0, y0, x1, y1 = card.title.line_ink(placed.line)
        bounds = (x0 - 40.0, y0 - 4.0, x1 + 40.0, y1 + 4.0)

        def level(t: float, bounds: Box = bounds) -> float:
            """Height of the colour in the line, as a picture row."""
            return bounds[3] - (bounds[3] - bounds[1]) * _ease_both((t - full + fill) / fill)

        def rim_pose(
            t: float, line: int = placed.line, level: Callable[[float], float] = level,
            bounds: Box = bounds, travel: float = 0.10 * placed.cap,
        ) -> _Pose | None:
            into = t - 0.06 * line * pace
            top = level(t)
            if into <= 0.0 or top <= bounds[1]:
                return None
            return _Pose(
                dy=travel * (1.0 - _ease_out(into / (0.3 * pace))),
                alpha=_unit(into / 0.12), clip=(bounds[0], bounds[1] - 60.0, bounds[2], top),
            )

        def fill_pose(
            t: float, level: Callable[[float], float] = level, bounds: Box = bounds
        ) -> _Pose | None:
            top, gone = level(t), (t - leave) / out
            if top >= bounds[3] or gone >= 1.0:
                return None
            foot = bounds[3] - (bounds[3] - bounds[1]) * _ease_in(gone)
            # The colour is the hit; a moment later the words stand in the text colour.
            hot = 1.0 - _ease_both((t - full - 0.10) / 0.22)
            return _Pose(accent=hot, clip=(bounds[0], top, bounds[2], foot))

        actors += [_Actor(_outline(sprite, width), rim_pose), _Actor(sprite, fill_pose)]

    def view(t: float) -> _View:
        beat = 0.035 * _decay(t - full, 0.08) if t >= full else 0.0
        return _View(card.centre, 1.0 + beat)

    actors += _fade_actors(card.sub, 0.25 * pace, leave, clock.sec)
    return _Scene(tuple(actors), view, min(full + 0.45, leave))


def _perform_sign_off(card: _Card, clock: _Clock) -> _Scene:
    """A quiet end card: the name, a hairline that opens from the middle, the invitation."""
    leave = _exit_at(clock, 0.20)
    actors = _fade_actors(card.title, 0.0, leave, clock.sec, rise=16.0)
    if card.sub is not None:
        foot, head = card.title.ink[3], card.sub.ink[1]
        middle = round((foot + head) / 2.0)
        cx = card.centre[0]
        reach = 46.0

        def rule_pose(t: float) -> _Pose | None:
            open_ = _ease_out((t - 0.12) / 0.45)
            gone = (t - leave) / 0.13
            if open_ <= 0.0 or gone >= 1.0:
                return None
            window = (cx - reach * open_, 0.0, cx + reach * open_, float(CANVAS_HEIGHT))
            return _Pose(accent=1.0, alpha=1.0 - _unit(gone), clip=window)

        rule = _solid((cx - reach, middle - 2, cx + reach, middle + 2))
        actors.append(_Actor(rule, rule_pose))
        actors += _fade_actors(card.sub, 0.18, leave, clock.sec)
    return _Scene(tuple(actors), _drift(card, leave, 0.006), min(0.8, leave))


@dataclass(frozen=True)
class _Style:
    """Type and performance of one title animation."""

    title: _Type
    sub: _Type
    perform: Callable[[_Card, _Clock], _Scene]
    gap: float = 46.0  # between the title and the small line
    width: float = CANVAS_WIDTH  # most the block may use, so that it has room to move
    shade: float = 0.0  # extra shadow for small type that stands over anything


_SUB = _Type(BOLD_WIDE, cap=35.0, cap_min=24.0, tracking=0.10, lead=0.6, lines=2)

TITLE_STYLES: dict[str, _Style] = {
    "rise": _Style(
        _Type(BOLD_CONDENSED, cap=196.0, cap_min=74.0, tracking=0.0), _SUB, _perform_rise
    ),
    "slam": _Style(
        _Type(BLACK_ITALIC, cap=190.0, cap_min=74.0, tracking=-0.018, lead=0.15), _SUB,
        _perform_slam, width=760.0,
    ),
    "track_in": _Style(
        _Type(MEDIUM_WIDE, cap=118.0, cap_min=60.0, tracking=0.045, lead=0.42), _SUB,
        _perform_track_in, width=760.0,
    ),
    "wipe": _Style(
        _Type(BOLD_SEMI, cap=170.0, cap_min=74.0, tracking=0.0, lead=0.24), _SUB, _perform_wipe
    ),
    "type_on": _Style(
        _Type(BOLD_CONDENSED, cap=150.0, cap_min=54.0, tracking=0.004, lead=0.20), _SUB,
        _perform_type_on,
    ),
    "outline_fill": _Style(
        _Type(IMPACT, cap=196.0, cap_min=80.0, tracking=0.012, lead=0.14), _SUB,
        _perform_outline_fill,
    ),
    "sign_off": _Style(
        _Type(MEDIUM_WIDE, cap=62.0, cap_min=40.0, tracking=-0.012, lead=0.45, lines=2),
        _Type(BOLD_WIDE, cap=32.0, cap_min=22.0, tracking=0.14, lead=0.6, lines=2),
        _perform_sign_off, gap=64.0, shade=0.22,
    ),
}


def _compose(
    title: str, sub: str, style: _Style, anchor: tuple[float, float],
    platforms: list[PlatformTarget], setter: _Setter,
) -> _Card:
    """Set the words as large as the safe area allows and centre their ink on the anchor."""
    rail_y = get_effective_safe_bounds(platforms).right_rail_y
    for bottom in (0.0, float(CANVAS_HEIGHT)):
        room = min(style.width, _room(anchor[0], bottom, platforms))
        block = _set_block(title, style.title, room, setter)
        below: _Block | None = None
        if sub:
            below = _set_block(sub, style.sub, min(room, 640.0), setter)
            below = below.moved(0.0, float(round(block.ink[3] + style.gap - below.ink[1])))
        x, y, w, h = _whole_box(_union([block.ink] + ([below.ink] if below else [])))
        left, top = clamp_box_to_safe_zone(
            round(anchor[0] * CANVAS_WIDTH - w / 2), round(anchor[1] * CANVAS_HEIGHT - h / 2),
            w, h, platforms,
        )
        if top + h <= rail_y:
            break
    ok, why = validate_box_in_safe_zone(left, top, w, h, platforms)
    if not ok:
        raise UnsupportedTextError(f"The title does not fit the safe area: {why}")
    dx, dy = float(left - x), float(top - y)
    return _Card(
        block.moved(dx, dy), below.moved(dx, dy) if below else None, (left, top, w, h)
    )


def _is_placeholder(name: str) -> bool:
    return not name.strip() or " ".join(name.split()).casefold() == _PLACEHOLDER_NAME


def _card_text(spec: GraphicOverlaySpec, brand: BrandConfig, upper: bool) -> tuple[str, str]:
    """The two lines of a card; the placeholder creator name is never shown."""
    title = "" if _is_placeholder(spec.title) else spec.title
    sub = "" if _is_placeholder(spec.subtitle) else spec.subtitle
    if spec.animation != "sign_off":
        if not title:
            title, sub = sub, ""
        return "|".join(_clean(p, upper) for p in title.split("|")), _clean(sub, upper)
    call = title or brand.cta_text
    names = [brand.handle, sub, brand.creator_name, brand.watermark_text]
    name = next(
        (n for n in names if not _is_placeholder(n) and n.casefold() not in call.casefold()), ""
    )
    # Names and handles keep the spelling their owner uses.
    return (_clean(name, False), _clean(call, True)) if name else (_clean(call, False), "")


_APPROACH_SEC = 0.134  # how long a slam falls


def _title_clock(spec: GraphicOverlaySpec, fps: float) -> tuple[int, _Clock]:
    """First frame of the clip and its clock.  A slam starts early enough to land on the beat."""
    start, end = round(spec.start_sec * fps), round(spec.end_sec * fps)
    hits = sorted({round(t * fps) for t in spec.accent_times if spec.start_sec <= t < spec.end_sec})
    if spec.animation == "slam":
        fall = max(2, round(_APPROACH_SEC * fps))
        land = max(fall, hits[0] if hits else start)
        start = land - fall
        hits = [land, *(h for h in hits if h > land + 0.25 * fps)]
    if end - start < max(6, round(0.3 * fps)):
        raise ValueError(f"Title {spec.overlay_id} is on screen too briefly to animate")
    return start, _Clock(end - start, fps, tuple((h - start) / fps for h in hits if h < end))


def render_title_clip(
    spec: GraphicOverlaySpec,
    brand: BrandConfig,
    platforms: list[PlatformTarget],
    fps: float,
    out_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
    *,
    upper: bool = True,
    background_luma: float | None = None,
) -> KineticClip:
    """Render ``spec`` with ``spec.animation`` (a key of ``TITLE_STYLES``).

    ``|`` in the title forces a line break.  ``background_luma`` (0..1, see
    :func:`measure_background_luma`) sets the text colour and how strong the shadow is; without
    it a medium background is assumed.  ``spec.motion`` and the fades are not used: every
    animation has its own way in and out.  Raises ValueError (UnsupportedTextError for text no
    font can draw) or RuntimeError.
    """
    style = TITLE_STYLES.get(spec.animation)
    if style is None:
        raise ValueError(
            f"Unknown title animation '{spec.animation}'. Choose from: {', '.join(TITLE_STYLES)}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    title, sub = _card_text(spec, brand, upper)
    card = _compose(
        title, sub, style, (spec.anchor_x, spec.anchor_y), platforms, _Setter(out_dir, ffmpeg_bin)
    )
    start, clock = _title_clock(spec, fps)
    paint = _paint(brand, background_luma)
    paint = replace(
        paint, contact=paint.contact + style.shade, ambient=paint.ambient + style.shade
    )
    stem = _file_stem(spec.overlay_id)
    return _finish(
        style.perform(card, clock), clock, start, paint, card.title.cap, card.ink,
        out_dir / f"{stem}_type.mkv", ffmpeg_bin,
    )


def _finish(
    scene: _Scene, clock: _Clock, start: int, paint: _Paint, cap: float,
    ink: tuple[int, int, int, int], path: Path, ffmpeg_bin: str,
) -> KineticClip:
    stage = _write_clip(scene, clock, paint, cap, path, ffmpeg_bin)
    still = path.with_name(f"{path.stem}_still.png")
    _save_still(stage, replace(scene, view=_still_view), paint, cap, ink, still)
    return KineticClip(
        path=path, start_frame=start, frames=clock.frames, x=stage.x, y=stage.y,
        width=stage.width, height=stage.height, still_path=still, ink_box=ink,
    )


# --- captions ----------------------------------------------------------------------------------

_PAUSE_SEC = 0.32  # a silence this long ends a group
_SHORTEST_SEC = 0.36  # no group is on screen for less
_HOLD_SEC = 0.28  # the last group before a silence stays this long after its last word
_CAPTION_FACE = BOLD_SEMI


@dataclass
class _Group:
    """Words shown together, and the frames between which they are on screen."""

    words: list[CaptionWord] = field(default_factory=list)
    first: int = 0
    last: int = 0  # the first frame without them


def spread_words(line: CaptionLine) -> list[CaptionWord]:
    """Word times of a caption line; without measured ones the time is shared by word length."""
    if line.words:
        out: list[CaptionWord] = []
        for word in line.words:
            parts = word.text.split()
            span = max(0.02, word.end_sec - word.start_sec) / max(1, len(parts))
            out += [
                CaptionWord(
                    text=part, start_sec=word.start_sec + i * span,
                    end_sec=word.start_sec + (i + 1) * span,
                )
                for i, part in enumerate(parts)
            ]
        return out
    texts = line.text.split()
    weights = [len(t.strip(".,!?;:")) + 1.6 for t in texts]
    marks = [0.0, *itertools.accumulate(weights)]
    span = (line.end_sec - line.start_sec) / max(marks[-1], 1e-6)
    return [
        CaptionWord(
            text=t, start_sec=line.start_sec + a * span, end_sec=line.start_sec + b * span
        )
        for t, (a, b) in zip(texts, itertools.pairwise(marks), strict=True)
    ]


def _phrases(words: Sequence[CaptionWord]) -> list[list[CaptionWord]]:
    """Split at silences and at punctuation: a group never runs across a thought."""
    out: list[list[CaptionWord]] = []
    for i, word in enumerate(words):
        before = words[i - 1] if i else None
        if (
            before is None
            or word.start_sec - before.end_sec > _PAUSE_SEC
            or before.text.rstrip("\u201d\u2019\"')")[-1:] in {*".!?,;:\u2026\u0964\u2013"}
        ):
            out.append([])
        out[-1].append(word)
    return out


def _split_phrase(phrase: list[CaptionWord], most: int, letters: int) -> list[list[CaptionWord]]:
    """Cut a phrase into groups of two to ``most`` words with the least awkwardness."""
    n = len(phrase)
    cost: list[tuple[float, int]] = [(0.0, 0)] + [(math.inf, 0)] * n
    for end in range(1, n + 1):
        for size in range(1, min(most, end) + 1):
            run = phrase[end - size : end]
            length = sum(len(w.text) for w in run) + size - 1
            price = 1.0 + {1: 4.0, 2: 0.35}.get(size, 0.0)
            price += 0.12 * max(0, length - letters)
            price += 0.9 * (end < n and run[-1].text.casefold() in _WEAK_WORDS)
            follow = phrase[end].start_sec if end < n else run[-1].end_sec + _HOLD_SEC
            price += 6.0 * (follow - run[0].start_sec < _SHORTEST_SEC)
            total = cost[end - size][0] + price
            if total < cost[end][0]:
                cost[end] = (total, end - size)
    out: list[list[CaptionWord]] = []
    end = n
    while end:
        begin = cost[end][1]
        out.insert(0, phrase[begin:end])
        end = begin
    return out


def group_words(
    words: Sequence[CaptionWord], fps: float, most: int = 4, letters: int = 16
) -> list[_Group]:
    """Caption groups with their frames.  None is shorter than a third of a second.

    A group that would only flash is joined to the neighbour it is spoken closer to.
    """
    ordered = sorted(words, key=lambda w: w.start_sec)
    runs = [run for phrase in _phrases(ordered) for run in _split_phrase(phrase, most, letters)]

    def shown(i: int) -> float:
        follow = runs[i + 1][0].start_sec if i + 1 < len(runs) else math.inf
        return min(follow, runs[i][-1].end_sec + _HOLD_SEC) - runs[i][0].start_sec

    i = 0
    while i < len(runs) and len(runs) > 1:
        if shown(i) >= _SHORTEST_SEC:
            i += 1
            continue
        before = runs[i][0].start_sec - runs[i - 1][-1].end_sec if i else math.inf
        after = runs[i + 1][0].start_sec - runs[i][-1].end_sec if i + 1 < len(runs) else math.inf
        left = i - 1 if before <= after else i
        runs[left : left + 2] = [runs[left] + runs[left + 1]]
        i = max(0, left)
    groups: list[_Group] = []
    for i, run in enumerate(runs):
        first = round(run[0].start_sec * fps)
        last = round((run[-1].end_sec + _HOLD_SEC) * fps)
        last = max(last, first + math.ceil(_SHORTEST_SEC * fps))
        if i + 1 < len(runs):
            follow = round(runs[i + 1][0].start_sec * fps)
            # A gap of a few frames would blink: the group stays until the next one comes.
            last = follow if follow - last < 0.2 * fps else last
        groups.append(_Group(run, first, last))
    return groups


def _caption_text(text: str, upper: bool) -> str:
    """A caption word without the full stop or comma that the group's end already says."""
    shown = _clean(text, upper)
    if not any(unicodedata.category(ch)[0] in "LNS" for ch in shown):
        return ""  # a lone dash or full stop is not a word
    if "." in shown[:-1]:  # an abbreviation such as U.S. keeps its last point
        return shown
    return re.sub("(?<=\\S)[.,;:\u0964]+$", "", shown)


def _caption_block(
    group: _Group, cap: float, room: float, foot: float, setter: _Setter, upper: bool
) -> _Block:
    """Set a group in as few lines as it needs; all groups stand on the same baseline."""
    kind = _Type(
        _CAPTION_FACE, cap=cap, cap_min=0.0, tracking=0.006, lead=0.30, lines=2,
        height=CANVAS_HEIGHT,
    )
    text = " ".join(_caption_text(w.text, upper) for w in group.words)
    block = _set_block(text, replace(kind, lines=1), room, setter)
    for lines in (2, 3):  # another line only where the words would otherwise get small
        if block.cap < 0.9 * cap:
            more = _set_block(text, replace(kind, lines=lines), room, setter)
            block = more if more.cap > block.cap else block
    base = max(p.y for p in block.words)
    return block.moved(CANVAS_WIDTH / 2.0, foot - base)


def _pop_actors(group: _Group, block: _Block, starts: list[float], end: float) -> list[_Actor]:
    """Each word springs up when it is spoken and is the accent colour until the next one."""
    actors: list[_Actor] = []
    for i, (placed, sprite) in enumerate(_word_sprites(block)):
        x0, y0, x1, _ = placed.ink
        until = starts[i + 1] if i + 1 < len(starts) else end

        def pose(t: float, start: float = starts[i], until: float = until) -> _Pose | None:
            since = t - start
            if since <= 0.0 or t >= end:
                return None
            spring = 1.0 - 0.26 * _decay(since, 0.050) * math.cos(since * 30.0)
            fade = 1.0 - _unit((t - until) / 0.08 + 0.2) if t > until else 1.0
            return _Pose(scale=spring, alpha=_unit(0.55 + since / 0.05), accent=fade)

        pivot = ((x0 + x1) / 2.0, (y0 + placed.y) / 2.0)
        actors.append(_Actor(sprite, pose, pivot))
    return actors


def _karaoke_actors(group: _Group, block: _Block, starts: list[float], end: float) -> list[_Actor]:
    """The whole line stands dimmed; each word lights up as it is spoken."""
    actors: list[_Actor] = []
    first = starts[0]
    for i, (_, sprite) in enumerate(_word_sprites(block)):
        until = starts[i + 1] if i + 1 < len(starts) else end

        def pose(t: float, start: float = starts[i], until: float = until) -> _Pose | None:
            if t <= first or t >= end:
                return None
            lit = _unit((t - start) / 0.07 + 0.3) if t > start else 0.0
            past = _unit((t - until) / 0.10) if t > until else 0.0
            appear = _unit((t - first) / 0.08 + 0.3)
            return _Pose(
                dy=8.0 * (1.0 - _ease_out((t - first) / 0.16)),
                alpha=appear * (0.55 + 0.45 * lit), accent=lit * (1.0 - past),
            )

        actors.append(_Actor(sprite, pose))
    return actors


CAPTION_STYLES: dict[
    str, tuple[int, int, Callable[[_Group, _Block, list[float], float], list[_Actor]]]
] = {
    # name: (most words in a group, letters a group should stay below, performance)
    "word_pop": (4, 16, _pop_actors),
    "karaoke": (7, 30, _karaoke_actors),
}


def render_caption_clips(
    captions: CaptionSpec,
    brand: BrandConfig,
    platforms: list[PlatformTarget],
    fps: float,
    out_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
    *,
    upper: bool = True,
    background_luma: float | None = None,
) -> list[KineticClip]:
    """Render the captions with ``captions.animation`` (a key of ``CAPTION_STYLES``).

    Groups that follow each other within a second share one clip, so a whole reel needs only a
    few FFmpeg inputs.  ``ink_box`` is the area all groups of the clip use together.
    Raises like :func:`render_title_clip`.
    """
    if not captions.enabled or not captions.lines:
        return []
    found = CAPTION_STYLES.get(captions.animation)
    if found is None:
        raise ValueError(
            f"Unknown caption animation '{captions.animation}'. "
            f"Choose from: {', '.join(CAPTION_STYLES)}"
        )
    most, letters, perform = found
    out_dir.mkdir(parents=True, exist_ok=True)
    words = [
        w for line in captions.lines for w in spread_words(line) if _caption_text(w.text, upper)
    ]
    groups = group_words(words, fps, most, letters)
    bounds = get_effective_safe_bounds(platforms)
    room = 2.0 * (bounds.right_rail_x - CANVAS_WIDTH / 2.0) - 2.0
    lowest = float(min(CANVAS_HEIGHT - captions.safe_margin_bottom_px, bounds.max_y))
    cap = max(60.0, min(75.0, 66.0 * captions.font_size / 54.0))
    setter = _Setter(out_dir, ffmpeg_bin)
    setter.prepare(_caption_text(w.text, upper) for w in words)
    blocks = [_caption_block(g, cap, room, lowest, setter, upper) for g in groups]
    # One baseline for the whole reel, high enough for the longest tail (comma, Devanagari).
    lift = math.floor(lowest - max(b.ink[3] for b in blocks)) if blocks else 0
    placed = {id(g): b.moved(0.0, float(lift)) for g, b in zip(groups, blocks, strict=True)}
    paint = _caption_paint(brand, background_luma)
    if captions.animation == "karaoke":
        paint = replace(paint, knock=1.8)
    clips: list[KineticClip] = []
    for run in _runs(groups, fps):
        start = run[0].first
        clock = _Clock(run[-1].last - start, fps)
        actors: list[_Actor] = []
        boxes: list[Box] = []
        for group in run:
            block = placed[id(group)]
            starts = [max(0.0, clock.snap(w.start_sec - start / fps)) for w in group.words]
            end = (group.last - start) / fps
            actors += perform(group, block, starts, end)
            boxes.append(block.ink)
        ink = _whole_box(_union(boxes))
        ok, why = validate_box_in_safe_zone(*ink, platforms)
        if not ok:
            raise UnsupportedTextError(f"Captions do not fit the safe area: {why}")
        scene = _Scene(tuple(actors), _still_view, (run[0].last - 0.5 - start) / fps)
        path = out_dir / f"captions_{len(clips):03d}.mkv"
        clips.append(_finish(scene, clock, start, paint, cap, ink, path, ffmpeg_bin))
    return clips


def _runs(groups: Sequence[_Group], fps: float) -> list[list[_Group]]:
    """Groups less than a second apart belong to one clip."""
    out: list[list[_Group]] = []
    for group in groups:
        if not out or group.first - out[-1][-1].last > fps:
            out.append([])
        out[-1].append(group)
    return out


# --- compositing -------------------------------------------------------------------------------


def clip_overlay_filters(
    cur_v: str, clips: list[tuple[int, KineticClip]], fps: float
) -> tuple[list[str], str]:
    """Filter lines that lay the clips (input index, clip) over ``[cur_v]``, and the new label.

    Time is counted in frames: the clip's first frame meets frame ``start_frame`` of the reel
    whatever time stamps its file carries.  After its last frame the picture passes untouched and
    the main video keeps its length.  The main video must be the BT.709 limited-range picture the
    engine works in; it is labelled so, because FFmpeg would otherwise assume BT.601 for an
    unlabelled stream and shift the colours of the type.

    Clip frames are stamped half a frame early.  Many files cannot store 1/30 s exactly, so a
    picture may come a hair before its clip frame, and FFmpeg would show the previous one again.
    The transparent frame added at the end keeps the last real one on screen for its full time.
    """
    if not clips:
        return [], cur_v
    rate = _rate(fps)
    lines = [
        f"[{cur_v}]setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
        "[kin_base]"
    ]
    label = "kin_base"
    for n, (index, clip) in enumerate(clips):
        lines.append(
            f"[{index}:v]tpad=stop=1:color=black@0,"
            f"settb={rate.denominator}/{2 * rate.numerator},"
            f"setpts=2*(N+{clip.start_frame})-1[kin{n}]"
        )
        lines.append(
            f"[{label}][kin{n}]overlay=x={clip.x}:y={clip.y}:eof_action=pass:"
            f"format=yuv420:alpha=straight[kin_v{n}]"
        )
        label = f"kin_v{n}"
    return lines, label
