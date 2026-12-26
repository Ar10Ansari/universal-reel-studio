"""Animated type: fonts and kerning, layout, caption grouping, clips and their overlay."""

from __future__ import annotations

import itertools
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.models.common import PlatformTarget
from app.models.motion import CaptionWord
from app.models.plan import CaptionLine, CaptionSpec, GraphicOverlaySpec, GraphicType
from app.models.project import BrandConfig
from engine.graphics import kinetic
from engine.graphics.kinetic import (
    TITLE_STYLES,
    KineticClip,
    UnsupportedTextError,
    choose_text_color,
    clip_overlay_filters,
    group_words,
    measure_background_luma,
    render_caption_clips,
    render_title_clip,
    spread_words,
)
from engine.graphics.safe_zones import validate_box_in_safe_zone

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
PLATFORMS = [PlatformTarget.INSTAGRAM_REELS, PlatformTarget.YOUTUBE_SHORTS]
BRAND = BrandConfig(creator_name="Alex Moto", accent_color="#F59E0B")

pytestmark = [
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg"),
    pytest.mark.skipif(
        not (kinetic.FONT_DIR / "bahnschrift.ttf").exists(), reason="needs the Windows fonts"
    ),
]


def _title(animation: str, title: str, start: float, end: float, out: Path) -> KineticClip:
    spec = _spec(animation, title, start, end)
    return render_title_clip(spec, BRAND, PLATFORMS, 30, out, FFMPEG)


def _spec(
    animation: str, title: str, start: float = 0.5, end: float = 1.5, **extra: object
) -> GraphicOverlaySpec:
    values: dict[str, object] = {
        "overlay_id": f"t_{animation}", "graphic_type": GraphicType.KINETIC_TITLE,
        "start_sec": start, "end_sec": end, "title": title, "animation": animation,
        "anchor_y": 0.6, "rationale": "test",
    }
    return GraphicOverlaySpec.model_validate({**values, **extra})


def _planes(clip: KineticClip) -> tuple[np.ndarray, np.ndarray]:
    """Luma and alpha of every stored frame."""
    raw = subprocess.run(
        [
            FFMPEG, "-v", "error", "-i", str(clip.path),
            "-f", "rawvideo", "-pix_fmt", "yuva420p", "-",
        ],
        capture_output=True, check=True,
    ).stdout
    area = clip.width * clip.height
    frames = np.frombuffer(raw, np.uint8).reshape(-1, area * 5 // 2)
    shape = (len(frames), clip.height, clip.width)
    return frames[:, :area].reshape(shape), frames[:, -area:].reshape(shape)


def _words(*items: tuple[str, float, float]) -> list[CaptionWord]:
    return [CaptionWord(text=t, start_sec=a, end_sec=b) for t, a, b in items]


# --- fonts and layout ----------------------------------------------------------------------------


def test_kerning_is_read_from_the_font() -> None:
    assert kinetic._kern(kinetic.BOLD_CONDENSED, "A", "V") < -0.02  # GPOS only
    assert kinetic._kern(kinetic.IMPACT, "A", "Y") < -0.02
    assert kinetic._kern(kinetic.BOLD_CONDENSED, "H", "H") == 0.0


def test_lines_are_balanced_and_never_end_on_a_filler(tmp_path: Path) -> None:
    kind = TITLE_STYLES["rise"].title
    block = kinetic._set_block("ONE MORE TURN", kind, 700.0, kinetic._Setter(tmp_path, FFMPEG))
    assert [p.line for p in block.words] == [0, 0, 1]
    assert block.cap >= 110
    longer = kinetic._set_block(
        "WE WALKED TO THE LAST VILLAGE", kind, 700.0, kinetic._Setter(tmp_path, FFMPEG)
    )
    for line in range(longer.line_count - 1):
        last = [p.word.text for p in longer.words if p.line == line][-1]
        assert last not in {"TO", "THE"}


def test_lines_never_touch(tmp_path: Path) -> None:
    setter = kinetic._Setter(tmp_path, FFMPEG)
    for text in ("FRONT FOOT DRIVE", "Quickly jumping, gently Ångström"):
        for style in TITLE_STYLES.values():
            block = kinetic._set_block(text, style.title, 420.0, setter)
            for line in range(block.line_count - 1):
                gap = block.line_ink(line + 1)[1] - block.line_ink(line)[3]
                assert gap >= 0.05 * block.cap


def test_text_nobody_can_draw_is_refused(tmp_path: Path) -> None:
    # Cuneiform; an emoji and nothing else; a private-use code, which has no agreed picture.
    for title in ("\U00012000\U00012001", "\U0001f600", "\ue000x"):
        with pytest.raises(UnsupportedTextError):
            render_title_clip(_spec("rise", title), BRAND, PLATFORMS, 30, tmp_path, FFMPEG)
    with pytest.raises(ValueError, match="Unknown title animation"):
        render_title_clip(_spec("bounce", "HELLO"), BRAND, PLATFORMS, 30, tmp_path, FFMPEG)


def test_typographic_punctuation() -> None:
    typed = kinetic._clean('don\'t "stop" - now...', True)
    assert typed == "DON\u2019T \u201cSTOP\u201d \u2013 NOW\u2026"


def test_joiners_stay_only_where_they_shape_letters() -> None:
    half = "\u0915\u094d\u200d\u092f"  # the joiner asks for the half form of the first letter
    assert kinetic._clean(half, True) == half
    assert kinetic._clean("ab\u200dc \u200d d\ufe0f", True) == "ABC D"
    assert kinetic._clean("GO \U0001f468\u200d\U0001f467 NOW", True) == "GO NOW"


def test_text_colour_follows_the_background() -> None:
    assert choose_text_color(0.4) == (255, 255, 255)
    assert choose_text_color(None, "#101010") == (255, 255, 255)  # too dark to stand on footage
    assert choose_text_color(0.4, "#FFE9A0") == (255, 233, 160)
    assert max(choose_text_color(0.95)) < 60
    bright = np.full((192, 108, 3), 240, np.uint8)
    luma = measure_background_luma(bright, (100, 100, 500, 300))
    assert luma == pytest.approx(240 / 255, abs=0.01)


# --- title clips ---------------------------------------------------------------------------------


@pytest.mark.parametrize("animation", sorted(TITLE_STYLES))
def test_every_title_animation_enters_rests_and_leaves(animation: str, tmp_path: Path) -> None:
    spec = _spec(animation, "RIDE", 0.5, 1.3, subtitle="Old town")
    clip = render_title_clip(spec, BRAND, PLATFORMS, 30, tmp_path, FFMPEG)
    luma, alpha = _planes(clip)
    assert len(alpha) == clip.frames
    assert clip.start_frame + clip.frames == 39
    assert clip.start_frame == (11 if animation == "slam" else 15)
    assert all(v % 2 == 0 for v in (clip.x, clip.y, clip.width, clip.height))
    assert clip.x >= 0 and clip.x + clip.width <= 1080
    assert clip.y >= 0 and clip.y + clip.height <= 1920
    assert validate_box_in_safe_zone(*clip.ink_box, PLATFORMS)[0]
    with Image.open(clip.still_path) as still:
        assert still.mode == "RGBA" and still.size == clip.ink_box[2:]
        assert np.asarray(still.convert("RGB")).max() >= 250
        # The box is the ink box: letters reach all four sides of it.
        solid = np.asarray(still)[..., 3] > 200
        assert solid[:4].any() and solid[-4:].any()
        assert solid[:, :4].any() and solid[:, -4:].any()
    rest = alpha[round(0.66 * len(alpha))]
    ink = (rest > 200) & (luma[round(0.66 * len(alpha))] > 100)
    assert ink.sum() > 3000
    assert (alpha[0] > 200).sum() < 0.6 * ink.sum()
    assert (alpha[-1] > 200).sum() < 0.35 * ink.sum()


def test_a_slam_lands_on_its_beat(tmp_path: Path) -> None:
    spec = _spec("slam", "RIDE", 0.7, 1.7, accent_times=[1.0])
    clip = render_title_clip(spec, BRAND, PLATFORMS, 30, tmp_path, FFMPEG)
    _, alpha = _planes(clip)
    land = 30 - clip.start_frame
    widths = [np.ptp(np.flatnonzero((a > 128).any(axis=0))) for a in alpha[1 : land + 12]]
    before, at = widths[land - 2], widths[land - 1]
    assert before > 1.05 * clip.ink_box[2]  # still falling one frame before the beat
    assert abs(at - clip.ink_box[2]) < 0.07 * clip.ink_box[2]  # there on the beat
    assert widths[-1] == pytest.approx(clip.ink_box[2], abs=4)


def test_the_placeholder_name_is_never_shown() -> None:
    plain = BrandConfig()
    spec = _spec("sign_off", "Follow for more", subtitle="Reel Studio Creator")
    assert kinetic._card_text(spec, plain, True) == ("Follow for more", "")
    assert kinetic._card_text(spec, BRAND, True) == ("Alex Moto", "FOLLOW FOR MORE")
    handle = plain.model_copy(update={"handle": "@alexmoto"})
    assert kinetic._card_text(spec, handle, True) == ("@alexmoto", "FOLLOW FOR MORE")
    named = _spec("sign_off", "Follow @alexmoto")
    assert kinetic._card_text(named, handle, True) == ("Follow @alexmoto", "")
    title = _spec("rise", "Night ride", subtitle="reel studio  creator")
    assert kinetic._card_text(title, plain, True) == ("NIGHT RIDE", "")


def test_devanagari_is_shaped_not_boxed(tmp_path: Path) -> None:
    if not (kinetic.FONT_DIR / "Nirmala.ttc").exists():
        pytest.skip("needs Nirmala UI")
    word = kinetic._shape_words(["\u0915\u094d\u0930\u093f\u0915\u0947\u091f"], tmp_path, FFMPEG)
    (shaped,) = word.values()
    assert shaped.picture is not None and shaped.picture.max() >= 250
    assert shaped.ink[1] < -1.0  # the vowel signs stand above the capital height
    # The head line joins the letters: some row is filled almost from side to side.
    assert ((shaped.picture > 128).mean(axis=1)).max() > 0.75
    assert not list(tmp_path.iterdir())


# --- captions ------------------------------------------------------------------------------------


def test_words_without_times_share_the_line_by_length() -> None:
    line = CaptionLine(start_sec=1.0, end_sec=3.0, text="A considerably longer word")
    words = spread_words(line)
    assert [w.text for w in words] == line.text.split()
    assert words[0].start_sec == 1.0 and words[-1].end_sec == pytest.approx(3.0)
    assert words[1].end_sec - words[1].start_sec > 2 * (words[0].end_sec - words[0].start_sec)


def test_groups_break_at_pauses_and_punctuation() -> None:
    words = _words(
        ("Hold", 0.0, 0.2), ("on", 0.2, 0.4), ("tight,", 0.4, 0.8), ("here", 0.8, 1.1),
        ("we", 1.1, 1.3), ("go", 1.3, 1.6), ("now", 2.4, 2.7), ("really", 2.7, 3.0),
    )
    texts = [[w.text for w in g.words] for g in group_words(words, 30)]
    assert texts == [["Hold", "on", "tight,"], ["here", "we", "go"], ["now", "really"]]


def test_no_group_flashes_by() -> None:
    rng = np.random.default_rng(3)
    t, words = 0.0, []
    for i in range(140):
        length = float(rng.uniform(0.06, 0.34))
        mark = str(rng.choice(["", "", "", ".", ","]))
        words.append(CaptionWord(text=f"word{i}{mark}", start_sec=t, end_sec=t + length))
        t += length + float(rng.choice([0.0, 0.02, 0.5]))
    groups = group_words(words, 30)
    assert [w.text for g in groups for w in g.words] == [w.text for w in words]
    for a, b in itertools.pairwise(groups):
        assert a.last <= b.first
        assert a.last - a.first >= 10


@pytest.mark.parametrize("animation", ["word_pop", "karaoke"])
def test_caption_clips_follow_the_words(animation: str, tmp_path: Path) -> None:
    first = _words(("keep", 0.5, 0.8), ("your", 0.8, 1.0), ("head", 1.0, 1.4), ("still.", 1.4, 1.8))
    lines = [
        CaptionLine(start_sec=0.5, end_sec=1.8, text="keep your head still.", words=first),
        CaptionLine(start_sec=4.0, end_sec=4.6, text="And again"),
    ]
    spec = CaptionSpec(lines=lines, animation=animation)
    clips = render_caption_clips(spec, BRAND, PLATFORMS, 30, tmp_path, FFMPEG)
    assert [c.start_frame for c in clips] == [15, 120]
    for clip in clips:
        assert validate_box_in_safe_zone(*clip.ink_box, PLATFORMS)[0]
        assert abs(clip.ink_box[0] + clip.ink_box[2] / 2 - 540) < 3
        assert clip.still_path.exists()
    _, alpha = _planes(clips[0])
    right = [int(np.flatnonzero((a > 200).any(axis=0)).max(initial=0)) for a in alpha]
    if animation == "word_pop":
        assert right[5] < right[14] < right[26]  # words appear one after the other
    assert not render_caption_clips(CaptionSpec(), BRAND, PLATFORMS, 30, tmp_path, FFMPEG)


# --- compositing ---------------------------------------------------------------------------------


def _overlay(clips: list[KineticClip], frames: int, colour: str) -> np.ndarray:
    """The area of the first clip in RGB, laid over a plain picture through the real filters."""
    lines, label = clip_overlay_filters("base", list(enumerate(clips, start=1)), 30)
    c = clips[0]
    graph = ";".join([
        "[0:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[base]", *lines,
        f"[{label}]crop={c.width}:{c.height}:{c.x}:{c.y},"
        "scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24[out]",
    ])
    inputs = [arg for clip in clips for arg in ("-i", str(clip.path))]
    raw = subprocess.run(
        [
            FFMPEG, "-v", "error", "-threads", "2", "-f", "lavfi", "-i",
            f"color={colour}:s=1080x1920:r=30:d={frames / 30},format=rgb24", *inputs,
            "-filter_complex", graph, "-map", "[out]", "-fps_mode", "passthrough",
            "-f", "rawvideo", "-",
        ],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, c.height, c.width, 3)


def test_overlay_is_frame_exact_and_keeps_the_length(tmp_path: Path) -> None:
    clip = _title("wipe", "RIDE", 0.2, 0.7, tmp_path / "a")
    late = _title("type_on", "RIDE", 0.8, 1.6, tmp_path / "b")
    out = _overlay([clip, late], 28, "0x406040").astype(int)
    assert len(out) == 28  # the second clip runs past the end and must not make it longer
    changed = [bool((np.abs(frame - out[0, 0, 0]) > 4).any()) for frame in out]
    assert not any(changed[:6]) and all(changed[7:20])
    assert not any(changed[21:24]) and all(changed[25:])


@pytest.mark.parametrize(
    ("time_base", "stamp"),
    [
        ("1/30", "N"),
        ("1/16000", "16*round(N*100/3)"),  # an MP4 made from a file that counts milliseconds
        ("1/1000", "floor(N*100/3)"),
    ],
)
def test_every_clip_frame_meets_its_own_picture(
    time_base: str, stamp: str, tmp_path: Path
) -> None:
    """Files store 1/30 s only roughly; the clip must not slip or repeat a frame because of it."""
    path = tmp_path / "steps.mkv"
    steps = range(40, 160, 10)
    size = 32 * 32
    raw = b"".join(
        bytes([v]) * size + bytes([128]) * (size // 2) + bytes([255]) * size for v in steps
    )
    tags = ["-pix_fmt", "yuva420p", "-colorspace", "bt709", "-color_range", "tv"]
    subprocess.run(
        [
            FFMPEG, "-v", "error", "-f", "rawvideo", *tags, "-s", "32x32", "-r", "30", "-i", "-",
            "-c:v", "ffv1", *tags, str(path),
        ],
        input=raw, check=True,
    )
    clip = KineticClip(path, 7, len(steps), 0, 0, 32, 32, path, (0, 0, 32, 32))
    lines, label = clip_overlay_filters("base", [(0, clip)], 30)
    graph = ";".join([
        f"color=black:s=32x32:r=30,format=yuv420p,settb={time_base},"
        f"setpts='{stamp}',trim=end_frame=24[base]", *lines,
    ])
    out = subprocess.run(
        [
            FFMPEG, "-v", "error", "-i", str(path), "-filter_complex", graph, "-map",
            f"[{label}]", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
        ],
        capture_output=True, check=True,
    ).stdout
    luma = np.frombuffer(out, np.uint8).reshape(-1, size * 3 // 2)[:, 0].tolist()
    assert luma == [16] * 7 + list(steps) + [16] * 5


def test_accent_colour_survives_the_overlay(tmp_path: Path) -> None:
    clip = _title("wipe", "RIDE", 0.0, 0.8, tmp_path)
    x, y, w, h = clip.ink_box
    x, y = x - clip.x, y - clip.y
    frame = _overlay([clip], 5, "black")[4]
    patch = frame[y + h // 3 : y + h // 2, x + w // 2 : x + w * 2 // 3].reshape(-1, 3)
    assert np.abs(patch.mean(axis=0) - np.array([0xF5, 0x9E, 0x0B])).max() <= 3.0


def test_letters_in_the_colour_of_the_picture_disappear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any light or dark fringe at the edges would show here."""
    accent = (0xF5, 0x9E, 0x0B)
    bare = kinetic._Paint(text=accent, accent=accent, contact=0.0, ambient=0.0)
    monkeypatch.setattr(kinetic, "_paint", lambda _brand, _luma: bare)
    clip = _title("rise", "RIDE", 0.0, 0.8, tmp_path)
    out = _overlay([clip], 14, "0xF59E0B").astype(int)
    assert np.abs(out - np.array(accent)).max() <= 4


def test_no_clips_no_filters() -> None:
    assert clip_overlay_filters("v7", [], 30) == ([], "v7")
