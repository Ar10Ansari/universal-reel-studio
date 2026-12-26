"""The styles in config/styles: complete, valid for the engine and really different."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import yaml

from engine.creative_director.edit_style import EditStyle, load_styles, style_for
from engine.graphics.kinetic import CAPTION_STYLES, TITLE_STYLES
from engine.rendering.color import LOOK_ALIASES, LOOKS

ROOT = Path(__file__).resolve().parents[2]
STYLES = load_styles()
GENRES = list(
    yaml.safe_load((ROOT / "config/genres/default_genres.yaml").read_text("utf-8"))["genres"]
)
EXPECTED = {
    "cinematic": "cinematic_slow",
    "motovlogging": "motovlog",
    "travel": "travel_montage",
    "sports": "sport_punchy",
    "vlog": "vlog",
    "educational": "talk_clean",
    "comedy": "comedy_snap",
    "product_beauty": "product_clean",
    "podcast_interview": "talk_clean",
    "mixed": "universal",
}
every_style = pytest.mark.parametrize("style", STYLES.values(), ids=list(STYLES))


def _file_names() -> list[str]:
    names: list[str] = []
    for path in sorted((ROOT / "config/styles").glob("*.yaml")):
        names += yaml.safe_load(path.read_text("utf-8"))["styles"]
    return names


def test_no_style_file_is_skipped_and_no_name_is_used_twice() -> None:
    names = _file_names()
    assert len(names) == len(set(names))
    assert set(names) == set(STYLES)


@pytest.mark.parametrize("genre", GENRES)
def test_every_genre_gets_the_style_made_for_it(genre: str) -> None:
    assert style_for(genre).name == EXPECTED[genre]


@every_style
def test_phrases_are_whole_bars(style: EditStyle) -> None:
    for phrase in [*style.rhythm.lead, *style.rhythm.body]:
        assert phrase and sum(phrase) % 4 == 0


@every_style
def test_names_are_known_to_the_engine(style: EditStyle) -> None:
    assert style.look.look in LOOKS or style.look.look in LOOK_ALIASES
    assert style.type.title in TITLE_STYLES
    assert style.type.end_card in TITLE_STYLES
    assert style.type.captions in CAPTION_STYLES
    assert style.label


@every_style
def test_lengths_can_be_cut_at_the_tempos_music_has(style: EditStyle) -> None:
    """Between 85 and 160 BPM most of the asked lengths lie inside the style's own limits."""
    rhythm = style.rhythm
    for bpm in (85, 100, 128, 155):
        beat = 60.0 / bpm
        lengths = [n * beat for phrase in rhythm.body for n in phrase]
        fits = [rhythm.min_shot_sec <= x <= rhythm.max_shot_sec + 1e-6 for x in lengths]
        assert sum(fits) >= 0.4 * len(fits), (bpm, lengths)
    # Quality control reports a silent shot of six seconds as a dull stretch.
    assert rhythm.max_shot_sec < 6.0


@every_style
def test_moves_stay_the_exception(style: EditStyle) -> None:
    assert style.joins.share <= 0.35
    if style.joins.share > 0.0:
        assert sum(style.joins.kinds.values()) == pytest.approx(1.0)
    # A halved shot must still have room for both halves of a move.
    assert style.joins.sec * 2.35 <= max(0.45, style.rhythm.min_shot_sec)


@every_style
def test_quiet_shots_play_at_a_speed_without_stutter(style: EditStyle) -> None:
    assert style.ramp.calm_speed in (0.5, 1.0)


def _character(style: EditStyle) -> tuple[object, ...]:
    beats = [n for phrase in style.rhythm.body for n in phrase]
    return (
        round(sum(beats) / len(beats), 1), style.look.look, style.type.title,
        round(style.camera.hero_punch, 2), round(style.joins.share, 2),
    )  # fmt: skip


def test_styles_are_clearly_different() -> None:
    for a, b in itertools.combinations(STYLES.values(), 2):
        different = sum(x != y for x, y in zip(_character(a), _character(b), strict=True))
        assert different >= 3, (a.name, b.name)


def test_the_poles_are_where_they_should_be() -> None:
    sport, talk, film = STYLES["sport_punchy"], STYLES["talk_clean"], STYLES["cinematic_slow"]
    assert talk.joins.share == 0.0 and talk.camera.hero_punch == 0.0
    assert sport.camera.hero_punch > film.camera.hero_punch
    assert sport.rhythm.min_shot_sec < film.rhythm.min_shot_sec
    assert sport.rhythm.cold_open and not film.rhythm.cold_open
    assert [s.name for s in STYLES.values() if s.camera.beat_punch > 0.0] == [
        "music_video", "motovlog",
    ]  # fmt: skip
