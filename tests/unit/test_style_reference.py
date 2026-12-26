"""Reading reference profiles and leaning an edit style towards them.

The literals below are the measured values of four real profiles, cut down to the fields that are
read; the long file lists of the originals are left out.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from engine.creative_director.edit_style import EditStyle, load_styles
from engine.creative_director.style_reference import (
    LOOK_TRAITS,
    ReferenceStyle,
    blend_style,
    compare_with_reference,
    load_reference_style,
    reference_from_data,
)
from engine.quality_control.picture_qc import PictureCheck, PictureReport, ReelLook, ShotReading
from engine.reference_intelligence.models import ProjectReferenceProfile, ReferenceItemAnalysis
from engine.rendering.color import LOOKS


def _measured(
    story: float, change: float, scenes: int, lengths: tuple[float, float, float, float],
    colour: tuple[float, float, float, float, float], light: list[float], chroma: float, bpm: float,
    held: int = 1, still: float | None = None, beat: tuple[int, int] | None = None,
) -> dict[str, Any]:  # fmt: skip
    mean, median, least, most = lengths
    cyan, blue, violet, warm, neutral = colour
    out: dict[str, Any] = {
        "timing": {
            "story_length_s": story, "change_on_new_drawing": change, "change_while_held": still,
            "frames_per_drawing": held,
        },
        "cuts": {
            "scenes": scenes, "scenes_per_minute": round(scenes / story * 60, 1),
            "scene_length_s": {"mean": mean, "median": median, "min": least, "max": most},
        },
        "colour": {
            "lightness_percentiles_2_25_50_75_98": light, "chroma_median": chroma,
            "share_by_hue": {"cyan_teal": cyan, "blue": blue, "violet_purple": violet,
                             "pink_red_orange_skin": warm, "neutral": neutral},
        },
        "sound": {"bpm": bpm},
    }  # fmt: skip
    if beat:
        out["sync"] = {
            "scene_start_to_beat_ms": {"median_distance": beat[0], "expected_by_chance": beat[1]}
        }
    return out


ARCADE = {
    "schema": "reference_style/1",
    "measured": _measured(14.23, 4.9, 1, (14.23, 14.23, 14.23, 14.23),
                          (0.004, 0.004, 0.027, 0.035, 0.911), [0, 0, 0, 9.0, 66.3], 0.0, 131.6),
    "seen": {
        "format": "3D (Blender) scene, 16:9 picture inside a 9:16 frame with a caption above",
        "transitions": ["one continuous camera path from object to object; no cut found",
                        "the camera swings to the next object with strong motion blur"],
        "typography": ["words switch on one at a time where they already belong"],
        "motion": ["slow push-in while reading, fast swing between objects"],
        "do_not_copy": ["the arcade set, its objects and signs"],
    },
}  # fmt: skip

GIANT_TYPE = {
    "schema": "reference_style/1",
    "measured": _measured(22.7, 11.0, 19, (1.19, 0.93, 0.37, 2.83),
                          (0.013, 0.039, 0.0, 0.074, 0.868), [0.1, 58.8, 99.3, 99.3, 99.3], 0.0,
                          84.0, beat=(169, 179)),
    "seen": {
        "format": "cut-out photos and black 3D type on white",
        "transitions": ["mostly one long camera move; what the detector lists as cuts between 0 "
                        "and 6.4 s are whips, not cuts",
                        "whip bursts: median 0.17 s, longest 0.30 s, with a median 0.7 s between"],
        "typography": ["one heavy condensed face, black on white",
                       "words stack downwards in perspective and stay"],
        "motion": ["almost still while words land, then a whip with long motion blur"],
    },
}  # fmt: skip

LYRIC_DRUM = {
    "schema": "reference_style/1",
    "measured": _measured(19.6, 8.3, 7, (2.8, 1.17, 0.13, 14.13),
                          (0.002, 0.13, 0.0, 0.007, 0.84), [0.0, 35.6, 51.1, 59.6, 93.6], 3.7,
                          72.5, beat=(180, 207)),
    "seen": {
        "format": "square; music-player card, then lyrics on a turning drum over a blurred photo",
        "transitions": ["inside the lyric part the drum spins to the next place; no cuts seen"],
        "typography": ["the current word goes from faint and blurred to solid white"],
        "motion": ["short sideways spins with streaked blur, then a slow drift"],
    },
}  # fmt: skip

RUBBER_HOSE = {
    "schema": "reference_style/1",
    "measured": _measured(25.0, 29.1, 32, (0.78, 0.72, 0.1, 1.67),
                          (0.14, 0.256, 0.428, 0.064, 0.111), [10.9, 32.6, 55.2, 76.0, 96.5], 43.5,
                          92.5, held=2, still=3.0, beat=(99, 162)),
    "seen": {
        "format": "Fully drawn 2D cartoon lyric video (1930s look), not edited camera footage",
        "transitions": {
            "straight_cut": 25,
            "hidden_in_a_gag": [{"frame": f, "kind": "liquid rises"} for f in range(6)],
            "never_used": ["cross dissolve", "whip blur", "glitch", "stock wipe"],
        },
        "motion": {
            "camera": "Almost locked; short punch-ins in 2-3 drawings",
            "acting": "Squash and stretch; poses snap and then hold",
        },
        "typography": {
            "letterform": "Heavy hand-cut cartoon capitals, uneven baseline",
            "build": "One word at a time on its own syllable",
            "pop": {"first_drawing_scale": 0.69},
        },
        "sound": {"bed": "The song alone is the bed; no added effect could be told apart"},
        "do_not_copy": ["hero character", "living car design"],
    },
}  # fmt: skip

RUBBER_HOSE["measured"]["sync"]["words_on_screen_per_s"] = 3.16  # type: ignore[index]

ALL = {"arcade": ARCADE, "giant": GIANT_TYPE, "drum": LYRIC_DRUM, "hose": RUBBER_HOSE}


def _engine_profile(**item: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "reference_id": "r1", "source_path": "x.mp4", "filename": "x.mp4", "media_kind": "video",
        "duration_sec": 50.01, "shot_count": 18, "avg_shot_duration_sec": 2.778,
        "saturation_score": 0.256, "contrast_score": 0.777, "warmth_score": 0.218,
        "reference_bpm": 120.0, **item,
    }  # fmt: skip
    return ProjectReferenceProfile(
        references_dir="references", item_count=1, video_count=1,
        items=[ReferenceItemAnalysis(**fields)], preferred_transitions=["hard_cut", "zoom_punch"],
        recommended_color_grade="moody_contrast", camera_motion_style="shaky_handheld",
        recommended_graphics_intensity="dynamic",
    ).model_dump()  # fmt: skip


@pytest.fixture(scope="module")
def styles() -> dict[str, EditStyle]:
    return load_styles()


def _pace(phrases: list[list[float]]) -> float:
    return sum(map(sum, phrases)) / sum(map(len, phrases))


# --- reading --------------------------------------------------------------------------------------


def test_reads_a_profile_described_with_dictionaries() -> None:
    ref = reference_from_data(RUBBER_HOSE, "hose")
    assert (ref.kind, ref.one_take, ref.on_beat, ref.camera) == ("drawn", False, True, "locked")
    assert ref.shot_sec == 0.78 and ref.capitals and ref.word_build == "pop"
    assert ref.picture_change == pytest.approx(16.1, abs=0.1)  # held drawings count too
    assert ref.moves_share == pytest.approx(6 / 31, abs=0.001)
    assert ref.never_used == ["whip", "dip", "shake"]
    assert ref.added_sounds is False and ref.snaps_and_holds
    assert ref.warmth is not None and ref.warmth < -0.6
    assert "hero character" in ref.do_not_copy


def test_reads_a_profile_described_with_lists() -> None:
    ref = reference_from_data(GIANT_TYPE, "giant")
    assert ref.kind == "graphic" and ref.camera == "whipping" and ref.word_build == "pop"
    # Its detected cuts are whips: they set the pace, but it still is one take.
    assert ref.one_take and ref.shot_sec == 1.19 and ref.move_sec == 0.17
    assert ref.added_sounds is None and ref.capitals is None and ref.words_per_sec is None


@pytest.mark.parametrize("data", [ARCADE, LYRIC_DRUM])
def test_one_moving_picture_has_no_cut_length(data: dict[str, Any]) -> None:
    ref = reference_from_data(data)
    assert ref.one_take and ref.shot_sec is None and ref.shots_per_minute is None
    assert any("cut length" in line for line in ref.ignored)
    assert ref.word_build == "light_up"


def test_white_page_is_not_a_grade() -> None:
    ref = reference_from_data(GIANT_TYPE)
    assert ref.lightness is None and ref.contrast is None and ref.warmth is None


def test_engine_profile_guesses_are_ignored(tmp_path: Path, styles: dict[str, EditStyle]) -> None:
    file = tmp_path / "reference_analysis.json"
    file.write_text(json.dumps({"reference_profile": _engine_profile()}), encoding="utf-8")
    ref = load_reference_style(file)
    assert ref.source == "engine_profile" and ref.name == "x.mp4"
    assert ref.shot_sec == pytest.approx(2.778, abs=0.001) and ref.warmth == 0.218
    assert ref.camera is None and ref.word_build is None and not ref.move_kinds
    assert "preferred transitions" in " ".join(ref.ignored)
    own = styles["sport_punchy"]
    out = blend_style(own, ref, bpm=120)
    assert out.joins == own.joins and out.type == own.type and out.camera == own.camera
    assert _pace(out.rhythm.body) > _pace(own.rhythm.body)  # it cuts slower


def test_empty_engine_profile_changes_nothing(styles: dict[str, EditStyle]) -> None:
    ref = reference_from_data(ProjectReferenceProfile(references_dir="r").model_dump())
    assert ref.is_empty and ref.shot_sec is None  # its defaults are not measurements
    out = blend_style(styles["vlog"], ref)
    assert out.model_copy(update={"notes": []}) == styles["vlog"]
    assert "holds no measured values" in out.notes[0]


def test_missing_and_strange_values_stay_none() -> None:
    ref = reference_from_data({"measured": {"cuts": None, "colour": "?", "sound": {"bpm": "x"}}})
    assert ref.is_empty and ref.bpm is None
    ref = reference_from_data({"measured": {}, "seen": {"motion": 3, "typography": [None, 5]}})
    assert ref.is_empty


def test_other_files_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="neither"):
        reference_from_data({"hello": 1})
    broken = tmp_path / "x.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON"):
        load_reference_style(broken)
    with pytest.raises(FileNotFoundError):
        load_reference_style(tmp_path / "missing.json")


# --- blending -------------------------------------------------------------------------------------


def test_drawn_reference_lends_rhythm_energy_and_type(styles: dict[str, EditStyle]) -> None:
    own, ref = styles["sport_punchy"], reference_from_data(RUBBER_HOSE, "hose")
    out = blend_style(own, ref, 0.6, bpm=128)
    assert _pace(out.rhythm.body) < 0.8 * _pace(own.rhythm.body)
    assert _pace(out.rhythm.body) <= _pace(out.rhythm.lead)  # the lead stays the calm part
    assert out.sound.density < 0.5 * own.sound.density + 0.1
    assert out.joins.kinds["whip"] < own.joins.kinds["whip"]
    assert out.camera.drift < own.camera.drift  # its camera is locked
    assert out.ramp.ease_in_sec < own.ramp.ease_in_sec
    text = " ".join(out.notes)
    assert "Rhythm" in text and "0.78 s" in text and "its drawing" in text
    assert own == load_styles()["sport_punchy"]  # the original is untouched


def test_strength_goes_from_nothing_to_all(styles: dict[str, EditStyle]) -> None:
    own, ref = styles["vlog"], reference_from_data(RUBBER_HOSE)
    assert blend_style(own, ref, 0.0) == own
    paces = [_pace(blend_style(own, ref, s, 110).rhythm.body) for s in (0.2, 0.5, 0.8, 1.0)]
    assert paces == sorted(paces, reverse=True) and paces[0] > paces[-1]
    assert blend_style(own, ref, 0.3).type.title == own.type.title  # type is not half changed
    assert blend_style(own, ref, 0.6).type.title == "slam"


@pytest.mark.parametrize("name", list(ALL))
@pytest.mark.parametrize("bpm", [None, 72.0, 128.0, 170.0])
def test_every_style_stays_valid(
    name: str, bpm: float | None, styles: dict[str, EditStyle]
) -> None:
    ref = reference_from_data(ALL[name], name)
    beat = 60.0 / (bpm or ref.bpm or 110.0)
    for own in styles.values():
        for strength in (0.3, 0.6, 1.0):
            out = blend_style(own, ref, strength, bpm)  # whole bars are checked by the model
            rhythm = out.rhythm
            assert len(rhythm.body) == len(own.rhythm.body)
            assert sum(rhythm.cold_open) == sum(own.rhythm.cold_open)
            assert sum(rhythm.lead_out) == sum(own.rhythm.lead_out)
            if rhythm != own.rhythm:
                shortest = min(b for p in [*rhythm.body, *rhythm.lead] for b in p) * beat
                assert shortest >= rhythm.min_shot_sec - 1e-6 and shortest >= 0.35
            assert out.look.look in LOOKS and out.joins.share <= 0.6
            assert out.name == own.name and len(out.notes) > len(own.notes)


def test_one_take_reference_leaves_the_rhythm_alone(styles: dict[str, EditStyle]) -> None:
    own = styles["travel_montage"]
    out = blend_style(own, reference_from_data(ARCADE, "arcade"), 0.6, 100)
    assert out.rhythm == own.rhythm
    assert out.joins.share > own.joins.share  # it changes place by moving
    assert any("Not used" in n and "cut length" in n for n in out.notes)


def test_colour_temperature_chooses_among_the_looks(styles: dict[str, EditStyle]) -> None:
    assert set(LOOK_TRAITS) <= set(LOOKS)
    warm_style = styles["travel_montage"]
    cool = blend_style(warm_style, reference_from_data(RUBBER_HOSE), 0.8, 110)
    assert LOOK_TRAITS[cool.look.look][0] < LOOK_TRAITS[warm_style.look.look][0]
    warm = ReferenceStyle(
        name="sunset", source="reference_style/1", kind="footage", warmth=0.8, saturation=0.6,
        contrast=0.85, lightness=50.0,
    )  # fmt: skip
    out = blend_style(styles["vlog"], warm, 0.8)
    assert LOOK_TRAITS[out.look.look][0] > LOOK_TRAITS["clean"][0] + 1.5
    assert any("warm colours" in n for n in out.notes)


# --- comparing ------------------------------------------------------------------------------------


def _report(lengths: list[float], cues: int = 3) -> PictureReport:
    shots, at = [], 0.0
    for i, length in enumerate(lengths):
        shots.append(ShotReading(index=i, asset_id="a", start_sec=at, end_sec=at + length))
        at += length
    checks = [
        PictureCheck(name="moves_between_shots", label="m", passed=True, score=1.0, detail="",
                     measured={"share": 0.2}),
        PictureCheck(name="designed_sounds", label="s", passed=True, score=1.0, detail="",
                     measured={"cues": cues}),
    ]  # fmt: skip
    look = ReelLook(
        picture_change=11.0, lightness=[5, 30, 52, 70, 90], chroma=18.0,
        share_by_hue={"cyan_teal": 0.05, "blue": 0.1, "violet_purple": 0.0,
                      "pink_red_orange_skin": 0.2, "neutral": 0.4},
    )  # fmt: skip
    return PictureReport(
        video_path="x.mp4", fps=30.0, duration_sec=at, passed=True, overall_score=1.0,
        checks=checks, shots=shots, look=look,
    )  # fmt: skip


def test_comparison_says_what_is_close_and_what_cannot_be_compared() -> None:
    rows = {
        r.what: r
        for r in compare_with_reference(
            _report([0.7, 0.8, 0.8, 1.6, 0.7]), reference_from_data(RUBBER_HOSE)
        )
    }
    assert rows["Time until the next picture, mean"].verdict == "close"
    assert rows["Joins that are more than a cut"].verdict == "close"
    assert rows["Warm minus cool colours (-1 to 1)"].verdict == "different"
    assert rows["Sounds beside the music"].verdict == "different"
    assert rows["Saturation (0 to 1)"].verdict == "not comparable"
    assert rows["New words"].verdict == "not comparable" and "reel" in rows["New words"].why
    assert rows["Drawing, characters and lettering"].verdict == "not comparable"


def test_comparison_does_not_compare_cuts_with_one_take() -> None:
    rows = compare_with_reference(_report([1.0, 2.0]), reference_from_data(ARCADE))
    assert rows[0].verdict == "not comparable" and "without cuts" in rows[0].why


def test_comparison_takes_a_profile_or_plain_numbers() -> None:
    ref = reference_from_data(RUBBER_HOSE)
    same = compare_with_reference(ref, ref)
    assert not [r for r in same if r.verdict == "different"]
    rows = compare_with_reference({"shot_sec": 3.0, "unknown": 1}, ref)
    assert rows[0].verdict == "different" and rows[1].verdict == "not comparable"
    with pytest.raises(TypeError):
        compare_with_reference(3, ref)  # type: ignore[arg-type]
