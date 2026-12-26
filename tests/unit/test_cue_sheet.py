"""Tests for the cue sheet: what gets a sound, where it lands, and how the music rides."""

from __future__ import annotations

import itertools
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from app.models.common import PlatformTarget
from app.models.motion import GainPoint, JoinHalf, Punch
from app.models.plan import (
    BeatLock,
    CaptionLine,
    CaptionSpec,
    EditDecisionPlan,
    GraphicOverlaySpec,
    GraphicType,
    SoundDesignSpec,
    TimelineSegmentPlan,
)
from engine.audio_intelligence.cue_sheet import (
    BREATH_SEC,
    MIN_GAP_SEC,
    Cue,
    build_cue_sheet,
    music_curve_filter,
    render_cue_stem,
)
from engine.audio_intelligence.impacts import ImpactEvent
from engine.audio_intelligence.sfx_synth import CATALOGUE, FILE_PEAK_DB, SR, DesignedSound
from engine.creative_director.edit_style import EditStyle, SoundStyle
from engine.music_intelligence.tempo import MusicSection

BEAT = 0.5  # 120 BPM
TRACK_IN = 40.0  # track time at the start of the reel
HERO = 8.0

# Track time: a build-up without bass, then the drop at 48 s = 8 s into the reel.
SECTIONS = [
    MusicSection(0.0, 32.0, -13.0, 0.9, "main"),
    MusicSection(32.0, 48.0, -24.4, 0.0, "buildup"),
    MusicSection(48.0, 90.0, -12.5, 0.9, "drop", 11.9),
]
STEADY = [MusicSection(0.0, 90.0, -13.0, 0.9, "main")]
HITS = {"clip": [ImpactEvent(1.0, 0.8, -6.0, 0.9)]}


def _segment(sec: float, **extra: object) -> TimelineSegmentPlan:
    return TimelineSegmentPlan.model_validate(
        {"asset_id": "clip", "source_in": 0.5, "source_out": 0.5 + sec, "rationale": "test",
         **extra}
    )  # fmt: skip


def _plan(
    joins: dict[int, tuple[str, str]] | None = None, music: bool = True, lock: bool = True,
    pinned: list[int] | None = None, shots: int = 16, **extra: object,
) -> EditDecisionPlan:  # fmt: skip
    """``shots`` shots of one second; the hero hit is half a second into shot 7's successor."""
    segments = [_segment(1.0) for _ in range(shots)]
    for i, (kind, direction) in (joins or {}).items():
        half = JoinHalf.model_validate({"kind": kind, "direction": direction})
        segments[i - 1] = segments[i - 1].model_copy(update={"join_out": half})
        segments[i] = segments[i].model_copy(update={"join_in": half})
    sound = SoundDesignSpec(
        music_output_mode="licensed_music_mix" if music else "clean_export",
        music_track_path="song.mp3" if music else None, music_license_verified=music,
        music_start_sec=TRACK_IN, music_bpm=60.0 / BEAT, music_first_beat_sec=0.0,
    )  # fmt: skip
    beat_lock = BeatLock(
        bpm=60.0 / BEAT, beat_period_sec=BEAT, total_beats=shots / BEAT, hero_index=8,
        hero_time_sec=HERO, drop_synced=True, pinned_indices=pinned or [],
    ) if lock else None  # fmt: skip
    return EditDecisionPlan.model_validate({
        "reel_id": "reel", "project_id": "p", "title": "t", "genre": "sports",
        "platform_targets": [PlatformTarget.INSTAGRAM_REELS], "target_duration_sec": shots,
        "style_preset": "x", "hook_rationale": "test", "timeline_segments": segments,
        "sound_design": sound, "beat_lock": beat_lock, **extra,
    })  # fmt: skip


def _style(**sound: float) -> EditStyle:
    return EditStyle(name="test", sound=SoundStyle.model_validate({"density": 1.0, **sound}))


def _named(cues: list[Cue], start: str) -> list[Cue]:
    return [c for c in cues if str(c["cue"]).startswith(start)]


def _gain_at(curve: list[GainPoint], t: float) -> float:
    return float(np.interp(t, [p.t for p in curve], [p.gain_db for p in curve]))


# --- cues --------------------------------------------------------------------------------------


def test_every_cue_puts_its_peak_on_the_event() -> None:
    plan = _plan({2: ("whip", "left"), 11: ("push", "none")}, pinned=[4, 12])
    cues, _ = build_cue_sheet(plan, _style(), SECTIONS, HITS)
    assert cues == sorted(cues, key=lambda c: float(c["time_sec"]))
    for cue in cues:
        assert set(cue) == {"cue", "time_sec", "gain_db", "pan", "peak_at_sec", "kind", "why"}
        assert all(isinstance(v, str | int | float) for v in cue.values())
        spec = CATALOGUE[str(cue["cue"])]
        assert float(cue["time_sec"]) + spec.peak_sec == pytest.approx(float(cue["peak_at_sec"]))
        assert float(cue["time_sec"]) >= 0.0
    assert [c["peak_at_sec"] for c in _named(cues, "whoosh")] == pytest.approx([2.0, 11.0])


@pytest.mark.parametrize(
    ("kind", "direction", "start"),
    [("whip", "left", "whoosh_short_rl_"), ("whip", "right", "whoosh_short_lr_"),
     ("whip", "up", "whoosh_short_"), ("push", "none", "whoosh_push_"),
     ("pull", "none", "whoosh_pull_"), ("spin", "ccw", "whoosh_spin_ccw_"),
     ("flash", "none", "flash_"), ("shake", "none", "shake_"),
     ("dip", "none", "reverse_swell_short_")],
)  # fmt: skip
def test_the_sound_of_a_move_follows_the_move(kind: str, direction: str, start: str) -> None:
    cues, _ = build_cue_sheet(_plan({11: (kind, direction)}), _style(), SECTIONS, {})
    joins = [c for c in cues if c["kind"] == "join"]
    assert len(joins) == 1 and str(joins[0]["cue"]).startswith(start)


def test_the_drop_gets_its_layers_and_a_breath_before_it() -> None:
    cues, _ = build_cue_sheet(_plan(), _style(), SECTIONS, {})
    at = {str(c["cue"]).rsplit("_", 1)[0]: float(c["peak_at_sec"]) for c in cues}
    assert at["impact"] == at["sub_drop"] == HERO
    riser = _named(cues, "riser")[0]
    assert float(riser["peak_at_sec"]) == pytest.approx(HERO - BREATH_SEC)
    assert CATALOGUE[str(riser["cue"])].length_sec == pytest.approx(4 * BEAT)
    # Under the drop: the bed is about -9.8 dB, the drop -12.5 dB, the riser stays below both.
    assert float(riser["gain_db"]) + FILE_PEAK_DB < -20.0


def test_steady_music_gets_no_dip_and_no_sub() -> None:
    plan = _plan()
    assert plan.beat_lock is not None
    lock = plan.beat_lock.model_copy(update={"drop_synced": False})
    cues, curve = build_cue_sheet(
        plan.model_copy(update={"beat_lock": lock}), _style(), STEADY, {}
    )
    assert curve == []
    assert _named(cues, "impact") and _named(cues, "reverse_swell")
    assert not _named(cues, "riser") and not _named(cues, "sub_drop")


def test_without_music_nothing_builds_up() -> None:
    plan = _plan({3: ("whip", "left")}, music=False)
    cues, curve = build_cue_sheet(plan, _style(), SECTIONS, {})
    assert curve == []
    assert {str(c["cue"]).split("_")[0] for c in cues} == {"whoosh", "impact"}


@pytest.mark.parametrize("sections", [SECTIONS, []])
def test_without_a_beat_lock(sections: list[MusicSection]) -> None:
    plan = _plan({3: ("whip", "left")}, lock=False)
    cues, _ = build_cue_sheet(plan, _style(), sections, {})
    assert _named(cues, "whoosh")
    # The cut at 8 s falls on the song's own drop, so it is treated as one.
    assert bool(_named(cues, "riser")) == bool(sections)
    off = _plan(lock=False, music=False)
    assert build_cue_sheet(off, _style(), sections, {}) == ([], [])


def test_importance_settles_a_collision_not_the_clock() -> None:
    title = GraphicOverlaySpec(
        overlay_id="t", graphic_type=GraphicType.CALLOUT, start_sec=1.8, end_sec=3.5, title="x",
        rationale="test",
    )  # fmt: skip
    plan = _plan({2: ("whip", "left")}, graphics=[title])
    cues, _ = build_cue_sheet(plan, _style(), STEADY, {})
    near = [c for c in cues if 1.6 < float(c["peak_at_sec"]) < 2.4]
    assert [c["kind"] for c in near] == ["join"]  # the earlier, smaller sound lost


def test_supporting_sounds_keep_their_distance_and_take_turns() -> None:
    joins = {i: ("whip", "left") for i in range(1, 16) if i != 8}
    cues, _ = build_cue_sheet(_plan(joins, pinned=list(range(16))), _style(), SECTIONS, HITS)
    support = sorted(float(c["peak_at_sec"]) for c in cues if c["kind"] != "drop")
    assert all(b - a >= MIN_GAP_SEC - 1e-6 for a, b in itertools.pairwise(support))
    assert all(abs(t - HERO) >= MIN_GAP_SEC - 1e-6 for t in support)
    names = [str(c["cue"]) for c in _named(cues, "whoosh")]
    assert len(names) > 8 and all(a != b for a, b in itertools.pairwise(names))


def test_real_hits_stay_the_star() -> None:
    plan = _plan(pinned=list(range(16)))
    cues, _ = build_cue_sheet(plan, _style(), SECTIONS, HITS)
    hits = [c for c in cues if c["kind"] == "hit"]
    assert 0 < len(hits) <= 8  # not every one of the fifteen
    assert all(float(c["gain_db"]) + FILE_PEAK_DB <= -14.0 for c in hits)
    assert all((float(c["peak_at_sec"]) % 1.0) == pytest.approx(0.5) for c in hits)


def test_density_thins_out_the_small_things_first() -> None:
    plan = _plan({2: ("whip", "left"), 11: ("push", "none"), 13: ("whip", "right")},
                 pinned=[4, 5, 10, 12, 14])  # fmt: skip
    counts = []
    for density in (0.0, 0.3, 0.6, 1.0):
        cues, _ = build_cue_sheet(plan, _style(density=density), SECTIONS, HITS)
        counts.append(len(cues))
    assert counts[0] == 0 and counts == sorted(counts) and counts[3] > counts[1]
    cues, _ = build_cue_sheet(plan, _style(density=0.65), SECTIONS, HITS)
    assert len(_named(cues, "whoosh")) == 3  # the moves all keep theirs


def test_nothing_plays_over_speech() -> None:
    joins = {2: ("whip", "left"), 5: ("whip", "right"), 12: ("push", "none")}
    line = CaptionLine(start_sec=4.6, end_sec=6.9, text="listen")
    plan = _plan(joins, captions=CaptionSpec(lines=[line]))
    cues, _ = build_cue_sheet(plan, _style(), SECTIONS, {}, speech=[(11.5, 12.5)])
    assert [float(c["peak_at_sec"]) for c in _named(cues, "whoosh")] == [2.0]
    riser = _named(cues, "riser")[0]
    assert float(riser["time_sec"]) >= 6.9  # shortened to start after the last word


def test_bass_only_sits_on_the_grid() -> None:
    plan = _plan()
    sound = plan.sound_design.model_copy(update={"music_first_beat_sec": 0.1})
    cues, _ = build_cue_sheet(plan.model_copy(update={"sound_design": sound}), _style(), SECTIONS)
    assert not any(CATALOGUE[str(c["cue"])].low_end for c in cues)
    assert any(c["kind"] == "drop" and c["peak_at_sec"] == HERO for c in cues)


def test_punches_mark_the_hits_of_an_unlocked_plan() -> None:
    plan = _plan(lock=False, music=False)
    plan.timeline_segments[3] = _segment(1.0, punches=[Punch(t=0.5)])
    cues, _ = build_cue_sheet(plan, _style(), [], {})
    assert [(c["kind"], c["peak_at_sec"]) for c in cues] == [("hit", 3.5)]


# --- the music's curve ---------------------------------------------------------------------------


def test_curve_lifts_the_lead_eases_back_and_dips_shortly() -> None:
    _, curve = build_cue_sheet(_plan(), _style(lead_lift_db=5.0, dip_db=-10.0), SECTIONS, {})
    times = [p.t for p in curve]
    assert times == sorted(times)
    lift = _gain_at(curve, 0.0)
    assert 0.5 <= lift <= 5.0
    assert _gain_at(curve, HERO - BEAT) < lift
    assert _gain_at(curve, HERO - 0.1) == pytest.approx(-10.0)
    assert _gain_at(curve, HERO) == _gain_at(curve, 15.0) == 0.0
    low = [t for t in np.arange(0.0, 16.0, 0.01) if _gain_at(curve, float(t)) < -3.0]
    assert low[-1] - low[0] < 1.2


def test_a_lead_that_is_loud_enough_is_left_alone() -> None:
    level = [MusicSection(0.0, 48.0, -14.0, 0.8, "main"), SECTIONS[2]]
    _, curve = build_cue_sheet(_plan(), _style(dip_beats=0.0), level, {})
    assert curve == []


def test_sections_are_read_in_track_time() -> None:
    late = [MusicSection(s.start_sec + 100.0, s.end_sec + 100.0, s.energy_db, s.low_band_ratio,
                         s.label) for s in SECTIONS]  # fmt: skip
    plan = _plan()
    sound = plan.sound_design.model_copy(update={"music_start_sec": TRACK_IN + 100.0})
    moved = plan.model_copy(update={"sound_design": sound})
    assert build_cue_sheet(moved, _style(), late, {}) == build_cue_sheet(
        plan, _style(), SECTIONS, {}
    )


CURVES = [
    [GainPoint(t=0.0, gain_db=5.0), GainPoint(t=1.0, gain_db=5.0), GainPoint(t=1.5, gain_db=1.0),
     GainPoint(t=1.62, gain_db=-10.0), GainPoint(t=1.97, gain_db=-10.0),
     GainPoint(t=1.994, gain_db=0.0)],
    [GainPoint(t=0.5, gain_db=-30.0), GainPoint(t=0.51, gain_db=6.0)],
    [GainPoint(t=0.0, gain_db=-3.0)],
]  # fmt: skip


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")
@pytest.mark.parametrize("points", CURVES)
def test_curve_filter_is_exact_in_ffmpeg(tmp_path: Path, points: list[GainPoint]) -> None:
    chain = music_curve_filter(points)
    assert chain is not None and len(chain) < 1000
    flat = tmp_path / "flat.wav"
    wavfile.write(flat, SR, np.full((SR * 5 // 2, 2), 0.25, dtype=np.float32))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(flat), "-filter_complex", f"[0:a]{chain}[a]",
         "-map", "[a]", "-f", "f32le", "-"], capture_output=True, check=True,
    ).stdout  # fmt: skip
    out = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    assert len(out) == SR * 5 // 2
    heard = 20.0 * np.log10(out[:, 0] / 0.25)
    wanted = np.interp(np.arange(len(out)) / SR, [p.t for p in points], [p.gain_db for p in points])
    assert float(np.max(np.abs(heard - wanted))) < 0.2


def test_curve_filter_of_nothing_is_none() -> None:
    assert music_curve_filter([]) is None
    flat = [GainPoint(t=0.0, gain_db=0.0), GainPoint(t=4.0, gain_db=0.0)]
    assert music_curve_filter(flat) is None


# --- the stem ------------------------------------------------------------------------------------


@pytest.fixture()
def click(tmp_path: Path) -> dict[str, DesignedSound]:
    """A sound that is a single full sample after 100 samples of silence."""
    data = np.zeros((4800, 2), dtype=np.float32)
    data[100] = 0.5
    path = tmp_path / "click.wav"
    wavfile.write(path, SR, data)
    return {"click": DesignedSound("click", path, "tick", 100 / SR, 0.1, "centre", False,
                                   -6.0, -30.0, -30.0)}  # fmt: skip


def test_stem_is_sample_accurate_and_as_long_as_the_reel(
    tmp_path: Path, click: dict[str, DesignedSound]
) -> None:
    cues: list[Cue] = [
        {"cue": "click", "time_sec": 0.5 - 100 / SR, "gain_db": -6.0},
        {"cue": "click", "time_sec": 1.0, "gain_db": 0.0, "pan": 1.0},
        {"cue": "click", "time_sec": 1.99, "gain_db": 0.0, "pan": 0.0},  # cut by the reel's end
    ]
    out = render_cue_stem(cues, click, 2.0, tmp_path / "deep" / "stem.wav")
    rate, x = wavfile.read(out)
    assert (rate, x.dtype, x.shape) == (SR, np.float32, (2 * SR, 2))
    assert x[SR // 2, 0] == pytest.approx(0.5 * 10 ** (-6 / 20), abs=1e-5)
    assert x[SR + 100, 0] == pytest.approx(0.0, abs=1e-6)
    assert x[SR + 100, 1] == pytest.approx(0.5 * np.sqrt(2.0), abs=1e-5)
    assert np.count_nonzero(np.abs(x) > 1e-5) == 5


def test_stem_without_cues_is_silence(tmp_path: Path) -> None:
    _, x = wavfile.read(render_cue_stem([], {}, 1.5, tmp_path / "s.wav"))
    assert x.shape == (72000, 2) and not x.any()


def test_a_cue_that_cannot_play_is_an_error(
    tmp_path: Path, click: dict[str, DesignedSound]
) -> None:
    with pytest.raises(ValueError, match="wosh"):
        render_cue_stem([{"cue": "wosh", "time_sec": 0.0}], click, 1.0, tmp_path / "s.wav")
    with pytest.raises(ValueError, match="outside"):
        render_cue_stem([{"cue": "click", "time_sec": 3.0}], click, 1.0, tmp_path / "s.wav")
    assert not (tmp_path / "s.wav").exists()
