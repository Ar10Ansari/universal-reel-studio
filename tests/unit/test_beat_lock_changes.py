"""A beat-locked reel stays honest when its music, pace or shots change after planning."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.cli.main import _beat_line
from app.config.settings import AppSettings
from app.models.plan import EditDecisionPlan
from app.models.qc import BeatSyncMeasure, CreativeQCReport
from app.orchestrator.pipeline import _beat_recut_fields
from engine.creative_director.beat_plan import decisions_after_retime, retime_kept_timeline
from engine.music_intelligence.models import MusicCandidate
from engine.music_intelligence.tempo import BeatGrid, DropPoint, GridBlock, MusicSection
from engine.quality_control.beat_sync_check import measure_beat_sync
from engine.rendering.reports import write_reel_creative_report
from tests.unit.test_director_beat_plan import _build, _candidate

MIX = "licensed_music_mix"


def _variant(
    bpm: float = 128.0, first_beat: float = 0.30, drop_beat: int = 96, with_grid: bool = True
) -> MusicCandidate:
    """Another licensed track: its own file, tempo, beat phase and drop."""
    base = _candidate()
    assert base.analysis is not None
    period = 60.0 / bpm
    drop_sec = first_beat + drop_beat * period
    bar16 = 16 * period
    analysis = base.analysis.model_copy(
        update={
            "beat_grid": BeatGrid(bpm, period, first_beat, first_beat, 0.9, 200.0),
            "sections": [
                MusicSection(first_beat, drop_sec, -20.0, 0.1, "breakdown"),
                MusicSection(drop_sec, 200.0, -9.0, 0.9, "drop", 11.0),
            ],
            "grid_drops": [DropPoint(drop_sec, drop_beat, 11.0)],
            "grid_blocks": [
                GridBlock(first_beat + k * bar16, first_beat + (k + 1) * bar16, 3.0, 0.8)
                for k in range(24)
            ],
        }
    )
    return base.model_copy(
        update={
            "candidate_id": "usr_other",
            "track_path": "D:/fake/other.wav",
            "analysis": analysis if with_grid else None,
        }
    )


def _apply(plan: EditDecisionPlan, track: MusicCandidate | None, mode: str) -> EditDecisionPlan:
    path = track.track_path if track is not None and mode == MIX else None
    timing, changes, note = retime_kept_timeline(plan, mode, path, track)
    sound = plan.sound_design.model_copy(update={**timing, "music_track_path": path})
    return plan.model_copy(update={**changes, "sound_design": sound, "beat_note": note or ""})


def test_same_track_keeps_its_timing() -> None:
    plan = _build()
    same = retime_kept_timeline(plan, MIX, plan.sound_design.music_track_path, _candidate())
    assert same == ({}, {}, None)


def test_leaving_the_music_mix_drops_the_lock_and_restores_camera_sound() -> None:
    plan = _build()
    # Under the music, shots are muted or levelled down.
    assert any(s.mute_audio or s.audio_gain_db != 0.0 for s in plan.timeline_segments)
    after = _apply(plan, None, "clean_export")
    assert after.beat_lock is None and "no longer carries music" in after.beat_note
    assert all(not s.mute_audio and s.audio_gain_db == 0.0 for s in after.timeline_segments)
    sd = after.sound_design
    assert sd.music_start_sec == 0.0 and sd.music_bpm is None and sd.music_first_beat_sec is None
    before = [s.output_duration_sec for s in plan.timeline_segments]
    assert [s.output_duration_sec for s in after.timeline_segments] == before
    assert measure_beat_sync(after, None) is None  # nothing left to hold the cuts to


def test_a_track_at_another_tempo_drops_the_lock_and_its_old_timing() -> None:
    plan = _build()
    after = _apply(plan, _variant(bpm=120.0), MIX)
    assert after.beat_lock is None
    assert "128.0 BPM" in after.beat_note and "120.0 BPM" in after.beat_note
    sd = after.sound_design
    # The old in-point and grid belong to the old track: none of it is carried over.
    assert sd.music_start_sec == 0.0 and sd.music_bpm is None and sd.music_first_beat_sec is None
    assert after.timeline_segments == plan.timeline_segments  # shots stay as planned


def test_a_same_tempo_track_keeps_the_lock_and_puts_its_drop_on_the_key_moment() -> None:
    plan = _build()
    lock = plan.beat_lock
    assert lock is not None and lock.hero_time_sec is not None
    other = _variant(first_beat=0.30, drop_beat=96)
    after = _apply(plan, other, MIX)
    kept = after.beat_lock
    assert kept is not None and kept.drop_synced and kept.music_candidate_id == "usr_other"
    period = 60.0 / 128.0
    drop_sec = 0.30 + 96 * period
    sd = after.sound_design
    assert kept.drop_track_sec == pytest.approx(drop_sec, abs=1e-3)
    assert sd.music_start_sec + lock.hero_time_sec == pytest.approx(drop_sec, abs=1e-3)
    assert sd.music_first_beat_sec == pytest.approx(0.30) and sd.music_fade_in_sec == 0.2
    beats_in = (sd.music_start_sec - 0.30) / period
    assert abs(beats_in - round(beats_in)) < 1e-3  # the reel still starts on a beat
    sync = measure_beat_sync(after, None)
    assert sync is not None and sync.planned_on_grid == 1.0


@pytest.mark.parametrize(("bpm", "kept"), [(128.05, True), (127.96, True), (128.2, False)])
def test_same_tempo_means_under_half_a_frame_of_drift_over_the_reel(bpm: float, kept: bool) -> None:
    plan = _build()
    after = _apply(plan, _variant(bpm=bpm), MIX)
    assert (after.beat_lock is not None) is kept
    if kept:
        sync = measure_beat_sync(after, None)
        assert sync is not None and sync.planned_on_grid == 1.0
        assert after.sound_design.music_bpm == pytest.approx(bpm)


def test_a_track_without_a_beat_grid_drops_the_lock() -> None:
    plan = _build()
    after = _apply(plan, _variant(with_grid=False), MIX)
    assert after.beat_lock is None and "no measured beat grid" in after.beat_note
    assert after.sound_design.music_start_sec == 0.0


def test_a_plan_without_a_lock_starts_a_new_track_from_its_beginning() -> None:
    classic = _build(candidate=_candidate(with_grid=False))
    assert classic.beat_lock is None
    stale = classic.model_copy(
        update={"sound_design": classic.sound_design.model_copy(update={"music_start_sec": 22.5})}
    )
    timing, changes, note = retime_kept_timeline(stale, MIX, "D:/fake/other.wav", _variant())
    assert timing["music_start_sec"] == 0.0 and changes == {}
    # The note must not go on saying whatever an earlier change left behind.
    assert note is not None and note.startswith("Not cut on the beat: the cuts were kept")


def test_the_plan_says_why_it_was_or_was_not_cut_on_the_beat() -> None:
    assert _build().beat_note.startswith("Cut on the beat: drop at")
    refused = _build(candidate=_candidate(with_grid=False))
    assert refused.beat_note == "Not cut on the beat: the track has no measured beat grid."


def test_a_pace_recut_replaces_what_follows_the_cuts_and_keeps_the_reels_own_choices() -> None:
    kept = _build().model_copy(update={"hook_text": "One more turn", "color_grade": "warm_dusk"})
    kept = kept.model_copy(
        update={"sound_design": kept.sound_design.model_copy(update={"music_intensity": 0.7})}
    )
    recut = _build(beat_pace=1)
    merged = kept.model_copy(update=_beat_recut_fields(kept, recut))
    assert merged.timeline_segments == recut.timeline_segments
    assert len(merged.timeline_segments) > len(kept.timeline_segments)  # faster: more shots
    assert merged.beat_lock is not None and merged.beat_lock.pace == 1
    assert merged.hook_text == "One more turn" and merged.color_grade == "warm_dusk"
    assert merged.graphics == kept.graphics and merged.captions == kept.captions
    assert merged.sound_design.music_intensity == 0.7
    assert merged.sound_design.sfx_cues == recut.sound_design.sfx_cues
    assert merged.creative_direction is not None and recut.creative_direction is not None
    cuts = merged.creative_direction.beat_sync_decisions
    assert cuts == recut.creative_direction.beat_sync_decisions
    assert merged.target_duration_sec == pytest.approx(kept.target_duration_sec, abs=2e-3)
    sync = measure_beat_sync(merged, None)
    assert sync is not None and sync.planned_on_grid == 1.0


def _review(plan: EditDecisionPlan) -> CreativeQCReport:
    return CreativeQCReport(
        reel_id=plan.reel_id,
        output_path="reel.mp4",
        technical_passed=True,
        creative_passed=True,
        overall_score=0.9,
        beat_sync=BeatSyncMeasure(
            planned_cuts=20,
            planned_on_grid=1.0,
            music_phase_worst_ms=6.6,
            music_phase_spread_ms=2.1,
        ),
    )


def test_command_line_says_how_the_reel_sits_on_the_beat() -> None:
    plan = _build()
    plain = _beat_line(plan, None)
    assert plain == "cut on the beat at 128.0 BPM, drop on the key moment at 7.5s"
    measured = _beat_line(plan, _review(plan))
    assert measured.endswith("audible beat within 7 ms of the cuts")
    classic = _build(candidate=_candidate(with_grid=False))
    assert _beat_line(classic, None).startswith("Not cut on the beat: the track has no measured")


def test_report_carries_the_beat_note_and_the_measurement(tmp_path: Path) -> None:
    settings = AppSettings(workspace_root=tmp_path / "ws")
    settings.ensure_runtime_dirs()
    plan = _build()
    project = SimpleNamespace(project_id=plan.project_id)
    json_path, md_path = write_reel_creative_report(
        plan, project, settings, creative_qc=_review(plan)
    )
    text = md_path.read_text(encoding="utf-8")
    assert "- **Beat cut:** Cut on the beat: drop at" in text
    # The share of cuts on a beat is the plan's own figure and is labelled as such.
    assert "- **Planned:** 100% of 20 cuts on a beat" in text
    assert "- **Measured on the render:** audible beat within 7 ms of the planned beats" in text
    assert "(wanders 2 ms over the reel)" in text
    stored = json_path.read_text(encoding="utf-8")
    assert '"beat_lock": {' in stored and '"beat_note": "Cut on the beat' in stored


def test_camera_sound_comes_back_when_music_goes_after_the_lock_was_already_dropped() -> None:
    plan = _build()
    assert plan.bed_levels
    levelled = [(s.mute_audio, s.audio_gain_db) for s in plan.timeline_segments]
    # Step 1: another track at another tempo. The lock goes, the music stays, so do the levels.
    other = _apply(plan, _variant(bpm=120.0), MIX)
    assert other.beat_lock is None and other.bed_levels
    assert [(s.mute_audio, s.audio_gain_db) for s in other.timeline_segments] == levelled
    # Step 2: music off. Without a lock the levels used to stay ducked for a bed that is gone.
    off = _apply(other, None, "clean_export")
    assert all(not s.mute_audio and s.audio_gain_db == 0.0 for s in off.timeline_segments)
    assert not off.bed_levels and "Camera sound restored" in off.beat_note


def test_a_classic_plan_keeps_its_own_levels_when_music_is_switched_off() -> None:
    classic = _build(candidate=_candidate(with_grid=False))
    assert classic.beat_lock is None and not classic.bed_levels
    boosted = classic.model_copy(
        update={
            "timeline_segments": [
                s.model_copy(update={"audio_gain_db": 4.0}) for s in classic.timeline_segments
            ]
        }
    )
    _timing, changes, note = retime_kept_timeline(boosted, "clean_export", None, None)
    assert "timeline_segments" not in changes  # +4 dB on a quiet clip is the editor's choice
    assert note == "Not cut on the beat: the reel carries no music."


def test_stored_beat_decisions_follow_what_happens_to_the_lock() -> None:
    plan = _build()
    assert plan.creative_direction is not None
    kinds = {d.decision_type for d in plan.creative_direction.beat_sync_decisions}
    assert {"beat_cut", "drop_transition"} <= kinds
    # Music off: nothing may go on claiming cuts on beats or a drop on the key moment.
    _timing, changes, _note = retime_kept_timeline(plan, "clean_export", None, None)
    left = decisions_after_retime(plan, changes)
    assert left is not None
    assert not {d.decision_type for d in left} & {"beat_cut", "drop_transition"}
    assert not any("pinned to this beat" in d.rationale for d in left)
    # Same tempo, but the new track's drop cannot be used: the drop line is rewritten.
    no_drop = _variant(drop_beat=4)  # the key moment sits on beat 16: the start would be < 0
    _timing, changes, _note = retime_kept_timeline(plan, MIX, no_drop.track_path, no_drop)
    assert changes["beat_lock"] is not None and not changes["beat_lock"].drop_synced
    kept = decisions_after_retime(plan, changes)
    assert kept is not None and len(kept) == len(plan.creative_direction.beat_sync_decisions)
    drop_lines = [d.rationale for d in kept if d.decision_type == "drop_transition"]
    assert drop_lines == ["Strongest moment placed on a bar line (the track has no usable drop)"]
    # Same track: nothing changed, nothing to rewrite.
    assert decisions_after_retime(plan, {}) is None


def test_report_and_command_line_say_when_the_beat_is_not_in_the_sound(tmp_path: Path) -> None:
    settings = AppSettings(workspace_root=tmp_path / "ws")
    settings.ensure_runtime_dirs()
    plan = _build()
    review = _review(plan)
    review.beat_sync = BeatSyncMeasure(
        planned_cuts=20, planned_on_grid=1.0, music_beat_found=False,
        picture_cuts_found=17, picture_cuts_unmatched=2,
    )  # fmt: skip
    project = SimpleNamespace(project_id=plan.project_id)
    _json_path, md_path = write_reel_creative_report(plan, project, settings, creative_qc=review)
    text = md_path.read_text(encoding="utf-8")
    assert "- **Planned:** 100% of 20 cuts on a beat" in text
    assert "- **Measured on the render:** the music's beat was not found in the sound" in text
    assert "17 of 20 planned cuts seen in the picture" in text
    assert _beat_line(plan, review).endswith("the music's beat was not found in the rendered sound")
    # Not measured at all is said as such, and is no claim either way.
    review.beat_sync = BeatSyncMeasure(planned_cuts=20, planned_on_grid=1.0)
    _json_path, md_path = write_reel_creative_report(plan, project, settings, creative_qc=review)
    assert "- **Measured on the render:** audible beat not measured" in md_path.read_text("utf-8")
    assert _beat_line(plan, review) == _beat_line(plan, None)
