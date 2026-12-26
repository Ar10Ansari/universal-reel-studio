"""The automatic director plans on the real beat grid when a gridded licensed track is mixed."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.models.analysis import GenrePrediction
from app.models.common import GraphicsIntensity, PlatformTarget
from app.models.media import TranscriptSegment
from app.models.plan import EditDecisionPlan
from app.models.project import BrandConfig, ProjectResponse
from engine.creative_director.director import build_edit_decision_plan
from engine.genre_detection.registry import GenreRegistry
from engine.music_intelligence import get_default_music_directions
from engine.music_intelligence.models import MusicCandidate, MusicMood, MusicTrackAnalysis
from engine.reel_planner.planner import ReelPlanDraft
from engine.rendering.assemble import plan_layout
from tests.unit.test_beat_planner import PERIOD, _footage, _grid, _music


def _candidate(with_grid: bool = True, duration: float = 200.0) -> MusicCandidate:
    sections, drops, blocks = _music()
    analysis = MusicTrackAnalysis(
        track_id="trk",
        title="Night Drive",
        duration_sec=duration,
        bpm_estimate=128.0,
        avg_energy=0.8,
        primary_mood=MusicMood.ENERGETIC,
        beat_grid=_grid(duration) if with_grid else None,
        sections=sections if with_grid else [],
        grid_drops=drops if with_grid else [],
        grid_blocks=blocks if with_grid else [],
        analysis_version=2 if with_grid else 0,
    )
    return MusicCandidate(
        candidate_id="usr_night",
        title="Night Drive",
        artist="Local Artist",
        source_type="user_uploaded",
        genre_tags=["sports"],
        target_mood=MusicMood.ENERGETIC,
        bpm=128.0,
        bpm_range=(114, 142),
        energy_level=0.8,
        analysis=analysis,
        track_path="D:/fake/night_drive.wav",
        license_status="user_verified",
        license_verified=True,
        licensing_notes="CC BY 4.0 - Local Artist",
        embed_allowed=True,
    )


def _build(
    candidate: MusicCandidate | None = None, speech: bool = False, **kw: object
) -> EditDecisionPlan:
    assets, scenes, audio, cands = _footage(12)
    if speech:
        said = TranscriptSegment(start_sec=0.0, end_sec=20.0, text="we talk all the way through")
        audio = [a.model_copy(update={"transcript_segments": [said]}) for a in audio]
    project = ProjectResponse(
        project_id="proj_beat",
        name="Studio Session",
        source_folder="D:/footage",
        requested_reels=1,
        platforms=[PlatformTarget.INSTAGRAM_REELS],
        graphics_intensity=GraphicsIntensity.DYNAMIC,
        brand=BrandConfig(creator_name="Apex", handle="@apex"),
        manual_genre_override=kw.pop("genre_override", None),  # type: ignore[arg-type]
        music_selection_mode=kw.pop("selection_mode", "ai_auto"),  # type: ignore[arg-type]
    )
    draft = ReelPlanDraft(
        reel_id="proj_beat_reel_01",
        reel_index=1,
        title="Studio Session",
        candidates=cands,
        target_duration_sec=30.0,
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
    )
    cand = candidate or _candidate()
    return build_edit_decision_plan(
        project=project,
        genre_prediction=GenrePrediction(scores={"sports": 0.9}, primary_genre="sports"),
        registry=GenreRegistry.load_from_directory(Path("config/genres")),
        draft=draft,
        assets=assets,
        scenes=scenes,
        audio_analyses=audio,
        **{"music_candidates": [cand], "selected_music_id": cand.candidate_id, **kw},  # type: ignore[arg-type]
    )


def test_gridded_licensed_track_gives_a_beat_locked_plan() -> None:
    plan = _build()
    lock = plan.beat_lock
    assert lock is not None and plan.beat_locked and plan.pacing_bpm_sync
    assert lock.total_beats == 64.0 and lock.bpm == pytest.approx(128.0)
    sd = plan.sound_design
    assert sd.music_output_mode == "licensed_music_mix" and sd.music_license_verified
    assert sd.music_bpm == pytest.approx(128.0) and sd.music_first_beat_sec == pytest.approx(0.05)
    # Timeline beat 0 is a track beat: the start sits a whole number of beats after beat one.
    beats_in = (sd.music_start_sec - 0.05) / PERIOD
    assert abs(beats_in - round(beats_in)) < 1e-3
    assert lock.drop_synced and lock.hero_time_sec is not None and lock.drop_track_sec is not None
    assert sd.music_start_sec + lock.hero_time_sec == pytest.approx(lock.drop_track_sec, abs=1e-3)
    assert plan.target_duration_sec == pytest.approx(64 * PERIOD, abs=2e-3)
    assert sd.music_gain_db is None  # the music level stays under the intensity control
    assert sd.normalize_lufs == -14.0


def test_beat_locked_plan_cuts_on_the_grid_frame_exactly() -> None:
    plan = _build()
    assets, *_ = _footage(12)
    layout = plan_layout(plan, {a.asset_id: a for a in assets})
    assert len(layout.cut_times) >= 12
    for cut in layout.cut_times[1:]:
        off = abs(cut / PERIOD - round(cut / PERIOD)) * PERIOD
        assert off <= 0.5 / plan.export_fps + 1e-6
    assert all(s.transition_in.value == "hard_cut" for s in plan.timeline_segments)
    assert layout.total_frames == round(64 * PERIOD * plan.export_fps)


def test_beat_locked_plan_never_ducks_the_music_or_flashes_captions() -> None:
    plan = _build()
    sd = plan.sound_design
    assert sd.dialogue_duck_windows == [] and sd.duck_ambient_during_speech is False
    assert plan.captions.lines == []
    total = plan.target_duration_sec
    for ov in plan.graphics:
        assert 0.0 <= ov.start_sec < ov.end_sec <= total
    cd = plan.creative_direction
    assert cd is not None
    kinds = {d.decision_type for d in cd.beat_sync_decisions}
    assert {"beat_cut", "drop_transition"} <= kinds
    hero = plan.timeline_segments[plan.beat_lock.hero_index]  # type: ignore[union-attr]
    assert hero.zoom_effect == "gentle_push_in"


def test_classic_path_is_used_when_beat_planning_cannot_apply() -> None:
    no_grid = _build(_candidate(with_grid=False))
    assert no_grid.beat_lock is None and no_grid.sound_design.music_bpm is None
    assert no_grid.sound_design.music_output_mode == "licensed_music_mix"
    talky = _build(speech=True)
    assert talky.beat_lock is None
    clean = _build(music_output_mode_override="clean_export")
    assert clean.beat_lock is None and clean.sound_design.music_track_path is None
    short = _build(_candidate(duration=10.0))
    assert short.beat_lock is None


def test_other_reels_footage_and_pace_are_respected() -> None:
    blocked = [(f"clip_{i:02d}", 0.0, 20.0) for i in (0, 2, 4)]
    plan = _build(blocked_source_ranges=blocked)
    assert plan.beat_lock is not None
    assert not {s.asset_id for s in plan.timeline_segments} & {"clip_00", "clip_02", "clip_04"}
    slow = _build(beat_pace=-1)
    fast = _build(beat_pace=1)
    assert slow.beat_lock is not None and fast.beat_lock is not None
    assert len(slow.timeline_segments) < len(plan.timeline_segments) <= len(fast.timeline_segments)


def test_beat_locked_plan_round_trips_through_json() -> None:
    plan = _build()
    again = EditDecisionPlan.model_validate_json(plan.model_dump_json())
    assert again.beat_lock == plan.beat_lock
    assert [s.output_duration_sec for s in again.timeline_segments] == [
        s.output_duration_sec for s in plan.timeline_segments
    ]


def test_music_too_quiet_to_hear_is_planned_as_no_music() -> None:
    # The renderer mixes nothing at intensity 0: the reel must not be cut to, and ducked
    # under, a track nobody will hear.
    for level in (0.0, 0.01):
        silent = _build(music_intensity=level)
        assert silent.beat_lock is None and not silent.bed_levels
        sound = silent.sound_design
        assert sound.music_output_mode == "clean_export" and sound.music_track_path is None
        assert not any(s.mute_audio for s in silent.timeline_segments)
        assert all(s.audio_gain_db >= 0.0 for s in silent.timeline_segments)
    quiet = _build(music_intensity=0.05)  # audible, however low: still a music reel
    assert quiet.beat_lock is not None and quiet.bed_levels


def test_a_classic_timeline_longer_than_a_plan_may_be_is_cut_back_from_the_tail() -> None:
    from app.models.plan import BeatSyncDecision, GraphicOverlaySpec, TimelineSegmentPlan
    from engine.creative_director.director import MAX_PLAN_DURATION_SEC, _fit_classic_timeline

    def shot(seconds: float, **kw: object) -> TimelineSegmentPlan:
        return TimelineSegmentPlan(
            asset_id="clip_00", source_in=0.0, source_out=seconds, rationale="test shot", **kw  # type: ignore[arg-type]
        )

    cards = _build().graphics
    assert cards
    end_card = cards[-1].model_copy(update={"start_sec": 186.0, "end_sec": 188.9})
    title = cards[0].model_copy(update={"start_sec": 0.15, "end_sec": 2.5})
    notes = [
        BeatSyncDecision(timestamp_sec=t, decision_type="beat_cut", rationale="cut here")
        for t in (10.0, 185.0)
    ]
    # 189 s: the freeze goes first, then the last shot gets shorter.
    long_reel = [shot(60.0), shot(60.0), shot(50.0), shot(18.15, freeze_at_end_sec=0.85)]
    segs, overlays, kept = _fit_classic_timeline(
        long_reel, [title, end_card], notes, MAX_PLAN_DURATION_SEC
    )
    total = sum(s.output_duration_sec for s in segs)
    assert 179.9 <= total <= MAX_PLAN_DURATION_SEC and round(total, 3) <= MAX_PLAN_DURATION_SEC
    assert len(segs) == 4 and segs[-1].freeze_at_end_sec == 0.0 and segs[:3] == long_reel[:3]
    assert isinstance(overlays[0], GraphicOverlaySpec) and overlays[0] == title
    assert overlays[-1].end_sec <= total - 0.1 + 1e-6  # the end card moved inside the reel
    assert overlays[-1].end_sec - overlays[-1].start_sec == pytest.approx(2.9, abs=0.01)
    assert [d.timestamp_sec for d in kept] == [10.0]
    # A last shot too short to shorten is dropped whole; slowed shots count at their length.
    tail = [shot(90.0), shot(72.0, speed=0.8), shot(0.9), shot(0.9)]
    segs, _overlays, _kept = _fit_classic_timeline(tail, [], [], MAX_PLAN_DURATION_SEC)
    assert len(segs) < 4 and sum(s.output_duration_sec for s in segs) <= MAX_PLAN_DURATION_SEC
    # A timeline inside the limit is returned untouched.
    assert _fit_classic_timeline(long_reel[:2], [title], notes, 180.0) == (
        long_reel[:2], [title], notes,
    )  # fmt: skip


def test_a_guessed_genre_is_not_printed_under_the_title() -> None:
    def title_card(plan: EditDecisionPlan) -> tuple[str, str]:
        hook = next(g for g in plan.graphics if g.graphic_type.value == "kinetic_title")
        return hook.title, hook.subtitle

    # The genre here is the classifier's guess: it must not appear on screen as a fact.
    assert title_card(_build()) == ("Studio Session", "")
    # Named by the user, it is theirs to show.
    assert title_card(_build(genre_override="sports")) == ("Studio Session", "Sports")


def _auto(**kw: object) -> EditDecisionPlan:
    """The user uploaded a song and left the choice of music to the engine."""
    pool = [*get_default_music_directions(), _candidate()]
    return _build(music_candidates=pool, selected_music_id=None, **kw)


def test_an_uploaded_song_is_used_without_being_picked_by_hand() -> None:
    plan = _auto()
    assert plan.sound_design.music_output_mode == "licensed_music_mix"
    assert plan.beat_locked and plan.sound_design.music_track_path


@pytest.mark.parametrize("mode", ["clean_export", "disabled"])
def test_a_project_set_to_no_music_gets_none(mode: str) -> None:
    plan = _auto(selection_mode=mode)
    assert plan.sound_design.music_output_mode == mode
    assert not plan.beat_locked
    # The volume is not what silenced it, so turning music on again must not start at zero.
    assert plan.creative_direction is not None
    assert plan.sound_design.music_intensity == pytest.approx(0.45)
    # Naming a song, or a mode, for this cut is the later and clearer wish.
    assert _build(selection_mode=mode).sound_design.music_output_mode == "licensed_music_mix"
    asked = _auto(selection_mode=mode, music_output_mode_override="licensed_music_mix")
    assert asked.sound_design.music_output_mode == "licensed_music_mix"


@pytest.mark.parametrize("silence", [
    {"music_output_mode_override": "clean_export"}, {"music_intensity": 0.0},
    {"selection_mode": "clean_export"},
])  # fmt: skip
def test_a_reel_without_music_never_says_a_song_was_mixed_in(silence: dict[str, object]) -> None:
    for plan in (_auto(**silence), *([] if "selection_mode" in silence else [_build(**silence)])):
        assert plan.sound_design.music_output_mode == "clean_export"
        said = plan.model_dump_json()
        assert "Mixed directly" not in said and "mode=licensed_music_mix" not in said
