"""The automatic repair step may swap a shot of a beat-locked reel, never move a cut."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.models.analysis import CandidateMoment
from app.models.media import SceneSegment
from app.models.plan import EditDecisionPlan
from app.models.qc import CreativeCheckResult, CreativeQCReport
from engine.ingestion.scanner import scan_footage_folder
from engine.quality_control.beat_sync_check import measure_beat_sync, planned_cut_times
from engine.quality_control.creative_qc import apply_targeted_creative_fixes
from tests.fixtures.media_factory import create_test_video
from tests.unit.test_beat_planner import _cand, _scene
from tests.unit.test_director_beat_plan import _build


def _weak_shot_report(plan: EditDecisionPlan, idx: int) -> CreativeQCReport:
    return CreativeQCReport(
        reel_id=plan.reel_id,
        revision=plan.revision,
        output_path="reel.mp4",
        technical_passed=True,
        creative_passed=False,
        overall_score=0.6,
        checks=[
            CreativeCheckResult(
                name="shot_quality",
                passed=False,
                score=0.3,
                detail="soft shot",
                weakness=f"Segment #{idx + 1} is soft.",
                recommended_fix="swap_segment",
                affected_segment_idx=idx,
            )
        ],
        weaknesses=[f"Segment #{idx + 1} is soft."],
    )


def _plain_shot(plan: EditDecisionPlan) -> int:
    """A shot that is neither the drop shot nor speed-ramped (those are pinned)."""
    lock = plan.beat_lock
    assert lock is not None
    return next(
        i
        for i, s in enumerate(plan.timeline_segments)
        if i != lock.hero_index and not s.speed_ramp and s.speed == 1.0
    )


def _spare(asset_id: str, start: float, end: float) -> tuple[SceneSegment, CandidateMoment]:
    scene = _scene(asset_id, 0, start, end)
    return scene, _cand(scene)


def test_swap_keeps_every_cut_of_a_beat_locked_reel_where_it_was() -> None:
    plan = _build()
    idx = _plain_shot(plan)
    old = plan.timeline_segments[idx]
    scene, cand = _spare("clip_90", 2.0, 12.0)
    revised, fixes = apply_targeted_creative_fixes(
        plan=plan, creative_qc=_weak_shot_report(plan, idx), candidates=[cand], scenes=[scene]
    )
    assert revised is not None and fixes
    new = revised.timeline_segments[idx]
    assert new.asset_id == "clip_90" and new.speed == 1.0 and not new.speed_ramp
    assert new.mute_audio  # a hit-less spare take brings no useful sound under the music
    assert new.output_duration_sec == old.output_duration_sec
    assert new.source_in >= 2.0 and new.source_out <= 12.0
    assert planned_cut_times(revised) == planned_cut_times(plan)
    assert revised.beat_lock == plan.beat_lock
    assert revised.target_duration_sec == plan.target_duration_sec
    sync = measure_beat_sync(revised, None)
    assert sync is not None and sync.planned_on_grid == 1.0


def test_swap_skips_takes_too_short_for_the_slot_or_already_on_screen() -> None:
    plan = _build()
    idx = _plain_shot(plan)
    need = plan.timeline_segments[idx].output_duration_sec
    other = next(s for i, s in enumerate(plan.timeline_segments) if i != idx)
    # Shares most of a shot the reel already shows, with different in and out points.
    seen_scene, seen = _spare(other.asset_id, other.source_in - 0.2, other.source_out + 3.0)
    seen_scene = seen_scene.model_copy(update={"scene_id": "seen_again"})
    short_scene, short = _spare("clip_91", 1.0, 1.0 + need - 0.2)
    good_scene, good = _spare("clip_92", 3.0, 13.0)
    revised, _ = apply_targeted_creative_fixes(
        plan=plan,
        creative_qc=_weak_shot_report(plan, idx),
        candidates=[seen, short, good],
        scenes=[seen_scene, short_scene, good_scene],
    )
    assert revised is not None
    assert revised.timeline_segments[idx].asset_id == "clip_92"


def test_the_drop_shot_and_ramped_shots_are_never_swapped() -> None:
    plan = _build()
    lock = plan.beat_lock
    assert lock is not None and lock.hero_index is not None
    scene, cand = _spare("clip_90", 2.0, 12.0)
    pinned = [lock.hero_index] + [
        i for i, s in enumerate(plan.timeline_segments) if s.speed_ramp or s.speed != 1.0
    ]
    for idx in dict.fromkeys(pinned):
        revised, fixes = apply_targeted_creative_fixes(
            plan=plan, creative_qc=_weak_shot_report(plan, idx), candidates=[cand], scenes=[scene]
        )
        assert revised is None and fixes == []


def test_rhythm_fix_never_trims_a_beat_locked_reel() -> None:
    plan = _build()
    report = _weak_shot_report(plan, 0)
    report.checks[0] = report.checks[0].model_copy(
        update={"name": "editing_rhythm", "recommended_fix": "tighten_rhythm"}
    )
    revised, fixes = apply_targeted_creative_fixes(
        plan=plan, creative_qc=report, candidates=[], scenes=[]
    )
    assert revised is None and fixes == []


def test_scan_leaves_out_excluded_file_names(tmp_path: Path) -> None:
    for name in ("CLIP_0104.MOV.mp4", "CLIP_0105.MOV.mp4", "nets_wide.mp4"):
        create_test_video(tmp_path / name, duration_sec=1.0, width=320, height=240)
    found = scan_footage_folder("p", tmp_path, exclude=["clip_0104*", "  ", "*.mov"])
    assert sorted(a.filename for a in found) == ["CLIP_0105.MOV.mp4", "nets_wide.mp4"]
    everything = scan_footage_folder("p", tmp_path)
    assert len(everything) == 3


def _fix_report(plan: EditDecisionPlan, name: str, fix: str, weakness: str) -> CreativeQCReport:
    report = _weak_shot_report(plan, 0)
    report.checks[0] = report.checks[0].model_copy(
        update={
            "name": name,
            "recommended_fix": fix,
            "weakness": weakness,
            "affected_segment_idx": None,
        }
    )
    return report


def test_shots_whose_hit_sits_on_a_beat_are_never_swapped() -> None:
    plan = _build()
    lock = plan.beat_lock
    assert lock is not None and len(lock.pinned_indices) >= 3
    plain_speed = [
        i
        for i in lock.pinned_indices
        if i != lock.hero_index
        and not plan.timeline_segments[i].speed_ramp
        and plan.timeline_segments[i].speed == 1.0
    ]
    assert plain_speed  # a hit in a short slot plays in real time: only the lock knows it
    scene, cand = _spare("clip_90", 2.0, 12.0)
    for idx in lock.pinned_indices:
        revised, fixes = apply_targeted_creative_fixes(
            plan=plan, creative_qc=_weak_shot_report(plan, idx), candidates=[cand], scenes=[scene]
        )
        assert revised is None and fixes == []
    for idx in lock.pinned_indices:
        assert not plan.timeline_segments[idx].mute_audio  # the hit is still heard


def test_swap_never_shows_frames_another_shot_already_shows() -> None:
    plan = _build()
    idx = _plain_shot(plan)
    need = plan.timeline_segments[idx].output_duration_sec
    other = next(s for i, s in enumerate(plan.timeline_segments) if i != idx)
    # The next scene of a clip the reel already uses: it only touches the shot on screen
    # (0.3 s, so the span itself counts as unused), but a cut centred in it would start
    # 0.1 s after that shot ends and repeat its last frames' neighbours.
    near_scene, near = _spare(other.asset_id, other.source_out - 0.3, other.source_out + need + 0.5)
    near_scene = near_scene.model_copy(update={"scene_id": "next_scene"})
    alone, fixes = apply_targeted_creative_fixes(
        plan=plan, creative_qc=_weak_shot_report(plan, idx),
        candidates=[near], scenes=[near_scene],
    )  # fmt: skip
    assert alone is None and fixes == []
    clean_scene, clean = _spare("clip_92", 3.0, 13.0)
    revised, _ = apply_targeted_creative_fixes(
        plan=plan, creative_qc=_weak_shot_report(plan, idx),
        candidates=[near, clean], scenes=[near_scene, clean_scene],
    )  # fmt: skip
    assert revised is not None and revised.timeline_segments[idx].asset_id == "clip_92"
    shown: dict[str, list[tuple[float, float]]] = {}
    for seg in revised.timeline_segments:
        for a, b in shown.get(seg.asset_id, []):
            assert min(b, seg.source_out) - max(a, seg.source_in) <= 0.05
        shown.setdefault(seg.asset_id, []).append((seg.source_in, seg.source_out))


def _title(plan: EditDecisionPlan) -> tuple[int, str]:
    return next(
        (i, g.overlay_id)
        for i, g in enumerate(plan.graphics)
        if g.graphic_type.value == "kinetic_title"
    )


def test_a_title_moved_off_a_face_never_comes_back_or_leaves_the_frame() -> None:
    plan = _build()
    at, title_id = _title(plan)
    assert plan.graphics[at].anchor_y == 0.68
    seen = [0.68]
    for _cycle in range(4):
        report = _fix_report(
            plan, "graphics", "relocate_overlay",
            f"Graphic '{title_id}' overlaps detected subject face at cy=0.69.",
        )  # fmt: skip
        revised, fixes = apply_targeted_creative_fixes(
            plan=plan, creative_qc=report, candidates=[], scenes=[]
        )
        if revised is None:
            assert fixes == []
            break
        # Every position is one the plan model accepts and the head-band rule does not flag.
        EditDecisionPlan.model_validate(revised.model_dump())
        y = revised.graphics[at].anchor_y
        assert not 0.16 <= y <= 0.42 and y not in seen
        seen.append(y)
        plan = revised
    assert seen == [0.68, 0.12]  # below the head band, then above it, then nothing is left


def test_a_title_in_the_head_band_goes_below_it_first() -> None:
    plan = _build()
    at, title_id = _title(plan)
    graphics = list(plan.graphics)
    graphics[at] = graphics[at].model_copy(update={"anchor_y": 0.22})
    plan = plan.model_copy(update={"graphics": graphics})
    report = _fix_report(
        plan, "graphics", "relocate_overlay",
        f"Graphic '{title_id}' sits in vertical portrait head band (y=0.22).",
    )  # fmt: skip
    revised, _fixes = apply_targeted_creative_fixes(
        plan=plan, creative_qc=report, candidates=[], scenes=[]
    )
    assert revised is not None and revised.graphics[at].anchor_y == 0.68


def test_only_the_overlay_that_is_in_the_way_is_moved() -> None:
    plan = _build()
    at, _title_id = _title(plan)
    other = next(g for g in plan.graphics if g.graphic_type.value != "kinetic_title")
    report = _fix_report(
        plan, "graphics", "relocate_overlay",
        f"Graphic '{other.overlay_id}' overlaps detected subject face at cy=0.80.",
    )  # fmt: skip
    revised, fixes = apply_targeted_creative_fixes(
        plan=plan, creative_qc=report, candidates=[], scenes=[]
    )
    # The end card cannot be moved this way, and the title is not what covers the face.
    assert revised is None and fixes == []
    assert plan.graphics[at].anchor_y == 0.68


def test_a_repair_that_keeps_the_length_leaves_the_end_card_on_its_beat() -> None:
    from tests.unit.test_beat_lock_changes import _variant

    moved = []
    for bpm in (90.0, 108.0, 116.0, 128.0, 142.0):
        plan = _build(candidate=_variant(bpm=bpm))
        assert plan.beat_lock is not None and plan.graphics
        report = _fix_report(plan, "audio_mix", "adjust_gain", "The mix is quiet.")
        revised, fixes = apply_targeted_creative_fixes(
            plan=plan, creative_qc=report, candidates=[], scenes=[]
        )
        assert revised is not None and fixes
        assert planned_cut_times(revised) == planned_cut_times(plan)
        before = [(g.overlay_id, g.start_sec, g.end_sec) for g in plan.graphics]
        after = [(g.overlay_id, g.start_sec, g.end_sec) for g in revised.graphics]
        if before != after:
            moved.append(bpm)
    assert moved == []  # rounding in the end clamp used to pull the card off its beat


def test_a_beat_cut_reel_may_return_to_its_clips_but_not_scramble_the_shoot() -> None:
    from engine.quality_control.creative_qc import chronology_jumps
    from tests.unit.test_beat_planner import _asset

    plan = _build()
    assets = {f"clip_{i:02d}": _asset(f"clip_{i:02d}") for i in range(12)}
    base = plan.timeline_segments[0]
    # The order the planner gave eight clips: every clip comes back two or three times.
    order = [0, 1, 2, 0, 6, 1, 0, 2, 3, 4, 2, 3, 4, 5, 6, 4, 5, 6, 7, 5, 3]
    shots = [base.model_copy(update={"asset_id": f"clip_{n:02d}"}) for n in order]
    montage = plan.model_copy(update={"timeline_segments": shots})
    jumps, allowed = chronology_jumps(montage, assets)
    assert (jumps, allowed) == (1, 3)  # only clip 06 appears before clips 03-05
    # Read as a plain timeline the same order is seven steps back in time.
    classic = montage.model_copy(update={"beat_lock": None})
    jumps, allowed = chronology_jumps(classic, assets)
    assert jumps == 7 and jumps > allowed
    # First appearances in reverse are still a scrambled shoot, beat-cut or not.
    reverse = [base.model_copy(update={"asset_id": f"clip_{i:02d}"}) for i in range(7, -1, -1)]
    backwards = plan.model_copy(update={"timeline_segments": reverse})
    jumps, allowed = chronology_jumps(backwards, assets)
    assert jumps == 7 and jumps > allowed


def test_rhythm_verdict_follows_what_was_heard_in_the_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.models.common import PlatformTarget
    from app.models.qc import BeatSyncMeasure, QCReport
    from engine.quality_control import creative_qc
    from engine.rendering.renderer import RenderResult
    from tests.unit.test_beat_planner import _footage

    plan = _build()
    assets, scenes, audio, _cands = _footage(12)
    video = create_test_video(tmp_path / "reel.mp4", duration_sec=2.0, width=540, height=960)
    render = RenderResult(
        reel_id=plan.reel_id,
        video_path=video,
        secondary_paths={PlatformTarget.INSTAGRAM_REELS: video},
        thumbnail_path=tmp_path / "thumb.jpg",
        ass_path=None,
        overlay_placements=[],
        encoder_used="libx264",
        expected_duration_sec=2.0,
    )
    tech = QCReport(reel_id=plan.reel_id, output_path=str(video), passed=True)

    def rhythm(**measured: object) -> creative_qc.CreativeCheckResult:
        sync = BeatSyncMeasure(planned_cuts=20, planned_on_grid=1.0, **measured)  # type: ignore[arg-type]
        monkeypatch.setattr(creative_qc, "measure_beat_sync", lambda _plan, _video: sync)
        report = creative_qc.evaluate_creative_quality(
            plan=plan, render_result=render, tech_qc=tech,
            assets=assets, scenes=scenes, audio_analyses=audio,
        )  # fmt: skip
        return next(c for c in report.checks if c.name == "editing_rhythm")

    on_grid = rhythm(music_phase_worst_ms=6.0, music_phase_spread_ms=4.0, music_beat_found=True)
    assert on_grid.passed and on_grid.score == 1.0 and on_grid.weakness is None
    # The sound was read and holds no beat at the planned tempo: no music, or the wrong one.
    silent = rhythm(music_beat_found=False)
    assert not silent.passed and silent.score <= 0.4
    assert silent.weakness is not None and "cannot be heard" in silent.weakness
    assert silent.recommended_fix is None  # nothing a trim or swap could repair
    # The sound could not be examined at all (no FFmpeg, a dry run): no verdict against it.
    unknown = rhythm()
    assert unknown.passed and unknown.score == pytest.approx(0.85)
    # Close everywhere but drifting: the reason names the drift, not the (harmless) offset.
    drifting = rhythm(music_phase_worst_ms=20.0, music_phase_spread_ms=35.0, music_beat_found=True)
    assert not drifting.passed and drifting.weakness is not None
    assert "wanders by 35 ms" in drifting.weakness and "20 ms" not in drifting.weakness
    late = rhythm(music_phase_worst_ms=140.0, music_phase_spread_ms=5.0, music_beat_found=True)
    assert not late.passed and late.weakness is not None and "140 ms off" in late.weakness
