"""Colour pipeline, per-clip segment graphs and frame-exact assembly maths."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.models.common import PlatformTarget
from app.models.media import MediaAsset, MediaType
from app.models.plan import EditDecisionPlan, SpeedRampPoint, TimelineSegmentPlan, TransitionType
from engine.rendering.assemble import (
    build_audio_mix_filters,
    build_overlay_filters,
    build_timeline_filters,
    loudness_gain_db,
    plan_layout,
)
from engine.rendering.color import build_sdr_filters, is_hdr_transfer, resolve_look
from engine.rendering.segments import (
    atempo_chain,
    build_segment_filtergraph,
    build_speed_pieces,
    segment_cache_key,
)


def _asset(transfer: str | None = "arib-std-b67", duration: float = 20.0) -> MediaAsset:
    return MediaAsset(
        asset_id="a1",
        project_id="p",
        source_path="C:/f/a.mp4",
        filename="a.mp4",
        sha256_prefix="ff",
        file_size_bytes=9,
        media_type=MediaType.VIDEO,
        duration_sec=duration,
        width=2160,
        height=3840,
        fps=60.0,
        has_audio=True,
        color_transfer=transfer,
    )


def _seg(**kw: object) -> TimelineSegmentPlan:
    base: dict[str, object] = {
        "asset_id": "a1",
        "source_in": 2.0,
        "source_out": 4.0,
        "rationale": "test clip",
    }
    base.update(kw)
    return TimelineSegmentPlan.model_validate(base)


def _plan(segments: list[TimelineSegmentPlan]) -> EditDecisionPlan:
    return EditDecisionPlan(
        reel_id="r",
        project_id="p",
        title="t",
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=10.0,
        genre="sports",
        style_preset="s",
        hook_rationale="why",
        timeline_segments=segments,
    )


def test_hdr_sources_are_tone_mapped_and_sdr_sources_are_not() -> None:
    assert is_hdr_transfer("arib-std-b67") and is_hdr_transfer("SMPTE2084")
    assert not is_hdr_transfer("bt709") and not is_hdr_transfer(None)
    hdr = ",".join(build_sdr_filters(_asset("arib-std-b67")))
    assert "tonemap=tonemap=hable" in hdr and "zscale=t=linear" in hdr
    assert hdr.index("zscale=t=linear") < hdr.index("tonemap=")
    assert "tonemap" not in ",".join(build_sdr_filters(_asset("bt709")))


def test_legacy_grade_names_resolve_to_real_looks() -> None:
    assert resolve_look("natural_balanced") == resolve_look("clean")
    assert resolve_look("cricket_floodlight_drama") == resolve_look("night_arena")
    assert resolve_look("none") is None and resolve_look("no_such_look") is None


def test_speed_pieces_follow_the_ramp() -> None:
    seg = _seg(speed=1.0, speed_ramp=[SpeedRampPoint(source_sec=3.0, speed=0.5)])
    pieces = build_speed_pieces(seg, 2.0, 4.0)
    assert [(p.rel_start, p.rel_end, p.speed) for p in pieces] == [(0.0, 1.0, 1.0), (1.0, 2.0, 0.5)]
    assert sum(p.output_duration for p in pieces) == pytest.approx(3.0)


def test_atempo_chain_stays_in_range() -> None:
    assert atempo_chain(1.0) == "anull"
    assert atempo_chain(0.25) == "atempo=0.5000,atempo=0.5000"
    assert atempo_chain(4.0) == "atempo=2.0000,atempo=2.0000"


def test_cache_key_changes_with_the_picture_not_with_the_rationale() -> None:
    a = _asset()
    layout_a = plan_layout(_plan([_seg()]), {"a1": a})
    layout_b = plan_layout(_plan([_seg(rationale="different words")]), {"a1": a})
    layout_c = plan_layout(_plan([_seg(exposure_ev=0.4)]), {"a1": a})
    key = segment_cache_key(layout_a.jobs[0])
    assert key == segment_cache_key(layout_b.jobs[0])
    assert key != segment_cache_key(layout_c.jobs[0])


def test_segment_graph_scales_before_tone_mapping() -> None:
    layout = plan_layout(
        _plan([_seg(zoom_from=1.0, zoom_to=1.2, crop_center_x=0.8)]), {"a1": _asset()}
    )
    graph = build_segment_filtergraph(layout.jobs[0])
    assert graph.index("scale=") < graph.index("tonemap=")
    assert "(iw-iw/zoom)*0.800" in graph and "[vout]" in graph and "[aout]" in graph


def test_transitions_are_centred_and_keep_the_total_length() -> None:
    segs = [
        _seg(source_in=2.0, source_out=4.0),
        _seg(
            source_in=6.0,
            source_out=8.0,
            transition_in=TransitionType.CROSS_DISSOLVE,
            transition_duration_sec=0.4,
        ),
        _seg(source_in=10.0, source_out=11.0),
    ]
    layout = plan_layout(_plan(segs), {"a1": _asset()})
    assert layout.cut_frames == [0, 60, 120] and layout.total_frames == 150
    name, frames = layout.transitions[1]
    assert name == "fade" and frames == 12
    # Half the dissolve comes from each side's source handle.
    assert layout.jobs[0].frame_count == 66 and layout.jobs[1].frame_count == 66
    filters, v_lbl, a_lbl = build_timeline_filters(layout)
    joined = ";".join(filters)
    assert "xfade=transition=fade:duration=0.4000:offset=1.8000" in joined
    assert v_lbl and a_lbl


def test_music_is_trimmed_in_the_graph_not_by_seeking() -> None:
    filters, label = build_audio_mix_filters(
        "a0", [(3, 1.5, -9.0)], 4, -7.0, (0.1, 0.5), [], 10.0, 123.76
    )
    joined = ";".join(filters)
    assert "atrim=start=123.7600:duration=10.0000" in joined
    assert "adelay=1500:all=1" in joined and label == "amix"


def test_overlay_fades_and_rise_motion() -> None:
    filters, label = build_overlay_filters(
        "v0", [(2, 1.0, 3.0, 100, 400, 0.2, 0.3)], 10.0, ["rise"]
    )
    joined = ";".join(filters)
    assert "fade=t=in:st=0:d=0.200:alpha=1" in joined and "fade=t=out:st=1.700" in joined
    assert "400+46*pow(" in joined and label == "vov0"


def test_loudness_gain_is_bounded() -> None:
    assert loudness_gain_db(-20.0, -14.0) == pytest.approx(6.0)
    assert loudness_gain_db(-60.0, -14.0) == 15.0
    assert loudness_gain_db(None, -14.0) == 0.0


def test_prune_segment_cache_drops_only_stale_unused_clips(tmp_path: Path) -> None:
    import os
    import time

    from engine.rendering.segments import prune_segment_cache

    old = time.time() - 10 * 86400
    kept_in_use = tmp_path / "seg_inuse.mkv"
    stale = tmp_path / "seg_stale.mkv"
    recent = tmp_path / "seg_recent.mkv"
    other = tmp_path / "notes.txt"
    for f in (kept_in_use, stale, recent, other):
        f.write_bytes(b"x" * 2048)
    for f in (kept_in_use, stale, other):
        os.utime(f, (old, old))

    removed = prune_segment_cache(tmp_path, keep={kept_in_use}, max_age_days=3.0)

    assert removed == 1
    assert not stale.exists()
    assert kept_in_use.exists() and recent.exists() and other.exists()
    assert prune_segment_cache(tmp_path / "missing", keep=set()) == 0


def test_sound_delay_correction_starts_the_sound_later_in_the_source() -> None:
    a = _asset()
    plain = plan_layout(_plan([_seg()]), {"a1": a}).jobs[0]
    fixed = plan_layout(_plan([_seg(audio_advance_sec=0.07)]), {"a1": a}).jobs[0]
    ramped = plan_layout(
        _plan([_seg(audio_advance_sec=0.07, speed_ramp=[{"source_sec": 3.0, "speed": 0.5}])]),
        {"a1": a},
    ).jobs[0]

    assert "atrim=start=" not in build_segment_filtergraph(plain).split("[vout]")[-1].split(
        "volume="
    )[0]
    assert "[0:a]atrim=start=0.0700,asetpts=PTS-STARTPTS," in build_segment_filtergraph(fixed)
    # With a speed ramp the shift happens once, before the sound is split into speed pieces.
    graph = build_segment_filtergraph(ramped)
    assert "[0:a]atrim=start=0.0700,asetpts=PTS-STARTPTS,asplit=2" in graph
    # The picture is untouched, and the corrected clip is cached separately.
    assert fixed.frame_count == plain.frame_count
    assert segment_cache_key(fixed) != segment_cache_key(plain)


def test_motion_blur_keeps_the_hdr_colour_tags_for_tone_mapping() -> None:
    hlg = _asset().model_copy(update={"color_primaries": "bt2020", "color_space": "bt2020nc"})
    job = plan_layout(_plan([_seg(motion_blur=True)]), {"a1": hlg}).jobs[0]
    graph = build_segment_filtergraph(job)
    # tmix forgets the frame's colour tags; they must be restored before the tone mapper runs.
    restored = (
        "tmix=frames=2:weights='1 1',"
        "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc,"
    )
    assert restored in graph
    assert graph.index("setparams=") < graph.index("zscale=")

    untagged = _asset(transfer=None)
    plain = build_segment_filtergraph(
        plan_layout(_plan([_seg(motion_blur=True)]), {"a1": untagged}).jobs[0]
    )
    assert "tmix=" in plain and "setparams=" not in plain
