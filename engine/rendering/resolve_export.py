"""Optional DaVinci Resolve timeline XML (FCPXML 1.9) exporter & local binary probe."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from app.models.media import MediaAsset
from app.models.plan import EditDecisionPlan, TimelineSegmentPlan, speed_pieces


def probe_davinci_resolve() -> dict[str, Any]:
    """Probe non-invasively whether DaVinci Resolve CLI/desktop is installed locally."""
    candidates = [
        Path("C:/Program Files/Blackmagic Design/DaVinci Resolve/Resolve.exe"),
        Path("C:/Program Files (x86)/Blackmagic Design/DaVinci Resolve/Resolve.exe"),
    ]
    found = next((p for p in candidates if p.exists()), None)
    on_path = shutil.which("Resolve")
    resolved_path = str(found) if found else on_path
    return {
        "available": resolved_path is not None,
        "executable": resolved_path,
        "fcpxml_interchange_supported": True,
    }


def _seconds(value: float) -> str:
    """A time in 1/60000 s: exact for whole frames at 30 fps and fine enough for source times."""
    ticks = round(value * 60000)
    return "0s" if ticks == 0 else f"{ticks}/60000s"


def _add_time_map(clip: ET.Element, seg: TimelineSegmentPlan) -> None:
    """Speed changes as points of (time in the shot, time in the source clip)."""
    time_map = ET.SubElement(clip, "timeMap", frameSampling="floor", preservesPitch="1")
    at = 0.0
    pieces = speed_pieces(seg)
    ET.SubElement(
        time_map, "timept", time="0s", value=_seconds(pieces[0][0]), interp="linear"
    )
    for start, end, speed in pieces:
        at += (end - start) / speed
        ET.SubElement(time_map, "timept", time=_seconds(at), value=_seconds(end), interp="linear")
    if seg.freeze_at_end_sec > 0.0:
        ET.SubElement(
            time_map,
            "timept",
            time=_seconds(at + seg.freeze_at_end_sec),
            value=_seconds(pieces[-1][1]),
            interp="linear",
        )


def _add_music(
    plan: EditDecisionPlan,
    resources: ET.Element,
    first: ET.Element,
    first_start: float,
    total: float,
) -> None:
    """The music bed as a clip hanging under the first shot, from its planned in-point."""
    sd = plan.sound_design
    if sd.music_output_mode != "licensed_music_mix" or not sd.music_track_path:
        return
    track = Path(sd.music_track_path)
    if not track.is_absolute() or not track.exists():
        return
    asset = ET.SubElement(
        resources,
        "asset",
        id="a_music",
        name=track.name,
        start="0s",
        duration=_seconds(sd.music_start_sec + total),
        hasAudio="1",
        audioSources="1",
        audioChannels="2",
        audioRate="48000",
    )
    ET.SubElement(asset, "media-rep", kind="original-media", src=track.as_uri())
    ET.SubElement(
        first,
        "asset-clip",
        name=track.name,
        ref="a_music",
        lane="-1",
        offset=_seconds(first_start),
        start=_seconds(sd.music_start_sec),
        duration=_seconds(total),
        audioRole="music",
    )


def export_plan_fcpxml(
    plan: EditDecisionPlan,
    assets: list[MediaAsset],
    output_path: Path,
) -> Path:
    """Export the cut as an FCPXML 1.9 timeline for optional hand finishing in an editor.

    Carries the shots on exact frames, their speed changes, clip sound levels and the music.
    Camera moves, joins, grade, animated type and designed sounds exist only in the render.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    asset_map = {a.asset_id: a for a in assets}

    root = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(root, "resources")
    fps = plan.export_fps or 30
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat1080x1920p{fps}",
        frameDuration=f"1/{fps}s",
        width="1080",
        height="1920",
    )

    used_assets: dict[str, str] = {}
    for seg in plan.timeline_segments:
        if seg.asset_id not in used_assets and seg.asset_id in asset_map:
            rid = f"a_{len(used_assets) + 1}"
            used_assets[seg.asset_id] = rid
            asset_obj = asset_map[seg.asset_id]
            asset_el = ET.SubElement(
                resources,
                "asset",
                id=rid,
                name=asset_obj.filename,
                start="0s",
                duration=_seconds(max(1.0, asset_obj.duration_sec)),
                hasVideo="1",
                hasAudio="1" if asset_obj.has_audio else "0",
            )
            ET.SubElement(
                asset_el,
                "media-rep",
                kind="original-media",
                src=Path(asset_obj.source_path).as_uri(),
            )

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name=plan.project_id)
    project = ET.SubElement(event, "project", name=plan.title)
    # Cuts sit on whole frames, rounded from the running total so that nothing drifts.
    edges = [0]
    running = 0.0
    for seg in plan.timeline_segments:
        running += seg.output_duration_sec
        edges.append(max(edges[-1] + 1, round(running * fps)))
    sequence = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=_seconds(edges[-1] / fps),
        tcStart="0s",
        tcFormat="NDF",
    )
    spine = ET.SubElement(sequence, "spine")

    for idx, seg in enumerate(plan.timeline_segments):
        rid = used_assets.get(seg.asset_id, "r1")
        asset_name = asset_map[seg.asset_id].filename if seg.asset_id in asset_map else seg.asset_id
        retimed = (
            bool(seg.velocity or seg.speed_ramp)
            or seg.speed != 1.0
            or seg.freeze_at_end_sec > 0.0
        )
        start = 0.0 if retimed else seg.source_in
        clip = ET.SubElement(
            spine,
            "asset-clip",
            name=f"{idx + 1:02d}_{asset_name}",
            ref=rid,
            offset=_seconds(edges[idx] / fps),
            start=_seconds(start),
            duration=_seconds((edges[idx + 1] - edges[idx]) / fps),
        )
        if retimed:
            _add_time_map(clip, seg)  # with a time map, start counts in the shot's own time
        if seg.mute_audio or abs(seg.audio_gain_db) > 0.05:
            level = "-96dB" if seg.mute_audio else f"{seg.audio_gain_db:.1f}dB"
            ET.SubElement(clip, "adjust-volume", amount=level)
        if idx == 0:
            _add_music(plan, resources, clip, start, edges[-1] / fps)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path
