"""Render a hand-authored cut (beat-measured shot list or EditDecisionPlan JSON) and measure it."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config.hardware import probe_hardware
from app.config.settings import AppSettings
from app.models.media import MediaAsset, MediaType
from app.models.plan import EditDecisionPlan
from engine.audio_intelligence.impacts import detect_impacts_in_file
from engine.ingestion.scanner import scan_footage_folder
from engine.media_intelligence.probe import MediaProbeError, probe_media_asset
from engine.music_intelligence.tempo import detect_sections, estimate_beat_grid
from engine.quality_control.measured import (
    beat_alignment,
    detect_cut_times,
    measure_loudness,
    read_color_tags,
)
from engine.reel_planner.auto_montage import build_auto_montage
from engine.reel_planner.shotlist import ShotList, compile_shot_list
from engine.rendering.assemble import plan_layout
from engine.rendering.renderer import RenderResult, render_reel


@dataclass(frozen=True)
class AuthoredRenderReport:
    """What was rendered and how it measures against the plan."""

    result: RenderResult
    plan: EditDecisionPlan
    plan_path: Path
    planned_cut_times: list[float]
    loudness_lufs: float | None
    true_peak_db: float | None
    color_summary: str
    cuts_on_beat: float | None
    mean_cut_offset_ms: float | None


def load_footage(project_id: str, folder: Path) -> list[MediaAsset]:
    """Scan a footage folder and probe every usable video file."""
    assets: list[MediaAsset] = []
    for asset in scan_footage_folder(project_id, folder, allowed_roots=[folder.resolve()]):
        if asset.media_type != MediaType.VIDEO:
            continue
        try:
            assets.append(probe_media_asset(asset))
        except MediaProbeError:
            continue
    return assets


def load_authored_plan(plan_file: Path, assets: list[MediaAsset]) -> EditDecisionPlan:
    """Read a shot list (has a ``shots`` key) or a full EditDecisionPlan from JSON."""
    data = json.loads(plan_file.read_text(encoding="utf-8"))
    if "shots" in data:
        return compile_shot_list(ShotList.model_validate(data), assets)
    return EditDecisionPlan.model_validate(data)


def render_authored_plan(
    plan_file: Path,
    footage_folder: Path,
    settings: AppSettings,
    encoder: str | None = None,
) -> AuthoredRenderReport:
    """Compile, render and measure an authored cut."""
    raw = json.loads(plan_file.read_text(encoding="utf-8"))
    project_id = str(raw.get("project_id", "manual"))
    assets = load_footage(project_id, footage_folder)
    plan = load_authored_plan(plan_file, assets)
    track = plan.sound_design.music_track_path
    if track and not Path(track).is_absolute():
        # Relative music paths are taken from the workspace root, then from the plan's folder.
        for base in (settings.workspace_root, plan_file.resolve().parent):
            if (base / track).exists():
                fixed = plan.sound_design.model_copy(
                    update={"music_track_path": str((base / track).resolve())}
                )
                plan = plan.model_copy(update={"sound_design": fixed})
                break
    chosen = encoder or probe_hardware(settings).selected_video_encoder
    result = render_reel(plan, assets, settings, encoder=chosen)

    reports_dir = settings.project_reports_dir(plan.project_id)
    reports_dir.mkdir(parents=True, exist_ok=True)
    saved_plan = reports_dir / f"{plan.reel_id}_rev{plan.revision}_plan.json"
    saved_plan.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    layout = plan_layout(plan, {a.asset_id: a for a in assets})
    planned_cuts = layout.cut_times[1:]
    loud = measure_loudness(result.video_path)
    tags = read_color_tags(result.video_path)
    sd = plan.sound_design
    on_beat: float | None = None
    offset_ms: float | None = None
    if sd.music_bpm and sd.music_first_beat_sec is not None:
        cuts = detect_cut_times(result.video_path)
        if cuts:
            # Timeline time of a track beat: subtract the music in-point.
            phase = sd.music_first_beat_sec - sd.music_start_sec
            frac, mean_off = beat_alignment(cuts, sd.music_bpm, phase)
            on_beat, offset_ms = frac, mean_off * 1000.0
    return AuthoredRenderReport(
        result=result,
        plan=plan,
        plan_path=saved_plan,
        planned_cut_times=planned_cuts,
        loudness_lufs=loud.integrated_lufs if loud is not None else None,
        true_peak_db=loud.true_peak_dbtp if loud is not None else None,
        color_summary=(
            f"{tags.pix_fmt} {tags.color_primaries}/{tags.color_transfer}/{tags.color_space} "
            f"{tags.color_range}"
            if tags is not None
            else "unmeasured"
        ),
        cuts_on_beat=on_beat,
        mean_cut_offset_ms=offset_ms,
    )


def build_auto_cut(
    music_file: Path,
    footage_folder: Path,
    settings: AppSettings,
    reel_id: str = "auto_montage",
    target_beats: int = 48,
    license_terms: str = "",
) -> Path:
    """Detect impacts and the music's beat grid, then write an automatic montage shot list."""
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-nostdin", "-i", str(music_file), "-vn", "-ac", "1",
         "-ar", "22050", "-f", "f32le", "-"],
        capture_output=True, shell=False, timeout=300, check=False,
    )  # fmt: skip
    samples = np.frombuffer(proc.stdout[: len(proc.stdout) // 4 * 4], dtype="<f4")
    if proc.returncode != 0 or len(samples) < 22050:
        raise ValueError(f"Could not decode music track: {music_file}")
    grid = estimate_beat_grid(samples, 22050)
    sections = detect_sections(samples, 22050, grid)
    assets = load_footage("auto", footage_folder)
    impacts = {
        a.asset_id: detect_impacts_in_file(Path(a.source_path)) for a in assets if a.has_audio
    }
    # Keep the saved cut portable: a track inside the workspace is stored relative to it.
    try:
        music_ref = music_file.resolve().relative_to(settings.workspace_root.resolve()).as_posix()
    except ValueError:
        music_ref = str(music_file.resolve())
    shot_list = build_auto_montage(
        assets, impacts, music_ref, grid, sections, reel_id=reel_id,
        project_id="auto", target_beats=target_beats, license_terms=license_terms,
    )  # fmt: skip
    out_dir = settings.workspace_root / "config" / "cuts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{reel_id}.json"
    out_file.write_text(shot_list.model_dump_json(indent=2), encoding="utf-8")
    return out_file
