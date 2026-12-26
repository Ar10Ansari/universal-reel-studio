"""Local CLI for Universal AI Reel Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from app.config.hardware import probe_hardware
from app.config.logging import configure_logging
from app.config.migration import migrate_workspace_layout
from app.config.settings import AppSettings
from app.models.common import ApprovalStatus, GraphicsIntensity, PlatformTarget
from app.models.plan import EditDecisionPlan, RevisionRequest
from app.models.project import BrandConfig, ProjectCreate
from app.models.qc import CreativeQCReport
from app.orchestrator.manual_render import build_auto_cut, render_authored_plan
from app.orchestrator.pipeline import StudioOrchestrator
from engine.creative_director.edit_style import load_styles
from engine.ingestion.downloader import TargetMediaKind

app = typer.Typer(name="reel-studio", help="Universal AI Reel Studio local CLI")
console = Console()


@app.command("hardware")
def hardware_command() -> None:
    """Inspect local CPU, RAM, disk, FFmpeg, and NVENC capabilities."""
    settings = AppSettings()
    caps = probe_hardware(settings)
    table = Table(title="Universal AI Reel Studio - Hardware Profile")
    table.add_column("Property")
    table.add_column("Value")
    table.add_row("CPU Cores (Phys/Log)", f"{caps.cpu_cores_physical}/{caps.cpu_cores_logical}")
    table.add_row("RAM (Avail/Total MB)", f"{caps.ram_available_mb}/{caps.ram_total_mb}")
    table.add_row("Workspace Free GB", f"{caps.workspace_free_gb} GB")
    table.add_row("GPU", caps.gpu_name or "None detected")
    table.add_row("NVENC Verified", str(caps.nvenc_available))
    table.add_row("Selected Encoder", caps.selected_video_encoder)
    table.add_row("Whisper Mode", f"{caps.whisper_device} ({caps.whisper_compute_type})")
    console.print(table)


@app.command("analyze")
def analyze_command(
    source_folder: Annotated[
        Path | None,
        typer.Argument(help="Local raw footage folder (defaults to workspace 'raw footage/')"),
    ] = None,
    name: Annotated[str, typer.Option(help="Project name")] = "CLI Project",
    requested_reels: Annotated[int, typer.Option(min=1, max=25)] = 1,
    references_folder: Annotated[
        Path | None,
        typer.Option("--references-folder", help="Optional custom references folder"),
    ] = None,
    reference_subfolder: Annotated[
        str | None,
        typer.Option("--reference-subfolder", help="Optional subfolder inside references/"),
    ] = None,
) -> None:
    """Scan and analyze raw footage and reference style non-destructively."""
    settings = AppSettings()
    configure_logging(settings.logs_dir)
    orch = StudioOrchestrator(settings)
    target_src = str(source_folder or settings.raw_footage_dir)
    target_refs = str(references_folder) if references_folder else str(settings.references_dir)
    project = orch.projects.create(
        ProjectCreate(
            name=name,
            source_folder=target_src,
            references_folder=target_refs,
            reference_subfolder=reference_subfolder,
            requested_reels=requested_reels,
        )
    )
    summary = orch.run_analysis(project.project_id)
    ref_profile = orch.get_project_reference_profile(project.project_id)
    console.print(f"[bold]Project:[/bold] {project.project_id}")
    console.print(
        f"Assets: {summary.asset_count} | Scenes: {summary.scene_count} | "
        f"Effective Genre: {summary.genre_prediction.effective_genre}"
    )
    console.print(
        f"Feasibility: Requested {summary.feasibility.requested_reels}, "
        f"Recommended {summary.feasibility.recommended_reels} "
        f"({summary.feasibility.feasibility_status})"
    )
    if ref_profile:
        console.print(f"References ({ref_profile.item_count}): {ref_profile.inspiration_summary}")
    for reason in summary.feasibility.reasons:
        console.print(f" - {reason}")


@app.command("styles")
def styles_command() -> None:
    """List the edit styles and the genres that pick them automatically."""
    for name, style in load_styles().items():
        genres = ", ".join(style.genres) or "only by name"
        console.print(f"[bold]{name}[/bold]  {style.label}  ({genres})")


@app.command("generate")
def generate_command(
    source_folder: Annotated[
        Path | None,
        typer.Argument(help="Local raw footage folder (defaults to workspace 'raw footage/')"),
    ] = None,
    name: Annotated[str, typer.Option(help="Project name")] = "Single Reel Studio",
    reels: Annotated[int, typer.Option(min=1, max=25, help="Requested Reel quantity")] = 1,
    platforms: Annotated[
        str,
        typer.Option(help="Comma-separated: instagram_reels,youtube_shorts"),
    ] = "instagram_reels,youtube_shorts",
    max_revisions: Annotated[
        int,
        typer.Option("--max-revisions", min=1, max=3, help="Max iterative review cycles (1-3)"),
    ] = 3,
    duration: Annotated[
        float | None,
        typer.Option("--duration", min=5.0, max=180.0, help="Target Reel length in seconds"),
    ] = None,
    exclude: Annotated[
        list[str] | None,
        typer.Option("--exclude", help="File-name pattern to leave out (repeatable)"),
    ] = None,
    style: Annotated[
        str,
        typer.Option(
            "--style",
            help="Edit style: auto (fits the genre), classic (plain cut) or a name from "
            "'reel-studio styles'",
        ),
    ] = "classic",
    genre: Annotated[
        str | None, typer.Option("--genre", help="Name the genre instead of detecting it")
    ] = None,
    intensity: Annotated[GraphicsIntensity, typer.Option()] = GraphicsIntensity.BALANCED,
    creator_name: Annotated[str, typer.Option()] = "Reel Studio Creator",
    allow_external_ai: Annotated[
        bool,
        typer.Option(help="Explicit consent for Gemini API"),
    ] = False,
    music_file: Annotated[
        Path | None,
        typer.Option("--music-file", help="Optional path to user-owned licensed audio track"),
    ] = None,
    music_licensed: Annotated[
        bool,
        typer.Option("--music-licensed", help="Confirm usage rights for --music-file"),
    ] = False,
    music_intensity: Annotated[
        float,
        typer.Option("--music-intensity", min=0.0, max=1.0, help="Music bed mix intensity"),
    ] = 0.45,
    no_original_audio: Annotated[
        bool,
        typer.Option("--no-original-audio", help="Mute camera audio when licensed music is mixed"),
    ] = False,
    references_folder: Annotated[
        Path | None,
        typer.Option("--references-folder", help="Optional custom references folder"),
    ] = None,
    reference_subfolder: Annotated[
        str | None,
        typer.Option("--reference-subfolder", help="Optional subfolder inside references/"),
    ] = None,
) -> None:
    """Run full analysis, reference matching, planning, rendering, and 12-point QC."""
    if music_file is not None and not music_licensed:
        console.print(
            "[red]Refusing --music-file without --music-licensed confirmation.[/red]"
        )
        raise typer.Exit(code=2)

    if style not in {"auto", "classic", *load_styles()}:
        console.print(f"[red]Unknown edit style '{style}'.[/red] See: reel-studio styles")
        raise typer.Exit(code=2)

    settings = AppSettings()
    configure_logging(settings.logs_dir)
    plat_list = [PlatformTarget(p.strip()) for p in platforms.split(",") if p.strip()]
    orch = StudioOrchestrator(settings)
    target_src = str(source_folder or settings.raw_footage_dir)
    target_refs = str(references_folder) if references_folder else str(settings.references_dir)
    project = orch.projects.create(
        ProjectCreate(
            name=name,
            source_folder=target_src,
            references_folder=target_refs,
            reference_subfolder=reference_subfolder,
            requested_reels=reels,
            target_duration_mode="custom" if duration is not None else "auto",
            target_duration_sec=duration,
            exclude_files=exclude or [],
            platforms=plat_list,
            max_revision_cycles=max_revisions,
            graphics_intensity=intensity,
            edit_style=style,
            manual_genre_override=genre,
            allow_external_ai=allow_external_ai,
            brand=BrandConfig(creator_name=creator_name),
        )
    )
    selected_music_id: str | None = None
    if music_file is not None:
        resolved_music = music_file.expanduser().resolve()
        cand = orch.register_user_music(
            project_id=project.project_id,
            filename=resolved_music.name,
            raw_bytes=resolved_music.read_bytes(),
            license_verified=True,
            license_terms="CLI user-confirmed usage rights (--music-licensed)",
        )
        selected_music_id = cand.candidate_id

    result = orch.run_full_pipeline(
        project.project_id,
        selected_music_id=selected_music_id,
        music_intensity=music_intensity,
        preserve_original_audio=not no_original_audio,
    )
    count = len(result["plans"])
    revisions = result.get("revisions", [])
    cqc_by_reel = {r.reel_id: r for r in result.get("creative_qc_reports", [])}
    console.print(
        f"[green]Generated {count} Reel(s) across {len(revisions)} revision(s) "
        f"for {project.project_id}[/green]"
    )
    for art in result["artifacts"]:
        cqc = cqc_by_reel.get(art.reel_id)
        cqc_txt = (
            f"CreativeQC={cqc.creative_passed} ({cqc.overall_score:.2f})"
            if cqc
            else "CreativeQC=N/A"
        )
        console.print(
            f" - {art.reel_id} rev {art.revision} ({art.platform_target.value}): "
            f"{art.video_path} | TechQC={art.qc_passed} | {cqc_txt} | "
            f"Status={art.approval_status.value}"
        )
    for plan in result["plans"]:
        console.print(f" - {plan.reel_id}: {_beat_line(plan, cqc_by_reel.get(plan.reel_id))}")


def _beat_line(plan: EditDecisionPlan, cqc: CreativeQCReport | None) -> str:
    """One line saying whether a reel was cut on the music's beats, and how well it landed."""
    lock = plan.beat_lock
    if lock is None:
        return plan.beat_note or "not cut on the beat (no licensed music mixed in)"
    parts = [f"cut on the beat at {lock.bpm:.1f} BPM"]
    if lock.drop_synced and lock.hero_time_sec is not None:
        parts.append(f"drop on the key moment at {lock.hero_time_sec:.1f}s")
    sync = cqc.beat_sync if cqc else None
    if sync is not None and sync.music_phase_worst_ms is not None:
        parts.append(f"audible beat within {sync.music_phase_worst_ms:.0f} ms of the cuts")
    elif sync is not None and sync.music_beat_found is False:
        parts.append("but the music's beat was not found in the rendered sound")
    return ", ".join(parts)


@app.command("review")
def review_command(
    project_id: str,
    reel_id: str,
    approve: Annotated[bool, typer.Option("--approve")] = False,
    reject: Annotated[bool, typer.Option("--reject")] = False,
    revise: Annotated[str | None, typer.Option("--revise")] = None,
    preserve_timeline: Annotated[
        bool, typer.Option("--preserve-timeline", help="Preserve timeline cuts during revision")
    ] = False,
    music_only: Annotated[
        bool, typer.Option("--music-only", help="Only adjust music/audio mix without recutting")
    ] = False,
    color_grade: Annotated[
        str | None, typer.Option("--color-grade", help="Override color grade LUT style")
    ] = None,
    hook_text: Annotated[
        str | None, typer.Option("--hook-text", help="Override opening hook overlay text")
    ] = None,
) -> None:
    """Manually approve, reject, or request a revision for a generated Reel."""
    settings = AppSettings()
    orch = StudioOrchestrator(settings)
    if revise:
        revised, art, qc = orch.revise_and_rerender(
            project_id,
            reel_id,
            RevisionRequest(
                feedback_text=revise,
                preserve_timeline=preserve_timeline,
                music_only=music_only,
                color_grade_override=color_grade,
                hook_text_override=hook_text,
            ),
        )
        cqc = orch.creative_qc_reports.get_latest(reel_id)
        cqc_txt = (
            f"CreativeQC={cqc.creative_passed} ({cqc.overall_score:.2f})" if cqc else ""
        )
        console.print(
            f"Re-rendered {revised.reel_id} rev {revised.revision}: "
            f"{art.video_path} | TechQC={qc.passed} | {cqc_txt}"
        )
    elif approve:
        res = orch.submit_review(project_id, reel_id, ApprovalStatus.APPROVED)
        console.print(f"Approved {res['reel_id']}")
    elif reject:
        res = orch.submit_review(project_id, reel_id, ApprovalStatus.REJECTED)
        console.print(f"Rejected {res['reel_id']}")
    else:
        raise typer.BadParameter("Specify --approve, --reject, or --revise")


@app.command("ingest-url")
def ingest_url_command(
    url: Annotated[str, typer.Argument(help="Public HTTPS URL to download permitted media from")],
    target: Annotated[
        TargetMediaKind,
        typer.Option("--target", help="Destination folder: raw_footage or references"),
    ] = "raw_footage",
    permitted: Annotated[
        bool,
        typer.Option("--permitted", help="Confirm copyright / usage permission for this URL"),
    ] = False,
    subfolder: Annotated[
        str | None,
        typer.Option("--subfolder", help="Optional subfolder inside target directory"),
    ] = None,
) -> None:
    """Download explicitly permitted HTTPS media into raw footage/ or references/ via yt-dlp."""
    settings = AppSettings()
    orch = StudioOrchestrator(settings)
    try:
        res = orch.ingest_permitted_url(
            url=url,
            permitted=permitted,
            target_kind=target,
            subfolder=subfolder,
        )
    except Exception as exc:
        console.print(f"[red]Download refused or failed: {exc}[/red]")
        raise typer.Exit(code=2) from exc
    console.print(f"[green]Saved permitted media:[/green] {res.saved_path}")


@app.command("migrate")
def migrate_command(
    remove_empty_legacy: Annotated[
        bool,
        typer.Option("--remove-empty-legacy", help="Delete empty legacy input/output/templates"),
    ] = False,
) -> None:
    """Back up config/DB and migrate legacy input/output folders to V3 export layout."""
    settings = AppSettings()
    report = migrate_workspace_layout(settings, remove_empty_legacy=remove_empty_legacy)
    console.print(f"[green]Migration complete.[/green] Backup: {report.backup_dir}")
    console.print(
        f"Moved: {report.files_moved} | Skipped: {report.files_skipped} | "
        f"DB rows updated: {report.db_rows_updated}"
    )
    for note in report.notes:
        console.print(f" - {note}")


@app.command("render-plan")
def render_plan_command(
    plan_file: Annotated[
        Path, typer.Argument(help="Shot list (beats) or EditDecisionPlan JSON to render")
    ],
    footage: Annotated[
        Path | None, typer.Option("--footage", help="Footage folder (default: 'raw footage/')")
    ] = None,
    encoder: Annotated[
        str | None, typer.Option("--encoder", help="h264_nvenc or libx264 (default: auto)")
    ] = None,
) -> None:
    """Render a hand-authored cut and report measured loudness, colour and beat sync."""
    settings = AppSettings()
    configure_logging(settings.logs_dir)
    folder = footage or (settings.workspace_root / "raw footage")
    report = render_authored_plan(plan_file, folder, settings, encoder)
    table = Table(title=f"Rendered {report.plan.reel_id}")
    table.add_column("Property")
    table.add_column("Value")
    table.add_row("Video", str(report.result.video_path))
    table.add_row("Duration", f"{report.result.expected_duration_sec:.2f} s")
    table.add_row("Encoder", report.result.encoder_used)
    table.add_row("Shots", str(len(report.plan.timeline_segments)))
    lufs = "unmeasured" if report.loudness_lufs is None else f"{report.loudness_lufs:.1f} LUFS"
    peak = "unmeasured" if report.true_peak_db is None else f"{report.true_peak_db:.1f} dBTP"
    table.add_row("Loudness / true peak", f"{lufs} / {peak}")
    table.add_row("Colour", report.color_summary)
    if report.cuts_on_beat is not None and report.mean_cut_offset_ms is not None:
        table.add_row(
            "Detected cuts on beat",
            f"{report.cuts_on_beat * 100:.0f}% (mean offset {report.mean_cut_offset_ms:.0f} ms)",
        )
    table.add_row("Compiled plan", str(report.plan_path))
    console.print(table)


@app.command("auto-cut")
def auto_cut_command(
    music: Annotated[Path, typer.Argument(help="Licensed music track to cut to")],
    footage: Annotated[
        Path | None, typer.Option("--footage", help="Footage folder (default: 'raw footage/')")
    ] = None,
    beats: Annotated[int, typer.Option(min=8, max=256, help="Montage length in beats")] = 48,
    reel_id: Annotated[str, typer.Option(help="Name of the cut")] = "auto_montage",
    license_terms: Annotated[str, typer.Option(help="Music licence / attribution text")] = "",
) -> None:
    """Build a beat-synced impact montage automatically and save it as an editable shot list."""
    settings = AppSettings()
    configure_logging(settings.logs_dir)
    folder = footage or (settings.workspace_root / "raw footage")
    out_file = build_auto_cut(music, folder, settings, reel_id, beats, license_terms)
    console.print(f"Shot list written to {out_file}")
    console.print(f"Render it with: reel-studio render-plan \"{out_file}\"")


@app.command("serve")
def serve_command(
    host: str = "127.0.0.1",
    port: int = 8742,
) -> None:
    """Start local FastAPI studio server (bound to localhost by default)."""
    uvicorn.run("app.api.main:app", host=host, port=port, reload=False)
