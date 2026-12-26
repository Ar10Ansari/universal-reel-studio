"""Resumable 14-stage pipeline orchestrator with SQLite checkpointing and crash recovery."""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.config.hardware import probe_hardware
from app.config.settings import AppSettings
from app.db.database import Database
from app.db.repositories import (
    AnalysisCacheRepository,
    CreativeQCReportRepository,
    JobRecord,
    JobRepository,
    MediaRepository,
    PreferenceRepository,
    ProjectRepository,
    QCReportRepository,
    ReelPlanRepository,
    ReviewRepository,
    RevisionSnapshotRepository,
)
from app.models.analysis import CandidateMoment, GenrePrediction, ProjectAnalysisSummary
from app.models.common import (
    ApprovalStatus,
    JobStage,
    JobStatus,
)
from app.models.media import AudioAnalysis, MediaAsset, MediaType, SceneSegment
from app.models.motion import MotionTrack
from app.models.plan import EditDecisionPlan, MusicOutputMode, MusicRecommendation, RevisionRequest
from app.models.project import ProjectResponse
from app.models.qc import CreativeQCReport, QCReport, RenderArtifact, RevisionSnapshot
from app.preferences.calibrator import PreferenceCalibrator
from app.security.paths import (
    SUPPORTED_AUDIO_EXTENSIONS,
    validate_contained_path,
    validate_source_folder,
)
from engine.audio_intelligence.acoustics import analyze_wav_acoustics
from engine.audio_intelligence.extractor import extract_audio_wav
from engine.audio_intelligence.transcriber import FasterWhisperTranscriber, TranscriberProtocol
from engine.clip_selection.scorer import score_narrative_candidates
from engine.creative_director.beat_plan import decisions_after_retime, retime_kept_timeline
from engine.creative_director.director import (
    MIN_AUDIBLE_MUSIC_INTENSITY,
    build_edit_decision_plan,
    revise_edit_decision_plan,
)
from engine.creative_director.gemini_adapter import GeminiCreativeAdapter
from engine.genre_detection.classifier import classify_project_genres
from engine.genre_detection.registry import GenreRegistry
from engine.ingestion.downloader import (
    DownloadRequest,
    DownloadResult,
    TargetMediaKind,
    download_permitted_media,
)
from engine.ingestion.scanner import scan_footage_folder
from engine.media_intelligence.probe import MediaProbeError, probe_media_asset
from engine.media_intelligence.proxy import ensure_proxy_video
from engine.media_intelligence.scenes import detect_scenes
from engine.media_intelligence.visual_analyzer import analyze_visual_scenes
from engine.music_intelligence import (
    MusicCandidate,
    analyze_music_file,
    build_user_track_candidate,
    get_default_music_directions,
    load_verified_project_music,
)
from engine.music_intelligence.analyzer import ANALYSIS_VERSION
from engine.narrative.detector import detect_narrative_units
from engine.quality_control.checks import run_quality_control
from engine.quality_control.creative_qc import (
    apply_targeted_creative_fixes,
    evaluate_creative_quality,
)
from engine.reel_planner.feasibility import estimate_reel_feasibility
from engine.reel_planner.planner import ReelPlanDraft, build_reel_drafts
from engine.reference_intelligence import (
    ProjectReferenceProfile,
    scan_and_analyze_references,
)
from engine.rendering.renderer import RenderResult, render_reel
from engine.rendering.reports import write_project_report, write_reel_creative_report
from engine.rendering.resolve_export import export_plan_fcpxml
from engine.trends.library import TrendLibrary
from engine.trends.providers import (
    LocalCatalogTrendProvider,
    TrendRefreshService,
    TrendRefreshSummary,
    UserCustomTrendProvider,
    YouTubePublicFeedProvider,
)

if TYPE_CHECKING:
    from engine.creative_director.studio_edit import StudioEdit

logger = logging.getLogger("reel_studio.orchestrator")
# Tracks whose re-analysis failed in this process (path, mtime, size): not retried each call.
_MUSIC_REFRESH_FAILED: set[tuple[str, int, int]] = set()

# Analysis cache kinds carry a version: bump it whenever an analyzer changes what it produces
# (HDR-aware probe, motion-based scene splits, impact events) so stale results are not reused.
PROBE_CACHE = "probe.v2"
SCENES_CACHE = "scenes.v2"
AUDIO_CACHE = "audio.v2"
TRACKS_CACHE = "motion_tracks"  # one entry per set of clips; the tracker's version is in the key


_GENERATION_KEY = "reel_generation"  # analysis-cache slot: which reels the last run made
_GENERATION_TYPE = "reel_ids"


class PipelineCancelledError(RuntimeError):
    """Raised cleanly when user cancels an active job."""


def _beat_recut_fields(kept: EditDecisionPlan, recut: EditDecisionPlan) -> dict[str, Any]:
    """What a beat re-cut replaces in a plan: everything tied to where the cuts fall.

    The reel's own choices (hook text, colour, captions, graphics, music level) stay.
    """
    sound = recut.sound_design
    update: dict[str, Any] = {
        "timeline_segments": recut.timeline_segments,
        "beat_lock": recut.beat_lock,
        "beat_note": recut.beat_note,
        "bed_levels": recut.bed_levels,
        "edit_style": recut.edit_style,
        "target_duration_sec": recut.target_duration_sec,
        "sound_design": kept.sound_design.model_copy(
            update={
                "music_start_sec": sound.music_start_sec,
                "music_bpm": sound.music_bpm,
                "music_first_beat_sec": sound.music_first_beat_sec,
                "music_fade_in_sec": sound.music_fade_in_sec,
                "music_fade_out_sec": sound.music_fade_out_sec,
                "sfx_cues": sound.sfx_cues,
                "dialogue_duck_windows": sound.dialogue_duck_windows,
                "music_curve": sound.music_curve,
                "designed_sfx": sound.designed_sfx,
            }
        ),
    }
    if kept.creative_direction is not None and recut.creative_direction is not None:
        update["creative_direction"] = kept.creative_direction.model_copy(
            update={"beat_sync_decisions": recut.creative_direction.beat_sync_decisions}
        )
    return update


def _beat_planning_scope(
    project: ProjectResponse,
    summary: ProjectAnalysisSummary,
    drafts: list[ReelPlanDraft],
    draft: ReelPlanDraft,
    claimed: list[tuple[str, float, float]],
) -> tuple[list[CandidateMoment] | None, list[tuple[str, float, float]] | None]:
    """(reserve footage, footage that belongs to other reels) for beat planning one reel.

    A single reel may draw on every scored moment of the project. With several reels each one
    stays clear of what the others were given or have already used, unless reuse is allowed.
    """
    if len(drafts) == 1:
        # One draft may draw on every scored moment, but never on what other reels show.
        return summary.candidates, (None if project.allow_clip_reuse else claimed or None)
    if project.allow_clip_reuse:
        return None, None
    others = [
        (span.asset_id, span.start_sec, span.end_sec)
        for other in drafts
        if other.reel_id != draft.reel_id
        for cand in other.candidates
        for span in cand.narrative_unit.clip_spans[:1]
    ]
    return None, others + claimed


class StudioOrchestrator:
    """Coordinates analysis, planning, creative direction, rendering, QC, and review."""

    def __init__(
        self,
        settings: AppSettings,
        db: Database | None = None,
        transcriber: TranscriberProtocol | None = None,
    ) -> None:
        self.settings = settings
        self.settings.ensure_runtime_dirs()
        self.settings.apply_runtime_env()

        self.db = db or Database(self.settings.db_path)
        self.db.initialize()

        self.projects = ProjectRepository(self.db)
        self.jobs = JobRepository(self.db)
        self.media = MediaRepository(self.db)
        self.cache = AnalysisCacheRepository(self.db)
        self.plans = ReelPlanRepository(self.db)
        self.qc_reports = QCReportRepository(self.db)
        self.creative_qc_reports = CreativeQCReportRepository(self.db)
        self.revision_snapshots = RevisionSnapshotRepository(self.db)
        self.reviews = ReviewRepository(self.db)
        self.pref_repo = PreferenceRepository(self.db)

        repo_config = Path(__file__).resolve().parents[2] / "config"
        self.calibrator = PreferenceCalibrator(
            self.pref_repo,
            self.settings.config_dir / "scoring_defaults.yaml",
        )
        genres_dir = self.settings.config_dir / "genres"
        if not genres_dir.exists() and (repo_config / "genres").exists():
            genres_dir = repo_config / "genres"
        self.registry = GenreRegistry.load_from_directory(genres_dir)
        catalog_file = self.settings.config_dir / "trends" / "trends_catalog.json"
        if not catalog_file.exists():
            default_cat = repo_config / "trends" / "trends_catalog.json"
            if default_cat.exists():
                catalog_file.parent.mkdir(parents=True, exist_ok=True)
                catalog_file.write_text(default_cat.read_text(encoding="utf-8"), encoding="utf-8")
        self.trends = TrendLibrary.load_from_file(catalog_file)
        self.trend_service = TrendRefreshService(
            catalog_path=catalog_file,
            providers=[
                LocalCatalogTrendProvider(catalog_file),
                YouTubePublicFeedProvider(enabled=False),
                UserCustomTrendProvider(self.settings.data_dir / "user_trends.json"),
            ],
        )
        self.gemini = GeminiCreativeAdapter(self.settings)
        self.transcriber: TranscriberProtocol = transcriber or FasterWhisperTranscriber(
            self.settings
        )

    def recover_on_startup(self) -> list[JobRecord]:
        """Mark any jobs left RUNNING at crash time as PAUSED and clean stray tmp renders."""
        recovered = self.jobs.recover_interrupted_jobs()
        for tmp_file in self.settings.output_dir.rglob("*.tmp.mp4"):
            tmp_file.unlink(missing_ok=True)
        return recovered

    def _check_cancel(self, job_id: str) -> None:
        if self.jobs.is_cancel_requested(job_id):
            raise PipelineCancelledError(f"Job {job_id} cancelled by user")

    def run_analysis(self, project_id: str, job_id: str | None = None) -> ProjectAnalysisSummary:
        """Execute non-destructive ingestion, probing, visual, audio, genre, and feasibility."""
        project = self._require_project(project_id)
        job = self.jobs.get(job_id) if job_id else self.jobs.create(project_id)
        assert job is not None

        try:
            self.jobs.update_stage(job.job_id, JobStatus.RUNNING, JobStage.INGESTION, 5.0)
            self._check_cancel(job.job_id)
            raw_assets = scan_footage_folder(
                project_id, project.source_folder, exclude=project.exclude_files
            )
            self.media.upsert_many(raw_assets)

            self.jobs.update_stage(job.job_id, JobStatus.RUNNING, JobStage.PROBE_AND_PROXY, 18.0)
            probed_assets: list[MediaAsset] = []
            for asset in raw_assets:
                self._check_cancel(job.job_id)
                cached_probe = self.cache.get(asset.asset_id, asset.sha256_prefix, PROBE_CACHE)
                if cached_probe:
                    probed = MediaAsset.model_validate(cached_probe)
                else:
                    try:
                        probed = probe_media_asset(asset)
                    except MediaProbeError as exc:
                        logger.warning("Skipping unprobeable asset %s: %s", asset.filename, exc)
                        continue
                    proxy = ensure_proxy_video(probed, self.settings)
                    if proxy is not None:
                        probed = probed.model_copy(update={"proxy_path": str(proxy)})
                    self.cache.put(asset.asset_id, asset.sha256_prefix, PROBE_CACHE, probed)
                if probed.duration_sec <= 0.0:
                    logger.warning("Skipping zero-duration asset %s", asset.filename)
                    continue
                probed_assets.append(probed)
            self.media.upsert_many(probed_assets)

            self.jobs.update_stage(job.job_id, JobStatus.RUNNING, JobStage.VISUAL_ANALYSIS, 35.0)
            all_scenes: list[SceneSegment] = []
            for asset in probed_assets:
                self._check_cancel(job.job_id)
                if asset.media_type != MediaType.VIDEO:
                    continue
                cached_sc = self.cache.get(asset.asset_id, asset.sha256_prefix, SCENES_CACHE)
                if cached_sc and isinstance(cached_sc.get("items"), list):
                    scenes = [SceneSegment.model_validate(s) for s in cached_sc["items"]]
                else:
                    spans = detect_scenes(asset)
                    scenes = analyze_visual_scenes(asset, spans)
                    self.cache.put(
                        asset.asset_id,
                        asset.sha256_prefix,
                        SCENES_CACHE,
                        {"items": [s.model_dump() for s in scenes]},
                    )
                all_scenes.extend(scenes)

            if project.edit_style != "classic":
                # Where the subject is and when it moves, for the studio edit.
                self.jobs.update_stage(
                    job.job_id, JobStatus.RUNNING, JobStage.VISUAL_ANALYSIS, 44.0
                )
                self._motion_tracks(
                    project_id,
                    probed_assets,
                    cancel_check=lambda: self.jobs.is_cancel_requested(job.job_id),
                )
                self._check_cancel(job.job_id)

            self.jobs.update_stage(job.job_id, JobStatus.RUNNING, JobStage.AUDIO_ANALYSIS, 52.0)
            all_audio: list[AudioAnalysis] = []
            try:
                for asset in probed_assets:
                    self._check_cancel(job.job_id)
                    if not asset.has_audio:
                        continue
                    cached_aud = self.cache.get(asset.asset_id, asset.sha256_prefix, AUDIO_CACHE)
                    if cached_aud:
                        aud = AudioAnalysis.model_validate(cached_aud)
                    else:
                        wav = extract_audio_wav(asset, self.settings)
                        if wav is None:
                            continue
                        aud = analyze_wav_acoustics(asset.asset_id, wav)
                        transcript = self.transcriber.transcribe(wav)
                        lang = getattr(self.transcriber, "last_detected_language", None)
                        aud = aud.model_copy(
                            update={"transcript_segments": transcript, "language": lang}
                        )
                        self.cache.put(asset.asset_id, asset.sha256_prefix, AUDIO_CACHE, aud)
                    all_audio.append(aud)
            finally:
                # Free Whisper weights before downstream stages on 16GB RAM hardware
                self.transcriber.release()
                gc.collect()

            self.jobs.update_stage(job.job_id, JobStatus.RUNNING, JobStage.GENRE_DETECTION, 65.0)
            genre_pred = classify_project_genres(
                registry=self.registry,
                assets=probed_assets,
                scenes=all_scenes,
                audio_analyses=all_audio,
                manual_override=project.manual_genre_override,
                project_name=project.name,
            )

            self.jobs.update_stage(
                job.job_id, JobStatus.RUNNING, JobStage.NARRATIVE_DETECTION, 74.0
            )
            units = detect_narrative_units(probed_assets, all_scenes, all_audio)

            self.jobs.update_stage(job.job_id, JobStatus.RUNNING, JobStage.CLIP_SELECTION, 82.0)
            weights = self.calibrator.get_effective_weights()
            candidates = score_narrative_candidates(units, all_scenes, all_audio, weights)

            self.jobs.update_stage(job.job_id, JobStatus.RUNNING, JobStage.REEL_PLANNING, 88.0)
            feasibility = estimate_reel_feasibility(
                candidates,
                requested_reels=project.requested_reels,
                allow_clip_reuse=project.allow_clip_reuse,
            )

            total_dur = round(sum(a.duration_sec for a in probed_assets), 2)
            word_count = sum(
                len(seg.text.split())
                for aud in all_audio
                for seg in aud.transcript_segments
            )
            summary = ProjectAnalysisSummary(
                project_id=project_id,
                asset_count=len(probed_assets),
                video_count=sum(1 for a in probed_assets if a.media_type == MediaType.VIDEO),
                audio_count=sum(1 for a in probed_assets if a.media_type == MediaType.AUDIO),
                total_duration_sec=total_dur,
                scene_count=len(all_scenes),
                transcript_word_count=word_count,
                genre_prediction=genre_pred,
                feasibility=feasibility,
                candidates=candidates,
            )
            self.cache.save_project_summary(summary)
            # Separately inspect & cache reference style profile if configured or populated
            self.analyze_project_references(project_id=project_id)
            return summary

        except PipelineCancelledError as exc:
            self.jobs.update_stage(
                job.job_id, JobStatus.CANCELLED, JobStage.INGESTION, 0.0, error_message=str(exc)
            )
            raise
        except Exception as exc:
            self.jobs.update_stage(
                job.job_id, JobStatus.FAILED, JobStage.INGESTION, 0.0, error_message=str(exc)
            )
            raise

    def get_project_music_pool(self, project_id: str | None = None) -> list[MusicCandidate]:
        """Return clean direction catalog plus verified uploaded music for the project."""
        pool: list[MusicCandidate] = []
        if project_id:
            proj_music_dir = validate_contained_path(project_id, self.settings.user_music_dir)
            pool.extend(load_verified_project_music(proj_music_dir))
        pool.extend(get_default_music_directions())
        return pool

    def refresh_project_music_analysis(self, project_id: str) -> int:
        """Re-analyse uploaded tracks whose stored analysis predates the beat grid.

        Old sidecars hold a rough tempo and no grid, so cuts planned from them drift off the
        beat. Called before planning, never from read-only listings. Returns how many changed.
        """
        proj_dir = validate_contained_path(project_id, self.settings.user_music_dir)
        if not proj_dir.is_dir():
            return 0
        refreshed = 0
        for meta in sorted(proj_dir.glob("*.music.json")):
            memo: tuple[str, int, int] | None = None
            try:
                cand = MusicCandidate.model_validate_json(meta.read_text(encoding="utf-8"))
                version = cand.analysis.analysis_version if cand.analysis else 0
                track = Path(cand.track_path) if cand.track_path else None
                if version >= ANALYSIS_VERSION or track is None or not track.exists():
                    continue
                stat = track.stat()
                memo = (str(track), stat.st_mtime_ns, stat.st_size)
                if memo in _MUSIC_REFRESH_FAILED:
                    continue
                analysis = analyze_music_file(
                    track,
                    track_id=cand.analysis.track_id if cand.analysis else None,
                    title=cand.title,
                    artist=cand.artist,
                    tmp_root=self.settings.tmp_dir,
                )
                update: dict[str, Any] = {"analysis": analysis}
                bpm = analysis.bpm_estimate
                if bpm:
                    update["bpm"] = bpm
                    update["bpm_range"] = (max(55, round(bpm - 14)), min(195, round(bpm + 14)))
                fresh = cand.model_copy(update=update)
                tmp_path = meta.with_name(meta.name + ".tmp")
                tmp_path.write_text(fresh.model_dump_json(indent=2), encoding="utf-8")
                os.replace(tmp_path, meta)  # atomic: a reader never sees half a file
                refreshed += 1
            except Exception as exc:  # a bad track must not stop planning: keep the old data
                logger.warning("Music re-analysis skipped for %s: %s", meta.name, exc)
                if memo is not None:
                    _MUSIC_REFRESH_FAILED.add(memo)
        return refreshed

    def register_user_music(
        self,
        project_id: str,
        filename: str,
        raw_bytes: bytes,
        license_verified: bool,
        license_terms: str,
        title: str | None = None,
        artist: str | None = None,
    ) -> MusicCandidate:
        """Validate, save, analyze via local DSP, and store user-owned licensed music."""
        self._require_project(project_id)
        if not license_verified:
            raise ValueError(
                "Music license verification is required before enabling licensed music mixing."
            )
        safe_name = Path(filename).name.strip()
        if not safe_name:
            raise ValueError("Music filename is empty")
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format '{ext}'. Allowed: {sorted(SUPPORTED_AUDIO_EXTENSIONS)}"
            )
        if len(raw_bytes) == 0:
            raise ValueError("Uploaded audio file is empty")
        if len(raw_bytes) > 35 * 1024 * 1024:
            raise ValueError("Audio upload exceeds 35 MB limit")

        proj_dir = validate_contained_path(project_id, self.settings.user_music_dir)
        proj_dir.mkdir(parents=True, exist_ok=True)
        dest_audio = validate_contained_path(safe_name, proj_dir)
        number = 2
        while dest_audio.exists() and dest_audio.read_bytes() != raw_bytes:
            # A reel's music timing belongs to the audio stored at its track's path, so other
            # audio under the same name gets a file (and with it a track id) of its own.
            dest_audio = validate_contained_path(
                f"{Path(safe_name).stem}_{number}{ext}", proj_dir
            )
            number += 1
        existed = dest_audio.exists()
        dest_audio.write_bytes(raw_bytes)

        try:
            analysis = analyze_music_file(
                dest_audio,
                title=title or Path(safe_name).stem.replace("_", " ").title(),
                artist=artist or "User Supplied",
                tmp_root=self.settings.tmp_dir,
            )
        except Exception as exc:
            if not existed:
                dest_audio.unlink(missing_ok=True)  # never keep a track without its analysis
            if isinstance(exc, RuntimeError | ValueError | OSError):
                raise ValueError(f"This audio file could not be read: {exc}") from exc
            raise
        summary = self.cache.get_project_summary(project_id)
        genre_tags = (
            [summary.genre_prediction.effective_genre, "mixed"] if summary else ["mixed"]
        )
        candidate = build_user_track_candidate(
            track_path=dest_audio,
            analysis=analysis,
            license_verified=True,
            license_terms=license_terms or "User-confirmed usage rights",
            genre_tags=genre_tags,
        )
        meta_path = dest_audio.with_suffix(dest_audio.suffix + ".music.json")
        meta_path.write_text(candidate.model_dump_json(indent=2), encoding="utf-8")
        return candidate

    def _ref_cache_file(self, project_id: str | None) -> Path:
        ref_dir = self.settings.data_dir / "reference_profiles"
        ref_dir.mkdir(parents=True, exist_ok=True)
        key = project_id or "workspace_default"
        return validate_contained_path(f"{key}.json", ref_dir)

    def analyze_project_references(
        self,
        project_id: str | None = None,
        references_folder: str | None = None,
        subfolder: str | None = None,
    ) -> ProjectReferenceProfile:
        """Scan reference videos/images separately without modifying originals."""
        target_sub = subfolder
        raw_dir: Path | None = None
        if references_folder:
            raw_dir = validate_source_folder(references_folder)
        elif project_id:
            proj = self.projects.get(project_id)
            if proj:
                if proj.references_folder:
                    raw_dir = validate_source_folder(proj.references_folder)
                if target_sub is None:
                    target_sub = proj.reference_subfolder

        ref_root = raw_dir or self.settings.references_dir
        profile = scan_and_analyze_references(
            ref_root,
            subfolder=target_sub,
            tmp_root=self.settings.tmp_dir,
        )
        self._ref_cache_file(project_id).write_text(
            profile.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return profile

    def get_project_reference_profile(
        self,
        project_id: str | None = None,
    ) -> ProjectReferenceProfile | None:
        """Load cached reference style profile if present, or scan references/ cleanly."""
        cache_file = self._ref_cache_file(project_id)
        if cache_file.exists():
            try:
                return ProjectReferenceProfile.model_validate_json(
                    cache_file.read_text(encoding="utf-8")
                )
            except Exception as exc:
                logger.warning("Re-scanning references after cache read issue: %s", exc)
        return self.analyze_project_references(project_id=project_id)

    def _reference_for(self, project: ProjectResponse) -> ProjectReferenceProfile | None:
        """The project's reference style, or None when the user switched references off."""
        if project.reference_mode == "off":
            return None
        return self.get_project_reference_profile(project.project_id)

    def ingest_permitted_url(
        self,
        url: str,
        permitted: bool,
        target_kind: TargetMediaKind = "raw_footage",
        subfolder: str | None = None,
    ) -> DownloadResult:
        """Safely download explicitly permitted HTTPS media into raw footage/ or references/."""
        dest_root = (
            self.settings.raw_footage_dir
            if target_kind == "raw_footage"
            else self.settings.references_dir
        )
        return download_permitted_media(
            DownloadRequest(
                url=url,
                permitted=permitted,
                target_kind=target_kind,
                subfolder=subfolder,
            ),
            dest_root=dest_root,
        )

    def refresh_trends(
        self,
        genre: str | None = None,
        platform: str | None = None,
    ) -> TrendRefreshSummary:
        """Refresh trends via configured modular providers and reload catalog."""
        summary = self.trend_service.refresh(genre=genre, platform=platform)
        self.trends = TrendLibrary.load_from_file(self.trend_service.catalog_path)
        return summary

    def _motion_tracks(
        self,
        project_id: str,
        assets: list[MediaAsset],
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, MotionTrack]:
        """Motion tracks of the project's clips, from the cache or measured now.

        Tracking the footage is a help, never a condition: without tracks the reel is still cut.
        """
        from engine.media_intelligence.motion_track import track_clips, track_signature

        videos = [a for a in assets if a.media_type == MediaType.VIDEO]
        if not videos:
            return {}
        key = track_signature(videos)
        cached = self.cache.get(project_id, key, TRACKS_CACHE)
        if cached and isinstance(cached.get("tracks"), dict):
            return {k: MotionTrack.model_validate(v) for k, v in cached["tracks"].items()}
        try:
            tracks = track_clips(videos, cancel_check=cancel_check)
        except Exception:
            logger.exception("Clip tracking failed for %s; continuing without it", project_id)
            return {}
        if not (cancel_check and cancel_check()):
            payload = {k: t.model_dump() for k, t in tracks.items()}
            self.cache.put(project_id, key, TRACKS_CACHE, {"tracks": payload})
        return tracks

    def _studio_edit(
        self,
        project: ProjectResponse,
        genre: str | GenrePrediction,
        assets: list[MediaAsset],
        ref_profile: ProjectReferenceProfile | None,
        bpm: float | None = None,
    ) -> StudioEdit | None:
        """Style and tracks for the studio edit, or None when the project wants the classic cut."""
        if project.edit_style == "classic":
            return None
        from engine.creative_director.studio_edit import studio_for

        return studio_for(
            project.edit_style,
            genre if isinstance(genre, str) else genre.effective_genre,
            self._motion_tracks(project.project_id, assets),
            ref_profile,
            use_reference=project.reference_mode != "off",
            bpm=bpm,
        )

    def _refinish(
        self,
        project: ProjectResponse,
        plan: EditDecisionPlan,
        assets: list[MediaAsset],
        audios: list[AudioAnalysis],
        ref_profile: ProjectReferenceProfile | None,
    ) -> EditDecisionPlan:
        """Re-fit camera, joins, type and sound after a reel was changed; a no-op for others."""
        if not plan.edit_style:
            return plan
        from engine.creative_director.studio_edit import refinish

        lock = plan.beat_lock
        studio = self._studio_edit(
            project, plan.genre, assets, ref_profile, lock.bpm if lock else None
        )
        if studio is None:
            return plan
        track = plan.sound_design.music_track_path
        song = next(
            (c for c in self.get_project_music_pool(project.project_id) if c.track_path == track),
            None,
        )
        sections = song.analysis.sections if track and song and song.analysis else []
        studio = replace(studio, keep_look=plan.color_grade != studio.style.look.look)
        return refinish(plan, studio, assets, audios, sections)

    def generate_plans(
        self,
        project_id: str,
        summary: ProjectAnalysisSummary,
        target_count: int | None = None,
        selected_music_id: str | None = None,
        music_output_mode_override: MusicOutputMode | None = None,
        music_intensity: float = 0.45,
        preserve_original_audio: bool = True,
    ) -> list[EditDecisionPlan]:
        """Generate and store independent validated EditDecisionPlans for each Reel."""
        project = self._require_project(project_id)
        assets = self.media.list_by_project(project_id)
        scenes = self._load_cached_scenes(assets)
        audios = self._load_cached_audio(assets)

        drafts = build_reel_drafts(
            project_id=project_id,
            candidates=summary.candidates,
            feasibility=summary.feasibility,
            platforms=project.platforms,
            target_count=target_count,
            custom_duration_sec=project.target_duration_sec,
            allow_clip_reuse=project.allow_clip_reuse,
            scenes=scenes,
            reference_profile=self._reference_for(project),
        )

        trend_matches = self.trends.query(
            genre=summary.genre_prediction.effective_genre,
            include_stale=False,
        )
        trend_refs = [f"{m.entry.trend_id} ({m.freshness_status})" for m in trend_matches[:4]]
        prefs = self.calibrator.get_effective_preferences()
        self.refresh_project_music_analysis(project_id)
        music_pool = self.get_project_music_pool(project_id)
        ref_profile = self._reference_for(project)
        chosen = next((c for c in music_pool if c.candidate_id == selected_music_id), None)
        studio = self._studio_edit(
            project,
            summary.genre_prediction,
            assets,
            ref_profile,
            chosen.bpm if chosen else None,
        )

        plans: list[EditDecisionPlan] = []
        claimed: list[tuple[str, float, float]] = []
        for draft in drafts:
            reserve, blocked = _beat_planning_scope(project, summary, drafts, draft, claimed)
            plan = build_edit_decision_plan(
                project=project,
                genre_prediction=summary.genre_prediction,
                registry=self.registry,
                draft=draft,
                assets=assets,
                scenes=scenes,
                audio_analyses=audios,
                user_preferences=prefs,
                trend_references=trend_refs,
                music_candidates=music_pool,
                selected_music_id=selected_music_id,
                music_output_mode_override=music_output_mode_override,
                music_intensity=music_intensity,
                preserve_original_audio=preserve_original_audio,
                reference_profile=ref_profile,
                reserve_candidates=reserve,
                blocked_source_ranges=blocked,
                studio=studio,
            )
            claimed.extend((t.asset_id, t.source_in, t.source_out) for t in plan.timeline_segments)
            transcripts = [
                c.narrative_unit.transcript_summary
                for c in draft.candidates
                if c.narrative_unit.transcript_summary
            ]
            plan, _ = self.gemini.maybe_refine_plan(project, plan, transcripts=transcripts)
            self.plans.save(plan)
            plans.append(plan)
        # Later re-cuts of one reel must rebuild the same set of drafts, whatever count was
        # asked for here, and must only stay clear of the reels of this generation.
        self.cache.put(
            project_id, _GENERATION_KEY, _GENERATION_TYPE, {"reel_ids": [p.reel_id for p in plans]}
        )
        return plans

    def _generated_reel_ids(self, project_id: str) -> list[str]:
        """Reel ids of the project's latest generation (empty when it was never recorded)."""
        record = self.cache.get(project_id, _GENERATION_KEY, _GENERATION_TYPE) or {}
        return [str(r) for r in record.get("reel_ids", [])]

    def _claimed_by_other_reels(
        self, project_id: str, reel_id: str
    ) -> list[tuple[str, float, float]]:
        """Source ranges shown by the other reels of the current generation."""
        current = set(self._generated_reel_ids(project_id))
        return [
            (t.asset_id, t.source_in, t.source_out)
            for other in self.plans.list_by_project(project_id)
            if other.reel_id != reel_id and (not current or other.reel_id in current)
            for t in other.timeline_segments
        ]

    def _next_revision(self, plan: EditDecisionPlan) -> int:
        """One more than every revision this reel ever had, rejected ones included.

        The repair loop may ship an earlier revision again; counting from the stored plan
        alone would then hand out a number whose files and history rows already exist.
        """
        taken = [s.revision for s in self.revision_snapshots.list_by_reel(plan.reel_id)]
        return max([plan.revision, *taken]) + 1

    def _archive_revision_snapshot(
        self,
        project_id: str,
        plan: EditDecisionPlan,
        render_res: RenderResult,
        tech_qc: QCReport,
        creative_qc: CreativeQCReport,
        assets: list[MediaAsset],
        weaknesses_targeted: list[str] | None = None,
        summary_note: str = "",
    ) -> RevisionSnapshot:
        """Preserve render artifacts, JSON EDL, and Resolve FCPXML per revision."""
        rev_dir = self.settings.project_revisions_dir(project_id) / f"rev_{plan.revision}"
        rev_dir.mkdir(parents=True, exist_ok=True)

        def _copy_if_distinct(src: Path | None, dst: Path) -> Path | None:
            if src is None or not src.exists():
                return None
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            return dst

        rev_video = _copy_if_distinct(
            render_res.video_path, rev_dir / f"{plan.reel_id}_rev{plan.revision}.mp4"
        ) or (rev_dir / f"{plan.reel_id}_rev{plan.revision}.mp4")

        rev_thumb = _copy_if_distinct(
            render_res.thumbnail_path, rev_dir / f"{plan.reel_id}_rev{plan.revision}.jpg"
        ) or (rev_dir / f"{plan.reel_id}_rev{plan.revision}.jpg")

        rev_storyboard = _copy_if_distinct(
            render_res.storyboard_path,
            rev_dir / f"{plan.reel_id}_rev{plan.revision}_storyboard.jpg",
        )

        rev_preview = _copy_if_distinct(
            render_res.preview_path,
            rev_dir / f"{plan.reel_id}_rev{plan.revision}_preview.mp4",
        )

        (rev_dir / f"{plan.reel_id}_edl.json").write_text(
            plan.model_dump_json(indent=2), encoding="utf-8"
        )
        export_plan_fcpxml(
            plan, assets, rev_dir / f"{plan.reel_id}_rev{plan.revision}.fcpxml"
        )

        snapshot = RevisionSnapshot(
            project_id=project_id,
            reel_id=plan.reel_id,
            revision=plan.revision,
            video_path=str(rev_video),
            preview_path=str(rev_preview) if rev_preview else None,
            thumbnail_path=str(rev_thumb),
            storyboard_path=str(rev_storyboard) if rev_storyboard else None,
            technical_passed=tech_qc.passed,
            creative_passed=creative_qc.creative_passed,
            creative_score=creative_qc.overall_score,
            weaknesses_targeted=weaknesses_targeted or [],
            summary_note=summary_note,
        )
        self.revision_snapshots.save(snapshot)
        return snapshot

    def _render_evaluate_and_save(
        self,
        project: ProjectResponse,
        plan: EditDecisionPlan,
        all_plans: list[EditDecisionPlan],
        assets: list[MediaAsset],
        scenes: list[SceneSegment],
        audios: list[AudioAnalysis],
        ref_profile: ProjectReferenceProfile | None,
        encoder: str,
        approval_state: ApprovalStatus,
        cancel_check: Callable[[], bool] | None = None,
        weaknesses_targeted: list[str] | None = None,
        summary_note: str = "",
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[RenderResult, QCReport, CreativeQCReport, list[RenderArtifact]]:
        """Render, run Technical QC + Creative QC, archive revision, and persist artifacts."""
        render_res = render_reel(
            plan=plan,
            assets=assets,
            settings=self.settings,
            encoder=encoder,
            cancel_check=cancel_check,
            progress=progress,
        )
        qc = run_quality_control(
            plan=plan,
            all_plans=all_plans,
            assets=assets,
            render_result=render_res,
            allow_clip_reuse=project.allow_clip_reuse,
        ).model_copy(update={"revision": plan.revision})
        self.qc_reports.save(qc)

        creative_qc = evaluate_creative_quality(
            plan=plan,
            render_result=render_res,
            tech_qc=qc,
            assets=assets,
            scenes=scenes,
            audio_analyses=audios,
            reference_profile=ref_profile,
        )
        self.creative_qc_reports.save(creative_qc)
        self._archive_revision_snapshot(
            project_id=project.project_id,
            plan=plan,
            render_res=render_res,
            tech_qc=qc,
            creative_qc=creative_qc,
            assets=assets,
            weaknesses_targeted=weaknesses_targeted,
            summary_note=summary_note,
        )

        report_md = str(
            self.settings.project_reports_dir(project.project_id)
            / f"{project.project_id}_report.md"
        )
        sb_str = str(render_res.storyboard_path) if render_res.storyboard_path else None
        saved_artifacts: list[RenderArtifact] = []
        for plat, video_path in render_res.secondary_paths.items():
            artifact = RenderArtifact(
                reel_id=plan.reel_id,
                project_id=project.project_id,
                revision=plan.revision,
                platform_target=plat,
                video_path=str(video_path),
                thumbnail_path=str(render_res.thumbnail_path),
                preview_path=(
                    str(render_res.preview_path) if render_res.preview_path else None
                ),
                storyboard_path=sb_str,
                report_path=report_md,
                duration_sec=render_res.expected_duration_sec,
                encoder_used=render_res.encoder_used,
                qc_passed=qc.passed,
                creative_qc_passed=creative_qc.creative_passed,
                creative_score=creative_qc.overall_score,
                approval_status=approval_state,
            )
            self.plans.save_render_artifact(artifact)
            saved_artifacts.append(artifact)
        return render_res, qc, creative_qc, saved_artifacts

    def _shot_progress(
        self, job_id: str, reel: EditDecisionPlan, base: float, share: float, done: int, count: int
    ) -> None:
        """Move the job's progress bar while a reel's shots are being rendered."""
        self.jobs.update_stage(
            job_id,
            JobStatus.RUNNING,
            JobStage.RENDERING,
            round(base + share * done / max(1, count), 1),
            checkpoint={"active_reel": reel.reel_id, "revision": reel.revision, "shots": done},
        )

    def _write_canonical_edl(self, project_id: str, plans_list: list[EditDecisionPlan]) -> None:
        if not plans_list:
            return
        cre_dir = self.settings.project_creative_reports_dir(project_id)
        cre_dir.mkdir(parents=True, exist_ok=True)
        payload = (
            plans_list[0].model_dump()
            if len(plans_list) == 1
            else [p.model_dump() for p in plans_list]
        )
        (cre_dir / "edit_decision_plan.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def render_and_qc_all(
        self,
        project_id: str,
        job_id: str,
        plans_list: list[EditDecisionPlan],
        summary: ProjectAnalysisSummary,
    ) -> tuple[list[RenderArtifact], list[QCReport]]:
        """Render plans sequentially with iterative Creative QC (<=3 cycles) and reporting."""
        project = self._require_project(project_id)
        assets = self.media.list_by_project(project_id)
        scenes = self._load_cached_scenes(assets)
        audios = self._load_cached_audio(assets)
        ref_profile = self._reference_for(project)
        hw = probe_hardware(self.settings)

        artifacts: list[RenderArtifact] = []
        qc_list: list[QCReport] = []
        cqc_list: list[CreativeQCReport] = []

        approval_state = (
            ApprovalStatus.PENDING_REVIEW
            if project.manual_approval_required
            else ApprovalStatus.APPROVED
        )
        total = max(1, len(plans_list))
        max_cycles = min(3, max(1, project.max_revision_cycles))

        for idx, plan in enumerate(plans_list):
            self._check_cancel(job_id)
            pct = 90.0 + (8.0 * idx / float(total))
            self.jobs.update_stage(
                job_id,
                JobStatus.RUNNING,
                JobStage.RENDERING,
                pct,
                checkpoint={"active_reel": plan.reel_id, "revision": plan.revision},
            )
            active_plan = plan
            _, qc, cqc, saved_arts = self._render_evaluate_and_save(
                project=project,
                plan=active_plan,
                all_plans=plans_list,
                assets=assets,
                scenes=scenes,
                audios=audios,
                ref_profile=ref_profile,
                encoder=hw.selected_video_encoder,
                approval_state=approval_state,
                cancel_check=lambda: self.jobs.is_cancel_requested(job_id),
                summary_note="Initial render & QC evaluation",
                progress=partial(self._shot_progress, job_id, active_plan, pct, 6.0 / total),
            )

            # Iterative perfection loop (Single-Reel mode, capped at max_cycles <= 3)
            # A revision can score worse than what it replaced, so remember the best cycle.
            best_rank = (qc.passed, cqc.creative_passed, round(cqc.overall_score, 4))
            best_state = (active_plan, qc, cqc, saved_arts)
            cycle = 1
            iterative_enabled = len(plans_list) == 1 and project.requested_reels == 1
            while (
                iterative_enabled
                and cycle < max_cycles
                and not (qc.passed and cqc.creative_passed and not cqc.weaknesses)
            ):
                self._check_cancel(job_id)
                revised_plan, fixes_applied = apply_targeted_creative_fixes(
                    plan=active_plan,
                    creative_qc=cqc,
                    candidates=summary.candidates,
                    scenes=scenes,
                    reference_profile=ref_profile,
                )
                if revised_plan is None or not fixes_applied:
                    break
                weak_before = list(cqc.weaknesses)
                active_plan = self._refinish(
                    project, revised_plan, assets, audios, ref_profile
                ).model_copy(update={"revision": self._next_revision(active_plan)})
                plans_list[idx] = active_plan
                self.plans.save(active_plan)
                cycle += 1
                self.jobs.update_stage(
                    job_id,
                    JobStatus.RUNNING,
                    JobStage.RENDERING,
                    min(98.0, pct + cycle * 2.0),
                    checkpoint={
                        "active_reel": active_plan.reel_id,
                        "revision": active_plan.revision,
                        "fixes_applied": fixes_applied,
                    },
                )
                _, qc, cqc, saved_arts = self._render_evaluate_and_save(
                    project=project,
                    plan=active_plan,
                    all_plans=plans_list,
                    assets=assets,
                    scenes=scenes,
                    audios=audios,
                    ref_profile=ref_profile,
                    encoder=hw.selected_video_encoder,
                    approval_state=approval_state,
                    cancel_check=lambda: self.jobs.is_cancel_requested(job_id),
                    weaknesses_targeted=weak_before,
                    summary_note="; ".join(fixes_applied),
                )
                rank = (qc.passed, cqc.creative_passed, round(cqc.overall_score, 4))
                if rank > best_rank:
                    best_rank, best_state = rank, (active_plan, qc, cqc, saved_arts)

            if best_state[0] is not active_plan:
                # The last revision was no better than an earlier one: ship the best (on a tie,
                # the earlier) instead of a change that bought nothing.
                active_plan, qc, cqc, saved_arts = best_state
                plans_list[idx] = active_plan
                self.plans.save(active_plan)
                # "Latest" must mean the cut that ships: put its reviews and files back on top.
                self.qc_reports.save(qc)
                self.creative_qc_reports.save(cqc)
                for art in saved_arts:
                    self.plans.save_render_artifact(art)

            qc_list.append(qc)
            cqc_list.append(cqc)
            artifacts.extend(saved_arts)

        self._write_canonical_edl(project_id, plans_list)
        write_project_report(
            project=project,
            assets=assets,
            genre_prediction=summary.genre_prediction,
            feasibility=summary.feasibility,
            plans=plans_list,
            qc_reports=qc_list,
            settings=self.settings,
            creative_qc_reports=cqc_list,
        )

        final_status = (
            JobStatus.AWAITING_APPROVAL
            if project.manual_approval_required
            else JobStatus.COMPLETED
        )
        final_stage = (
            JobStage.APPROVAL_GATE
            if project.manual_approval_required
            else JobStage.FINAL_EXPORT
        )
        self.jobs.update_stage(job_id, final_status, final_stage, 100.0)
        return artifacts, qc_list

    def _mark_cancelled(self, job_id: str, reason: str) -> None:
        self.jobs.update_stage(
            job_id, JobStatus.CANCELLED, JobStage.RENDERING, 0.0, error_message=reason
        )

    def run_full_pipeline(
        self,
        project_id: str,
        job_id: str | None = None,
        target_count: int | None = None,
        selected_music_id: str | None = None,
        music_output_mode_override: MusicOutputMode | None = None,
        music_intensity: float = 0.45,
        preserve_original_audio: bool = True,
    ) -> dict[str, Any]:
        """Run end-to-end analysis, planning, creative direction, rendering, QC, and reporting."""
        job = self.jobs.get(job_id) if job_id else self.jobs.create(project_id)
        assert job is not None
        try:
            summary = self.run_analysis(project_id, job_id=job.job_id)
            self.jobs.update_stage(job.job_id, JobStatus.RUNNING, JobStage.CREATIVE_DIRECTION, 89.0)
            plans_list = self.generate_plans(
                project_id,
                summary,
                target_count=target_count,
                selected_music_id=selected_music_id,
                music_output_mode_override=music_output_mode_override,
                music_intensity=music_intensity,
                preserve_original_audio=preserve_original_audio,
            )
            artifacts, qc_list = self.render_and_qc_all(
                project_id, job.job_id, plans_list, summary
            )
            cqc_list = [
                rep
                for p in plans_list
                if (rep := self.creative_qc_reports.get_latest(p.reel_id)) is not None
            ]
            revisions = self.revision_snapshots.list_by_project(project_id)
            return {
                "job_id": job.job_id,
                "summary": summary,
                "plans": plans_list,
                "artifacts": artifacts,
                "qc_reports": qc_list,
                "creative_qc_reports": cqc_list,
                "revisions": revisions,
            }
        except PipelineCancelledError as exc:
            self._mark_cancelled(job.job_id, str(exc))
            raise
        except Exception as exc:
            if self.jobs.is_cancel_requested(job.job_id):
                # The renderer reports a cancel as an error of its own kind.
                self._mark_cancelled(job.job_id, str(exc))
                raise PipelineCancelledError(str(exc)) from exc
            self.jobs.update_stage(
                job.job_id,
                JobStatus.FAILED,
                JobStage.RENDERING,
                0.0,
                error_message=str(exc),
            )
            raise

    def revise_and_rerender(
        self,
        project_id: str,
        reel_id: str,
        revision: RevisionRequest,
    ) -> tuple[EditDecisionPlan, RenderArtifact, QCReport]:
        """Apply targeted manual revision feedback, re-render, and run Tech + Creative QC."""
        project = self._require_project(project_id)
        plan = self.plans.get(reel_id)
        if plan is None or plan.project_id != project_id:
            raise KeyError(f"Reel plan not found: {reel_id}")

        self.reviews.record(
            project_id,
            reel_id,
            ApprovalStatus.REVISION_REQUESTED,
            feedback_text=revision.feedback_text,
            revision_payload=revision.model_dump(),
        )
        self.calibrator.apply_review_feedback(
            plan, ApprovalStatus.REVISION_REQUESTED, revision.feedback_text, revision
        )

        pace_step = {"faster": 1, "slower": -1}.get(revision.pacing_delta or "", 0)
        if revision.preserve_timeline or revision.music_only:
            pace_step = 0
        pace_note = ""
        if plan.beat_lock is not None and pace_step:
            # Scaling speeds would push every cut off the beat: re-cut in beats instead.
            revised = revise_edit_decision_plan(
                plan, revision.model_copy(update={"pacing_delta": None})
            )
            wanted = max(-1, min(1, plan.beat_lock.pace + pace_step))
            recut = (
                self._replan_beat_pace(project, plan, wanted)
                if wanted != plan.beat_lock.pace
                else None
            )
            if recut is not None:
                revised = revised.model_copy(update=_beat_recut_fields(revised, recut))
                pace_note = " Re-cut on the beat grid with the new pace."
            else:
                pace_note = (
                    " Pace unchanged: the reel is cut to the music's beats and cannot go "
                    "further that way."
                )
        else:
            revised = revise_edit_decision_plan(plan, revision)
        assets = self.media.list_by_project(project_id)
        scenes = self._load_cached_scenes(assets)
        audios = self._load_cached_audio(assets)
        ref_profile = self._reference_for(project)
        revised = self._refinish(project, revised, assets, audios, ref_profile)
        revised = revised.model_copy(update={"revision": self._next_revision(plan)})
        self.plans.save(revised)

        all_plans = self.plans.list_by_project(project_id)
        hw = probe_hardware(self.settings)

        _, qc, creative_qc, saved_arts = self._render_evaluate_and_save(
            project=project,
            plan=revised,
            all_plans=all_plans,
            assets=assets,
            scenes=scenes,
            audios=audios,
            ref_profile=ref_profile,
            encoder=hw.selected_video_encoder,
            approval_state=ApprovalStatus.PENDING_REVIEW,
            weaknesses_targeted=[revision.feedback_text] if revision.feedback_text else [],
            summary_note=(
                f"Manual revision: {revision.feedback_text or 'targeted update'}.{pace_note}"
            ),
        )
        primary_plat = revised.platform_targets[0]
        primary_artifact = next(
            (a for a in saved_arts if a.platform_target == primary_plat),
            saved_arts[0],
        )
        self._write_canonical_edl(project_id, all_plans)
        write_reel_creative_report(
            revised, project, self.settings, qc=qc, creative_qc=creative_qc
        )
        return revised, primary_artifact, qc

    def _replan_beat_pace(
        self, project: ProjectResponse, plan: EditDecisionPlan, pace: int
    ) -> EditDecisionPlan | None:
        """Re-cut a beat-locked reel with shorter or longer shots, still on the beat grid."""
        lock = plan.beat_lock
        summary = self.cache.get_project_summary(project.project_id)
        if lock is None or summary is None:
            return None
        assets = self.media.list_by_project(project.project_id)
        scenes = self._load_cached_scenes(assets)
        ref_profile = self._reference_for(project)
        drafts, draft = self._draft_for_reel(project, plan, summary, scenes, ref_profile)
        if draft is None:
            return None
        claimed = self._claimed_by_other_reels(project.project_id, plan.reel_id)
        reserve, blocked = _beat_planning_scope(project, summary, drafts, draft, claimed)
        fresh = build_edit_decision_plan(
            project=project,
            genre_prediction=summary.genre_prediction,
            registry=self.registry,
            draft=draft,
            assets=assets,
            scenes=scenes,
            audio_analyses=self._load_cached_audio(assets),
            user_preferences=self.calibrator.get_effective_preferences(),
            trend_references=plan.trend_references,
            music_candidates=self.get_project_music_pool(project.project_id),
            selected_music_id=lock.music_candidate_id,
            music_output_mode_override="licensed_music_mix",
            music_intensity=plan.sound_design.music_intensity,
            preserve_original_audio=plan.sound_design.preserve_original_audio,
            reference_profile=ref_profile,
            reserve_candidates=reserve,
            blocked_source_ranges=blocked,
            beat_pace=pace,
            studio=self._studio_edit(
                project, summary.genre_prediction, assets, ref_profile, lock.bpm
            ),
        )
        if fresh.beat_lock is None:
            return None
        if fresh.beat_lock.music_candidate_id != lock.music_candidate_id:
            return None  # the reel's own track is gone: never re-cut it to another one
        return fresh

    def _draft_for_reel(
        self,
        project: ProjectResponse,
        existing: EditDecisionPlan,
        summary: ProjectAnalysisSummary,
        scenes: list[SceneSegment],
        ref_profile: ProjectReferenceProfile | None,
    ) -> tuple[list[ReelPlanDraft], ReelPlanDraft | None]:
        """Rebuild the project's drafts and find (or approximate) the one behind a stored reel."""
        drafts = build_reel_drafts(
            project_id=project.project_id,
            candidates=summary.candidates,
            feasibility=summary.feasibility,
            platforms=existing.platform_targets,
            target_count=len(self._generated_reel_ids(project.project_id))
            or project.requested_reels,
            custom_duration_sec=project.target_duration_sec,
            allow_clip_reuse=project.allow_clip_reuse,
            scenes=scenes,
            reference_profile=ref_profile,
        )
        matching_draft = next((d for d in drafts if d.reel_id == existing.reel_id), None)
        if matching_draft is None and summary.candidates:
            asset_ids = {s.asset_id for s in existing.timeline_segments}
            matching_cands = [
                c
                for c in summary.candidates
                if any(sp.asset_id in asset_ids for sp in c.narrative_unit.clip_spans)
            ] or summary.candidates[:2]
            matching_draft = ReelPlanDraft(
                reel_id=existing.reel_id,
                reel_index=1,
                title=existing.title,
                platform_targets=existing.platform_targets,
                target_duration_sec=existing.target_duration_sec,
                candidates=matching_cands,
            )
        return drafts, matching_draft

    def update_reel_creative_plan(
        self,
        project_id: str,
        reel_id: str,
        selected_music_id: str | None = None,
        music_output_mode: MusicOutputMode | None = None,
        music_intensity: float = 0.45,
        preserve_original_audio: bool = True,
        regenerate: bool = True,
        rerender: bool = True,
    ) -> tuple[EditDecisionPlan, RenderArtifact | None, QCReport | None]:
        """Apply music selection, intensity, audio preservation, and creative regeneration."""
        project = self._require_project(project_id)
        existing = self.plans.get(reel_id)
        if existing is None or existing.project_id != project_id:
            raise KeyError(f"Reel plan not found: {reel_id}")

        self.refresh_project_music_analysis(project_id)
        music_pool = self.get_project_music_pool(project_id)
        chosen = (
            next((c for c in music_pool if c.candidate_id == selected_music_id), None)
            if selected_music_id
            else None
        )
        if selected_music_id and chosen is None:
            raise KeyError(f"Music candidate not found: {selected_music_id}")

        if (
            music_output_mode == "licensed_music_mix"
            and chosen is not None
            and not chosen.license_verified
        ):
            raise ValueError(
                "Selected music candidate is not license-verified for embedded mixing."
            )

        assets = self.media.list_by_project(project_id)
        scenes = self._load_cached_scenes(assets)
        audios = self._load_cached_audio(assets)
        summary = self.cache.get_project_summary(project_id)
        lock_note: str | None = None

        if regenerate and summary is not None:
            ref_profile = self._reference_for(project)
            drafts, matching_draft = self._draft_for_reel(
                project, existing, summary, scenes, ref_profile
            )
            if matching_draft is not None:
                claimed = self._claimed_by_other_reels(project_id, reel_id)
                reserve, blocked = _beat_planning_scope(
                    project, summary, drafts, matching_draft, claimed
                )
                fresh = build_edit_decision_plan(
                    project=project,
                    genre_prediction=summary.genre_prediction,
                    registry=self.registry,
                    draft=matching_draft,
                    assets=assets,
                    scenes=scenes,
                    audio_analyses=audios,
                    user_preferences=self.calibrator.get_effective_preferences(),
                    trend_references=existing.trend_references,
                    music_candidates=music_pool,
                    selected_music_id=selected_music_id,
                    music_output_mode_override=music_output_mode,
                    music_intensity=music_intensity,
                    preserve_original_audio=preserve_original_audio,
                    reference_profile=ref_profile,
                    reserve_candidates=reserve,
                    blocked_source_ranges=blocked,
                    studio=self._studio_edit(
                        project,
                        summary.genre_prediction,
                        assets,
                        ref_profile,
                        chosen.bpm if chosen else None,
                    ),
                )
                updated_plan = fresh.model_copy(update={"revision": self._next_revision(existing)})
            else:
                updated_plan = existing.model_copy(
                    update={"revision": self._next_revision(existing)}
                )
        else:
            # Direct sound design update preserving timeline edits
            sd = existing.sound_design.model_copy()
            cd = existing.creative_direction.model_copy() if existing.creative_direction else None
            target_cand = chosen
            resolved_mode: MusicOutputMode = music_output_mode or sd.music_output_mode
            if target_cand is not None:
                if (
                    music_output_mode == "licensed_music_mix"
                    or (
                        music_output_mode is None
                        and target_cand.license_verified
                        and target_cand.embed_allowed
                        and target_cand.track_path
                    )
                ):
                    if not (target_cand.license_verified and target_cand.track_path):
                        raise ValueError("Selected music cannot be mixed without verified license.")
                    resolved_mode = "licensed_music_mix"
                elif resolved_mode == "licensed_music_mix":
                    resolved_mode = "clean_export"

            silent = music_intensity <= MIN_AUDIBLE_MUSIC_INTENSITY and sd.music_gain_db is None
            if resolved_mode == "licensed_music_mix" and silent:
                # The renderer mixes nothing this quiet: treat it as what it is, no music,
                # so the reel is not left cut to (and ducked under) a silent track.
                resolved_mode = "clean_export"

            sd_update: dict[str, Any]
            if resolved_mode == "disabled":
                sd_update = {
                    "music_output_mode": "disabled",
                    "music_track_path": None,
                    "music_license_verified": False,
                    "music_intensity": 0.0,
                    "preserve_original_audio": preserve_original_audio,
                }
            elif resolved_mode == "licensed_music_mix":
                track_p = target_cand.track_path if target_cand else sd.music_track_path
                lic_ok = target_cand.license_verified if target_cand else sd.music_license_verified
                lic_terms = (
                    target_cand.licensing_notes if target_cand else sd.music_license_terms
                )
                if not lic_ok or not track_p:
                    raise ValueError("No license-verified music file available for mixing.")
                sd_update = {
                    "music_output_mode": "licensed_music_mix",
                    "music_track_path": track_p,
                    "music_license_verified": True,
                    "music_license_terms": lic_terms,
                    "music_intensity": music_intensity,
                    "preserve_original_audio": preserve_original_audio,
                }
            else:
                sd_update = {
                    "music_output_mode": "clean_export",
                    "music_track_path": None,
                    "music_license_verified": False,
                    "music_intensity": music_intensity,
                    "preserve_original_audio": preserve_original_audio,
                }

            if target_cand is not None:
                sd_update["music_recommendation"] = MusicRecommendation(
                    mood=target_cand.target_mood.value,
                    bpm_range=target_cand.bpm_range,
                    reference_style=f"{target_cand.title} ({target_cand.target_mood.value})",
                    embed_unlicensed_audio=False,
                    note=target_cand.licensing_notes,
                    candidate_id=target_cand.candidate_id,
                    energy_level=target_cand.energy_level,
                    license_status=target_cand.license_status,
                )
                if cd is not None:
                    cd.music_candidate_id = target_cand.candidate_id
                    cd.music_direction_title = target_cand.title
                    cd.music_bpm = target_cand.bpm
                    cd.music_energy = target_cand.energy_level

            # The in-point, tempo and beat phase belong to one track; never carry them over.
            timing, plan_update, lock_note = retime_kept_timeline(
                existing, resolved_mode, sd_update.get("music_track_path"), target_cand
            )
            sd_update.update(timing)
            if lock_note:
                plan_update["beat_note"] = lock_note
            still_true = decisions_after_retime(existing, plan_update)
            if cd is not None and still_true is not None:
                cd.beat_sync_decisions = still_true
            new_sd = sd.model_copy(update=sd_update)
            updated_plan = existing.model_copy(
                update={
                    "revision": self._next_revision(existing),
                    "sound_design": new_sd,
                    "creative_direction": cd,
                    **plan_update,
                }
            )
            ref_profile = self._reference_for(project)
            updated_plan = self._refinish(project, updated_plan, assets, audios, ref_profile)

        self.plans.save(updated_plan)

        if not rerender:
            write_reel_creative_report(updated_plan, project, self.settings)
            return updated_plan, None, None

        ref_profile = self._reference_for(project)
        all_plans = self.plans.list_by_project(project_id)
        hw = probe_hardware(self.settings)
        _, qc, creative_qc, saved_arts = self._render_evaluate_and_save(
            project=project,
            plan=updated_plan,
            all_plans=all_plans,
            assets=assets,
            scenes=scenes,
            audios=audios,
            ref_profile=ref_profile,
            encoder=hw.selected_video_encoder,
            approval_state=ApprovalStatus.PENDING_REVIEW,
            summary_note=" ".join(
                filter(None, ["Updated music / creative controls.", lock_note])
            ),
        )
        self._write_canonical_edl(project_id, all_plans)
        write_reel_creative_report(
            updated_plan, project, self.settings, qc=qc, creative_qc=creative_qc
        )
        primary_plat = updated_plan.platform_targets[0]
        primary_artifact = next(
            (a for a in saved_arts if a.platform_target == primary_plat),
            saved_arts[0],
        )
        return updated_plan, primary_artifact, qc

    def get_reel_creative_report(
        self,
        project_id: str,
        reel_id: str,
    ) -> tuple[dict[str, Any], str]:
        """Generate or return persisted per-Reel Creative Decision Report."""
        project = self._require_project(project_id)
        plan = self.plans.get(reel_id)
        if plan is None or plan.project_id != project_id:
            raise KeyError(f"Reel plan not found: {reel_id}")
        qc = self.qc_reports.get_latest(reel_id)
        cqc = self.creative_qc_reports.get_latest(reel_id)
        # Measurements of another revision say nothing about this plan.
        if cqc is not None and cqc.revision != plan.revision:
            cqc = None
        if qc is not None:
            same = (
                qc.revision == plan.revision
                if qc.revision is not None  # reports stored before revisions were recorded:
                else cqc is not None and qc.output_path == cqc.output_path
            )
            if not same:
                qc = None
        json_path, md_path = write_reel_creative_report(
            plan, project, self.settings, qc=qc, creative_qc=cqc
        )
        return (
            json.loads(json_path.read_text(encoding="utf-8")),
            md_path.read_text(encoding="utf-8"),
        )

    def submit_review(
        self,
        project_id: str,
        reel_id: str,
        status: ApprovalStatus,
        feedback_text: str = "",
    ) -> dict[str, Any]:
        """Approve or reject a rendered Reel and calibrate creator preferences."""
        plan = self.plans.get(reel_id)
        if plan is None or plan.project_id != project_id:
            raise KeyError(f"Reel plan not found: {reel_id}")
        self.reviews.record(project_id, reel_id, status, feedback_text=feedback_text)
        self.plans.update_artifact_approval(reel_id, status)
        prefs = self.calibrator.apply_review_feedback(plan, status, feedback_text=feedback_text)

        artifacts = self.plans.list_render_artifacts(project_id)
        project = self._require_project(project_id)
        if (
            artifacts
            and all(a.approval_status != ApprovalStatus.PENDING_REVIEW for a in artifacts)
            and project.latest_job_id
        ):
            self.jobs.update_stage(
                project.latest_job_id,
                JobStatus.COMPLETED,
                JobStage.FINAL_EXPORT,
                100.0,
            )
        return {"reel_id": reel_id, "status": status.value, "preferences": prefs}

    def _require_project(self, project_id: str) -> ProjectResponse:
        proj = self.projects.get(project_id)
        if proj is None:
            raise KeyError(f"Project not found: {project_id}")
        return proj

    def _load_cached_scenes(self, assets: list[MediaAsset]) -> list[SceneSegment]:
        out: list[SceneSegment] = []
        for asset in assets:
            cached = self.cache.get(asset.asset_id, asset.sha256_prefix, SCENES_CACHE)
            if cached and isinstance(cached.get("items"), list):
                out.extend(SceneSegment.model_validate(s) for s in cached["items"])
        return out

    def _load_cached_audio(self, assets: list[MediaAsset]) -> list[AudioAnalysis]:
        out: list[AudioAnalysis] = []
        for asset in assets:
            cached = self.cache.get(asset.asset_id, asset.sha256_prefix, AUDIO_CACHE)
            if cached:
                out.append(AudioAnalysis.model_validate(cached))
        return out
